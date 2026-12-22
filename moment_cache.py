"""Compare direct GLM window scoring with a CPU cache of visual merger outputs.

Use --audit for a CPU-only review. The video command uses local weights and CUDA.
No calls to an inference service. Input videos and query results stay local.
"""
import argparse
import io
import json
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image


def margin(ab):
    (a, b), (c, d) = ab
    return (a - b - c + d) / 2


def nearest(times, t):
    i = min(len(times) - 1, int(np.searchsorted(times, t)))
    return i - 1 if i and t - times[i-1] <= times[i] - t else i


def schedule(times, count):
    """Four sampled positions per two-second window. Preserve repeated indices."""
    times = np.asarray(times, dtype=float)
    if (count < 1 or len(times) < 2 or times[0] != 0 or times[-1] < 2
            or not np.isfinite(times).all() or not (np.diff(times) > 0).all()):
        raise ValueError("Need increasing source times from 0, covering 2 seconds or more")
    return [
        (float(t), tuple(nearest(times, t + (j + .5) / 2) for j in range(4)))
        for t in np.linspace(0, times[-1] - 2, count)
    ]


def summarize(rows):
    """Validate complete rectangular measurements. Count changes around zero explicitly."""
    if not rows:
        raise ValueError("No requests")
    pairs = [(r["window"], r["query"]) for r in rows]
    windows = {i for i, _ in pairs}
    queries = {j for _, j in pairs}
    if len(set(pairs)) != len(rows) or len(rows) != len(windows) * len(queries):
        raise ValueError("Require exactly one row per window and query")
    baseline, cached, exact, flips = [], [], 0, 0
    for r in rows:
        a = np.asarray(r["normal"]["ab"], float)
        b = np.asarray(r["hot"]["ab"], float)
        if a.shape != (2, 2) or b.shape != (2, 2) or not np.isfinite([a, b]).all():
            raise ValueError("Invalid paired scores")
        exact += int(np.array_equal(a, b))
        flips += int((margin(a) > 0) != (margin(b) > 0))
        baseline.append(r["normal"]["seconds"])
        cached.append(r["hot"]["seconds"])
    fixed = {(r["cache_s"], r["layout_batch_s"], r["cache_bytes"]) for r in rows}
    if len(fixed) != 1:
        raise ValueError("Mixed builds; summarize a single uninterrupted run at a time")
    build, layout, size = fixed.pop()
    times = [build, layout, *baseline, *cached]
    if not np.isfinite(times).all() or min(times) < 0 or size <= 0:
        raise ValueError("Bad time or storage accounting")
    return dict(windows=len(windows), queries=len(queries), requests=len(rows),
                all_four_equal=exact, flips=flips, normal_s=sum(baseline),
                normal_ms=median(baseline) * 1000, hot_ms=median(cached) * 1000,
                build_s=build, layout_s=layout, hot_s=sum(cached),
                cached_total_s=build + layout + sum(cached), cpu_mib=size / 2**20)


def make_bank(video, dest, rate=4):
    """Decode PTS on CPU. Use explicit orientation and a fixed-resolution source."""
    import av
    import cv2
    cv2.setNumThreads(1)
    frames = []
    size = first = prev = None
    want = 0
    with av.open(str(video)) as c, zipfile.ZipFile(dest, "x") as z:
        stream = c.streams.video[0]
        stream.thread_count = 2
        for i, frame in enumerate(c.decode(stream)):
            if frame.pts is None:
                raise ValueError("Source lacks presentation timestamps")
            now = float(frame.pts * frame.time_base)
            if first is None:
                first = now
            if prev is not None and now < prev:
                raise ValueError("Nonmonotone presentation timestamps")
            prev = now
            t = now - first
            if t * rate + 1e-5 < want:
                continue
            want = int(t * rate + 1e-5) + 1
            pixels = frame.to_ndarray(format="bgr24")
            h, w = pixels.shape[:2]
            scale = min(448 / max(w, h), 1)
            shape = (round(w * scale), round(h * scale))
            if size and shape != size:
                raise ValueError("Source changes size")
            size = shape
            pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 86])
            if not ok:
                raise ValueError("Cannot encode frame")
            z.writestr(f"{len(frames)}.jpg", jpg.tobytes())
            frames.append([i, round(t, 6), int(frame.pts)])
        if not frames:
            raise ValueError("No decoded frames")
        z.writestr("index.json", json.dumps(dict(size=size, frames=frames)))


def prompts(p, q):
    start = "这些画面按时间从早到晚拍摄。"
    desc = f"检索要求：{q}。只判断这段画面中是否出现该动作。仅出现相应人物、场景或器材不算。"
    result = []
    for answer in ("A=有，B=没有。", "A=没有，B=有。"):
        content = [dict(type="text", text=start)] + [dict(type="image")] * 4
        content.append(dict(type="text", text=desc + answer + "请只输出一个英文字母。"))
        raw = p.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                                    enable_thinking=False, add_generation_prompt=True)
        if raw.count("<|begin_of_image|>") != 4:
            raise ValueError("Unexpected image slots")
        result.append(raw + "<|begin_of_box|>")
    return result


class WindowReader:
    """Only valid for one engine, one immutable bank, one layout and one session."""
    def __init__(self, engine, bank, size):
        self.e, self.z, self.size = engine, bank, size
        self.p, self.t, self.model = engine.p, engine.t, engine.model
        self.lm = self.model.model.language_model
        self.layout = {}
        self.cache = {}
        self.p.tokenizer.padding_side = "left"

    def images(self, indices):
        return [Image.open(io.BytesIO(self.z.read(f"{k}.jpg"))).convert("RGB")
                .resize(self.size, Image.Resampling.BICUBIC) for k in indices]

    def encode(self, q, images):
        x = self.p(text=prompts(self.p, q), images=images, padding=True, return_tensors="pt")
        x.pop("token_type_ids", None)
        if not (x.input_ids[:, -1] == 151361).all():
            raise ValueError("This readout requires the GLM-4.6V answer box token")
        return x

    def build(self, tasks, queries):
        t = self.t
        t.cuda.synchronize()
        start = perf_counter()
        for _, ids in tasks:
            if ids in self.cache:
                continue
            # Preserve the direct input batch, including both possible answer maps.
            x = self.encode(queries[0], self.images(ids * 2))
            features = self.model.model.get_image_features(
                x.pixel_values.cuda(), x.image_grid_thw.cuda(), return_dict=True).pooler_output
            if len(features) != 8:
                raise ValueError("Unexpected number of images")
            left, right = t.cat(features[:4], 0), t.cat(features[4:], 0)
            if not t.equal(left, right):
                raise ValueError("Cannot deduplicate unequal halves")
            self.cache[ids] = left.detach().contiguous().cpu()
        t.cuda.synchronize()
        build = perf_counter() - start
        total = sum(x.numel() * x.element_size() for x in self.cache.values())
        start = perf_counter()
        for q in queries:
            x = self.encode(q, [Image.new("RGB", self.size)] * 8)
            del x["pixel_values"]
            pos, _ = self.model.model.get_rope_index(**x)
            self.layout[q] = (x.input_ids, x.image_grid_thw, x.attention_mask,
                              x.input_ids == self.p.image_token_id, pos)
        return dict(cache_s=build, layout_batch_s=perf_counter()-start, cache_bytes=total)

    def normal(self, q, ids):
        x = self.encode(q, self.images(ids) * 2)
        tokens, grid, *_ = self.layout[q]
        if not self.t.equal(tokens, x.input_ids) or not self.t.equal(grid, x.image_grid_thw):
            raise ValueError("Variable image or token layout")
        return self.model(**x.to("cuda:0"), logits_to_keep=1, use_cache=False).logits

    def hot(self, q, ids):
        tokens, _, att, mask, pos = self.layout[q]
        emb = self.lm.embed_tokens(tokens.cuda())
        feat = self.cache[ids].repeat(2, 1).cuda()
        if feat.size(0) != int(mask.sum()) or feat.size(1) != emb.size(-1):
            raise ValueError("Visual token shape mismatch")
        emb = emb.masked_scatter(mask.cuda().unsqueeze(-1), feat)
        y = self.lm(inputs_embeds=emb, attention_mask=att.cuda(), position_ids=pos.cuda(),
                    use_cache=False)
        return self.model.lm_head(y.last_hidden_state[:, -1:])

    def timed(self, call, q, ids):
        self.t.cuda.synchronize()
        self.t.cuda.reset_peak_memory_stats()
        start = perf_counter()
        y = call(q, ids)
        ab = y[:, -1, self.e.ids].float().tolist()
        top = y[:, -1].argmax(-1).tolist()
        self.t.cuda.synchronize()
        return dict(ab=ab, score=margin(ab), top=top, seconds=perf_counter()-start,
                    peak_mib=round(self.t.cuda.max_memory_allocated()/2**20))


def benchmark(engine, bank, queries, count):
    if not queries or len(set(queries)) != len(queries) or any(not q.strip() for q in queries):
        raise ValueError("Provide distinct, nonempty queries")
    with zipfile.ZipFile(bank) as z, engine.t.inference_mode():
        meta = json.loads(z.read("index.json"))
        frames = meta["frames"]
        tasks = schedule([x[1] for x in frames], count)
        w, h = meta["size"]
        reader = WindowReader(engine, z, (280, 168) if w > h else (168, 280))
        costs = reader.build(tasks, queries)
        for fn in (reader.normal, reader.hot):
            reader.timed(fn, queries[0], tasks[0][1])
        rows = []
        for k, (start, ids) in enumerate(tasks):
            for j, q in enumerate(queries):
                row = dict(window=k, query=j, span=[start, start+2], idx=ids,
                           source=[frames[i][:2] for i in ids], **costs)
                keys = ["normal", "hot"] if len(rows) % 2 == 0 else ["hot", "normal"]
                for key in keys:
                    row[key] = reader.timed(getattr(reader, key), q, ids)
                rows.append(row)
        return dict(engine=engine.meta, queries=queries, summary=summarize(rows), rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", type=Path, help="CPU audit of a previous benchmark JSON")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--video", type=Path)
    ap.add_argument("--query", action="append")
    ap.add_argument("--windows", type=int, default=24)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.audit:
        out = summarize(json.loads(args.audit.read_bytes())["rows"])
    else:
        if not all([args.video, args.model, args.query, args.out]):
            ap.error("benchmark requires --video, --model, --query and --out")
        if args.out.exists():
            ap.error("choose a new output file")
        from evidence_glm import Engine
        with tempfile.TemporaryDirectory() as temp:
            bank = Path(temp) / "frames.zip"
            start = perf_counter()
            make_bank(args.video, bank)
            prepare_s = perf_counter() - start
            report = benchmark(Engine(args.model), bank, args.query, args.windows)
            report["prepare_s"] = prepare_s
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, allow_nan=False)
        out = report["summary"]
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
