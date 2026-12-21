"""Frozen GLM-4.6V-Flash, image-token taps and receipt-only swaps. No answer key or fitting."""
import argparse
from copy import deepcopy
import inspect
from pathlib import Path
from time import perf_counter

import numpy as np

from contact_track import read, require, save
from evidence_glm import Engine, sha, text
from relay_glm import messages, PREFIX, TOOLS
from relay_inputs import unpack

STAGES = ("block12", "block24", "norm", "pre", "post")
LAYERS = (1, 20, 40)
POOLS = ("global", "center", "contact")


def masks(h, w, xy):
    """2x2 groups are contiguous. Region selection uses group centres on the resized image."""
    y, x = np.mgrid[0:h, 0:w]
    x, y = (x.ravel()+.5)/w, (y.ravel()+.5)/h
    mid = (abs(x-.5) <= .25) & (abs(y-.5) <= .25)
    local = np.zeros_like(mid)
    if xy is not None:
        u, v = xy
        require(0 <= u < 448 and 0 <= v < 252)
        # Radius 48 on the original geometry detector's 448 x 252 canvas.
        local = (448*x-u-.5)**2 + (252*y-v-.5)**2 <= 48**2
        require(local.any())
    require(mid.any())
    return (np.ones_like(mid), mid, local)


def validate(plan, jobs, images):
    require(set(plan) == {"archive", "pairs", "xy"} and set(plan["xy"]) == set(images))
    groups = {tuple(j["options"]) for j in jobs.values()}
    require(len(plan["pairs"]) == len(groups))
    used = set()
    for pair in plan["pairs"]:
        a, b = pair
        require(a < b and jobs[a]["options"] == jobs[b]["options"])
        require(jobs[a]["receipt"] != jobs[b]["receipt"])
        used.add(tuple(jobs[a]["options"]))
    require(used == groups)


def prompt(engine, task):
    items, tools = messages(), deepcopy(TOOLS)
    if task == "copy":
        tools[0]["function"]["description"] = "返回要查找的原图。"
        items[0]["content"][0] = text("下面有两张候选图。先调用 inspect_source 获得要查找的图片。"
                                     "该图片与其中一个候选完全相同。调用 review_window 选择与它完全相同的候选。"
                                     "只输出函数调用。")
        items[2]["content"][0] = text("要查找的原图")
        items[3]["content"] = "现在调用一次 review_window 选择与原图完全相同的候选。"
    else:
        require(task == "route")
    raw = engine.p.apply_chat_template(items, tools=tools, tokenize=False, enable_thinking=False,
                                       add_generation_prompt=True) + PREFIX
    require(raw.count("<|begin_of_image|>") == 3 and "<think></think>" in raw)
    tok = engine.p.tokenizer
    for label, t in zip("AB", engine.ids):
        require(tok.encode(raw+label, add_special_tokens=False) == tok.encode(raw, add_special_tokens=False)+[t])
    return raw


class Taps:
    def __init__(self, e):
        self.e = e
        base, self.t = e.model.model, e.t
        v, lm = base.visual, base.language_model
        require(v.spatial_merge_size == 2 and len(v.blocks) == 24 and len(lm.layers) == 40)
        self.hooks = []
        self.head = e.model.lm_head.weight[e.ids].detach().float()
        require(e.model.lm_head.bias is None)

        def store(name):
            def capture(_module, _args, output):
                self.h[name] = output
            return capture

        for i in (12, 24):
            self.hooks.append(v.blocks[i-1].register_forward_hook(store("block"+str(i))))
        self.hooks.append(v.post_layernorm.register_forward_hook(store("norm")))
        self.hooks.append(v.merger.register_forward_hook(self.merge))
        self.hooks.append(lm.register_forward_pre_hook(self.embeds, with_kwargs=True))
        for i in LAYERS:
            self.hooks.append(lm.layers[i-1].register_forward_hook(store("l"+str(i))))
        self.hooks.append(lm.norm.register_forward_hook(store("final")))

    def merge(self, module, args, out):
        self.h["pre"] = args[0]
        if self.donor is not None:
            n = self.counts[-1]
            require(out[-n:].shape == self.donor.shape and out.dtype == self.donor.dtype)
            before = out
            out = out.clone()
            out[-n:] = self.donor
            require(self.t.equal(before[:-n], out[:-n]) and not self.t.equal(before[-n:], out[-n:]))
        self.h["post"] = out
        return out

    def embeds(self, module, args, kwargs):
        self.h["inserted"] = kwargs["inputs_embeds"][0, self.index]

    def forward(self, images, raw, donor=None):
        self.h, self.donor = {}, donor
        x = self.e.p(text=raw, images=images, return_tensors="pt")
        x.pop("token_type_ids", None)
        grid = x.image_grid_thw.tolist()
        require(len(grid) == 3 and all(t == 1 and h % 2 == w % 2 == 0 for t, h, w in grid))
        self.grids = [(h//2, w//2) for t, h, w in grid]
        self.counts = [h*w for h, w in self.grids]
        idx = (x.input_ids[0] == self.e.p.image_token_id).nonzero().flatten()
        require(len(idx) == sum(self.counts))
        for group in idx.split(self.counts):
            require(int(group[-1]-group[0])+1 == len(group))
        self.index = idx.to("cuda:0")
        x = x.to("cuda:0")
        out = self.e.model(**x, use_cache=False, logits_to_keep=1)
        require(self.t.equal(self.h["inserted"], self.h["post"]))
        logits = out.logits[0, -1].float()
        a, b = logits[self.e.ids].tolist()
        # High precision on the final two output rows only. The hidden states are still BF16.
        high = self.head @ self.h["final"][0, -1].float()
        return dict(ab=a-b, fp=float(high[0]-high[1]), top=int(logits.argmax()),
                    grid=grid, tokens=int(x.input_ids.shape[1]), prompt=sha(raw.encode()))

    def visual(self, positions):
        n = sum(self.counts)
        batch = []
        weights = np.zeros((3*len(POOLS), n), np.float32)
        start = 0
        for i, ((h, w), xy) in enumerate(zip(self.grids, positions, strict=True)):
            for k, mask in enumerate(masks(h, w, xy)):
                weights[i*len(POOLS)+k, start:start+h*w] = mask/max(1, int(mask.sum()))
            start += h*w
        weights = self.t.tensor(weights, device="cuda:0")
        for name in STAGES:
            z = self.h[name]
            group = 4 if name in STAGES[:3] else 1
            require(z.ndim == 2 and len(z) == n*group)
            grid = z.view(n, group, -1).float().mean(1)
            batch.append((weights @ grid).view(3, len(POOLS), -1))
        return self.t.cat(batch, -1).cpu().numpy()

    def contextual(self):
        # [layer, option A / B / receipt / decision, dim]; states after each block, before final norm.
        out = []
        for k in LAYERS:
            z = self.h["l"+str(k)][0]
            pools = [chunk.float().mean(0) for chunk in z[self.index].split(self.counts)]
            out.append(self.t.stack(pools+[z[-1].float()]))
        return self.t.stack(out).cpu().numpy()


def atomic_npz(path, **values):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)


def run(model, archive, schedule, root):
    jobs, images = unpack(archive)
    plan = read(schedule)
    validate(plan, jobs, images)
    require(plan["archive"] == sha(archive.read_bytes()))
    root.mkdir(exist_ok=True, parents=True)
    engine = Engine(model)
    torch = engine.t
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = dict(archive=plan["archive"], schedule=sha(schedule.read_bytes()), model=engine.meta,
                impl=sha(Path(inspect.getsourcefile(type(engine.model))).read_bytes()),
                code=sha(Path(__file__).read_bytes()))
    raws = {k: prompt(engine, k) for k in ("route", "copy")}
    begin = perf_counter()
    results = dict(meta=meta, rows={}, patches={}, controls={})
    vectors, context, donors = {}, [], {}
    subset = {h for pair in plan["pairs"] for h in pair}
    repeat_error = 0.
    with torch.inference_mode():
        taps = Taps(engine)
        for i, (h, j) in enumerate(sorted(jobs.items())):
            rows = []
            for flip in (False, True):
                opts = j["options"][::-1] if flip else j["options"]
                keys = [*opts, j["receipt"]]
                row = taps.forward([images[k] for k in keys], raws["route"])
                row["flip"] = flip
                rows.append(row)
                if i == 0 and not flip:
                    results["dims"] = {k: list(taps.h[k].shape) for k in STAGES}
                    print("example", row, results["dims"], flush=True)
                vec = taps.visual([plan["xy"][k] for k in keys])
                for k, v in zip(keys, vec):
                    if k in vectors:
                        repeat_error = max(repeat_error, float(abs(vectors[k]-v).max()))
                    else:
                        vectors[k] = v.copy()
                if h in subset and not flip:
                    donors[h] = taps.h["post"][-taps.counts[-1]:].clone().cpu()
                if h in subset:
                    context.append(taps.contextual())
            results["rows"][h] = rows
            if i % 16 == 0:
                print("taps", i+1, len(jobs), round(perf_counter()-begin, 2), flush=True)
                save(root/"probe.json", results)
        require(set(images) == set(vectors) and set(donors) == subset)
        results["repeat_error"] = repeat_error
        atomic_npz(root/"states.npz", names=sorted(vectors), vectors=np.stack([vectors[k] for k in sorted(vectors)]),
                   jobs=sorted(subset), context=np.stack(context).reshape(len(subset), 2, *context[0].shape))
        results["states"] = sha((root/"states.npz").read_bytes())
        save(root/"probe.json", results)
        print("features", repeat_error, round(perf_counter()-begin, 2), flush=True)
        for i, pair in enumerate(plan["pairs"]):
            for h, donor in (pair, pair[::-1]):
                j = jobs[h]
                rows = []
                for flip in (False, True):
                    opts = j["options"][::-1] if flip else j["options"]
                    pics = [images[k] for k in [*opts, j["receipt"]]]
                    row = taps.forward(pics, raws["route"], donors[donor].to("cuda:0"))
                    row.update(flip=flip, donor=donor)
                    rows.append(row)
                results["patches"][h] = rows
            save(root/"probe.json", results)
            if i % 4 == 0:
                print("patch", i+1, round(perf_counter()-begin, 2), flush=True)
        # Same image grid for all three inputs here. Only the instructions differ between controls.
        for i, (a, b) in enumerate(sorted({tuple(j["options"]) for j in jobs.values()})):
            for k in (a, b):
                rows = []
                for task in ("route", "copy"):
                    for flip in (False, True):
                        opts = (b, a) if flip else (a, b)
                        row = taps.forward([images[x] for x in (*opts, k)], raws[task])
                        row.update(flip=flip, task=task)
                        rows.append(row)
                require(k not in results["controls"])
                results["controls"][k] = rows
            if i % 4 == 0:
                print("copy", i+1, round(perf_counter()-begin, 2), flush=True)
            save(root/"probe.json", results)
    results["seconds"] = perf_counter()-begin
    results["peak_mib"] = torch.cuda.max_memory_allocated()/2**20
    save(root/"probe.json", results)
    print("done", results["seconds"], results["peak_mib"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "archive", "schedule", "root"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
