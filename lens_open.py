"""Unforced three-picture QA. Keep format adherence separate from an explicit final answer."""
import argparse
from pathlib import Path
import re
from time import perf_counter

from contact_track import read, require, save
from evidence_glm import Engine, sha
from lens_bridge import render
from lens_readout import plain
from relay_inputs import unpack

END = r"(?:<\|(?:endoftext|user|observation|assistant)\|>\s*)+$"
BOXED = r"<\|begin_of_box\|>\s*([AB])\s*<\|end_of_box\|>"


def classify(raw, finished):
    """A strict one-letter response or a separate, unambiguous closing answer. Never infer from mentions."""
    if not finished:
        return dict(strict=None, final=None, kind="cut")
    s = re.sub(END, "", raw.strip()).strip()
    m = re.fullmatch(BOXED+r"|([AB])", s)
    if m:
        answer = "AB".index(next(x for x in m.groups() if x))
        return dict(strict=answer, final=answer, kind="strict")
    end = re.search(BOXED+r"[。.!！]?$", s)
    if not end:
        end = re.search(r"(?:^|\n|答案(?:是|为|[:：])|选择|选项|应选)\s*(?:候选\s*)?\*{0,2}([AB])\*{0,2}[。.!！]?$", s)
    if end:
        return dict(strict=None, final="AB".index(end[1]), kind="suffix")
    return dict(strict=None, final=None, kind="no_suffix")


def run(model, archive, root, batch=4):
    require(1 <= batch <= 8)
    jobs, pics = unpack(archive)
    previous = read(root/"answer.json")
    require(previous["meta"]["parent"]["archive"] == sha(archive.read_bytes()) and set(jobs) == set(previous["rows"]))
    e = Engine(model)
    raw = render(e.p, plain())
    stops = e.model.generation_config.eos_token_id
    stops = [stops] if isinstance(stops, int) else list(stops)
    meta = dict(parent=previous["meta"], code=sha(Path(__file__).read_bytes()),
                prompt=sha(raw.encode()), limit=128, batch=batch, stops=stops)
    dest = root/"open.json"
    rec = read(dest) if dest.exists() else dict(meta=meta, model=e.meta, rows={})
    require(rec["meta"] == meta)
    todo = []
    for k in sorted(jobs):
        for f in (0, 1):
            before = previous["rows"][k][f]
            require(before["start"]["prompt"] == meta["prompt"] and before["flip"] == f)
            if k not in rec["rows"] or rec["rows"][k][f] is None:
                todo.append((k, f))
    start = perf_counter()
    with e.t.inference_mode():
        for i in range(0, len(todo), batch):
            group = todo[i:i+batch]
            images = []
            for k, f in group:
                j = jobs[k]
                keys = j["options"][::-1] if f else j["options"]
                images += [pics[x] for x in [*keys, j["receipt"]]]
            x = e.p(text=[raw]*len(group), images=images, return_tensors="pt")
            x.pop("token_type_ids", None)
            n = int(x.input_ids.shape[1])
            require(all(n == previous["rows"][k][f]["start"]["tokens"] for k, f in group))
            require(x.image_grid_thw.tolist() == [[1, 14, 24], [1, 14, 24], [1, 22, 40]]*len(group))
            x = x.to("cuda:0")
            out = e.model.generate(**x, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=meta["limit"])
            for (k, f), ids in zip(group, out[:, n:].tolist(), strict=True):
                end = next((a for a, v in enumerate(ids) if v in stops), None)
                seq = ids if end is None else ids[:end]
                text = e.p.tokenizer.decode(seq, skip_special_tokens=False)
                info = classify(text, end is not None)
                row = dict(flip=bool(f), first=int(ids[0]), finished=end is not None,
                           length=len(seq), raw=text, **info)
                rec["rows"].setdefault(k, [None, None])[f] = row
            save(dest, rec)
            print("qa", i+len(group), len(todo), round(perf_counter()-start, 2),
                  round(e.t.cuda.max_memory_allocated()/2**20), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--batch", type=int, default=4)
    run(**vars(cli.parse_args()))
