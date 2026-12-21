"""Check that the single-image decision is measured at GLM's actual answer position."""
import argparse
from pathlib import Path
from time import perf_counter

from contact_track import read, require, save
from evidence_glm import Engine, sha
from lens_bridge import forward, question, render
from relay_inputs import unpack

BOX = "<|begin_of_box|>"


def run(model, archive, root):
    _, pics = unpack(archive)
    orig = read(root/"single.json")
    require(orig["meta"]["archive"] == sha(archive.read_bytes()) and set(pics) == set(orig["rows"]))
    e = Engine(model)
    tok = e.p.tokenizer
    ident = tok.convert_tokens_to_ids(BOX)
    require(tok.encode(BOX, add_special_tokens=False) == [ident])
    require(all(r["top"] == ident for pair in orig["rows"].values() for r in pair),
            "First token isn't consistently a box. Check unconstrained outputs before using this control.")
    for k in ("config", "template", "transformers", "labels", "attention", "torch", "gpu"):
        require(orig["model"][k] == e.meta[k])
    meta = dict(parent=orig["meta"], first=ident, prefix=BOX, code=sha(Path(__file__).read_bytes()))
    prompts = [render(e.p, question(b)) for b in (False, True)]
    for prompt in prompts:
        base = tok.encode(prompt, add_special_tokens=False)
        for label, option in zip("AB", e.ids):
            require(tok.encode(prompt+BOX+label, add_special_tokens=False) == base+[ident, option])
    dest = root/"slot.json"
    obj = read(dest) if dest.exists() else dict(meta=meta, model=e.meta, rows={})
    require(obj["meta"] == meta)
    start = perf_counter()
    with e.t.inference_mode():
        for i, k in enumerate(sorted(pics)):
            if k in obj["rows"]:
                continue
            pair = []
            for f, prompt in enumerate(prompts):
                before = orig["rows"][k][f]
                require(before["prompt"] == sha(prompt.encode()) and before["flip"] == f)
                row = forward(e, prompt+BOX, [pics[k]])
                require(row["tokens"] == before["tokens"]+1 and row["grid"] == before["grid"])
                row.update(flip=bool(f))
                pair.append(row)
            obj["rows"][k] = pair
            if i % 12 == 0 or i+1 == len(pics):
                save(dest, obj)
                print("answer", i+1, len(pics), round(perf_counter()-start, 2), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "root"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
