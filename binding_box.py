"""Read the format decision and the next letter in a single causal GLM pass."""
import argparse
import io
import json
import math
from pathlib import Path
from time import perf_counter
import zipfile

from PIL import Image

from binding_glm import question, uid, require
from evidence_glm import Engine, sha, write

BOX = 151361


def call(engine, images, reverse):
    p, torch = engine.p, engine.t
    prefix = p.apply_chat_template(question(reverse), tokenize=False, enable_thinking=False,
                                   add_generation_prompt=True)
    require(prefix.count("<|begin_of_image|>") == 4 and "<think></think>" in prefix)
    prompt = prefix+"<|begin_of_box|>"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    x = p(text=prompt, images=images, return_tensors="pt")
    x.pop("token_type_ids", None)
    n = int((x.input_ids == p.image_token_id).sum())
    require(n == 576 and int(x.input_ids[0, -1]) == BOX)
    context = x.to("cuda:0")
    with torch.inference_mode():
        logits = engine.model(**context, use_cache=False, logits_to_keep=2).logits[0].float()
        top = logits.argmax(dim=-1).tolist()
        ab = (logits[:, engine.ids[0]]-logits[:, engine.ids[1]]).tolist()
    torch.cuda.synchronize()
    require(len(top) == len(ab) == 2 and all(map(math.isfinite, ab)))
    return dict(top=top, ab=ab, visual=n, prompt_sha=sha(prompt.encode()), initial_sha=sha(prefix.encode()),
                tokens=x.input_ids.shape[1], seconds=perf_counter()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


def infer(engine, archive, out):
    out.mkdir(exist_ok=True, parents=True)
    meta = dict(engine.meta, archive=sha(archive.read_bytes()), reader=sha(Path(__file__).read_bytes()),
                question=sha(Path(question.__code__.co_filename).read_bytes()),
                engine=sha(Path(Engine.call.__code__.co_filename).read_bytes()))
    path = out/"engine.json"
    if path.exists():
        old = json.loads(path.read_bytes())
        require(all(old[k] == v for k, v in meta.items() if k not in ("load_s", "free_mib")))
    else:
        write(path, meta)
    with zipfile.ZipFile(archive) as z:
        plan = json.loads(z.read("plan.json"))
        for i, (h, names) in enumerate(sorted(plan.items()), 1):
            require(uid(names) == h)
            dst = out/(h+".json")
            if dst.is_file():
                require(json.loads(dst.read_bytes())["images"] == names)
                continue
            images = []
            for digest in names:
                data = z.read(digest+".png")
                require(sha(data) == digest)
                im = Image.open(io.BytesIO(data)).convert("RGB")
                require(im.size == (448, 252))
                images.append(im)
            runs = [call(engine, images, rev) for rev in (False, True)]
            write(dst, dict(images=names, runs=runs))
            if i == 1 or i % 20 == 0 or i == len(plan):
                print(out.name, i, len(plan), flush=True)
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob("*.json")):
            z.write(p, p.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    infer(Engine(a.model), a.archive, a.out)
