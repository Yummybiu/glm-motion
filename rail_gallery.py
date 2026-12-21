"""Anonymous two-class prototypes. Both readers consume the very same PNGs and references."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

from PIL import Image
from evidence_glm import sha, write
from rail_glm import check

MODES = ("rgb", "point", "axis", "path", "shuffle", "only", "diagram", "swap")
SIZE = (392, 224)


def support(events, n, query):
    # Pick whole recordings before assigning either class. Independent of predictions and cues.
    candidates = []
    for i in range(0, 4*n, 2):
        pair = events[i:i+2]
        if pair[0]["person"] == query["person"] or query["pair"]//2 == pair[0]["pair"]//2:
            continue
        rank = sha("".join(sorted(e["source"] for e in pair)).encode())
        candidates.append((rank, pair))
    sites = {5: [], 6: []}
    chosen = set()
    for _, pair in sorted(candidates):
        if pair[0]["person"] in chosen:
            continue
        check({e["target"] for e in pair} == {5, 6})
        chosen.add(pair[0]["person"])
        for e in pair:
            sites[e["target"]].append(e["job"])
        if len(chosen) == 2:
            break
    check(len(chosen) == 2)
    return [sites[5], sites[6]]


def build(root):
    from rail_cv import read_inputs
    key, plan, jobs = read_inputs(root)
    events, n = key["events"], len(plan["blocks"])
    table, refs, pngs = {}, {}, {}
    with zipfile.ZipFile(root/"bundle.zip") as z:
        def convert(h):
            if h not in pngs:
                data = z.read(h+".png")
                check(sha(data) == h)
                pic = Image.open(BytesIO(data)).convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
                tmp = BytesIO()
                pic.save(tmp, "PNG")
                pngs[h] = (sha(tmp.getvalue()), tmp.getvalue())
            return pngs[h][0]

        for i, e in enumerate(events):
            members = support(events, n, e)
            h = e["job"]
            pack = {}
            for mode in MODES:
                if mode == "swap" and i >= 4*n:
                    continue
                actual = "path" if mode == "swap" else mode
                def lookup(k):
                    return [convert(j) for j in jobs[k][actual]["images"]]
                query = lookup(h)
                if mode == "swap":
                    query[1] = lookup(events[i ^ 2]["job"])[1]
                groups = [[lookup(v) for v in g] for g in members]
                # Hide both orientation and the query's own order from the reader.
                first = groups[0] < groups[1]
                check(groups[0] != groups[1])
                pack[mode] = dict(query=query, groups=sorted(groups))
                refs.setdefault(h, {})[mode] = dict(first=first, members=members)
            k = sha(json.dumps(pack, sort_keys=True).encode())
            check(k not in table)
            table[k] = pack
            refs[h]["key"] = k
    path = root/"gallery.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("jobs.json"), json.dumps(table, sort_keys=True).encode())
        for k, b in sorted(dict(pngs.values()).items()):
            z.writestr(zipfile.ZipInfo(k+".png"), b)
    write(root/"gallery_key.json", dict(parent=key["archive"], archive=sha(path.read_bytes()), refs=refs))
    print("tasks", len(table), sum(map(len, table.values())), "images", len(pngs))


def get(z, k):
    raw = z.read(k+".png")
    check(sha(raw) == k)
    return Image.open(BytesIO(raw)).convert("RGB")


def cv(root, config, weights):
    from statistics import mean
    from hole_cv import clip_vectors
    archive = root/"gallery.zip"
    with zipfile.ZipFile(archive) as z:
        jobs = json.loads(z.read("jobs.json"))
        images = {f[:-4]: get(z, f[:-4]).resize((224, 224), Image.Resampling.LANCZOS)
                  for f in z.namelist() if f.endswith(".png")}
    vec = clip_vectors(images, config, weights)
    out = {}
    for k, pack in jobs.items():
        out[k] = {}
        for mode, job in pack.items():
            def sim(ref):
                check(len(ref) == len(job["query"]))
                return mean(float(vec[x].astype(float) @ vec[y].astype(float)) for x, y in zip(job["query"], ref))
            a, b = [mean(sim(v) for v in group) for group in job["groups"]]
            out[k][mode] = a-b
    write(root/"gallery_cv.json", dict(archive=sha(archive.read_bytes()), out=out,
                                       script=sha(Path(__file__).read_bytes()), model=sha(weights.read_bytes())))
    print("scored", len(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--clip", nargs=2, type=Path, metavar=("CONFIG", "WEIGHTS"))
    a = p.parse_args()
    if a.clip:
        cv(a.root, *a.clip)
    else:
        build(a.root)
