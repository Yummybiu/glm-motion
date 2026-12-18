"""Convert per-recording state transitions to a frozen replay. Keep targets outside GLM inputs."""
import argparse
import csv
import json
from pathlib import Path
import zipfile
from contact_track import read, require, save
from evidence_glm import sha
from position_queries import OPERATIONS, DEFINITIONS, queries

PLACES = (5, 6)
IMAGES = {"same": "两次在同一个安装位", "different": "两次在不同安装位"}


def parse(path):
    return list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines()))


def trace(folder):
    status = [(int(Path(t).stem), tuple(map(int, r))) for t, *r in parse(folder/"PSR_labels_raw.csv")]
    require(status and all(len(v) == 11 and set(v) <= {-1, 0, 1} for t, v in status))
    require(all(a[0] < b[0] for a, b in zip(status, status[1:])))
    observed, installs = [], []
    for i, (t, state) in enumerate(status):
        for j in PLACES:
            if not i or status[i-1][1][j] != state[j]:
                observed.append((t, j, state[j]))
                if i and state[j]:
                    installs.append((t, j, state[j]))
    events = [(int(Path(t).stem), int(n)//3, 1 if int(n)%3 == 0 else -1)
              for t, n, *_ in parse(folder/"PSR_labels_with_errors.csv") if int(n) in (15, 16, 18, 19)]
    require(installs == events, "action and transition streams disagree")
    require(all(a[0] < b[0] for a, b in zip(events, events[1:])))
    return observed, events, status


def generate(root):
    paths = sorted(root.rglob("PSR_labels_raw.csv"))
    require(len(paths) == len({p.parent.name for p in paths}) > 0)
    for path in paths:
        d = path.parent
        obs, events, states = trace(d)
        for a, b in zip(events, events[1:]):
            key = f"{d.name}.{a[0]}.{b[0]}"
            # Labels only for the offline oracle. Do not send them to a model.
            yield key, d, a, b, [r for r in obs if r[0] <= b[0]], [r for r in states if r[0] <= b[0]]


def nearest(frames, t):
    return min(frames, key=lambda u: (abs(u-t), u)) if frames else None


def text_inputs():
    return {sha(q.encode()): dict(text=q, spec=dict(zip(OPERATIONS, DEFINITIONS)), images=[]) for q in queries()}


def vision_inputs(root, dest):
    inputs, keys, payload = {}, {}, {}
    for name, folder, a, b, _, _ in generate(root):
        frames = sorted(int(x.stem) for x in (folder/"rgb").glob("*.jpg"))
        times = [a[0], b[0]]
        chosen = [nearest(frames, t) for t in times]
        if None in chosen or max(abs(t-u) for t, u in zip(times, chosen)) > 15:
            continue
        require(chosen[0] < chosen[1])
        images = []
        for u in chosen:
            raw = (folder/"rgb"/f"{u:06d}.jpg").read_bytes()
            h = sha(raw)
            payload[h] = raw
            images.append(h)
        key = sha("".join(images).encode())
        require(key not in inputs)
        inputs[key] = dict(text="请给出选择。", spec=IMAGES, images=images)
        keys[key] = dict(case=name, times=times, chosen=chosen, same=a[1] == b[1], images=images)
    with zipfile.ZipFile(dest/"place_image.zip", "x") as z:
        z.writestr("inputs.json", json.dumps(inputs, ensure_ascii=False))
        for key, buf in sorted(payload.items()):
            z.writestr(key+".jpg", buf)
    save(dest/"image_refs.json", keys)
    return keys


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    text = args.dest/"place_text.zip"
    if text.exists():
        with zipfile.ZipFile(text) as z:
            require(json.loads(z.read("inputs.json")) == text_inputs())
    else:
        with zipfile.ZipFile(text, "x") as z:
            z.writestr("inputs.json", json.dumps(text_inputs(), ensure_ascii=False))
    refs = vision_inputs(args.root, args.dest)
    print(len(refs), "pairs,", sum(r["same"] for r in refs.values()), "same position")
