"""Execute the selected second request after blind prediction and verify the returned RGB burst."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image

from contact_track import read, require, save
from evidence_glm import sha
from relay_inputs import render, unpack
from relay_score import check_rows


def get_burst(labels, clip, mid):
    base = labels.resolve()
    folder = (base/clip/"rgb").resolve()
    require(base in folder.parents and folder.parent.name == clip)
    frames = []
    for t in range(mid-2, mid+3):
        p = (folder/f"{t:06d}.jpg").resolve()
        require(p.parent == folder)
        data = p.read_bytes()
        with Image.open(BytesIO(data)) as im:
            require(im.size == (1280, 720) and im.format == "JPEG")
            im.load()
        frames.append(dict(t=t, sha=sha(data), bytes=len(data)))
    return frames


def replay(root, labels, predictions):
    key = read(root/"key.json")
    require(sha((root/"input.zip").read_bytes()) == key["archive"])
    jobs, images = unpack(root/"input.zip")
    check_rows(key, jobs)
    methods = read(predictions)
    require(methods["archive"] == key["archive"])
    # The physical lookup is post-selection. Verify that each candidate really points
    # to its preview. A no-op returns no RGB. No predictions are updated here.
    results, bursts = [], {}
    for r in key["rows"]:
        clip, event = key["pool"][r["person"]]
        job = jobs[r["ids"]["full"]]
        for n, h in zip(r["options"], job["options"]):
            t = event[str(n)]["mid"]
            path = labels/clip/"rgb"/f"{t:06d}.jpg"
            require(render(Image.open(path).convert("RGB"), "candidate").tobytes() == images[h].tobytes())
        for m, a in methods["rows"][r["ids"]["full"]].items():
            result = dict(query=r["ids"]["full"], method=m, chosen=a)
            if a is not None:
                require(type(a) is int and a in (0, 1))
                h = job["options"][a]
                t = event[str(r["options"][a])]["mid"]
                if h not in bursts:
                    burst = get_burst(labels, clip, t)
                    require(burst[2]["sha"] == key["sources"][f"{clip}/rgb/{t:06d}.jpg"])
                    bursts[h] = dict(clip=clip, frames=burst)
                require(bursts[h]["clip"] == clip and bursts[h]["frames"][2]["t"] == t)
                result.update(burst=h, correct=a == r["target"])
            results.append(result)
    save(root/"recalls.json", dict(archive=key["archive"], pred=sha256(predictions.read_bytes()).hexdigest(),
                                  requests=results, bursts=bursts))
    print(len(results), "requests,", sum("burst" in r for r in results), "executed,",
          len(bursts), "unique windows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("labels", type=Path)
    cli.add_argument("predictions", type=Path)
    replay(**vars(cli.parse_args()))
