"""Build a second blind bundle. Only the receipt varies across three image conditions."""
import argparse
from io import BytesIO
from pathlib import Path

from PIL import Image
from contact_track import read, require, save
from evidence_glm import sha
from relay_inputs import render, pack_id, serialize, unpack
from relay_score import check_rows

MODES = ("remove", "install", "plus2")


def build(labels, relay, root):
    key = read(relay/"key.json")
    jobs, images = unpack(relay/"input.zip")
    check_rows(key, jobs)
    require(key["archive"] == sha((relay/"input.zip").read_bytes()))
    js, pics, schedule, files = {}, {}, {}, {}
    root.mkdir(exist_ok=True, parents=True)

    def png(im):
        buf = BytesIO()
        im.save(buf, "PNG")
        h = sha(buf.getvalue())
        pics[h] = buf.getvalue()
        return h

    for r in key["rows"]:
        h = r["ids"]["full"]
        job = jobs[h]
        for k in [job["receipt"], *job["options"]]:
            require(png(images[k]) == k)
        clip, info = key["pool"][r["person"]]
        item = info[str(r["first"]-2)]
        require(item["x"] <= item["mid"] < item["mid"]+2 <= item["y"])
        ids = {}
        for mode in MODES:
            if mode == "remove":
                q = job["receipt"]
            else:
                t = item["mid"]+2*int(mode == "plus2")
                name = f"{clip}/rgb/{t:06d}.jpg"
                data = (labels/name).read_bytes()
                files[name] = sha(data)
                image = Image.open(BytesIO(data)).convert("RGB")
                require(image.size == (1280, 720))
                if mode == "install":
                    require(files[name] == key["sources"][name])
                    require(png(render(image, "candidate")) == job["options"][r["target"]])
                q = png(render(image, "full"))
            j = dict(options=job["options"], receipt=q)
            ids[mode] = pack_id(j)
            require(ids[mode] not in js)
            js[ids[mode]] = j
        require(h == ids["remove"])
        schedule[h] = ids
    require(len(js) == 3*len(key["rows"]) and len(pics) == 4*len(key["rows"]))
    archive = root/"frames.zip"
    serialize(archive, js, pics)
    require(unpack(archive)[0] == js)
    save(root/"frame_key.json", dict(parent=key["archive"], files=files, archive=sha(archive.read_bytes()),
                                     schedule=schedule))
    print("Images, unique three-image tasks:", len(pics), len(js))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("labels", "relay", "root"):
        cli.add_argument(k, type=Path)
    build(**vars(cli.parse_args()))
