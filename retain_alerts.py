"""Get one extra prefix for the visibility audit only. Never participates in caching."""
import argparse
from pathlib import Path
from contact_track import frame, index, read, require, save, tracker
from retain_tracks import digest, locate, versions


def run(bank, root, starts, dest, src, weights, device):
    net = tracker(src, weights, device)
    records = index(bank)
    h = digest(weights)
    for key, options in sorted(read(starts).items()):
        k, step = key.split("_")
        rec = records[k]
        t = rec["spans"][step]["end"]-4
        data = [frame(root, k, n, rec) for n in range(t, t+21)]
        meta = dict(sha=[v[1] for v in data], code=versions()+[digest(Path(__file__))],
                    model=h, starts=options)
        path = dest/(key+".json")
        if path.is_file():
            require(read(path)["meta"] == meta)
            continue
        result = {name: locate(net, [v[0] for v in data], seed)
                  for name, seed in options.items() if seed is not None}
        save(path, dict(meta=meta, result=result))
        print(key, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "root", "starts", "dest", "src", "weights"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--device", default="cuda:0")
    run(**vars(cli.parse_args()))
