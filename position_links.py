"""Bring prior visual tracks into the review store, separately from verified workflow records."""
from collections import Counter
from math import dist, isfinite
from contact_track import read, require
from contact_views import labels
from evidence_glm import sha
from position_inputs import generate


def attach_tracks(root, dest, db):
    roles, controls = read(dest/"roles.json"), read(dest/"switch_controls.json")
    decisions = read(dest/"switch_picks.json")
    seen = set()
    keys = []
    with db.db:
        for key, folder, a, b, _, _ in generate(root):
            k = folder.name[:2]
            if k not in controls or folder.name != k+"_main_0_1":
                continue
            require(k not in seen and (a[1], b[1]) == (5, 6))
            seen.add(k)
            prior, current = roles[k+"_15"], roles[k+"_18"]
            frames = [prior["t"]+8, current["t"]]
            meta = read(dest/"retain_raw"/(k+"_15.json"))["meta"]
            require(frames == [meta["frames"][8], meta["frames"][-1]])
            for t, i in zip(frames, (8, -1)):
                digest = sha((folder/"rgb"/f"{t:06d}.jpg").read_bytes())
                require(meta["sha"][i] == digest)
                db.db.execute("INSERT OR IGNORE INTO capture VALUES(?,?,?)", (folder.name, t, digest))
                require(db.db.execute("SELECT digest FROM capture WHERE asset=? AND frame=?",
                                      (folder.name, t)).fetchone() == (digest,))
            # These are correlated proposals, not independent evidence of a switch.
            old = controls[k]["8"]["tracker"]
            action = decisions[k+"_18"]["joint"]["fixed8"]
            new = current["choices"][action["new"]]["xy"]
            require(all(isfinite(x) for x in old+new))
            require(action["matched"] == any(dist(old, c["xy"]) <= 12 for c in current["choices"]))
            db.db.execute("INSERT INTO candidate_link VALUES(?,?,?,?,?,?,?,?,?)",
                          (key, folder.name, *frames, *old, *new, int(action["matched"])))
            keys.append((key, k, b[0], frames[1]))
    require(set(controls) == seen)
    return keys


def audit_tracks(db, keys, folder):
    # Reference coordinates appear only after producing all proposals.
    start, targets = labels(folder)
    out = {}
    for mode in ("event", "after_capture"):
        counts = Counter()
        for key, k, b, frame in keys:
            candidate = db.locate(key, as_of=b if mode == "event" else max(frame, b))
            counts[candidate["result"]] += 1
            if targets[k]["old"] is None:
                continue
            counts["evaluable"] += 1
            if candidate["result"] == "candidate_only":
                counts["recommended_evaluable"] += 1
                old = dist(candidate["old"], targets[k]["old"]) <= 12
                new = dist(candidate["new"], start[k][1]) <= 12
                counts["both"] += old and new
                counts["old"] += old
                counts["new"] += new
        out[mode] = dict(counts)
    return out
