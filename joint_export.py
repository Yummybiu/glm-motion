"""Compact public tables, never any video identifiers, original frames, hashes or labels."""
import argparse
import json
from pathlib import Path
from motion_pool import check, load


def brief(values):
    return {n:values[n] for n in ("correct", "gain", "loss", "net", "supported",
        "supported_gain", "supported_loss", "gain_with_id", "gain_with_better_joints",
        "slots", "keep", "swap", "zoom", "calls")}


def export(report):
    result = dict(protocol=report["protocol"], groups={})
    for group, sections in report["groups"].items():
        out = dict(n=sections["n"], eligible=sections["eligible"])
        if "limits" in sections:
            out["limits"] = sections["limits"]
        result["groups"][group] = out
        out["zoom"] = {}
        for mode, data in sections["zoom"].items():
            out["zoom"][mode] = {k:v for k, v in data.items() if k!="substitute"}
            out["zoom"][mode]["substitute"] = {p:brief(v) for p,v in data["substitute"].items()}
        for name in ("main","all","flow20","ten","thirty","main_arm","all_arm"):
            if name not in sections:
                continue
            if group != "total" and name not in ("main","all"):
                continue
            row = sections[name]
            out[name] = dict(capacity=row["capacity"])
            if "pairs" in row:
                out[name]["pairs"] = row["pairs"]
            if name=="main" and group=="total":
                out[name]["methods"] = row["methods"]
            else:
                out[name]["methods"] = {k:brief(v) for k,v in row["methods"].items()
                            if group=="total" or k in ("keep","identity","cv","glm","glm_at_cv","cv_at_glm")}
    return result


def save_report(source, dest):
    data = export(load(source))
    check(dest.resolve() != source.resolve())
    lines = ["{"]
    for name, block in data.items():
        if name == "protocol":
            lines.append('  "protocol": '+json.dumps(block, sort_keys=True)+',')
        else:
            lines.append('  "groups": {')
            parts = []
            for group, entries in sorted(block.items()):
                fields = [f'      "{k}": '+json.dumps(v,sort_keys=True,allow_nan=False)
                          for k,v in sorted(entries.items())]
                parts.append(f'    "{group}": {{\n'+",\n".join(fields)+"\n    }")
            lines.append(",\n".join(parts))
            lines.append("  }")
    lines.append("}")
    raw = "\n".join(lines)+"\n"
    check(json.loads(raw) == data)
    dest.write_bytes(raw.encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    save_report(**vars(p.parse_args()))
