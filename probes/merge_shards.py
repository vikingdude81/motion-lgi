"""Merge sharded probe outputs into the standard cell JSON schema.

Usage: python probes/merge_shards.py            -> probes/results/self_wrong_powerup.json
Shard files: probes/results/shards/{cell}_shardKofN.json
ratio_by_layer is recomputed from summed speed_s/speed_w (exact, not averaged).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "probes" / "results"
SHARDS = RES / "shards"

def main():
    out_name = sys.argv[1] if len(sys.argv) > 1 else "self_wrong_powerup.json"
    cells = defaultdict(lambda: {"speed_s": None, "speed_w": None,
                                 "sep": defaultdict(list), "xi": {}, "model": None,
                                 "n_shards": 0})
    for f in sorted(SHARDS.glob("*_shard*of*.json")):
        cell = f.name.split("_shard")[0]
        d = json.loads(f.read_text())
        c = cells[cell]
        c["model"] = d["model"]
        c["n_shards"] += 1
        ss = [sum(x) for x in zip(c["speed_s"], d["speed_s"])] if c["speed_s"] else d["speed_s"]
        sw = [sum(x) for x in zip(c["speed_w"], d["speed_w"])] if c["speed_w"] else d["speed_w"]
        c["speed_s"], c["speed_w"] = ss, sw
        for L, vals in d["sep"].items():
            c["sep"][L].extend(vals)
        for L, cond in d["xi"].items():
            for k, vals in cond.items():
                c["xi"].setdefault(L, {}).setdefault(k, []).extend(vals)
    merged = {}
    for cell, c in cells.items():
        ratio = [w / s if s else 0.0 for w, s in zip(c["speed_w"], c["speed_s"])]
        merged[cell] = {"model": c["model"], "n_shards": c["n_shards"],
                        "ratio_by_layer": ratio,
                        "sep": dict(c["sep"]), "xi": c["xi"]}
        n = len(c["sep"][next(iter(c["sep"]))])
        print(f"{cell}: {c['n_shards']} shards, {n} samples/layer, "
              f"surprise ratio mean {sum(ratio)/len(ratio):.3f}")
    (RES / out_name).write_text(json.dumps(merged, indent=2))
    print(f"-> {RES / out_name}")

if __name__ == "__main__":
    main()
