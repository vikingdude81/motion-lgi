"""Friction probe for ONE M2b checkpoint vs the fixed M1 reference (same offsets/protocol as the
pre-registered probe). Writes metrics JSON + the raw xi array. Gate statistic = L3 trimmed-mean delta."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\akbon\OneDrive\Documents\GitHub\motion-lgi\probes")
import l5_friction_probe as P  # noqa: E402

RAW = Path(r"C:\Users\akbon\OneDrive\Documents\GitHub\motion-lgi\probes\results\l5_friction_raw_seed_2234.npz")

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()

P.ARMS = {"M2b": (Path(a.ckpt), True)}
P.setup_numerics()
torch.set_num_threads(a.threads)
stream = P.get_stream()
offs = P.offsets_for(stream)
rec = P.run_arm("M2b", stream, offs)

M1 = np.load(RAW)["M1_xi"]                    # identical across seeds (shared baseline checkpoint)
d = rec["xi"] - M1
d3 = d[:, :, 3].ravel()
ev = np.abs(d3) > 0.3
out = {
    "tmd_by_layer": [P.trimmed_mean(d[:, :, l].ravel()) for l in range(4)],
    "L3_tmd": P.trimmed_mean(d3),
    "L3_mean": float(d3.mean()),
    "L3_median": float(np.median(d3)),
    "L3_events_frac": float(ev.mean()),
    "L3_events_neg": int((d3[ev] < 0).sum()),
    "L3_events_pos": int((d3[ev] > 0).sum()),
    "gate_floor_pass": bool(abs(P.trimmed_mean(d3)) < 0.15),
}
out_dir = Path(a.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
np.save(out_dir / "M2b_xi.npy", rec["xi"])
(out_dir / "friction.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"[friction] L3 tmd={out['L3_tmd']:+.4f} pass={out['gate_floor_pass']}", flush=True)
