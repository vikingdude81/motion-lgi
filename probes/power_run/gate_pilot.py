"""
Acceptance gate: replay the pilot's exact offsets through the GPU port and compare against the
stored pilot xi values (probes/results/self_wrong_basin.json, self_wrong_cross.json).

Pass criteria (README step 3):
  * per-value |dxi| < 1e-3 (float32) / 1e-6 (float64)
  * friction-event classification identical (gap = xi_wrong - xi_self <= -0.3), checked both per layer
    and at the pair level (mean over layers), i.e. the same pairs are flagged.

Usage:  python gate_pilot.py [--dtype float32|float64] [--cells s4w,s4t,s1t,s1w] [--out gate_float32.json]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import xi_sim as X

RES = Path(__file__).resolve().parents[1] / "results"
PILOT_SRC = {
    "s4w": ("self_wrong_basin.json", "stage4"),
    "s1t": ("self_wrong_basin.json", "stage1"),
    "s4t": ("self_wrong_cross.json", "stage4_on_tinystories"),
    "s1w": ("self_wrong_cross.json", "stage1_on_wikipedia"),
}
N_PILOT_OFFSETS = 8
THRESH = -0.3


def pilot_arrays(cell):
    fn, key = PILOT_SRC[cell]
    d = json.load(open(RES / fn))[key]["xi"]
    s = np.stack([np.asarray(d[str(L)]["self"]) for L in X.SEP_LAYERS], axis=-1)    # (32, 4)
    w = np.stack([np.asarray(d[str(L)]["wrong"]) for L in X.SEP_LAYERS], axis=-1)
    return s.reshape(N_PILOT_OFFSETS, X.N_POS, -1), w.reshape(N_PILOT_OFFSETS, X.N_POS, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--cells", default="s4w,s4t,s1t,s1w")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    tol = 1e-3 if args.dtype == "float32" else 1e-6
    X.setup_numerics()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} dtype={args.dtype} tol={tol}", flush=True)

    report = {"dtype": args.dtype, "tol": tol, "cells": {}}
    all_pass = True
    for cell in args.cells.split(","):
        t0 = time.time()
        # pilot used n_total=N_PAIRS=8 offsets, pair range [0:8]
        r = X.run_cell(cell, 0, N_PILOT_OFFSETS, N_PILOT_OFFSETS, device, dtype)
        dt = time.time() - t0
        ps, pw = pilot_arrays(cell)
        ds = np.abs(r["xi_self"] - ps)
        dw = np.abs(r["xi_wrong"] - pw)
        n_bad = int((ds > tol).sum() + (dw > tol).sum())
        n_tot = ds.size + dw.size
        # event classification: per layer and pair-level (mean over layers)
        ev_g_pilot = (pw - ps) <= THRESH
        ev_g_port = (r["xi_wrong"] - r["xi_self"]) <= THRESH
        ev_pair_pilot = (pw - ps).mean(-1) <= THRESH
        ev_pair_port = (r["xi_wrong"] - r["xi_self"]).mean(-1) <= THRESH
        layer_mismatch = int((ev_g_pilot != ev_g_port).sum())
        pair_mismatch = int((ev_pair_pilot != ev_pair_port).sum())
        ok = (n_bad == 0) and layer_mismatch == 0 and pair_mismatch == 0 and r["causal_ok"]
        all_pass &= ok
        print(f"\n[{cell}] {dt:.1f}s  causal_ok={r['causal_ok']}")
        print(f"   max|dxi| self {ds.max():.2e}  wrong {dw.max():.2e}  mean {np.r_[ds.ravel(), dw.ravel()].mean():.2e}")
        print(f"   values over tol: {n_bad}/{n_tot}")
        print(f"   events (per-layer) pilot {int(ev_g_pilot.sum())} port {int(ev_g_port.sum())} mismatch {layer_mismatch}")
        print(f"   events (pair-level) pilot {int(ev_pair_pilot.sum())}/{ev_pair_pilot.size} "
              f"port {int(ev_pair_port.sum())} mismatch {pair_mismatch}")
        print(f"   => {'PASS' if ok else 'FAIL'}", flush=True)
        report["cells"][cell] = {
            "seconds": dt, "max_abs_dxi_self": float(ds.max()), "max_abs_dxi_wrong": float(dw.max()),
            "values_over_tol": n_bad, "n_values": n_tot,
            "event_mismatch_layer": layer_mismatch, "event_mismatch_pair": pair_mismatch,
            "pilot_events_pair": int(ev_pair_pilot.sum()), "port_events_pair": int(ev_pair_port.sum()),
            "causal_ok": r["causal_ok"], "pass": bool(ok),
            "worst_self": [float(x) for x in np.sort(ds.ravel())[::-1][:8]],
            "worst_wrong": [float(x) for x in np.sort(dw.ravel())[::-1][:8]],
        }
    report["ALL_PASS"] = bool(all_pass)
    print(f"\nGATE {'PASSED' if all_pass else 'FAILED'} ({args.dtype})")
    out = args.out or f"gate_{args.dtype}.json"
    (Path(__file__).resolve().parent / out).write_text(json.dumps(report, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
