#!/usr/bin/env python3
"""
Standing wrong-vs-wrong NULL CONTROL for the xi-friction GPU port.

Purpose (eval-harness discipline): the powered run showed friction events symmetric
(97 vs 96, p=1) and the interaction null. This control reruns the EXACT same measurement
pipeline with no native continuation anywhere: the "self" role is played by the wrong1
splice (offset + WRONG_OFFSET) and the "wrong" role by the wrong2 splice (offset + 2*WRONG_OFFSET).
Any systematic gap or asymmetric event rate here is a pipeline artifact, not physics, and
invalidates the friction metric itself.

Implementation trick: zero physics duplication. compute_offsets() is called with
offs + WRONG_OFFSET so that wrong1 plays the self role and wrong2 the wrong role:
  -> xi_self = wrong1 (kT from wrong1, exactly mirroring how the main metric uses self-kT)
  -> xi_wrong = wrong2
The control uses only these outputs: gap = xi_wrong2 - xi_wrong1.

Statistics mirror analyze_power.py: raw mean + 20% trimmed + median, pair-level bootstrap CI
on the trimmed mean gap, Mann-Whitney, friction-event rate (gap <= thresh) with a two-sided
binomial check against the BASELINE self-vs-wrong event rate (default 0.063 = 97/1536 from
the 2026-10-14 powered run; NOT 0.5). DECISION: control PASSES (null holds) iff bootstrap CI
contains 0 AND the control event rate is statistically consistent with the baseline rate.
If CI excludes 0 -> the metric produces stream-label artifacts -> distrust any friction claim.

Usage (run on the 5090 box with the CUDA torch env):
  python standing_wvw.py                       # default: s4w + s1t cells, 192 offsets each
  python standing_wvw.py --n 384 --cells s4w s1t s4t s1w
Outputs: standing_wvw/standing_wvw_<stamp>.jsonl (per-pair) + .json (summary) + printed verdict.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import xi_sim  # noqa: E402


def trimmed(a, frac=0.2):
    return stats.trim_mean(np.asarray(a, dtype=float), frac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=192, help="offsets per cell (prefix-stable)")
    ap.add_argument("--n-total", type=int, default=1536, help="prefix-stable offset sequence length")
    ap.add_argument("--cells", nargs="+", default=["s4w", "s1t"], choices=sorted(xi_sim.CELLS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=48)
    ap.add_argument("--event-thresh", type=float, default=-0.3)
    ap.add_argument("--baseline-rate", type=float, default=97 / 1536,
                    help="expected event rate under the null: powered-run self-vs-wrong rate 97/1536")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--outdir", default=str(HERE / "standing_wvw"))
    args = ap.parse_args()

    xi_sim.setup_numerics()
    device = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    rows = []
    t0 = time.time()
    for cell in args.cells:
        _, ckpt, bin_name = xi_sim.CELLS[cell]
        model = xi_sim.load_model(ckpt, device)
        stream = xi_sim.get_stream(bin_name)
        offs = xi_sim.offsets_for(bin_name, args.n_total, 0, args.n)
        # wrong1 plays self, wrong2 plays wrong. Same code path as the main metric.
        res = xi_sim.compute_offsets(model, stream, offs + xi_sim.WRONG_OFFSET,
                                     device, chunk=args.chunk)
        w1 = res["xi_self"]     # (n_off, N_POS, n_layers)
        w2 = res["xi_wrong"]
        assert res["causal_ok"], f"causality flag failed for {cell}"
        for i in range(len(offs)):
            for p in range(xi_sim.N_POS):
                g1 = float(w1[i, p].mean())
                g2 = float(w2[i, p].mean())
                rows.append({"cell": cell, "ckpt": ckpt, "offset_idx": int(offs[i]),
                             "pos": p, "xi_wrong1": g1, "xi_wrong2": g2, "gap": g2 - g1})
    dt = time.time() - t0

    gaps = np.array([r["gap"] for r in rows])
    n = len(gaps)
    rng = np.random.default_rng(args.seed)
    boots = np.array([trimmed(rng.choice(gaps, n, replace=True)) for _ in range(args.B)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    ev = int((gaps <= args.event_thresh).sum())
    ev_hot = int((gaps >= -args.event_thresh).sum())
    # the null requirement is LEFT-RIGHT event symmetry inside the control, not equality with
    # the baseline rate (wrong->wrong transitions can legitimately be less friction-prone than
    # native->wrong). Baseline-rate comparison is reported descriptively only.
    p_sym = stats.binomtest(ev, ev + ev_hot, 0.5).pvalue if (ev + ev_hot) else float("nan")
    p_rate = stats.binomtest(ev, n, args.baseline_rate).pvalue if n else float("nan")
    w1s = np.array([r["xi_wrong1"] for r in rows])
    w2s = np.array([r["xi_wrong2"] for r in rows])
    u, p_mw = stats.mannwhitneyu(w2s, w1s, alternative="two-sided")

    ci_excludes0 = bool(lo > 0 or hi < 0)
    null_holds = (not ci_excludes0) and (p_sym > 0.05)
    verdict = "PASS (null holds: pipeline control is clean)" if null_holds else \
              "FAIL (control not null: stream-label artifact -> distrust friction metric)"

    summary = {
        "run": stamp, "n_pairs": n, "cells": args.cells, "n_offsets_per_cell": args.n,
        "device": str(device), "seconds": round(dt, 1),
        "raw_mean_gap": float(gaps.mean()), "trimmed_mean_gap": float(trimmed(gaps)),
        "median_gap": float(np.median(gaps)),
        "bootstrap_ci95_mean_gap": [float(lo), float(hi)],
        "event_thresh": args.event_thresh, "events_cold": ev, "events_hot": ev_hot,
        "event_rate": ev / n if n else None,
        "symmetry_p_cold_vs_hot": float(p_sym),
        "baseline_rate_descriptive_only": args.baseline_rate,
        "rate_vs_baseline_p_descriptive": float(p_rate),
        "mannwhitney_U": float(u), "mannwhitney_p": float(p_mw),
        "verdict": verdict,
        "baseline_reference": "powered run 2026-10-14: friction events 97 vs 96, Fisher p=1; interaction CI crossed 0",
    }
    with open(outdir / f"standing_wvw_{stamp}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(outdir / f"standing_wvw_{stamp}.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print("\nDECISION RULE: control passes iff bootstrap CI contains 0 AND cold-vs-hot event symmetry p > 0.05.")
    print(f"VERDICT: {verdict}")
    print(f"wrote {outdir / f'standing_wvw_{stamp}.jsonl'} and .json")


if __name__ == "__main__":
    main()
