#!/usr/bin/env python3
"""
Pair-level statistics for the xi-friction 2x2 power run.

Encodes the lesson from the retraction: NEVER trust raw cell means on
heavy-tailed bimodal xi-gap distributions. This script reports, in order:
  1. n per cell + raw mean + 20% trimmed mean + median (agreement check)
  2. pair-level bootstrap CI on the bearer x stream interaction
  3. Mann-Whitney U (self vs wrong) within each bearer
  4. friction-event rates + Fisher exact test
  5. achieved power estimate for the interaction

Input: JSONL records with fields: bearer, stream, seed, xi (configurable).
Gap per (bearer, seed): xi(stream=A) - xi(stream=B)  (default A=wrong, B=self,
so a NEGATIVE gap = wrong-colder = friction direction).

Usage:
  python analyze_power.py power_results/ [--xi-field xi] [--event-thresh -0.3]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats


def load(outdir, xi_field):
    recs = {}
    for path in glob.glob(os.path.join(outdir, "*.jsonl")):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if xi_field not in r:
                    continue
                key = (r["bearer"], r["stream"], r["seed"])
                recs[key] = r[xi_field]
    return recs


def trimmed(a, frac=0.2):
    return stats.trim_mean(np.asarray(a, dtype=float), frac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--xi-field", default="xi")
    ap.add_argument("--self-stream", default="self")
    ap.add_argument("--wrong-stream", default="wrong")
    ap.add_argument("--event-thresh", type=float, default=-0.3,
                    help="gap <= this counts as a friction event")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261014)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    recs = load(args.outdir, args.xi_field)
    if not recs:
        raise SystemExit(f"no records with field '{args.xi_field}' found in {args.outdir}/*.jsonl")

    # organize: bearer -> seed -> {stream: xi}
    by_bearer = defaultdict(lambda: defaultdict(dict))
    for (b, s, seed), xi in recs.items():
        by_bearer[b][seed][s] = xi

    print(f"loaded {len(recs)} pair measurements; bearers={sorted(by_bearer)}")

    gaps = {}  # bearer -> array of (wrong - self) gaps
    for b in sorted(by_bearer):
        g = []
        for seed, streams in by_bearer[b].items():
            if args.wrong_stream in streams and args.self_stream in streams:
                g.append(streams[args.wrong_stream] - streams[args.self_stream])
        gaps[b] = np.array(g)
        n = len(g)
        if n:
            print(f"\n== bearer {b}: n={n} matched pairs")
            print(f"   raw mean gap   = {gaps[b].mean():+.4f}")
            print(f"   20% trimmed    = {trimmed(gaps[b]):+.4f}")
            print(f"   median         = {np.median(gaps[b]):+.4f}")
            ev = (gaps[b] <= args.event_thresh).sum()
            print(f"   friction events (gap<={args.event_thresh}): {ev}/{n} = {ev/n:.1%}")

    bearers = sorted(gaps)
    if len(bearers) != 2:
        print("\nNOTE: interaction test needs exactly 2 bearers; got", bearers)

    # pair-level bootstrap on interaction = gap_b1 - gap_b2 (matched by index-independent resample)
    if len(bearers) == 2:
        g1, g2 = gaps[bearers[0]], gaps[bearers[1]]
        if len(g1) and len(g2):
            obs = trimmed(g1) - trimmed(g2)
            boots = np.empty(args.B)
            for i in range(args.B):
                boots[i] = trimmed(rng.choice(g1, len(g1), replace=True)) - \
                          trimmed(rng.choice(g2, len(g2), replace=True))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            print(f"\n== interaction (trimmed, {bearers[0]} - {bearers[1]}) = {obs:+.4f}")
            print(f"   pair-level bootstrap 95% CI = [{lo:+.4f}, {hi:+.4f}]  "
                  f"{'EXCLUDES 0' if (lo > 0 or hi < 0) else 'CROSSES 0 -> NO CLAIM'}")

            # Mann-Whitney within each bearer
            for b in bearers:
                # need per-pair xi arrays for self vs wrong
                s_self = [by_bearer[b][sd][args.self_stream] for sd in by_bearer[b]
                          if args.self_stream in by_bearer[b][sd]]
                s_wrong = [by_bearer[b][sd][args.wrong_stream] for sd in by_bearer[b]
                           if args.wrong_stream in by_bearer[b][sd]]
                if len(s_self) >= 5 and len(s_wrong) >= 5:
                    u, p = stats.mannwhitneyu(s_wrong, s_self, alternative="two-sided")
                    print(f"   Mann-Whitney {b} (wrong vs self): U={u:.0f} p={p:.4g}")

            # Fisher on event counts
            e1, n1 = (g1 <= args.event_thresh).sum(), len(g1)
            e2, n2 = (g2 <= args.event_thresh).sum(), len(g2)
            if n1 and n2:
                odds, pf = stats.fisher_exact([[e1, n1 - e1], [e2, n2 - e2]])
                print(f"   Fisher event-rate {bearers[0]} {e1}/{n1} vs {bearers[1]} {e2}/{n2}: p={pf:.4g}")

            # achieved power proxy: sd of trimmed bootstrap
            sd = boots.std()
            if sd > 0:
                print(f"   bootstrap SE = {sd:.4f}; observed/SE = {obs/sd:+.2f} sigma")
                print(f"   pairs/cell needed for 2 sigma at this effect size ~ "
                      f"{int(np.ceil(4 * sd**2 / obs**2 * len(g1)))}" if obs != 0 else "")

    print("\nDECISION RULE (from the retraction): claim the interaction only if "
          "bootstrap CI excludes 0 AND trimmed means agree in direction AND event rates differ.")


if __name__ == "__main__":
    main()
