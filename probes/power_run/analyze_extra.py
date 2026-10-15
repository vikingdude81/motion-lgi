"""
Supplementary diagnostics for the powered 2x2 run. NOT part of the pre-specified decision rule in
analyze_power.py; these probe two things that script cannot see:

  1. Event DIRECTION. analyze_power counts only gap <= -0.3 ("friction", wrong-colder). If wrong-warmer
     events (gap >= +0.3) are about as common, the "always wrong-colder" claim is a selection effect of
     counting one tail. Sign test among |gap| >= thresh events.
  2. Independence. The 4 positions of an offset share one 32-token context, so offsets (not pairs) are the
     independent draws. Cluster bootstrap resamples offsets, keeping each offset's 4 pairs together.

Also reports the pilot's own pair-level event direction for comparison, and per-position event rates.
Usage: python analyze_extra.py power_results/ [--thresh 0.3] [--B 10000]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

PILOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def load_pairs(outdir):
    rec = {}
    for f in glob.glob(os.path.join(outdir, "*.jsonl")):
        for line in open(f):
            line = line.strip()
            if line:
                r = json.loads(line)
                rec[(r["cell"], r["offset_idx"], r["pos"], r["stream"])] = r
    pairs = {}
    for (cell, oi, pos, stream), r in rec.items():
        if stream == "wrong" and (cell, oi, pos, "self") in rec:
            s = rec[(cell, oi, pos, "self")]
            pairs[(cell, oi, pos)] = (r["bearer"], r["xi"] - s["xi"])
    return pairs


def trimmed(a, f=0.2):
    return stats.trim_mean(np.asarray(a, float), f)


def sign_report(name, gaps, thr):
    neg = int((gaps <= -thr).sum())
    pos = int((gaps >= thr).sum())
    n = neg + pos
    p = stats.binomtest(neg, n, 0.5).pvalue if n else float("nan")
    frac = neg / n if n else float("nan")
    print(f"   {name:<22s} n={len(gaps):4d}  wrong-colder {neg:3d} ({neg/len(gaps):5.1%})  "
          f"wrong-warmer {pos:3d} ({pos/len(gaps):5.1%})  colder-share {frac:5.1%}  sign-test p={p:.3g}")
    return neg, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261014)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    P = load_pairs(a.outdir)
    cells = sorted({k[0] for k in P})
    print(f"{len(P)} pairs over cells {cells}; event threshold |gap| >= {a.thresh}\n")

    print("== 1. EVENT DIRECTION (pair-level gap = mean over layers of xi_wrong - xi_self)")
    allg = np.array([v[1] for v in P.values()])
    sign_report("ALL", allg, a.thresh)
    for c in cells:
        g = np.array([v[1] for k, v in P.items() if k[0] == c])
        sign_report(f"cell {c}", g, a.thresh)
    for grp in ("native", "foreign"):
        g = np.array([v[1] for v in P.values() if v[0] == grp])
        sign_report(f"group {grp}", g, a.thresh)
    print("   asymmetry mean(gap) raw/trimmed/median: "
          f"{allg.mean():+.4f} / {trimmed(allg):+.4f} / {np.median(allg):+.4f}")
    big = allg[np.abs(allg) >= a.thresh]
    print(f"   among |gap|>={a.thresh}: mean {big.mean():+.3f}  (negatives mean "
          f"{big[big<0].mean():+.3f}, positives mean {big[big>0].mean():+.3f})")

    print("\n== 2. PER-POSITION event rate (|gap| >= thresh, either direction)")
    for pos in range(4):
        g = np.array([v[1] for k, v in P.items() if k[2] == pos])
        print(f"   pos {pos}: {(np.abs(g) >= a.thresh).mean():6.1%}  "
              f"(colder {(g <= -a.thresh).mean():5.1%} / warmer {(g >= a.thresh).mean():5.1%})  n={len(g)}")

    print("\n== 3. PILOT pair-level direction (128 pairs, same definition)")
    pil = []
    for fn, keys in (("self_wrong_basin.json", ["stage4", "stage1"]),
                     ("self_wrong_cross.json", ["stage4_on_tinystories", "stage1_on_wikipedia"])):
        d = json.load(open(os.path.join(PILOT, fn)))
        for k in keys:
            xi = d[k]["xi"]
            w = np.stack([xi[L]["wrong"] for L in ("4", "10", "12", "20")]).mean(0)
            s = np.stack([xi[L]["self"] for L in ("4", "10", "12", "20")]).mean(0)
            pil.append(w - s)
    pil = np.concatenate(pil)
    sign_report("PILOT ALL", pil, a.thresh)

    print("\n== 4. CLUSTER (offset) BOOTSTRAP of the interaction, foreign - native, trimmed 20%")
    clusters = defaultdict(list)           # (group, cell, offset_idx) -> gaps
    for (c, oi, pos), (grp, gap) in P.items():
        clusters[(grp, c, oi)].append(gap)
    byg = {grp: [np.array(v) for k, v in clusters.items() if k[0] == grp] for grp in ("native", "foreign")}
    obs = trimmed(np.concatenate(byg["foreign"])) - trimmed(np.concatenate(byg["native"]))
    boots = np.empty(a.B)
    for i in range(a.B):
        draws = {}
        for grp in ("native", "foreign"):
            idx = rng.integers(0, len(byg[grp]), len(byg[grp]))
            draws[grp] = np.concatenate([byg[grp][j] for j in idx])
        boots[i] = trimmed(draws["foreign"]) - trimmed(draws["native"])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"   offsets per group: native {len(byg['native'])}, foreign {len(byg['foreign'])}")
    print(f"   interaction = {obs:+.5f}   cluster-bootstrap 95% CI [{lo:+.5f}, {hi:+.5f}]  "
          f"{'EXCLUDES 0' if (lo > 0 or hi < 0) else 'CROSSES 0'}")
    # event-rate difference with clustered resampling (negative events only, as in analyze_power)
    ev = {grp: np.array([(v <= -a.thresh).mean() for v in byg[grp]]) for grp in byg}
    d_obs = ev["foreign"].mean() - ev["native"].mean()
    db = np.empty(a.B)
    for i in range(a.B):
        db[i] = (rng.choice(ev["foreign"], len(ev["foreign"])).mean()
                 - rng.choice(ev["native"], len(ev["native"])).mean())
    l2, h2 = np.percentile(db, [2.5, 97.5])
    print(f"   wrong-colder event-rate diff (foreign-native) = {d_obs:+.4f}  cluster 95% CI [{l2:+.4f}, {h2:+.4f}]")


if __name__ == "__main__":
    main()
