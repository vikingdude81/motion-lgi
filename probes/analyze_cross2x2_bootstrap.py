"""Bootstrap significance test for the 2x2 bearer x stream xi-gap interaction.

Cells:
  native  : stage1 x tinystories, stage4 x wikipedia   (from self_wrong_basin.json)
  foreign : stage4 x tinystories, stage1 x wikipedia   (from self_wrong_cross.json)

Per-pair xi gap = mean over layers {4,10,12,20} of (xi_wrong - xi_self).
Interaction statistic = mean(foreign cell means) - mean(native cell means).
Bootstrap resamples PAIRS within each cell (pairs are the independent unit;
layers within a pair are correlated and are averaged away first).
"""
import json
import numpy as np
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
LAYERS = ["4", "10", "12", "20"]

def cell_gaps(cell):
    """Return (n_pairs, gaps[n_pairs]) where gap = mean over layers of wrong-self."""
    per_layer = []
    for L in LAYERS:
        s = np.asarray(cell["xi"][L]["self"], dtype=float)
        w = np.asarray(cell["xi"][L]["wrong"], dtype=float)
        per_layer.append(w - s)
    M = np.stack(per_layer)          # (4 layers, n_pairs)
    return M.shape[1], M.mean(axis=0), M  # pairs, pair-mean, full matrix

native = {}
foreign = {}
base = json.load(open(RES / "self_wrong_basin.json"))
cross = json.load(open(RES / "self_wrong_cross.json"))
native["stage1_x_tinystories"] = base["stage1"]
native["stage4_x_wikipedia"] = base["stage4"]
foreign["stage4_x_tinystories"] = cross["stage4_on_tinystories"]
foreign["stage1_x_wikipedia"] = cross["stage1_on_wikipedia"]

rng = np.random.default_rng(20261014)
NB = 20000

cells = {}
for name, cell in {**native, **foreign}.items():
    n, gaps, M = cell_gaps(cell)
    cells[name] = dict(n=n, gaps=gaps, M=M,
                       mean=gaps.mean(), se=gaps.std(ddof=1) / np.sqrt(n))

print("=== per-cell pair-mean xi gap (wrong - self) ===")
for name, c in cells.items():
    kind = "native " if name in native else "foreign"
    print(f"  {kind} {name:24s} n={c['n']:3d}  mean {c['mean']:+.4f}  se {c['se']:.4f}")

def boot_mean(gaps, nb=NB):
    idx = rng.integers(0, len(gaps), size=(nb, len(gaps)))
    return gaps[idx].mean(axis=1)

# --- interaction statistic: foreign - native (positive => foreign amplifies) ---
def interaction_boot(nb=NB):
    vals = np.zeros(nb)
    for d in (native, foreign):
        for name in d:
            vals_ = boot_mean(cells[name]["gaps"], nb)
            vals += vals_ / len(d) * (1 if d is foreign else -1)
    return vals

I = interaction_boot()
obs = (np.mean([cells[k]["mean"] for k in foreign])
       - np.mean([cells[k]["mean"] for k in native]))
lo, hi = np.percentile(I, [2.5, 97.5])
p_one = (I <= 0).mean()
print("\n=== interaction (foreign - native), pair-bootstrap ===")
print(f"  observed {obs:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]   p(one-sided, H0: I<=0) = {p_one:.4f}")

# --- the '4.6x' claim: stage4 foreign vs stage4 native ---
a = cells["stage4_x_tinystories"]["gaps"]; b = cells["stage4_x_wikipedia"]["gaps"]
Ba, Bb = boot_mean(a), boot_mean(b)
D = Ba - Bb
lo2, hi2 = np.percentile(D, [2.5, 97.5])
print("\n=== stage4 foreign - stage4 native (the 4.6x contrast) ===")
print(f"  observed {a.mean()-b.mean():+.4f}   95% CI [{lo2:+.4f}, {hi2:+.4f}]   p(one-sided) = {(D<=0).mean():.4f}")

# --- same for stage1 ---
a1 = cells["stage1_x_wikipedia"]["gaps"]; b1 = cells["stage1_x_tinystories"]["gaps"]
D1 = boot_mean(a1) - boot_mean(b1)
lo3, hi3 = np.percentile(D1, [2.5, 97.5])
print("\n=== stage1 foreign - stage1 native ===")
print(f"  observed {a1.mean()-b1.mean():+.4f}   95% CI [{lo3:+.4f}, {hi3:+.4f}]   p(one-sided) = {(D1<=0).mean():.4f}")

# --- layer-resolved interaction: which layers carry the mismatch signal? ---
print("\n=== layer-resolved interaction (foreign - native) ===")
for i, L in enumerate(LAYERS):
    f = np.concatenate([cells[k]["M"][i] for k in foreign])
    nv = np.concatenate([cells[k]["M"][i] for k in native])
    Bf, Bn = boot_mean(f), boot_mean(nv)
    Dl = Bf - Bn
    lo4, hi4 = np.percentile(Dl, [2.5, 97.5])
    print(f"  L{L:>2s}: {f.mean()-nv.mean():+.4f}  95% CI [{lo4:+.4f}, {hi4:+.4f}]  p={(Dl<=0).mean():.4f}")

# --- honest sign test: effective independent sign tests ---
# pairs within a cell are independent; collapse layers (correlated) -> 1 sign per pair.
print("\n=== sign consistency at the PAIR level (independent unit) ===")
tot_neg = tot = 0
for name, c in cells.items():
    neg = (c["gaps"] < 0).sum()
    print(f"  {name:24s} {neg}/{c['n']} pairs negative")
    tot_neg += neg; tot += c["n"]
print(f"  total {tot_neg}/{tot} pairs negative across all cells")
