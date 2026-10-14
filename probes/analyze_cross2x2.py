"""
2x2 bearer-vs-stream analysis for probe #1 (self-vs-wrong).

Cells:
  diagonal (self_wrong_basin.json):
    stage4_knowledge  x wikipedia    (native)
    stage1_tinystories x tinystories (native)
  off-diagonal (self_wrong_cross.json):
    stage4_knowledge  x tinystories
    stage1_tinystories x wikipedia

Decisive statistic: xi_gap = xi_final(wrong) - xi_final(self), per pair.
  - If |xi_gap| tracks the MODEL (stage1 cells big on both streams),
    the source-texture signal is a BEARER property.
  - If |xi_gap| tracks the STREAM (tinystories-stream cells big on both
    models), it is stream material, not bearer.

CPU-only, reads JSON only.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
LAYERS = ["4", "10", "12", "20"]

diag = json.load(open(OUT / "self_wrong_basin.json"))
cross = json.load(open(OUT / "self_wrong_cross.json"))

CELLS = {
    ("stage1", "tinystories"): diag["stage1"],
    ("stage4", "wikipedia"):    diag["stage4"],
    ("stage4", "tinystories"):  cross["stage4_on_tinystories"],
    ("stage1", "wikipedia"):    cross["stage1_on_wikipedia"],
}


def xi_gaps(cell, L):
    xs = np.array(cell["xi"][L]["self"])
    xw = np.array(cell["xi"][L]["wrong"])
    return xw - xs


print(f"{'cell':30s} " + " ".join(f"L{L:>2s} gap (neg-frac)" for L in LAYERS))
gap_by_cell = {}
for (m, s), cell in CELLS.items():
    row, gaps_all = [], []
    for L in LAYERS:
        g = xi_gaps(cell, L)
        gaps_all.append(g)
        row.append(f"{g.mean():+.3f} ({(g < 0).mean():.2f})")
    gap_by_cell[(m, s)] = np.concatenate(gaps_all)
    print(f"{m+' x '+s:30s} " + " ".join(row))

print("\n--- pooled over layers (128 pairs/cell) ---")
for (m, s), g in gap_by_cell.items():
    print(f"{m+' x '+s:30s} mean {g.mean():+.4f}  std {g.std():.4f}  "
          f"neg-frac {(g < 0).mean():.2f}")

print("\n--- effects ---")
s1 = np.concatenate([gap_by_cell[("stage1", st)] for st in ("tinystories", "wikipedia")])
s4 = np.concatenate([gap_by_cell[("stage4", st)] for st in ("tinystories", "wikipedia")])
ts = np.concatenate([gap_by_cell[(mo, "tinystories")] for mo in ("stage1", "stage4")])
wk = np.concatenate([gap_by_cell[(mo, "wikipedia")] for mo in ("stage1", "stage4")])
print(f"bearer effect : stage1 {s1.mean():+.4f} vs stage4 {s4.mean():+.4f}  "
      f"(delta {s1.mean()-s4.mean():+.4f})")
print(f"stream effect : tinystories {ts.mean():+.4f} vs wikipedia {wk.mean():+.4f}  "
      f"(delta {ts.mean()-wk.mean():+.4f})")

# interaction: two-way decomposition, cell = grand + bearer_dev + stream_dev + int
grand = np.concatenate(list(gap_by_cell.values())).mean()
bdev = {"stage1": s1.mean() - grand, "stage4": s4.mean() - grand}
sdev = {"tinystories": ts.mean() - grand, "wikipedia": wk.mean() - grand}
native = np.concatenate([gap_by_cell[("stage1", "tinystories")],
                         gap_by_cell[("stage4", "wikipedia")]]).mean()
foreign = np.concatenate([gap_by_cell[("stage4", "tinystories")],
                          gap_by_cell[("stage1", "wikipedia")]]).mean()
print(f"native pairing  {native:+.4f}  vs  foreign pairing {foreign:+.4f}  "
      f"(foreign amplifies gap {foreign/native:.2f}x)")
for (m, s), g in gap_by_cell.items():
    inter = g.mean() - (grand + bdev[m] + sdev[s])
    print(f"  interaction {m+' x '+s:26s} {inter:+.4f}")

# paired within-stream bearer contrast (same pairs, different bearer)
for st, k1, k4 in (("tinystories", ("stage1", "tinystories"), ("stage4", "tinystories")),
                   ("wikipedia",    ("stage1", "wikipedia"),    ("stage4", "wikipedia"))):
    g1, g4 = gap_by_cell[k1], gap_by_cell[k4]
    d = g1 - g4
    print(f"paired bearer contrast on {st:12s}: stage1-stage4 {d.mean():+.4f} "
          f"+- {d.std():.4f}  (n={len(d)})")

# separation + surprise summary per cell
print("\n--- separation d(T)/d(0) mean per cell ---")
for (m, s), cell in CELLS.items():
    seps = {L: np.mean(cell["sep"][L]) for L in LAYERS}
    ratio = np.mean(cell["ratio_by_layer"])
    print(f"{m+' x '+s:30s} " + " ".join(f"L{L}:{seps[L]:.3f}" for L in LAYERS) +
          f"  | surprise {ratio:.3f}")

# figure: 2x2 panels, per-layer xi gap bars
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
order = [("stage1", "tinystories"), ("stage4", "tinystories"),
         ("stage1", "wikipedia"), ("stage4", "wikipedia")]
for ax, (m, s) in zip(axes.flat, order):
    g = gap_by_cell[(m, s)]
    per_layer = [xi_gaps(CELLS[(m, s)], L).mean() for L in LAYERS]
    ax.bar([int(L) for L in LAYERS], per_layer, width=3, color="teal")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title(f"{m} on {s} stream")
    ax.set_xlabel("layer")
    ax.set_xticks([int(L) for L in LAYERS])
axes[0, 0].set_ylabel("xi(wrong) - xi(self)")
fig.suptitle("xi(wrong)-xi(self): foreign streams amplify the gap for both "
             "bearers;\nonly stage4 on its native stream stays flat")
fig.tight_layout()
fig.savefig(OUT / "cross2x2.png", dpi=140)
print(f"\n[fig] {OUT/'cross2x2.png'}")
