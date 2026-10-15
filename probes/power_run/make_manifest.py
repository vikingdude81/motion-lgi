"""
Build pairs.csv for the powered 2x2 (checkpoint x corpus) xi-friction run.

Design (README step 5, made concrete against the real probe):
  cells    s4w, s4t, s1t, s1w   (stage4/stage1 checkpoint x wikipedia/tinystories stream)
  groups   bearer = "native"  for s4w, s1t   (checkpoint matches corpus)
           bearer = "foreign" for s4t, s1w   (mismatched cross-swap cells)
           -> analyze_power.py sorts to ['foreign','native'], so its interaction = foreign - native,
              the exact statistic of the retracted claim.
  pair     = (corpus offset, position 0..3). 4 positions share one 32-token context, so offsets are the
             true independent draws; 96 offsets x 4 positions = 384 pairs/cell.
  offsets  pilot used the first 8 of RandomState(11).randint(...). Power run uses indices 8.. of the SAME
           prefix-stable sequence => disjoint from the pilot by construction (asserted below).
  rows     each pair is measured as a `self` row and a `wrong` row (3072 rows = 1536 pairs).
  xi       per (pair, stream) = mean over layers {4,10,12,20}; gap = xi_wrong - xi_self = the audit's pair gap.

Usage: python make_manifest.py [--offsets-per-cell 96] [--out pairs.csv]
"""
import argparse
import csv

import numpy as np

import xi_sim as X

CELL_ORDER = ["s4w", "s4t", "s1t", "s1w"]
N_PILOT_OFFSETS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offsets-per-cell", type=int, default=96)
    ap.add_argument("--out", default="pairs.csv")
    a = ap.parse_args()
    n_new = a.offsets_per_cell
    n_total = N_PILOT_OFFSETS + n_new

    rows = []
    for ci, cell in enumerate(CELL_ORDER):
        bin_name = X.CELLS[cell][2]
        full = X.offsets_for(bin_name, n_total)
        pilot = X.offsets_for(bin_name, N_PILOT_OFFSETS)
        assert np.array_equal(full[:N_PILOT_OFFSETS], pilot), f"{cell}: offsets are not prefix-stable!"
        new = full[N_PILOT_OFFSETS:]
        assert not (set(map(int, new)) & set(map(int, pilot))), f"{cell}: power offsets overlap pilot"
        assert len(set(map(int, new))) == len(new), f"{cell}: duplicate offsets"
        group = "native" if cell in X.NATIVE else "foreign"
        for oi in range(N_PILOT_OFFSETS, n_total):
            for pos in range(X.N_POS):
                seed = ci * 100000 + oi * X.N_POS + pos          # unique per pair, > any pilot seed
                for stream in ("self", "wrong"):
                    rows.append({"pair_id": f"{cell}_{stream}_{seed}", "bearer": group, "stream": stream,
                                 "seed": seed, "cell": cell, "offset_idx": oi, "pos": pos,
                                 "n_total": n_total})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_pairs = len(rows) // 2
    print(f"wrote {a.out}: {len(rows)} rows = {n_pairs} pairs "
          f"({n_pairs // len(CELL_ORDER)} pairs/cell, {n_new} offsets/cell x {X.N_POS} positions)")
    print("pilot offsets excluded: indices 0..%d of the prefix-stable sequence (assertions passed)"
          % (N_PILOT_OFFSETS - 1))


if __name__ == "__main__":
    main()
