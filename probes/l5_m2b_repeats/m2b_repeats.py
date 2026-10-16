"""Repeat M2b training for the floor gate and record the gate statistic for each repeat.

Each job = train M2b exactly as the suite does (run_l5_construction_order.py --skip_m3, same defaults)
into its own folder, then run the friction probe on the resulting best checkpoint.
Existing results (l5_results_gpu, CPU runs) are never touched.

  python m2b_repeats.py --seeds 2234 --reps 2 --parallel 2        # determinism check
  python m2b_repeats.py --seeds 1234,2234,3234 --reps 10 --parallel 5
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
RUNNER = EXP / "run_l5_construction_order.py"
FRICTION = HERE / "m2b_friction.py"


def run_job(seed, rep, out_root, threads, base_seed_offset):
    train_seed = seed + base_seed_offset * rep
    d = out_root / f"seed_{seed}" / f"rep_{rep}"
    d.mkdir(parents=True, exist_ok=True)
    tag = f"seed{seed}/rep{rep}"
    t0 = time.time()
    if not (d / "M2b_adapted_retrofit" / "best_model.pt").exists():
        with open(d / "train.log", "w", encoding="utf-8") as f:
            rc = subprocess.call([sys.executable, str(RUNNER), "--device", "cuda", "--threads", str(threads),
                                  "--seed", str(train_seed), "--skip_m3", "--out_dir", str(d)],
                                 cwd=str(EXP), stdout=f, stderr=subprocess.STDOUT)
        if rc != 0:
            print(f"[job] {tag} TRAIN FAILED rc={rc}", flush=True)
            return {"seed": seed, "rep": rep, "train_seed": train_seed, "error": f"train rc={rc}"}
    if not (d / "friction.json").exists():
        with open(d / "friction.log", "w", encoding="utf-8") as f:
            rc = subprocess.call([sys.executable, str(FRICTION), "--ckpt",
                                  str(d / "M2b_adapted_retrofit" / "best_model.pt"),
                                  "--out_dir", str(d), "--threads", str(threads)],
                                 cwd=str(EXP), stdout=f, stderr=subprocess.STDOUT)
        if rc != 0:
            print(f"[job] {tag} FRICTION FAILED rc={rc}", flush=True)
            return {"seed": seed, "rep": rep, "train_seed": train_seed, "error": f"friction rc={rc}"}
    r = json.loads((d / "friction.json").read_text(encoding="utf-8"))
    r.update({"seed": seed, "rep": rep, "train_seed": train_seed, "minutes": (time.time() - t0) / 60})
    print(f"[job] {tag} train_seed={train_seed} L3 tmd={r['L3_tmd']:+.4f} "
          f"{'PASS' if r['gate_floor_pass'] else 'FAIL'} ({r['minutes']:.1f} min)", flush=True)
    return r


def ckpt_diff(a, b):
    sa = torch.load(a, map_location="cpu", weights_only=False)["model_state_dict"]
    sb = torch.load(b, map_location="cpu", weights_only=False)["model_state_dict"]
    return max(float((sa[k].float() - sb[k].float()).abs().max()) for k in sa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="2234")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out_root", default=str(HERE))
    ap.add_argument("--vary_seed", type=int, default=0,
                    help="if >0, rep r trains with seed + vary_seed*r (new seeds) instead of the same seed")
    a = ap.parse_args()
    out_root = Path(a.out_root)
    seeds = [int(s) for s in a.seeds.split(",")]
    jobs = [(s, r) for s in seeds for r in range(a.reps)]
    print(f"[driver] {len(jobs)} jobs, parallel={a.parallel}, vary_seed={a.vary_seed}", flush=True)
    with ThreadPoolExecutor(a.parallel) as ex:
        results = list(ex.map(lambda j: run_job(j[0], j[1], out_root, a.threads, a.vary_seed), jobs))
    (out_root / f"summary_{'_'.join(map(str, seeds))}_{a.reps}reps.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print("\n===== SUMMARY: L3 trimmed-mean delta (M2b - M1), gate |tmd| < 0.15 =====", flush=True)
    for s in seeds:
        rs = [r for r in results if r["seed"] == s and "L3_tmd" in r]
        if not rs:
            continue
        t = np.array([r["L3_tmd"] for r in rs])
        print(f"seed {s}: n={len(t)} tmd mean={t.mean():+.3f} sd={t.std(ddof=1) if len(t) > 1 else float('nan'):.3f} "
              f"min={t.min():+.3f} max={t.max():+.3f} pass={int((np.abs(t) < 0.15).sum())}/{len(t)}", flush=True)
        print("   values: " + " ".join(f"{x:+.3f}" for x in t), flush=True)
        if len(rs) >= 2 and a.vary_seed == 0:
            p0 = out_root / f"seed_{s}" / "rep_0" / "M2b_adapted_retrofit" / "best_model.pt"
            p1 = out_root / f"seed_{s}" / "rep_1" / "M2b_adapted_retrofit" / "best_model.pt"
            print(f"   same-seed checkpoint max|diff| rep0 vs rep1: {ckpt_diff(p0, p1):.3e}", flush=True)
    print("[driver] DONE", flush=True)


if __name__ == "__main__":
    main()
