"""LGI gate-trajectory program: instrumented deterministic retrain + thermostat analysis.

The devcohort checkpoints carry no per-epoch gate history. Because the trainer is
bitwise deterministic, retraining each seed with --track_record + gate logging
reproduces the exact same checkpoints while capturing the missing signal:
gate trajectory vs per-epoch record-ablation delta (delta_nll_epoch).

Thermostat (xi-friction) signature to test, per M3 seed:
  T1: |gate| grows monotonically-ish away from 0 while delta_nll_epoch goes negative
  T2: corr(|gate|_t, |delta|_t) > 0 within seed
  T3: anti-damping coupling: d|gate|/depoch > 0 in epochs where val_nll is rising
      relative to recent minimum (loss stress opens the suppression channel)
  T4: M2b retrofit gates stay flat (|g| <= 0.001) across all epochs (control)
"""
import json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = Path(r"C:/Users/akbon/AppData/Local/hermes/workspace/consciousness_research/l5_experiment/run_l5_construction_order.py")
BASE = Path(r"E:\bearer_backups\cseries_retrain_2026-11")
OUT = HERE / "devcohort_traj"
SEEDS = [2234, 3234, 1234, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313]
POST = HERE / "post_discord.py"


def notify(msg: str):
    try:
        subprocess.run([sys.executable, str(POST), msg], timeout=30)
    except Exception:
        pass


def main():
    t0 = time.time()
    ok = []
    for seed in SEEDS:
        sd = OUT / f"seed_{seed}"
        res = sd / "l5_construction_order_results.json"
        if res.exists():
            ok.append(seed)
            continue
        cmd = [sys.executable, str(RUNNER), "--device", "cuda", "--out_dir", str(sd),
               "--seed", str(seed), "--base_dir", str(BASE), "--track_record"]
        with open(HERE / "traj.log", "a", encoding="utf-8") as lg:
            rc = subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT)
        print(f"[traj] seed {seed} rc={rc} ({time.time()-t0:.0f}s)", flush=True)
        if rc == 0:
            ok.append(seed)
            notify(f"[LGI-traj] seed {seed} trained+instrumented ({len(ok)}/{len(SEEDS)})")
    notify(f"[LGI-traj] retrains done: {len(ok)}/{len(SEEDS)} in {(time.time()-t0)/60:.0f} min -> analysis")


if __name__ == "__main__":
    main()
