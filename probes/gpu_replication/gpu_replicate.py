# -*- coding: utf-8 -*-
"""L5 seed replication — standalone GPU orchestrator.

Run AFTER unloading Strata (frees the 5090). Double-click run_gpu.bat or:
    python gpu_replicate.py

Does, in order:
  1. Preflight: GPU free >= 4 GB, torch sees CUDA.
  2. Full L5 suite (M1/M2a/M2b/M3) for seeds 2234 + 3234 on GPU (~20-40 min).
  3. Friction probes (CPU, ~60 s each) on both seeds.
  4. Pre-registered cross-seed criteria check -> PASS/FAIL table.

Logs to gpu_replicate.log next to this file. Idempotent: completed seeds are
skipped by the suite (results json exists), probes are cheap to redo.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(r"C:\Users\akbon\AppData\Local\hermes\workspace\consciousness_research\l5_experiment")
PROBES = Path(r"C:\Users\akbon\OneDrive\Documents\GitHub\motion-lgi\probes")
RESULTS_GPU = EXP / "l5_results_gpu"
PKG = Path(__file__).resolve().parent
LOG = PKG / "gpu_replicate.log"

SEEDS = ["2234", "3234"]

def log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def run(cmd: list[str], cwd: Path, label: str) -> int:
    log(f"RUN {label}: {' '.join(cmd)}")
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        rc = subprocess.call(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT)
    log(f"{label}: rc={rc} in {(time.time()-t0)/60:.1f} min")
    return rc

def preflight() -> bool:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        ).decode()
        free = int(out.strip().splitlines()[0])
    except Exception as e:
        log(f"preflight: nvidia-smi failed: {e}")
        return False
    log(f"GPU free: {free} MiB")
    if free < 4000:
        log("FAIL: need >= 4000 MiB free. Unload Strata (E:\\Strata\\engine\\strata.exe) first.")
        return False
    r = subprocess.call([sys.executable, "-c",
                        "import torch; assert torch.cuda.is_available(); "
                        "print('CUDA ok:', torch.cuda.get_device_name(0))"],
                        stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
    return r == 0

def criteria_check() -> bool:
    """Pre-registered (2026-10-15, before replication data existed):
      per seed:  M3-M2b L0 tmd < -0.3   (root pump in grown-in)
                 M3-M2b L3 tmd > +0.3   (top brake in grown-in)
                 M2b-M1 L3 |tmd| < 0.15 (retrofit floor ~ vanilla)
      headline:  sign pattern consistent across all seeds.
    """
    files = {
        "1234 (original)": PROBES / "results" / "l5_friction_results.json",
        "2234": PROBES / "results" / "l5_friction_results_seed_2234.json",
        "3234": PROBES / "results" / "l5_friction_results_seed_3234.json",
    }
    all_pass = True
    rows = []
    for seed, path in files.items():
        if not path.exists():
            rows.append(f"{seed:16s}  MISSING: {path}")
            all_pass = False
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        c = d["contrasts"]
        l0 = c["M3_minus_M2b"]["L0"]["trimmed_mean_delta"]
        l3 = c["M3_minus_M2b"]["L3"]["trimmed_mean_delta"]
        p0 = c["M3_minus_M2b"]["L0"].get("wilcoxon_p", "n/a")
        p3 = c["M3_minus_M2b"]["L3"].get("wilcoxon_p", "n/a")
        m2b_l3 = c["M2b_minus_M1"]["L3"]["trimmed_mean_delta"]
        ok = (l0 < -0.3) and (l3 > 0.3) and (abs(m2b_l3) < 0.15)
        all_pass &= ok
        rows.append(
            f"{seed:16s}  L0 tmd={l0:+.3f} (p={p0})  L3 tmd={l3:+.3f} (p={p3})  "
            f"M2b-M1 L3 tmd={m2b_l3:+.3f}  -> {'PASS' if ok else 'FAIL'}")
    report = ["", "=" * 78, "PRE-REGISTERED CROSS-SEED CRITERIA", "=" * 78] + rows + [
        "=" * 78,
        f"HEADLINE (sign pattern across seeds): {'ALL PASS' if all_pass else 'NOT ALL PASS'}",
        "=" * 78, ""]
    for line in report:
        log(line)
    with open(PKG / "criteria_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    return all_pass

def main():
    log("=" * 60)
    log("L5 GPU replication started")
    if not preflight():
        log("ABORT: preflight failed. Close Strata, then rerun.")
        input("Press Enter to exit...")
        sys.exit(1)

    RESULTS_GPU.mkdir(exist_ok=True)
    rc = run([sys.executable, str(EXP / "run_l5_gpu_suite.py"),
              "--device", "cuda", "--stages", "seeds", "--seeds", "2234,3234"],
             EXP, "suite(seeds 2234,3234)")
    if rc != 0:
        log("ABORT: suite failed; see log.")
        input("Press Enter to exit...")
        sys.exit(rc)

    for seed in SEEDS:
        rc = run([sys.executable, str(PROBES / "l5_friction_probe.py"),
                  "--results_dir", str(RESULTS_GPU / f"seed_{seed}"),
                  "--out_tag", f"_seed_{seed}"],
                 PROBES, f"friction probe seed_{seed}")
        if rc != 0:
            log(f"WARNING: probe seed_{seed} failed")

    criteria_check()
    log("DONE. Outputs: l5_results_gpu/, probes/results/l5_friction_results_seed_*.json, criteria_report.txt")
    input("Press Enter to exit...")

if __name__ == "__main__":
    main()
