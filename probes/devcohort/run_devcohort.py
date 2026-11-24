# -*- coding: utf-8 -*-
"""L5-DEV cohort orchestrator — ONE COMMAND for the overnight run.

For each of 12 pre-registered seeds:
  1) train M1/M2b/M3 via run_l5_construction_order.py  (skipped if results exist)
  2) run devcohort_battery.py surgery battery on the fresh checkpoints
Then compute the PRE_REG criteria and write MORNING_REPORT.md.

Preflight: needs >= 4 GB free GPU by default (--force to run alongside Strata;
results are deterministic either way, only wall-clock differs).

Idempotent: every stage skips if its output json already exists.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
L5 = Path(r"C:/Users/akbon/AppData/Local/hermes/workspace/consciousness_research/l5_experiment")
RUNNER = L5 / "run_l5_construction_order.py"
BATTERY = HERE / "devcohort_battery.py"
# Feb-2026 original phase1_baseline .pt was deleted; C-series Nov retrain baseline
# survives with byte-identical config (disclosed in PRE_REG amendment v2).
BASE_DIR = Path(r"E:\bearer_backups\cseries_retrain_2026-11")
OUT = HERE / "devcohort_results"
LOG = HERE / "devcohort.log"

SEEDS = [2234, 3234, 1234, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313]


def log(msg: str):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def notify(msg: str):
    """Live progress to the Discord thread via REST (works with the brain down)."""
    try:
        subprocess.run([sys.executable, str(HERE / "post_discord.py"), msg],
                       timeout=30, capture_output=True)
    except Exception:
        pass


def preflight(force: bool) -> bool:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"]).decode()
        free = max(int(x) for x in out.split())
    except Exception as e:
        log(f"preflight: nvidia-smi failed: {e}")
        return False
    log(f"GPU free (max across GPUs): {free} MiB")
    if free < 4000 and not force:
        log("need >= 4000 MiB free; unload Strata or pass --force "
            "(deterministic anyway, slower under contention)")
        return False
    r = subprocess.call([sys.executable, "-c",
                         "import torch; assert torch.cuda.is_available(); "
                         "print('CUDA ok:', torch.cuda.get_device_name(0))"],
                        stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
    return r == 0


def run_stage(cmd: list[str], label: str) -> int:
    log(f"RUN {label}")
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    log(f"{label}: rc={rc} in {(time.time()-t0)/60:.1f} min")
    return rc


def bootstrap_ci(vals, n_boot=5000, seed=1):
    vals = np.asarray(vals)
    rng = np.random.default_rng(seed)
    means = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(n_boot)]
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def criteria():
    rows = []
    for seed in SEEDS:
        bp = OUT / f"seed_{seed}" / "battery.json"
        if not bp.exists():
            rows.append({"seed": seed, "status": "MISSING"})
            continue
        r = json.loads(bp.read_text(encoding="utf-8"))
        m3, m2b = r["M3"], r["M2b"]
        def ratio(d):
            return (d["delta_rescue_xplant"] / d["delta_tax"]
                    if abs(d["delta_tax"]) > 1e-4 else float("nan"))
        R3, R2b = ratio(m3), ratio(m2b)
        rows.append({"seed": seed,
                     "tax_M3": m3["delta_tax"], "tax_M2b": m2b["delta_tax"],
                     "sham_M3": m3["delta_sham"], "sham_M2b": m2b["delta_sham"],
                     "resc_rand_M3": m3["delta_rescue_random"],
                     "resc_rand_M2b": m2b["delta_rescue_random"],
                     "resc_x_M3": m3["delta_rescue_xplant"],
                     "resc_x_M2b": m2b["delta_rescue_xplant"],
                     "gate_M3": m3["table_stats"]["gate"],
                     "gate_M2b": m2b["table_stats"]["gate"],
                     "R_M2b_host": R2b, "R_M3_host": R3,
                     "asym": R2b - R3})
    ok = [r for r in rows if r.get("status") != "MISSING"]

    def frac(pred):
        return sum(1 for r in ok if pred(r)), len(ok)

    tax_abs = [abs(r["tax_M3"]) - abs(r["tax_M2b"]) for r in ok]
    mean, lo, hi = bootstrap_ci(tax_abs)
    h1_pass, n1 = frac(lambda r: abs(r["tax_M3"]) > abs(r["tax_M2b"]) + 1e-6)
    h3_pass, _ = frac(lambda r: abs(r["sham_M3"]) < 1e-5 and abs(r["sham_M2b"]) < 1e-5)
    h4_pass, _ = frac(lambda r: abs(r["resc_rand_M3"]) <= max(1e-6, abs(r["tax_M3"])/4)
                      and abs(r["resc_rand_M2b"]) <= max(1e-6, abs(r["tax_M2b"])/4))
    # H2' machinery-gated: both arms of each seed counted
    h2_n = h2_ok = 0
    for r in ok:
        for arm in ("M3", "M2b"):
            gate = r[f"gate_{arm}"]
            resc = abs(r[f"resc_x_{arm}"])
            tax = abs(r[f"tax_{arm}"])
            h2_n += 1
            if abs(gate) > 0.05:
                h2_ok += resc > tax / 4
            elif abs(gate) < 0.01:
                h2_ok += resc < max(1e-4, tax / 4 + 1e-6)
            else:
                h2_n -= 1  # gate in gray zone: excluded by rule
    return rows, {
        "n": len(ok),
        "H1p": {"pass": h1_pass >= max(1, int(n1 * 10 / 11)) and not (lo <= 0 <= hi),
                "count": f"{h1_pass}/{n1}", "abs_tax_diff_mean": mean, "ci95": [lo, hi]},
        "H2p": {"pass": h2_ok >= int(h2_n * 9 / 11), "count": f"{h2_ok}/{h2_n}"},
        "H3": {"pass": h3_pass == len(ok)},
        "H4": {"pass": h4_pass == len(ok)},
    }


def report():
    rows, crit = criteria()
    lines = ["# L5-DEV morning report", "",
             f"generated: {time.strftime('%Y-%m-%d %H:%M')}  protocol: PRE_REG.md 2026-11-24  n={crit.get('n')} seeds", ""]
    for name, c in crit.items():
        if not isinstance(c, dict):
            continue
        lines.append(f"**{name}: {'PASS' if c['pass'] else 'FAIL'}** — {json.dumps(c)}")
    lines += ["", "| seed | tax_M3 | tax_M2b | gate_M3 | gate_M2b | resc_x_M3 | R(M2b host) | sham_ok |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("status") == "MISSING":
            lines.append(f"| {r['seed']} | MISSING |||||||")
            continue
        sh = abs(r["sham_M3"]) < 1e-5 and abs(r["sham_M2b"]) < 1e-5
        lines.append(f"| {r['seed']} | {r['tax_M3']:+.4f} | {r['tax_M2b']:+.4f} | "
                     f"{r['gate_M3']:+.3f} | {r['gate_M2b']:+.3f} | {r['resc_x_M3']:+.4f} | "
                     f"{r['R_M2b_host']:+.3f} | {sh} |")
    (HERE / "MORNING_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    log("wrote MORNING_REPORT.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--battery_only", action="store_true",
                    help="skip training, run batteries on existing dirs")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not preflight(args.force):
        sys.exit(1)
    for seed in SEEDS:
        sd = OUT / f"seed_{seed}"
        if not args.battery_only:
            if (sd / "l5_construction_order_results.json").exists():
                log(f"skip train seed {seed} (results exist)")
            else:
                sd.mkdir(parents=True, exist_ok=True)
                rc = run_stage([sys.executable, str(RUNNER), "--device", args.device,
                                "--out_dir", str(sd), "--seed", str(seed),
                                "--base_dir", str(BASE_DIR)], f"train seed {seed}")
                if rc != 0:
                    log(f"train seed {seed} FAILED rc={rc} — continuing")
        if (sd / "battery.json").exists():
            log(f"skip battery seed {seed} (exists)")
        else:
            run_stage([sys.executable, str(BATTERY), "--results_dir", str(sd),
                       "--device", args.device], f"battery seed {seed}")
        try:
            b = json.loads((sd / "battery.json").read_text(encoding="utf-8"))
            notify(f"[L5-DEV seed {seed}] tax M3 {b['M3']['delta_tax']:+.4f} | "
                   f"M2b {b['M2b']['delta_tax']:+.4f} | gates "
                   f"{b['M3']['table_stats']['gate']:+.3f}/{b['M2b']['table_stats']['gate']:+.3f}")
        except Exception:
            pass
    report()
    _, crit = criteria()
    notify("[L5-DEV CRITERIA] " + " ".join(
        f"{k}:{'PASS' if v.get('pass') else 'FAIL'}"
        for k, v in crit.items() if isinstance(v, dict)))


if __name__ == "__main__":
    main()
