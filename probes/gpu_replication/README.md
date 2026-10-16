# L5 Seed Replication — GPU Package

**TL;DR: Close Strata, double-click `run_gpu.bat`, wait ~30–45 min, read `criteria_report.txt`.**

## What this runs
1. Preflight — refuses to start unless the GPU has ≥4 GB free (i.e. Strata unloaded) and torch sees CUDA.
2. Full L5 construction-order suite (M1 vanilla / M2a inference-overlay / M2b retrofit / M3 grown-in) for seeds **2234** and **3234** on the 5090.
3. Friction probes (thermostat ξ, CPU ~60 s each) on both seeds' checkpoints.
4. Pre-registered criteria check (thresholds fixed 2026-10-15 before any replication data existed):
   - per seed: M3−M2b **L0** trimmed Δ < −0.3 (root pump)
   - per seed: M3−M2b **L3** trimmed Δ > +0.3 (top brake)
   - per seed: M2b−M1 **L3** |trimmed Δ| < 0.15 (retrofit floor ≈ vanilla)
   - headline: sign pattern consistent across seeds 1234, 2234, 3234

## Outputs
- `l5_experiment\l5_results_gpu\seed_2234\` and `seed_3234\` — results JSONs + checkpoints
- `motion-lgi\probes\results\l5_friction_results_seed_2234.json` (+ `_seed_3234`, + raw `.npz`)
- `criteria_report.txt` (in this folder) — the PASS/FAIL table
- `gpu_replicate.log` (in this folder) — full transcript

## Notes
- Idempotent: if a seed's results JSON already exists the suite skips it; safe to rerun after a crash.
- CPU partial from the interrupted run is preserved at `l5_experiment\l5_results_cpu_partial_seed2234\` (M1/M2a/M2b only) — the GPU run redoes seed 2234 fresh; the CPU partial is kept only as an audit record (also committed to motion-lgi as `6df8898`).
- Expected GPU timings: M2b ≈ 10 epochs, M3 ≈ 20 epochs, ~913 steps/epoch — minutes, not hours.
