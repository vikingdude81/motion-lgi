# Powered xi-friction 2x2 run (GPU port)

Run date: 2026-10-14. Hardware: RTX 5090, torch 2.11 cu128, TF32 disabled, float32.

## Verdict

**No claim survives.** The bearer x stream mismatch interaction is zero at 384 pairs per cell.
The friction events are real as a phenomenon, but they are **symmetric**: wrong-colder and wrong-warmer
events are equally common. The "always wrong-colder" description was a one-tail counting effect.

## What was run

| Item | Value |
|---|---|
| Cells | s4w, s4t, s1t, s1w (checkpoint stage4/stage1 x corpus wikipedia/tinystories) |
| Groups | native = s4w, s1t. foreign = s4t, s1w. Interaction = foreign - native |
| Pair | (corpus offset, position 0..3). 96 new offsets x 4 positions = 384 pairs per cell |
| Total | 1536 pairs, each measured under self and wrong = 3072 rows |
| Offsets | Indices 8.. of the pilot's prefix-stable RandomState(11) sequence, disjoint from the pilot (asserted) |
| xi per pair | Mean over layers 4, 10, 12, 20. Gap = xi_wrong - xi_self (the audit's pair gap) |
| Wall time | 74 s total. Steady state 0.052 s per offset (full run about 20 s of compute) |

## Port validation (the acceptance gate)

The pilot JSONs store 1024 xi values (4 cells x 8 offsets x 4 positions x 4 layers x self/wrong).
The GPU port replays the exact pilot offsets and compares every value.

* max |dxi| = 6.6e-7 (tolerance 1e-3). 0 of 1024 values over tolerance.
* Friction-event flags identical: 34 per-layer events and 9 pair-level events, 0 mismatches.
* Causality check (context states identical between self and wrong) passed in all cells.

Details in `gate_float32.json`. The port is not bit-identical to the CPU pilot, and no claim is made that it is.

## Prescribed analysis (`analyze_power.py`, output in `analysis_power.txt`)

| | foreign (n=768) | native (n=768) |
|---|---|---|
| raw mean gap | +0.0010 | +0.0081 |
| 20% trimmed | -0.0003 | +0.0000 |
| median | +0.0000 | +0.0000 |
| events gap <= -0.3 | 49 (6.4%) | 48 (6.2%) |
| Mann-Whitney wrong vs self | p = 0.545 | p = 0.715 |

* Interaction (trimmed, foreign - native) = -0.0003, pair-level bootstrap 95% CI [-0.0009, +0.0002]. Crosses 0.
* Fisher event rate 49/768 vs 48/768: p = 1.
* Decision rule outcome: **no claim**. All three conditions fail.

## Supplementary analysis (`analyze_extra.py`, output in `analysis_extra.txt`)

These checks were not in the pre-specified rule. They are reported because the prescribed script counts only one tail.

| Check | Result |
|---|---|
| Event direction, all pairs | wrong-colder 97 (6.3%), wrong-warmer 96 (6.2%), colder-share 50.3%, sign test p = 1.0 |
| Two-sided event rate | 193 of 1536 = 12.6% (pilot 13 of 128 = 10.2%) |
| Pilot direction | 9 colder vs 4 warmer, p = 0.27. Consistent with chance |
| Cluster bootstrap (offsets), interaction | -0.00031, 95% CI [-0.00100, +0.00031]. Crosses 0 |
| Event-rate difference foreign - native (cluster) | +0.0013, 95% CI [-0.0208, +0.0221] |
| Event size | colder mean -0.515, warmer mean +0.611 |

Per-cell colder-share ranged from 40% to 65% (s1w p = 0.099, the others p > 0.2). With four cell-level looks this is not evidence of anything.

## What this does and does not show

Shows:
* No bearer x stream interaction, to within a trimmed-mean CI of about +-0.001.
* No wrong-colder asymmetry in event direction.
* No difference in event rate between native and foreign cells, to within about +-2 percentage points.

The README's "2574 pairs needed for 2 sigma" line is an artifact. It extrapolates from an effect size of -0.0003,
which is effectively zero, so it should not be read as a recommendation to collect more pairs.

Does not show:
* Why events occur. About 1 in 8 pairs has a self/wrong xi gap of 0.3 or more in either direction.
  A symmetric rate is what you would expect if the event depends on which token sits in the live slot rather than on
  self versus wrong identity. That is a hypothesis and has not been tested here.
* Anything about other coupling implementations. One probe is not the class.

Suggested control (cheap, seconds on this port): a wrong-vs-wrong pairing, two different random splices.
If it yields the same 12.6% symmetric event rate, the events carry no information about self versus wrong.

## Deviations from the work order

* The README assumed an adaptive-step Tsit5. The real probe uses diffrax `ConstantStepSize` with dt = 0.01,
  exactly 100 steps. The port reproduces that schedule, so no per-pair step masking was needed.
* The README manifest line says 1536 rows. The statement "384 pairs per cell x 4 cells = 1536 pairs" was followed,
  which gives 3072 rows because each pair is measured under both streams.
* The README `bearer` labels b1 and b2 were mapped to native and foreign so that `analyze_power.py`
  computes the retracted statistic (foreign - native) unchanged.
* The README says to keep float64-equivalent accuracy. The original sim is float32 end to end,
  so the port is float32 with TF32 off, and the gate is against the float32 pilot values.

## Caveats

* The 4 positions of an offset share one 32-token context. Pair-level CIs treat them as independent.
  The cluster bootstrap fixes this and gives the same conclusion.
* Friction events are basin switches, so tiny numeric differences could in principle flip a pair.
  The gate showed 0 flips across 9 pair-level events, which is reassuring but not a proof.
* Threshold of 0.3 is inherited from the retraction.

## Reproduce

```bash
cd probes/power_run
python gate_pilot.py --dtype float32
python make_manifest.py --out pairs.csv
python power_driver.py --sim xi_sim --manifest pairs.csv --all --nshards 24 --device cuda --workers 1 --batch 64 --outdir power_results
python analyze_power.py power_results/ --event-thresh -0.3
python analyze_extra.py power_results/
```

Use a CUDA torch environment (the repo `.venv` is CPU-only and has jax/diffrax, which the port does not need).
`tsit5_tableau.json` was exported from diffrax 0.7.2 so the port uses the exact coefficients.
