# L5 construction-order replication: results as rates, a metric problem, and a pre-registered plan

Written 2026-10-17. Section 3 was written after the corrected-protocol batch was launched and before any
output of that batch was read (only the driver's start line was seen). Section 4 is filled in afterward.

## 1. Results of the first batches, stated as rates

Instrument: thermostat xi friction probe (layers L0 to L3) on the L5 arms M1 (vanilla baseline), M2b (retrofit) and
M3 (grown-in). Statistic: 10% trimmed-mean paired delta over 512 (offset, position) pairs. M1 is one shared baseline
checkpoint, identical for every seed.

Pre-registered per-seed gates (fixed 2026-10-15): gate 1 M3-M2b at L0 below -0.3. Gate 2 M3-M2b at L3 above +0.3.
Gate 3 M2b-M1 at L3 within 0.15.

| Seed | L0 | L3 | Floor (gate 3) | Verdict |
|---|---|---|---|---|
| 1234 (original) | -0.615 | +0.741 | -0.032 | PASS |
| 2234 | -0.455 | +0.414 | -0.155 | FAIL (by 0.005, gate 3 only) |
| 3234 | -0.678 | +0.656 | -0.009 | PASS |

The seed 2234 miss was investigated.

* Same-seed GPU reruns are deterministic (checkpoints differ by at most 3e-6, identical gate value).
  The same seed trained on CPU gave -0.049. So variation between trainings is real and needs new seeds to measure.
* 30 new-seed M2b trainings: floor statistic mean -0.084, sd 0.066, range -0.202 to +0.084. 4 of 30 fail (13%,
  95% CI 3% to 27%). M2b is not centered on M1: L3 is about -0.08 and L0 about +0.09.
* The floor gate measures net direction, not distance. In every seed M2b differs from M1 by more than 0.3 on
  55% to 66% of pairs. Seeds that pass do so because the changes cancel.
* 30 new-seed M3 trainings: L3 effect over M1 is positive in 30 of 30 (mean +0.69, sd 0.31, range +0.23 to +1.65).
  L0 effect is tight (mean -0.57, sd 0.09). The original seed 2234 M3 (+0.235) is the weakest of the 30.

Pass rates over all 900 pairings of the 30 M3 runs with the 30 M2b runs:

| Gate | Pass rate |
|---|---|
| 1 (L0 root pump) | 98.9% |
| 2 (L3 top brake) | 98.0% |
| 3 (floor) | 86.7% |

Probability that one seed passes all three: about 84%. All three of three seeds: about 59%. At least one fail
in three seeds: about 41%. So a "NOT ALL PASS" headline on three seeds is an ordinary outcome even when the
effect is real. Replication should be judged as a rate over many seeds, not as three coin flips.

## 2. A validation-metric problem found while investigating

15.4% of validation targets are pad tokens. Training ignores pad targets (`pad_id=0` in the model forward), but the
validation loss that drives early stopping and best-checkpoint selection in `train_arm` used `ignore_index=-100`,
so it included pad.

| Arm | NLL incl. pad (logged) | NLL real tokens | NLL on pad targets |
|---|---|---|---|
| M1 baseline | 0.508 | 0.601 | 0.000 |
| M2b | 0.527 | 0.621 | 0.010 |
| M3 | 2.283 | 0.613 | 11.47 |

The M1 baseline was trained with pad as a target, so it predicts pad perfectly. M3 receives no gradient on pad, so it
scores about 11.5 there. The logged M3 value follows directly: 0.846 x 0.613 + 0.154 x 11.47 = 2.28.

Consequences:

* The earlier statement that M3 is "far less converged" than M2b (val_nll 1.7 to 2.3 versus 0.53) was largely this
  artifact. It is withdrawn.
* The M2b validation "blow-up" after epoch 4 is loss of pad prediction, not overfitting on real text.
* Best-checkpoint selection chose epochs by pad retention, not real quality. M2b best epoch median 1 (range 0 to 3).
  M3 best epoch median 4 (range 0 to 16).
* Real-token NLL over the 60 checkpoints: M1 0.601. M2b 0.621 (sd 0.003). M3 0.704 (sd 0.086, range 0.596 to 0.893).
* The L3 effect tracks real-token quality across M3 runs (Spearman +0.65, p below 0.001). The L0 effect does not
  (rho -0.28, p = 0.13).
* Quality-matched M3 runs (real NLL at or below 0.65, n = 8): L0 -0.50 (gate 1 passes 96%), L3 +0.52 (gate 2 passes
  93%). A linear fit extrapolates the L3 effect to +0.46 (95% CI +0.35 to +0.56) at M2b-matched quality.
  This supports the signature surviving quality matching, with L3 weaker than the overall average. It is
  correlational and rests on n = 8.

Also noted, not fixed in this batch: the channel's training-mode forward writes the current batch to the record
before reading it. In a causality test on a trained M3, changing only tokens 101 to 127 shifted logits at positions
up to 100 by 0.24 (M2b: 6e-5; eval mode: exactly 0). The leak exists structurally, but validation NLL is identical
with and without it (0.6151 versus 0.6150), so it is not materially exploited as measured.

## 3. Pre-registered plan for the corrected-protocol batch

Batch: 15 training seeds (base seeds 1234, 2234, 3234 x 5 repeats, repeat r uses base + 111 x r, so repeat 0 is the
original seed). Each seed trains M2b (10 epochs) and M3 (20 epochs). The only change from the earlier suite is that
the validation loss used for early stopping and best-checkpoint selection ignores pad targets, as training does.
The leak in section 2 is left in place. The probe, offsets, M1 reference and statistic are unchanged.

Validity check V1 (matching). The mean real-token NLL of M3 and M2b differ by at most 0.05, and each is within
0.05 of the M1 baseline (0.601). If V1 fails, gates 1 and 2 are reported as descriptive only and the contrast is
declared confounded.

Primary criteria, evaluated per seed with that seed's own M2b and M3:

* P1 root pump: M3-M2b at L0 below -0.3. Supported if at least 13 of 15 seeds pass.
* P2 top brake: M3-M2b at L3 above +0.3. Supported if at least 12 of 15 seeds pass.
* P3 sign pattern: L0 below 0 and L3 above 0 for M3-M2b in at least 14 of 15 seeds.

Verdict. "Replicated" if V1, P1, P2 and P3 all hold. "Partially replicated" if V1 and P1 hold but P2 does not.
Otherwise "not replicated".

The floor statistic (M2b-M1 at L3) is reported as a distribution (mean, sd, fraction of pairs with |delta| above 0.3)
with no pass or fail, because it measures net bias rather than distance.

Where the thresholds come from. They were calibrated on the first batch, and this batch is the confirmatory data.
With N = 15, if the true per-seed pass probabilities are as estimated there, the criteria are very likely met
(P1 at p = 0.99: 100%. P2 at p = 0.93: 98%). If the true rates are poor, passing by luck is unlikely
(P1 at p = 0.60: 3%. P2 at p = 0.50: 2%. P3 at p = 0.85: 32%).

Reported regardless of outcome: the per-seed table, pooled means and spreads, and offset-clustered bootstrap
intervals. Any deviation from this plan will be listed explicitly.

Limitations stated in advance: one architecture and scale, one instrument (xi friction), M3 run-to-run variation
is included but only through new seeds, and the unfixed record leak. This instrument tests construction order. It
does not test bearer-specific, non-transferable state, which is evidenced elsewhere in the program.

## 4. Results of the corrected-protocol batch

Evaluated 2026-10-17 exactly as written in section 3. All 15 seeds completed and none failed.
Per-seed data: `l5_experiment/l5_results_gpu_fixedval/` (`run.log`, `fixedval_analysis_rows.json`, `varied/`).

Validity check V1 holds. Mean real-token NLL: M2b 0.606, M3 0.594, M1 0.601. The M3-M2b gap is 0.012.
With the corrected selection both arms now pick late epochs (M2b epochs 8 to 9, M3 epochs 18 to 19).

| Criterion | Rule | Result | Outcome |
|---|---|---|---|
| P1 root pump | M3-M2b L0 below -0.3 in at least 13/15 | 15/15 | supported |
| P2 top brake | M3-M2b L3 above +0.3 in at least 12/15 | 15/15 | supported |
| P3 sign pattern | L0 below 0 and L3 above 0 in at least 14/15 | 15/15 | supported |

**Pre-registered verdict: replicated.**

Pooled M3-M2b: L0 mean -0.581 (sd 0.096, range -0.752 to -0.377). L3 mean +0.674 (sd 0.212, range +0.314 to +1.009).
By base seed, both gates pass 5/5 for 1234, 2234 and 3234. The offset-clustered 95% interval includes the threshold
in one seed for L0 (2234 repeat 3) and one seed for L3 (2234 repeat 0, +0.314 with interval +0.15 to +0.46).

Floor statistic (M2b-M1 at L3), descriptive as planned: mean -0.159, sd 0.059. M2b differs from M1 by more than 0.3
on 70% of pairs on average.

Post-hoc additions (not part of the pre-registered criteria):

| Arm vs M1 (trimmed-mean xi delta) | L0 | L3 |
|---|---|---|
| M3 grown-in | -0.357 (sd 0.113) | +0.491 (sd 0.180) |
| M2b retrofit | +0.190 (sd 0.023) | -0.159 (sd 0.059) |

* Retrofit and grown-in move xi in opposite directions from the vanilla baseline at both layers. The M3-M2b
  contrast therefore combines two displacements. Against M1 alone the signs hold in 15/15 seeds at both layers,
  but the magnitude gates would pass less often: L0 below -0.3 in 10/15 and L3 above +0.3 in 13/15.
* The retrofit displacement is very reproducible at L0 (sd 0.023).
* The original gate 3 (|M2b-M1| below 0.15 at L3) would pass only 7/15 under the corrected protocol. A properly
  trained retrofit moves xi further from vanilla than the early-epoch checkpoints did, which supports treating
  that gate as descriptive.

Notes: both arms finish close to their epoch caps (M2b 8 to 9 of 10, M3 18 to 19 of 20), so neither is shown to be fully
converged. The record leak from section 2 was left in place. This instrument tests construction order only. It does
not test bearer-specific, non-transferable state.
