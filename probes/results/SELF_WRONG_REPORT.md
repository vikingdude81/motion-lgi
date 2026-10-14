# Probe #1 — Self-vs-Wrong Basin Separation: Results

**Date:** 2026-10-14 · CPU-only · `probes/self_wrong_basin_probe.py`
**Data:** `probes/results/self_wrong_basin.json` · Figure: `self_wrong_basin.png`

## Protocol
Wrong-bearer splice faithful to constitutive-gpt: 32-token context from a
real tokenized stream; SELF = same-source continuation, WRONG = tokens
spliced 5,000 positions away (different document). Frozen-context
attention: live token flows through ONE block attending to causal-identical
context K/V (asserted bit-identical between conditions). 8 pairs × 4
continuation positions × 2 models:
- stage4_knowledge on wikipedia.tokens.bin (its final diet)
- stage1_tinystories on tinystories.tokens.bin (its native diet)

## Results

### 1. Surprise ratio — CLEAN NULL
mean |v_wrong| / |v_self| = 0.994 (stage4), 0.989 (stage1). Flat across
all 24 layers (range 0.974–1.011). **Block-level flow speed does not
register source surprise.** The NLL-gap analogue does not exist at single-
block scale.

### 2. Separation — BIMODAL, but no source attribution yet
d(T)/d(0) under paired pure-ODE flow: mean ~0.64 but median ~1.0;
19/32 pairs DIVERGE (sep>1, pushed apart by the field) while 13/32
contract strongly (same basin). The field is a mix of contracting and
diverging regions — consistent with the no-fixed-points finding
(flow structure, not rest structure).
**Missing control:** we never measured self-vs-self or wrong-vs-wrong
separation. Without it, divergence cannot be attributed to SOURCE
difference — it may just be generic state-space mixing. Probe #1b fix:
add same-source control pairs.

### 3. xi gap — the suggestive signal
xi_final(wrong) − xi_final(self), per layer (mean over 32 pairs):

| Layer | stage4 | stage1 |
|---|---|---|
| L4  | −0.004 | **−0.042** |
| L10 | −0.004 | **−0.029** |
| L12 | −0.013 | **−0.027** |
| L20 | −0.008 | −0.009 |

- All 8 gaps negative: wrong continuations run COLDER in every layer of
  every model (directional consistency).
- stage1's gap is 3–7× larger than stage4's at L4/L10/L12.
- Per-pair std (0.13–0.29) >> per-layer SE: NOT individually significant.
  The claim is the pattern (sign + magnitude ordering), not any single cell.

## Interpretation
1. **The 0.509 self-vs-wrong gap is NOT local to single blocks.** Speed
   null + no source-attributed basin separation = bearer-specificity is
   emergent in the 24-layer composition / output head, not stored in any
   one block's flow.
2. **Curriculum breadth washes out source texture.** [SUPERSEDED — see
   significance audit below: the stage1-vs-stage4 gap ratio that motivated
   this claim is a tail-pair artifact, not significant.] The narrow-upbringing
   model (stage1, TinyStories only) keeps a 3–7× larger xi self/wrong gap
   than the four-regime model (stage4). Consistent with the depth sweep:
   stage4's 69% function-space rewrite at L10–L13 coincides with loss of
   block-level source sensitivity. Instruction-style curricula SMOOTH the
   source texture of the flow. (Speculative but data-aligned.)
## 2x2 Cross-Swap (bearer-vs-stream de-confound)

`probes/self_wrong_basin_probe.py --cross` → `self_wrong_cross.json`,
analysis `probes/analyze_cross2x2.py`, figure `cross2x2.png`.
Pooled xi gap (wrong − self) over 4 layers × 8 pairs × 4 positions = 128 pairs/cell:

| cell | pooled xi gap | std | neg-frac |
|---|---|---|---|
| stage1 × tinystories (native)  | −0.0265 | 0.160 | 0.28 |
| stage4 × wikipedia  (native)   | **−0.0073** | 0.231 | 0.34 |
| stage4 × tinystories (foreign) | −0.0334 | 0.201 | 0.33 |
| stage1 × wikipedia  (foreign)  | −0.0368 | 0.161 | 0.43 |

**Neither main effect tells the story:**
- bearer effect: stage1 −0.0317 vs stage4 −0.0203 (Δ −0.011)
- stream effect: tinystories −0.0300 vs wikipedia −0.0220 (Δ −0.008)
- **interaction: exactly ±0.0091, perfectly symmetric on the diagonal.**
  Native pairings shrink the gap; foreign pairings amplify it.
  Foreign streams amplify the gap **2.08×** (−0.0351 vs −0.0169).

Paired within-stream bearer contrasts (same seed/pairs, only bearer differs):
- on tinystories: stage1−stage4 = +0.007 ± 0.010 (n=128) → nothing
- on wikipedia:   stage1−stage4 = −0.030 ± 0.016 (n=128) → ~1.8 SE, suggestive

Surprise ratio and separation are **bearer/stream blind**: ratio 0.979–0.994
and sep 0.63–0.69 in all four cells. Only the thermostat xi carries signal.

### Significance audit — RETRACTION of the mismatch-interaction claim
`probes/analyze_cross2x2_bootstrap.py` (pair-level bootstrap, 20k resamples,
plus rank tests and event counts) kills the interaction claim:

- Interaction (foreign − native): observed −0.018, **95% CI [−0.081, +0.043]**,
  bootstrap p = 0.72; cell-label permutation p = 0.33. Indistinguishable from 0.
- stage4 foreign-vs-native ("4.6×") contrast: −0.026, CI [−0.128, +0.076]. Nothing.
- Mann–Whitney (tail-resistant): p = 0.58 / 0.16 / 0.32. Nothing.
- **20% trimmed means and medians are 0.000 in ALL FOUR CELLS.** The raw cell
  means are produced by 2–3 extreme pairs each (top-3 pairs contribute
  102–571% of each cell's gap sum; the remaining ~29 pairs are slightly POSITIVE).
- The "16/16 layer×cell means negative" sign argument is invalid: the 4 layers
  within a cell share the same 32 pairs (correlated), so the effective sign
  test is 4/4 cells → p = 0.06, and even those means are tail artifacts.
- Friction-EVENT counts (gap < −0.1): 4, 4, 5, 2 per 32 — statistically
  identical across cells (Fisher p = 0.71). Event RATE is bearer/stream blind.

**What survives:**
1. **Sparse friction events are real.** ~10–15% of self/wrong pairs produce
   large negative xi gaps (−0.3 to −0.7); ~85% are exactly null (|gap| < 0.005,
   IQR ±0.003). Bimodal structure, direction always wrong-colder. This is the
   reproducible phenomenon, not the cell means.
2. Surprise ratio and separation remain bearer/stream blind (all cells).
3. The thermostat's xi is still the only DOF that registers anything at all —
   but at n=32/cell it registers a bearer-INDEPENDENT ~12% event rate.

**What is dead:** "familiarity detector", "2.08× foreign amplification",
"native-flat / foreign-amplified diagonal", and the curriculum-washout
reading built on the same fragile means. Power analysis: pooled sd 0.18,
interaction 0.018 → **~385 pairs/cell needed for 2-sigma** (~12× current n;
~30+ CPU-hours per cell at current probe cost, or cluster-parallel).

## Probe #1b backlog
- Same-source control pairs (self_i vs self_k) to attribute separation.
- Full-stack velocity field (all 24 blocks composed) — where the 0.509
  gap actually lives.
- Mismatch-direction asymmetry: stage4's native-flatness is the strongest
  single cell; test a third bearer (stage2_slimorca) to see if the
  native-stream dip is a general curriculum-depth effect.
