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
2. **Curriculum breadth washes out source texture.** The narrow-upbringing
   model (stage1, TinyStories only) keeps a 3–7× larger xi self/wrong gap
   than the four-regime model (stage4). Consistent with the depth sweep:
   stage4's 69% function-space rewrite at L10–L13 coincides with loss of
   block-level source sensitivity. Instruction-style curricula SMOOTH the
   source texture of the flow. (Speculative but data-aligned.)
3. **Caveat:** models ran on their own streams (wikipedia vs tinystories),
   so the xi-gap difference is confounded with stream identity. The clean
   follow-up is the 2×2 cross: each model on each stream. If the gap
   tracks the BEARER (stage1 big on both streams), it is a bearer property;
   if it tracks the STREAM, it is not.

## Probe #1b backlog
- Same-source control pairs (self_i vs self_k) to attribute separation.
- 2×2 cross-swap (model × stream) to de-confound bearer vs stream.
- Full-stack velocity field (all 24 blocks composed) — where the 0.509
  gap actually lives.
