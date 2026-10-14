# NanoGPT-as-Velocity-Field Crossover Probe — Results

**Date:** 2026-10-14 · **Host:** CPU-only (Strata untouched) · **Code:** `probe/nanogpt_xi_probe.py`

## Setup

- Velocity field = single transformer block residual, `v(h) = Block(h) − h`, at **native 1024-dim** (no random projection — fixes the Stage-6 demo hack).
- Source: `harmonic-field-consciousness/NanoGPT/checkpoints/` — `HarmonicGPTV3` 350M (24 blocks, n_embd=1024, MoE n_experts=1).
- **Construction-order chain:** `stage1_tinystories` (pretrain) → `stage2_slimorca` → `stage3_wikipedia` → `stage4_knowledge` (instruct). Same architecture, different training history.
- Blocks probed: L4 (early), L12 (middle), L20 (late).
- h0 = real token embeddings (wte rows). kT_target calibrated per model per layer to its own natural KE scale.
- Thermostat: Nosé–Hoover, Q = 0.001·N·kT (τ≈0.03; the auto Q=N·kT is too inertial at this scale — ξ never moved in the first run), ξ clamped [−2, 5].
- Presence-tax control: pure ODE (σ=0), thermostat ON vs OFF, identical path otherwise → displacement is attributable purely to ξ.

## Results

### 1. Natural KE scale (energy landscape vs depth)

| Layer | stage1 KE | stage4 KE |
|---|---|---|
| L4  | 35,246 | 14,164 |
| L12 | 3,861  | 3,620  |
| L20 | 29,299 | 22,826 |

U-shaped depth profile (hot ends, cold middle). Instruct-tuning **cooled L4 by 60%** but L20 only ~22%.

### 2. ξ signature (thermostat response, SDE σ=0.1 CORE)

| Layer | stage1 ξ_final | stage4 ξ_final |
|---|---|---|
| L4  | −0.662 ±0.001 | −0.56, −0.36, −0.28 (seed-spread 0.28) |
| L12 | −0.68 ±0.03   | −0.52 ±0.02 |
| L20 | −0.64 ±0.004  | −0.50 ±0.006 |

- All ξ **negative** (anti-damping): along the flow, KE falls below the calibrated target — the block *contracts* the flow field; the thermostat injects energy to keep it alive. Opposite sign to the GPT-2 Stage-6 result (ξ>0 braking) — different regime because kT here is calibrated to the *initial* KE while the flow decays.
- **stage1 ξ is rigid**: depth-invariant, seed-invariant (±0.004).
- **stage4 ξ is heterogeneous**: seed-dependent at L4 (spread 0.28). The instructed model has a more varied local basin landscape in early layers.
- ξ is a **history-bearing observable**: same layer, same weights-distance, different thermostat signature.

### 3. Presence-tax displacement (ODE, thermostat ON vs OFF)

| Layer | stage1 | stage4 |
|---|---|---|
| L4  | ~100 | ~91 |
| L12 | ~10  | ~13 |
| L20 | ~31  | ~40 |

The tax (ξ coupling, weights untouched) moves endpoints by 10–100 units — comparable to the flow's own displacement. Bearer analogue: the **bearer (thermostat) is not the thing changed (weights)**, yet it changes the outcome. Wall-consistent.

### 4. Construction-order signature (stage1 vs stage4, same layer)

| Layer | weight rel. distance | function rel. distance |
|---|---|---|
| L4  | 0.059 | 0.45 |
| L12 | 0.059 | 0.69 |
| L20 | 0.058 | 0.33 |

**The headline result:** weight-space distance is uniform (~5.8%) across all layers — a state-matched view says "barely changed." Function-space distance varies 2× across depth and peaks at 69% in the middle layer. **Construction history is written in function space, invisible to weight norms.** This is the history-bearing vs state-matched claim, quantified.

### 5. Fixed points — honest null

Zero fixed points of `v(h)=0` found by Adam (8 seeds × 400 steps, tol 0.5) in any block. A trained mid-layer block **never stops the flow** — it is pure transport. Attractor structure for trained LMs must be defined on flow observables (endpoint basins after fixed-time integration, direction fields), not point fixed points. `attractor.py`'s fixed-point machinery works for *learned toy* fields but needs re-specification for trained blocks.

## Bearer-theory mapping

- ξ = presence tax in dynamical form: modulates energy flow without touching weights; endpoint displacement 10–100 with identical weights.
- ξ clamp [−2, 5] = Wall/limiter; not saturated here (max |ξ| ≈ 0.7).
- Depth profile (hot ends / cold middle) = occupancy DEPTH profile analogue.
- Construction-order function distance = L5 memory construction-order, measured on real checkpoints instead of simulated ones.

## Caveats

- T=1 token flow: attention degenerates to the value path (softmax over one position). MLP dominates; attention dynamics not yet probed. Next step: live-token + frozen-context attention.
- 3 seeds per cell; stage4-L4 seed spread needs more samples.
- kT calibrated to initial KE; the anti-damping reading depends on that convention (relative comparisons across models are unaffected).

## Raw data

`probe/results/nanogpt_xi_probe_layer{4,12,20}.json`

---

## UPDATE — full 24-layer depth sweep (`probes/depth_sweep.py`)

The 3-point sample was real. Full profile across all 24 blocks:

- **Weight rel-dist: flat 0.050–0.059** across every layer. State-matched
  analysis sees one uniform, small change. Nothing to distinguish depth.
- **Function rel-dist: 0.27 → 0.86**, a 3× spread with a clear peak at
  **L10–L13** (0.86, 0.71, 0.69, 0.61). Cosine agreement drops to 0.74
  there — the velocity field *direction* is rewritten, not just magnitude.
- **Flow speed |v| is U-shaped**: ~200 at L0 and L23, minimum ~55–80 at
  L10–L13. **The layers where construction history rewrote the dynamics
  most are exactly the layers where the flow is slowest.** Slow middle
  layers = fine-grained computation = where training history accumulates.
  Fast end layers are mostly transport.
- **slow_frac = 0 at every layer**: no sample ever has |v| < 0.25× its own
  layer mean. Near the embedding cloud the flow is never locally flat
  relative to its own scale — Claude's slow-manifold re-specification gets
  a nuanced answer: the slow structure exists as the U-shaped depth
  profile, not as local rest regions in state space.

Figure: `probes/results/depth_sweep.png` (top: weight vs function distance;
bottom: |v| depth profile). Data: `probes/results/depth_sweep.json`.

Engineering fixes propagated to src (per Claude): `compute_thermal_mass`
now applies `dim_scale` (0.001 for dims >256, 1.0 below); `sde_solver`
auto-selects Tsit5 when σ=0, EulerHeun otherwise. 20/20 tests pass.

