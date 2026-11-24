# PRE-REGISTRATION — L5-DEV: Identity Locus of a Developed vs. Bolted-on Bearer

**Date written:** 2026-11-24 (before any cohort GPU run; three seeds — 2234, 3234 and prior CPU 1234 — were trained earlier under the L5 protocol and are reused as-is; their checkpoints predate this document and will not be regenerated.)
**Program:** Bearer theory / harmonic-field-consciousness, instrumented via motion-lgi L5 suite + squid bearer-primitives (commits eba7a5e/f3d089e/2b9b35c/1affb19).
**Question:** Is knowledge carried by the bearer *state* (experience-written sediment record) in a way that depends on construction order — i.e., does the *identity locus* of the capability move depending on how it was developed?

## Model & data (fixed)
- L5Transformer: SpectralTransformer base (vocab 97, n_embd 256, n_head 4, n_layer 4, block_size 256, dropout 0.1) + SedimentChannel (rank 64, 512 slots, ReZero gate) injected after last block. ~1.6M params.
- Data: TinyStories char-level pipeline, max_stories 10000, poison_fraction 0.0, val NLL on max_val_samples=1000, same `language_dataset` loader as L5 (loader seed-independent for eval order).
- Arms (per seed): M1 vanilla (no channel), M2b retrofit (baseline weights + channel, fine-tuned, 10 ep), M3 grown-in (fresh init + channel from step 0, 20 ep). Code: `run_l5_construction_order.py` unmodified.

## Surgery battery (new; per seed, applied to M3 and M2b best checkpoints)
Content-only transplant: keys/vals buffers swapped; read-side machinery (W_q/W_k/W_v/W_o/gate) stays host-native.
1. **present** — val NLL with checkpoint's sediment table as saved.
2. **erased** — table zeroed, machinery intact (`SedimentChannel.erase`).
3. **sham** — erase then restore from clone. (Negative control.)
4. **random** — keys/vals replaced by N(0, std(keys)) noise of same shape. (Content-specificity null.)
5. **xplant A→B / B→A** — M3 table into M2b model, M2b table into M3 model.

Derived per-seed metrics:
- Δ_tax = NLL(erased) − NLL(present)  (record load-bearingness)
- Δ_rescue(xplant) = NLL(erased) − NLL(xplant)  (foreign-record rescue)
- R = Δ_rescue / Δ_tax  (rescue fraction, clipped to [−1, 2])
- Asym = R(M3→M2b) − R(M2b→M3)

## Predictions (pre-registered)
- **H1 (grown-in carries more):** Δ_tax(M3) > Δ_tax(M2b) for ≥ 11/12 seeds; bootstrap 95% CI (5000 draws, rng seed 1) of the mean difference excludes 0.
- **H2 (anti-mirror transplant):** Asym ≠ 0 (two-sided bootstrap CI excludes 0, ≥ 10/12 seeds same sign). Direction is EXPLORATORY: L5 friction results (retrofit ≈ 1/7 magnitude, inverted) motivate asymmetry but no direction is claimed here.
- **H3 (sham exactness):** |Δ_sham| < 1e-5 NLL for all seeds/arms. (Instrument integrity.)
- **H4 (specificity):** Δ_rescue(random) ≈ 0 ± Δ_tax/4 (random records rescue nothing).
- **H5 (Wall extension):** for the M1 vanilla arm (no channel), the battery is identity by construction; included as audit arm — any nonzero delta signals a bug, not a finding.

## AMENDMENT v2 (2026-11-24, after instrument smoke, before cohort run)
A battery smoke test was run on the ONE pre-existing checkpoint pair (seed_2234) to validate the instrument. Observed: sham exact (0.000000); M3 |Δ_tax| = 0.502 but NEGATIVE (erasure improves M3 val NLL); M2b Δ_tax = 0.0000 exactly (retrofit channel gate ≈ 0 — the bolted-on record is causally inert for its own host); transplanting M2b's table into the M3 host HURT (Δ_rescue = −0.136); transplanting M3's table into the M2b host changed nothing (host gate decides).
Given these, the confirmatory hypotheses are restated BEFORE any new run and apply to the 11 seeds not yet smoked (seed_2234 kept as disclosed pilot):
- **H1′ (differential dependence):** |Δ_tax(M3)| > |Δ_tax(M2b)| for ≥ 10/11 fresh seeds; CI of mean |difference| excludes 0. The raw sign of Δ_tax(M3) is reported as a directional result (smoke suggests the grown-in record is load-bearing as NOISE the model learned around — a bearer-state tax, not a capability store).
- **H2′ (machinery-gated transplant):** transplant effect is nonzero iff the HOST's read machinery is live: |Δ_rescue_xplant| > tax/4 for arms with |gate| > 0.05 and ≈ 0 for arms with |gate| < 0.01, ≥ 9/11.
- H3, H4 unchanged. R = Δ_rescue/Δ_tax is reported only when |Δ_tax| > 1e-4; otherwise R is undefined by rule and raw deltas are used.
This amendment is itself the protocol working: the smoke changed the framing (capability locus in weights for both arms; record = bearer-state tax in the grown-in arm) BEFORE confirmatory data.

BASELINE SUBSTITUTION (disclosed 2026-11-24, before any confirmatory seed): the original Feb-2026 shared phase1_baseline checkpoint (language_experiments/20260207_103425/phase1_baseline/best_model.pt) was found deleted; only its JSONs survive. The cohort uses the Nov-2026 C-series retrain phase1 baseline (E:\bearer_backups\cseries_retrain_2026-11\phase1_baseline\best_model.pt), verified config-identical to the original spec (vocab 97, n_embd 256, n_head 4, n_layer 4, block 256, dropout 0.1, max_forbidden_rank 16). Same shared base for all seeds, as in the original design. A first chain attempt failed at this missing-file step (all seeds rc=1, zero results posted); the table posted from that attempt is void and not evidence of anything.

## Seeds
12 total: 2234, 3234 (existing GPU ckpts), 1234 (re-run fresh on GPU for uniformity), and 9 new: 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313. (Same seed set style as C-series n=12.)

## Stopping / analysis rules
- No post-hoc arm addition. If H1 fails at ≥ 4 seeds the identity-locus framing is reported as null, not re-parameterized.
- Multiple comparisons: H1–H4 are four pre-specified tests, no correction; exploratory direction reported separately.
- Determinism: same-seed reruns are bit-identical on this codebase; any repeat uses a new seed.
- Report: battery.json per seed + suite summary + PASS/FAIL table (criteria_check style), plus gate/n_written/attn_entropy stats per arm as bearer-state covariates.

## Limits stated in advance
Small synthetic model; single substrate family; "identity locus" is defined operationally as the state layer whose erasure/rescue profile tracks construction order. Nothing here bears on phenomenal claims. Construction-order effects are transferable; bearer-specific non-transferable state is NOT claimed.
