# POWER RUN — GPU Work Order (for Claude Code)

## Context (why)
The xi-friction 2x2 (bearer x stream cross-swap) needs a powered run:
**384 pairs/cell x 4 cells = 1536 pairs.** The pilot (16 pairs, ~78 s/pair on
2 CPU threads) produced a cell-mean "mismatch interaction" that was RETRACTED
after pair-level bootstrap (CI crossed 0; tail-pair artifacts). The surviving
phenomenon is sparse friction events (~12% of self/wrong pairs, gap -0.3...-0.7,
always wrong-colder). The power run decides whether the event-rate difference
and the interaction survive at ~385 pairs/cell (needed for 2 sigma).

**Non-negotiable analysis rule:** never claim from raw cell means. xi-gap
distributions are heavy-tailed bimodal. Use trimmed means, pair-level
bootstrap, rank tests, and event counts. `analyze_power.py` encodes this.

## Step 0 — Locate the original sim code
It lives on this machine (NOT the remote box). Find it:
```bash
grep -rl -E "Tsit5|dim_scale|EulerHeun|thermostat" --include="*.py" \
  ~/ .../harmonic-field-consciousness .../continuant-probe .../constitutive-gpt .../gabriels-horn 2>/dev/null
# also look for the pilot results:
find . -name "*.json" -newermt 2026-09-01 | xargs grep -l -i "xi" 2>/dev/null | head
```
Known facts about it: src/ has dim_scale auto-Q (thermostat Q ~ 0.001*N*kT at
1024-dim) + Tsit5/EulerHeun auto-select. Do NOT change the physics: keep
auto-Q, keep solver auto-selection semantics, keep float64-equivalent accuracy.

## Step 1 — Adapter
Wrap the existing measurement path as:
```python
def measure_pair(spec: dict, device: str) -> dict:
    # spec: {"pair_id","bearer","stream","seed", ...}
    # returns {"pair_id","bearer","stream","seed","xi", ...extras}
```
`stream` must be one of `self` / `wrong`; `bearer` the two bearer models
(the two cells). Preserve every field the pilot recorded.

## Step 2 — GPU conversion (the actual ask)
The per-pair ODE is 1024-dim — tiny. A single pair on GPU will be SLOWER than
CPU (kernel-launch bound). The speedup comes from **batching pairs**:
1. Vectorize the state: `(P, N)` tensors where P = pairs in the batch.
   All pairs in a batch may have different bearers — carry bearer params as
   `(P, ...)` tensors and index per pair.
2. Batched Tsit5/EulerHeun: same tableau, but every stage eval is batched.
   Keep per-pair adaptive dt as a `(P,)` vector (step all, mask finished).
3. float32 on GPU is acceptable ONLY if Step 3 passes; otherwise float64.
4. No CPU syncs inside the integration loop (no .item(), no python-level
   per-step branching on tensor values).
5. Expose `measure_pairs_batch(specs, device) -> list[dict]`.
If the original code is scipy-based, port the integrator to torch — the
tableau port is mechanical; verify against scipy on 2 pairs first.

## Step 3 — Acceptance gate (do NOT skip)
Re-run the original 16 pilot pairs through the GPU path and compare against
the pilot results JSON:
- per-pair |Δxi| < 1e-3 (float32) or < 1e-6 (float64)
- friction-event classification identical (same pairs flagged)
If the gate fails, fix before launching — a subtly wrong GPU port of a
retracted-then-repowered experiment is the worst outcome possible.

## Step 4 — Benchmark
```bash
python power_driver.py --sim <module> --manifest pairs.csv --bench
```
If cuda isn't >2x faster than cpu even batched, just run CPU sharded — it's
~3h and zero port risk. Report the numbers either way.

## Step 5 — Manifest
Generate `pairs.csv` (template: `pair_id,bearer,stream,seed`):
384 seeds x {bearer1,bearer2} x {self,wrong} = 1536 rows. Seeds must be
DISJOINT from the 16 pilot seeds. Use the pilot's seed-generation scheme,
extended.

## Step 6 — Launch
GPU (batched):
```bash
python power_driver.py --sim <module> --manifest pairs.csv --all \
  --nshards 24 --device cuda --workers 1 --batch 64
```
CPU fallback (no port needed):
```bash
python power_driver.py --sim <module> --manifest pairs.csv --all \
  --nshards 48 --device cpu --workers 12   # ~3h, resumable
```
Crash-safe: rerun the same command, completed pairs are skipped.
If Strata is loaded on the GPU (holds ~31.5/32.6 GB), the GPU run is blocked —
check with `nvidia-smi` first; CPU fallback in that case.

## Step 7 — Analyze + report
```bash
python analyze_power.py power_results/ --event-thresh -0.3
```
Report to the human, verbatim fields: n/cell, raw vs trimmed vs median,
bootstrap CI on interaction (excludes 0? Y/N), Mann-Whitney p per bearer,
event rates + Fisher p, observed/SE sigma. State the decision-rule outcome
explicitly. Commit results JSONL + analysis output to the repo as audit trail.

## Expected runtime
- GPU batched (P=64): 1536 pairs likely 10-60x faster than single CPU worker
  → order of 20-90 min. Measure on Step 4 and extrapolate; don't guess.
- CPU 12 workers: ~3h (measured 78 s/pair).
