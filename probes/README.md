# probes/ — Bearer Theory × Motion-LGI crossover probes

Each probe tests a specific Bearer Theory hypothesis using the motion-lgi
dynamical machinery on REAL checkpoints from `harmonic-field-consciousness/
NanoGPT/checkpoints/` (HarmonicGPTV3 350M construction-order chain:
stage1_tinystories → stage2_slimorca → stage3_wikipedia → stage4_knowledge).

All probes are CPU-only (Strata-safe): `JAX_PLATFORMS=cpu .venv/Scripts/python.exe probes/<probe>.py`

## Probe index

| Probe | Bearer hypothesis tested | Status | Key result |
|---|---|---|---|
| `nanogpt_xi_probe.py` | "The bearer is not the thing changed" (Wall, L4/L3): a governance layer that never touches weights changes the outcome. Also: ξ is a history-bearing observable. | done (L4, L12, L20) | Presence-tax endpoint displacement 10–100 units with identical weights. ξ rigid (−0.65±0.004) for stage1, seed-heterogeneous for stage4. Zero fixed points: trained blocks never stop the flow. |
| `self_wrong_basin_probe.py` | Self-vs-wrong gap (0.509) as basin separation: does single-block flow separate same-source from spliced continuations? | done (2×2 bearer×stream, 256 pairs) + significance audit | Speed ratio NULL (0.98–0.99, flat all layers, all 4 cells). Separation bimodal, bearer/stream blind. Real phenomenon: **sparse friction events** — ~12% of pairs show large negative ξ gap (wrong-colder, −0.3…−0.7), ~85% exactly null — at a bearer/stream-INDEPENDENT rate. The earlier "mismatch interaction / familiarity detector" claim was RETRACTED: bootstrap CI crosses 0, trimmed means 0.000 in all cells, event counts identical (see `results/SELF_WRONG_REPORT.md` audit + `analyze_cross2x2_bootstrap.py`). |
| `depth_sweep.py` | Construction history is invisible to state-matched analysis, visible to dynamical analysis (core BT claim). | done (all 24 layers) | Weight rel-dist flat 0.050–0.059; function rel-dist varies 0.27–0.86, peaking at L10–L13 — exactly where flow speed is minimal. History concentrates in the slow middle layers. |

## Shared method

- Velocity field: `v(h) = Block(h) − h` at native 1024-dim, T=1 token flow
  (no random projection — unlike the old Stage-6 demo path).
- Inputs: real token embeddings (wte rows), not random normals.
- Thermostat: Nosé–Hoover, Q = 0.001·N·kT (see `compute_thermal_mass`
  dim_scale note in `src/ode/thermostat.py`).
- Presence-tax control: pure ODE (σ=0), thermostat ON vs OFF, same path.

## Open hypotheses queued for probes

1. **Self-vs-wrong gap as basin separation** (constitutive-gpt, gap 0.509):
   live-token + frozen-context attention; expect basin separation distance
   or trajectory-curvature difference between self vs wrong continuations.
2. **Slow manifolds / limit cycles** (Claude's re-specification): `slow_frac`
   proxy found ZERO slow regions near the embedding cloud at any layer —
   the U-shaped |v| depth profile IS the slow structure (middle layers slow
   in absolute terms, but never locally flat relative to their own scale).
   Limit-cycle search still open.
3. **Occupancy DEPTH profile** (C-series floor mechanism): the U-shaped |v|
   profile (hot ends ~200, cold middle ~55–80) is the dynamical analogue of
   the bearer DEPTH profile; connect to C2b layer-0-chance finding.
4. **QRNG vs PRNG at transformer scale** (Entropic Bridge): rerun Stage-4
   comparison with block velocity fields (KE ~10^4, not 10^-3).

Results live in `probes/results/`; narrative in `probes/results/CROSSOVER_REPORT.md`.
