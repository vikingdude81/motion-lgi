# Motion-Based Lattice Grid Inference (Motion-LGI)

**Inference as Motion, Not Lookup**

This project implements a motion-based inference framework that replaces static point-based
AI logic with continuous dynamical systems. Instead of discrete layer-by-layer forward passes,
inference evolves as a trajectory through a learned velocity field governed by Stochastic
Differential Equations (SDEs).

## Core Concepts

### Neural ODE: Depth as Time
Instead of fixed layers, the hidden state `h` evolves continuously:
```
dh/dt = f(h, θ)
```
where `f` is a neural network (or a frozen transformer) defining the "velocity" of thought.

### Nosé-Hoover Thermostat: Adaptive Damping
Prevents oscillation between competing attractors via co-evolving friction:
```
dh/dt = f(h,θ) - ξ·h
dξ/dt = (1/Q)(|ḣ|² - kT_target)
```

### SDE with QRNG: Stochastic Grain
Transforms deterministic flow into a Langevin process:
```
dh = f(h,θ)dt - ξ·h·dt + σ(T_zone)·dW
```
where `dW` is noise from QRNG (or PRNG for testing).

### Thermal Gradient: Non-Uniform Noise
Three concentric thermal zones across the cluster:
- **Core** (5090/Threadripper): Hot — exploration, binding, phase transitions
- **Mid** (3060/4070): Warm — adaptive refinement via Nosé-Hoover
- **Edge** (A2000/output): Cold — convergence, final output

### ZMQ Entropy Backbone: Distributed Noise
Hub broadcasts pre-shaped entropy packets via ZMQ PUB/SUB.
Nodes apply local thermostat modulation on top of zone-level noise.

### Transformer Velocity Field: Real Models as ODE Dynamics
Any HuggingFace transformer block becomes the velocity field `f(h,θ)`.
The block's residual stream IS the velocity — no retraining needed.
Uses `jax.pure_callback` to bridge JAX's SDE solver with PyTorch models at runtime.

## Architecture

```
motion-lgi/
├── src/
│   ├── ode/
│   │   ├── neural_ode.py        # Core Neural ODE solver with diffrax
│   │   ├── thermostat.py        # Nosé-Hoover adaptive damping
│   │   └── sde_solver.py        # Full SDE integration (ODE + thermostat + noise)
│   ├── entropy/
│   │   ├── qrng_source.py       # Entropy sources (QRNG JSON / PRNG)
│   │   ├── thermal_gradient.py  # Boltzmann thermal envelope
│   │   └── zmq_backbone.py      # ZMQ PUB/SUB entropy distribution
│   ├── lattice/
│   │   ├── node.py              # Individual LGI inference node
│   │   └── cluster.py           # Multi-node cluster orchestration
│   ├── model/
│   │   ├── velocity_field.py    # MLP / ResNet / Transformer velocity fields
│   │   └── attractor.py         # Attractor basin analysis
│   └── diagnostics/
│       ├── trajectory.py        # Trajectory logging & visualization
│       └── energy.py            # Kinetic/potential energy monitoring
├── tests/
│   └── test_core.py             # 20 unit tests (velocity, ODE, thermostat, SDE, entropy, attractor)
├── configs/
│   ├── single_node.yaml         # Local development config
│   └── cluster.yaml             # Multi-node cluster config
├── notebooks/
│   └── 01_toy_spiral.py         # Toy classification problem
├── run.py                       # All research stages (1-7)
├── requirements.txt
└── pyproject.toml
```

## Quick Start

### Install
```bash
pip install -e ".[dev]"
```

### Run All Stages
```bash
python run.py --stage all
```

### Run Individual Stages
```bash
python run.py --stage 1    # Deterministic ODE on spirals
python run.py --stage 2    # ODE + Nosé-Hoover thermostat
python run.py --stage 3    # Full SDE with thermal zone noise
python run.py --stage 4    # QRNG vs PRNG Entropic Bridge test
python run.py --stage 5    # ZMQ entropy backbone (local cluster sim)
python run.py --stage 6    # Transformer model as velocity field (GPT-2)
python run.py --stage 7    # Multi-node cluster with trajectory handoff
```

### Use a Different Model
```bash
python run.py --stage 6 --model gpt2-medium
python run.py --stage 6 --model meta-llama/Llama-2-7b-hf
```

### Tests
```bash
python -m pytest tests/ -v   # 20 tests
```

## Research Stages — Verified Results

### Stage 1: Deterministic Neural ODE ✓
Trains a ResNet velocity field on 2D spiral classification via diffrax.
Verifies continuous-depth inference converges (loss < 0.01 typical).

### Stage 2: Nosé-Hoover Thermostat ✓
Adds co-evolving friction variable ξ. Confirmed self-regulation:
- ξ responds to kinetic energy (brakes when KE > kT, accelerates when KE < kT)
- Distinct behavior across CORE/MID/EDGE zones

### Stage 3: Full SDE with Noise ✓
EulerHeun solver for strong-order-1 convergence. Noise via `lineax.DiagonalLinearOperator`.
Thermal zones produce differentiated output distributions.

### Stage 4: QRNG Entropic Bridge ✓
50-trial Mann-Whitney U test comparing PRNG vs QRNG noise sources.
Data: 386K quantum hardware samples from helios-trajectory-analysis (QHW JSON streams).
Result: p = 0.986 (no significant difference) — expected baseline for toy geometry.

### Stage 5: ZMQ Entropy Backbone ✓
Local cluster simulation: hub + 3 zone subscribers (CORE/MID/EDGE).
924 QRNG packets delivered, zone-differentiated entropy confirmed, ξ feedback loop operational.

### Stage 6: Transformer ↔ SDE Integration ✓
GPT-2 (124M) layer 6/12 as frozen velocity field via `TransformerVelocityField`:
- State dim 64 ↔ model dim 768 with learned projection layers
- `jax.pure_callback` bridges JAX tracing to PyTorch runtime
- 5 trials: |output| ≈ 1.2, KE ≈ 4.2–5.5, thermostat ξ ≈ 0.65–0.83
- PRNG vs QRNG: mean 1.43 ± 0.06 vs 1.44 ± 0.07
- Text→Embed→SDE→Latent round-trip functional

### Stage 7: Multi-Node Cluster
Local cluster integration test. Trajectory handoff CORE → MID → EDGE
with real ZMQ backbone and transformer velocity field.

## Hardware Mapping

| Node | Role | Thermal Zone | QRNG σ |
|------|------|-------------|--------|
| Threadripper + 5090 | Core reasoning / Entropy hub | CORE (hot) | 1.0 |
| Xeon + 3060 | Light inference | MID (warm) | 0.3 |
| Ryzen + 4070 | Intermediate refinement | MID (warm) | 0.3 |
| Ryzen + A2000 | Output / routing | EDGE (cold) | 0.05 |

## Key Dependencies

- **JAX** + **diffrax** + **equinox** + **lineax**: Differentiable SDE solver stack
- **PyTorch** + **transformers**: HuggingFace model loading for Stage 6+
- **pyzmq**: ZMQ PUB/SUB for distributed entropy backbone
- **numpy**, **scipy**: Numerical utilities and statistical tests
