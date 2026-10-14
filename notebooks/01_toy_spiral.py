# %% [markdown]
# # Motion-LGI: Toy Spiral Problem
# 
# Walk through all research stages on a simple 2D classification task.
# 
# ## Stages
# 1. **Deterministic ODE** — Train Neural ODE on two spirals
# 2. **Add Thermostat** — Verify Nosé-Hoover self-regulation
# 3. **Add SDE Noise** — PRNG noise, verify attractor escape
# 4. **Swap to QRNG** — Entropic Bridge hypothesis test
# 
# Run cells sequentially. Each stage builds on the previous.

# %% [markdown]
# ## Setup

# %%
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

# Check GPU
print(f"JAX devices: {jax.devices()}")
print(f"Default backend: {jax.default_backend()}")

key = jax.random.PRNGKey(42)

# %% [markdown]
# ## Stage 1: Neural ODE on Two Spirals

# %%
from src.ode.neural_ode import (
    NeuralODEClassifier, make_spiral_dataset, train_neural_ode
)

# Generate dataset
k1, key = jax.random.split(key)
X, y = make_spiral_dataset(500, noise=0.3, key=k1)

# Visualize
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(X[y==0, 0], X[y==0, 1], c='blue', alpha=0.5, s=10, label='Class 0')
ax.scatter(X[y==1, 0], X[y==1, 1], c='red', alpha=0.5, s=10, label='Class 1')
ax.set_title("Two Interleaved Spirals")
ax.legend()
ax.set_aspect('equal')
plt.show()

# %%
# Train the Neural ODE classifier
model, X, y, losses = train_neural_ode(num_epochs=200, seed=42)

# %%
# Plot training loss
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(losses)
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("Stage 1: Neural ODE Training Loss")
ax.set_yscale('log')
plt.show()

# %%
# Visualize learned trajectories
fig, ax = plt.subplots(figsize=(10, 10))

# Plot data points
ax.scatter(X[y==0, 0], X[y==0, 1], c='blue', alpha=0.2, s=5)
ax.scatter(X[y==1, 0], X[y==1, 1], c='red', alpha=0.2, s=5)

# Plot trajectories for sample points
sample_indices = list(range(0, 1000, 50))
for idx in sample_indices:
    logits, traj = model(X[idx], return_trajectory=True)
    if traj is not None:
        # Project trajectory back to 2D for visualization
        # (trajectories are in state_dim space, we need to visualize)
        # For now, plot first 2 dims of the state
        points = np.array(traj[:, :2])
        color = 'blue' if y[idx] == 0 else 'red'
        ax.plot(points[:, 0], points[:, 1], color=color, alpha=0.3, linewidth=0.5)

ax.set_title("Stage 1: Inference Trajectories Through State Space")
ax.set_aspect('equal')
plt.show()

# %% [markdown]
# ## Stage 2: Add Nosé-Hoover Thermostat
# 
# Verify that ξ self-regulates:
# - Rises when trajectory oscillates (high KE)
# - Falls when trajectory settles (low KE)
# - KE converges toward kT_target

# %%
from src.ode.sde_solver import MotionInference, SDEConfig

# Create motion system (SDE with thermostat, low noise for Stage 2)
k1, key = jax.random.split(key)
config = SDEConfig(
    state_dim=16,
    hidden_dim=64,
    noise_sigma=0.01,  # Very low noise — focus on thermostat behavior
    thermal_zone="MID",
    kT_target=0.1,
    rayleigh_coeff=0.01,
)
system = MotionInference(config, key=k1)

# Run inference with diagnostics
thermostat_results = []
for i in range(20):
    k_infer, key = jax.random.split(key)
    output, diag = system(X[i * 50], key=k_infer, return_diagnostics=True)
    thermostat_results.append(diag)
    if i < 5:
        print(f"Sample {i*50}: final_ξ={diag['final_xi']:.4f}, "
              f"final_KE={diag['final_ke']:.4f}")

# %%
# Plot thermostat dynamics
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

for i, diag in enumerate(thermostat_results[:10]):
    t = np.linspace(0, 1, len(diag['xi_trajectory']))
    ax1.plot(t, diag['xi_trajectory'], alpha=0.5, linewidth=0.8)
    ax2.plot(t, diag['kinetic_energy'], alpha=0.5, linewidth=0.8)

ax1.set_ylabel("ξ (friction coefficient)")
ax1.set_title("Stage 2: Nosé-Hoover Thermostat Self-Regulation")
ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)

ax2.set_ylabel("Kinetic Energy |ḣ|²")
ax2.set_xlabel("Inference Time t")
ax2.axhline(y=config.kT_target, color='r', linestyle='--',
            alpha=0.5, label=f'kT_target = {config.kT_target}')
ax2.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Stage 3: Add SDE Noise (PRNG)
# 
# Increase noise and verify:
# - Noise helps escape shallow attractors
# - Deep attractors remain stable
# - Different thermal zones produce different behavior

# %%
# Compare thermal zones
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, zone in zip(axes, ["CORE", "MID", "EDGE"]):
    k1, key = jax.random.split(key)
    zone_config = SDEConfig(
        state_dim=16, hidden_dim=64,
        noise_sigma=0.3,  # Higher noise to see zone differences
        thermal_zone=zone,
        kT_target=0.1,
    )
    zone_system = MotionInference(zone_config, key=k1)

    ke_traces = []
    for i in range(10):
        k_infer, key = jax.random.split(key)
        _, diag = zone_system(X[i * 100], key=k_infer, return_diagnostics=True)
        ke_traces.append(np.array(diag['kinetic_energy']))

    for trace in ke_traces:
        t = np.linspace(0, 1, len(trace))
        ax.plot(t, trace, alpha=0.4, linewidth=0.8)

    ax.set_title(f"{zone} Zone")
    ax.set_xlabel("Time")
    ax.set_ylabel("Kinetic Energy")
    ax.axhline(y=0.1, color='r', linestyle='--', alpha=0.3)

plt.suptitle("Stage 3: Thermal Zone Kinetic Energy Profiles", fontsize=14)
plt.tight_layout()
plt.show()

# %%
# Stochastic variation: run same input multiple times
# Different noise realizations → different trajectories → same attractor?
k1, key = jax.random.split(key)
config = SDEConfig(state_dim=16, hidden_dim=64, noise_sigma=0.2, thermal_zone="MID")
system = MotionInference(config, key=k1)

test_input = X[0]
outputs = []
for trial in range(50):
    k_trial, key = jax.random.split(key)
    output, _ = system(test_input, key=k_trial)
    outputs.append(np.array(output))

outputs = np.array(outputs)
print(f"Output mean: [{outputs[:, 0].mean():.3f}, {outputs[:, 1].mean():.3f}]")
print(f"Output std:  [{outputs[:, 0].std():.3f}, {outputs[:, 1].std():.3f}]")
print("(Low std = converging to same attractor despite different noise)")

# %% [markdown]
# ## Stage 4: QRNG vs PRNG (Entropic Bridge)
# 
# Swap noise source and compare trajectory statistics.
# 
# **Hypothesis:** Genuine quantum noise produces measurably different
# trajectory distributions than deterministic PRNG.

# %%
from src.entropy.qrng_source import PRNGSource, compare_entropy_sources

# Compare two PRNG sources (baseline — should show NO difference)
source_a = PRNGSource(seed=42)
source_b = PRNGSource(seed=123)
baseline = compare_entropy_sources(source_a, source_b)

print("Baseline: PRNG vs PRNG (different seeds)")
print(f"  Significant dimensions: {baseline['significant_dims']} / {baseline['dim']}")
print(f"  Mean p-value: {baseline['mean_p']:.4f}")
print(f"  Autocorr lag-1: A={baseline['autocorr_lag1_a']:.4f}, "
      f"B={baseline['autocorr_lag1_b']:.4f}")

# %%
# TODO Stage 4: Replace source_b with QRNGFileSource pointing to your HWRNG output
# 
# from src.entropy.qrng_source import QRNGFileSource
# qrng = QRNGFileSource("/path/to/your/qrng_entropy.bin")
# result = compare_entropy_sources(PRNGSource(seed=42), qrng)
# 
# If result['significant_dims'] > baseline['significant_dims'],
# the Entropic Bridge hypothesis has support.

print("\n--- Stage 4 requires QRNG hardware ---")
print("Swap in QRNGFileSource when ready.")

# %% [markdown]
# ## Next Steps
# 
# - **Stage 5:** Deploy ZMQ entropy backbone across cluster
#   ```bash
#   # Terminal 1 (Threadripper):
#   python -m src.entropy.zmq_backbone --mode hub
#   
#   # Terminal 2 (3060 node):
#   python -m src.entropy.zmq_backbone --mode node --zone MID --node-id xeon-3060
#   ```
# 
# - **Stage 6:** Replace MLPVelocityField with frozen 1B model block
#   ```python
#   from src.model.velocity_field import FrozenModelVelocityField
#   vf = FrozenModelVelocityField(your_model_forward_fn)
#   ```
