"""
Neural ODE: Continuous-depth inference via diffrax.

Instead of discrete layers, the hidden state evolves as:
    dh/dt = f(h, θ)

The ODE solver decides how many function evaluations to use
and at what temporal resolution — adaptive computation depth.

Stage 1-2 of the research plan.
"""

import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax
import optax
from functools import partial
from typing import NamedTuple, Optional

from src.model.velocity_field import MLPVelocityField, ResNetVelocityField


class ODEConfig(NamedTuple):
    """Configuration for the Neural ODE solver."""
    state_dim: int = 2          # Dimension of hidden state
    hidden_dim: int = 128       # Velocity field hidden layer width
    t0: float = 0.0             # Start of integration (input)
    t1: float = 1.0             # End of integration (output)
    dt0: float = 0.1            # Initial step size for adaptive solver
    solver: str = "heun"        # "heun" for ODE, "euler_heun" for SDE
    max_steps: int = 256        # Safety limit on solver steps
    rtol: float = 1e-3          # Relative tolerance (adaptive stepping)
    atol: float = 1e-3          # Absolute tolerance (adaptive stepping)


class NeuralODE(eqx.Module):
    """
    Neural ODE module: wraps a velocity field with a diffrax solver.
    
    Forward pass:
        1. Take input state h(0)
        2. Integrate dh/dt = f(h,θ) from t0 to t1
        3. Return h(t1) as the output
    
    The integration depth is ADAPTIVE — simple inputs converge quickly,
    complex inputs get more "thinking time."
    """
    velocity_field: eqx.Module
    config: ODEConfig = eqx.field(static=True)

    def __init__(self, config: ODEConfig, *, key: jax.random.PRNGKey):
        self.config = config
        self.velocity_field = ResNetVelocityField(
            state_dim=config.state_dim,
            hidden_dim=config.hidden_dim,
            key=key,
        )

    def __call__(self, h0: jnp.ndarray, return_trajectory: bool = False):
        """
        Integrate the ODE from h0.
        
        Args:
            h0: Initial state [state_dim]
            return_trajectory: If True, return full trajectory for visualization
            
        Returns:
            h1: Final state [state_dim]
            trajectory: (Optional) States at saved time points
        """
        solver = diffrax.Heun()
        stepsize_controller = diffrax.PIDController(
            rtol=self.config.rtol,
            atol=self.config.atol,
        )

        if return_trajectory:
            # Save trajectory at regular intervals for visualization
            saveat = diffrax.SaveAt(ts=jnp.linspace(
                self.config.t0, self.config.t1, 50
            ))
        else:
            saveat = diffrax.SaveAt(t1=True)

        term = diffrax.ODETerm(self.velocity_field)

        solution = diffrax.diffeqsolve(
            terms=term,
            solver=solver,
            t0=self.config.t0,
            t1=self.config.t1,
            dt0=self.config.dt0,
            y0=h0,
            stepsize_controller=stepsize_controller,
            saveat=saveat,
            max_steps=self.config.max_steps,
        )

        if return_trajectory:
            return solution.ys[-1], solution.ys
        return solution.ys[-1], None


class NeuralODEClassifier(eqx.Module):
    """
    Full Neural ODE classifier for the toy spiral problem.
    
    Architecture:
        input (2D) → linear projection → ODE flow → linear readout → logits
    
    The ODE block replaces what would normally be N stacked hidden layers.
    """
    input_proj: eqx.nn.Linear
    ode: NeuralODE
    output_proj: eqx.nn.Linear

    def __init__(self, input_dim: int = 2, state_dim: int = 16,
                 hidden_dim: int = 64, num_classes: int = 2,
                 *, key: jax.random.PRNGKey):
        k1, k2, k3 = jax.random.split(key, 3)

        self.input_proj = eqx.nn.Linear(input_dim, state_dim, key=k1)
        self.ode = NeuralODE(
            ODEConfig(state_dim=state_dim, hidden_dim=hidden_dim),
            key=k2,
        )
        self.output_proj = eqx.nn.Linear(state_dim, num_classes, key=k3)

    def __call__(self, x: jnp.ndarray, return_trajectory: bool = False):
        h0 = jax.nn.gelu(self.input_proj(x))
        h1, traj = self.ode(h0, return_trajectory=return_trajectory)
        logits = self.output_proj(h1)
        return logits, traj


# =============================================================================
# Dataset: Two Interleaved Spirals
# =============================================================================

def make_spiral_dataset(n_points: int = 500, noise: float = 0.3,
                        *, key: jax.random.PRNGKey):
    """
    Generate two interleaved spirals — the ideal toy problem because:
    - Low dimensional (2D) — easy to visualize trajectories
    - Nonlinear decision boundary — exposes whether ODE flow learns useful dynamics
    - Known attractor structure — we can verify basins form correctly
    
    Returns:
        X: [2*n_points, 2] coordinates
        y: [2*n_points] labels (0 or 1)
    """
    k1, k2 = jax.random.split(key)
    theta = jnp.linspace(0, 4 * jnp.pi, n_points)
    r = jnp.linspace(0.5, 5.0, n_points)

    # Spiral 1
    x1 = r * jnp.cos(theta) + jax.random.normal(k1, (n_points,)) * noise
    y1 = r * jnp.sin(theta) + jax.random.normal(k2, (n_points,)) * noise

    k3, k4 = jax.random.split(k2)

    # Spiral 2 (rotated by π)
    x2 = r * jnp.cos(theta + jnp.pi) + jax.random.normal(k3, (n_points,)) * noise
    y2 = r * jnp.sin(theta + jnp.pi) + jax.random.normal(k4, (n_points,)) * noise

    X = jnp.concatenate([
        jnp.stack([x1, y1], axis=1),
        jnp.stack([x2, y2], axis=1),
    ])
    y = jnp.concatenate([jnp.zeros(n_points), jnp.ones(n_points)]).astype(jnp.int32)

    return X, y


# =============================================================================
# Training Loop
# =============================================================================

def cross_entropy_loss(model, x, y):
    """Compute cross-entropy loss for a single sample."""
    logits, _ = model(x)
    return -jax.nn.log_softmax(logits)[y]


@eqx.filter_jit
def train_step(model, opt_state, optimizer, x_batch, y_batch):
    """Single training step with gradient computation."""
    def batch_loss(model):
        losses = jax.vmap(cross_entropy_loss, in_axes=(None, 0, 0))(
            model, x_batch, y_batch
        )
        return jnp.mean(losses)

    loss, grads = eqx.filter_value_and_grad(batch_loss)(model)
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


def train_neural_ode(num_epochs: int = 200, batch_size: int = 64,
                     learning_rate: float = 1e-3, seed: int = 42):
    """
    Train the Neural ODE classifier on the spiral dataset.
    
    This is Stage 1 — deterministic ODE only, no thermostat or noise.
    """
    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)

    # Generate dataset
    X, y = make_spiral_dataset(500, noise=0.3, key=k1)
    n_samples = X.shape[0]

    # Build model
    model = NeuralODEClassifier(
        input_dim=2, state_dim=16, hidden_dim=64, num_classes=2, key=k2
    )

    # Optimizer
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    print("=" * 60)
    print("Stage 1: Neural ODE on Two Spirals")
    print("=" * 60)
    print(f"  Samples: {n_samples}")
    print(f"  State dim: 16, Hidden dim: 64")
    print(f"  Integration: t=[0, 1], adaptive Heun solver")
    print()

    losses = []
    for epoch in range(num_epochs):
        # Shuffle
        perm = jax.random.permutation(
            jax.random.PRNGKey(epoch), n_samples
        )
        X_shuffled = X[perm]
        y_shuffled = y[perm]

        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, n_samples - batch_size + 1, batch_size):
            x_batch = X_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]
            model, opt_state, loss = train_step(
                model, opt_state, optimizer, x_batch, y_batch
            )
            epoch_loss += loss
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        losses.append(float(avg_loss))

        if (epoch + 1) % 20 == 0 or epoch == 0:
            # Compute accuracy
            logits_all = jax.vmap(lambda x: model(x)[0])(X)
            preds = jnp.argmax(logits_all, axis=1)
            accuracy = jnp.mean(preds == y)
            print(f"  Epoch {epoch+1:3d} | Loss: {avg_loss:.4f} | "
                  f"Accuracy: {accuracy:.1%}")

    print()
    print("Training complete. Model ready for Stage 2 (thermostat).")
    return model, X, y, losses


# =============================================================================
# Demo
# =============================================================================

if __name__ == "__main__":
    model, X, y, losses = train_neural_ode()

    # Extract trajectories for visualization
    print("\nExtracting sample trajectories...")
    sample_indices = [0, 100, 500, 600]  # 2 from each spiral
    for idx in sample_indices:
        logits, traj = model(X[idx], return_trajectory=True)
        pred = jnp.argmax(logits)
        label = y[idx]
        print(f"  Sample {idx}: label={label}, pred={pred}, "
              f"trajectory shape={traj.shape}")
