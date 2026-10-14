"""
Attractor Analysis: Tools for understanding the learned dynamics.

In motion-based AI, inference = falling into an attractor basin.
These tools help you:
    - Find fixed points (stable concepts)
    - Identify limit cycles (recursive/periodic patterns)
    - Map basin boundaries (decision surfaces)
    - Measure trajectory curvature (decision points)
"""

import jax
import jax.numpy as jnp
import equinox as eqx
from typing import List, Tuple, Optional
from functools import partial


def find_fixed_points(velocity_field, state_dim: int, n_probes: int = 1000,
                      *, key: jax.random.PRNGKey,
                      tolerance: float = 1e-4,
                      max_iterations: int = 100) -> List[jnp.ndarray]:
    """
    Find fixed points of the velocity field: states where f(h) ≈ 0.
    
    These are the "concepts" — stable representations that inference
    trajectories converge toward.
    
    Method: Random initialization + Newton-like iteration.
    """
    keys = jax.random.split(key, n_probes)
    fixed_points = []

    for k in keys:
        h = jax.random.normal(k, (state_dim,)) * 2.0

        for _ in range(max_iterations):
            v = velocity_field(0.0, h)
            speed = jnp.linalg.norm(v)
            if speed < tolerance:
                fixed_points.append(h)
                break
            # Gradient descent on |f(h)|²
            grad_fn = jax.grad(lambda h: jnp.sum(velocity_field(0.0, h) ** 2))
            h = h - 0.01 * grad_fn(h)

    # Deduplicate (merge points within tolerance)
    unique = []
    for fp in fixed_points:
        is_new = True
        for existing in unique:
            if jnp.linalg.norm(fp - existing) < tolerance * 10:
                is_new = False
                break
        if is_new:
            unique.append(fp)

    return unique


def classify_fixed_point(velocity_field, fixed_point: jnp.ndarray) -> dict:
    """
    Classify a fixed point by its stability (Jacobian eigenvalues).
    
    Returns:
        - "stable": All eigenvalues have negative real part (attractor)
        - "unstable": Any eigenvalue has positive real part (repeller)
        - "saddle": Mixed signs (saddle point / decision boundary)
    """
    # Compute Jacobian at the fixed point
    jacobian = jax.jacobian(lambda h: velocity_field(0.0, h))(fixed_point)
    eigenvalues = jnp.linalg.eigvals(jacobian)
    real_parts = jnp.real(eigenvalues)

    if jnp.all(real_parts < 0):
        stability = "stable"
    elif jnp.all(real_parts > 0):
        stability = "unstable"
    else:
        stability = "saddle"

    return {
        "point": fixed_point,
        "stability": stability,
        "eigenvalues": eigenvalues,
        "max_real_eigenvalue": float(jnp.max(real_parts)),
        "has_oscillatory_modes": bool(jnp.any(jnp.abs(jnp.imag(eigenvalues)) > 1e-6)),
    }


def trajectory_curvature(trajectory: jnp.ndarray) -> jnp.ndarray:
    """
    Compute curvature along a trajectory.
    
    High curvature = decision point (transition between basins).
    These are exactly the points where QRNG noise matters most.
    
    Args:
        trajectory: [T, state_dim] array of states
        
    Returns:
        curvature: [T-2] array of curvature values
    """
    # First derivative (velocity)
    v = jnp.diff(trajectory, axis=0)
    # Second derivative (acceleration)
    a = jnp.diff(v, axis=0)

    # Curvature = |a| / |v|² (simplified for discrete samples)
    v_mid = v[:-1]  # align with acceleration
    speed = jnp.linalg.norm(v_mid, axis=1) + 1e-8
    accel_mag = jnp.linalg.norm(a, axis=1)

    curvature = accel_mag / (speed ** 2)
    return curvature


def find_decision_points(trajectory: jnp.ndarray,
                         threshold_percentile: float = 90.0) -> jnp.ndarray:
    """
    Find time indices where the trajectory makes "decisions."
    
    Returns indices into the trajectory where curvature exceeds
    the threshold — these are the moments of state transition.
    """
    curv = trajectory_curvature(trajectory)
    threshold = jnp.percentile(curv, threshold_percentile)
    return jnp.where(curv > threshold)[0] + 1  # +1 for alignment


def basin_membership(velocity_field, points: jnp.ndarray,
                     fixed_points: List[jnp.ndarray],
                     n_steps: int = 200, dt: float = 0.01) -> jnp.ndarray:
    """
    Determine which attractor basin each point belongs to.
    
    Evolves each point forward in time and checks which fixed point
    it converges to. This maps the decision surface.
    
    Args:
        points: [N, state_dim] grid of test points
        fixed_points: List of known attractors
        
    Returns:
        labels: [N] index of nearest attractor for each point
    """
    fp_array = jnp.stack(fixed_points)

    def evolve_and_assign(h0):
        h = h0
        for _ in range(n_steps):
            h = h + dt * velocity_field(0.0, h)
        # Assign to nearest fixed point
        distances = jnp.linalg.norm(fp_array - h[None, :], axis=1)
        return jnp.argmin(distances)

    labels = jax.vmap(evolve_and_assign)(points)
    return labels
