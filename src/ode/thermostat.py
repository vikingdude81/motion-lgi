"""
Nosé-Hoover Thermostat: Adaptive friction that prevents oscillation.

Instead of hand-tuning a friction coefficient, the thermostat introduces
an auxiliary variable ξ that co-evolves with the hidden state:

    dh/dt = f(h,θ) - ξ·h          (damped velocity field)
    dξ/dt = (1/Q)(|ḣ|² - kT)      (thermostat dynamics)

When kinetic energy (|ḣ|²) exceeds target temperature kT:
    → ξ increases → system brakes
When kinetic energy drops below kT:
    → ξ decreases → system loosens

This gives CRITICAL DAMPING emergently — the system naturally settles
into attractor basins without overshooting, but retains enough energy
to escape shallow traps.

The thermal mass Q controls thermostat responsiveness:
    Q too small → thermostat itself oscillates (meta-oscillation)
    Q too large → thermostat responds too slowly to be useful
    Q optimal  → proportional to state_dim * kT_target

Stage 2 of the research plan.
"""

import jax
import jax.numpy as jnp
import equinox as eqx
from typing import NamedTuple


class ThermostatConfig(NamedTuple):
    """Configuration for the Nosé-Hoover thermostat."""
    kT_target: float = 0.1          # Target "temperature" (desired kinetic energy)
    Q: float = 1.0                  # Thermal mass (thermostat inertia)
    xi_init: float = 0.0            # Initial friction coefficient
    xi_min: float = -2.0            # Lower bound on ξ (negative = anti-damping)
    xi_max: float = 5.0             # Upper bound on ξ (prevent runaway damping)
    rayleigh_coeff: float = 0.0     # Optional Rayleigh dissipation (v² damping)


class ThermostatState(NamedTuple):
    """State of the thermostat at a given time."""
    xi: float           # Current friction coefficient
    kinetic_energy: float   # Current |ḣ|²
    temperature: float      # Instantaneous temperature estimate


def compute_thermal_mass(state_dim: int, kT_target: float,
                         dim_scale: float | None = None) -> float:
    """
    Compute optimal thermal mass Q.
    
    In molecular dynamics, Q is typically proportional to 
    N_dof * kT_target, where N_dof is degrees of freedom.
    
    For LGI, degrees of freedom = state dimension.
    
    IMPORTANT (NanoGPT crossover probe, 2026-10-14): the raw N*kT scaling
    is far too inertial at transformer state dims (1024+). With Q = N*kT,
    xi cannot respond within a t=1 integration window — the thermostat is
    effectively off. Empirically Q ~ 0.001*N*kT (coupling timescale
    tau ~ 0.03) tracks the dynamics at 1024-dim. dim_scale defaults to
    0.001 for state_dim > 256 and 1.0 below (toy dims keep old behavior).
    """
    if dim_scale is None:
        dim_scale = 0.001 if state_dim > 256 else 1.0
    return float(dim_scale) * float(state_dim) * kT_target


class NoseHooverDynamics(eqx.Module):
    """
    Augmented dynamics that couples the velocity field with thermostat.
    
    The ODE solver integrates the COMBINED system:
        y = [h, ξ]  (augmented state)
        
        dy/dt = [
            f(h,θ) - ξ·h,                    # damped velocity
            (1/Q)(|f(h,θ)|² - kT_target)      # thermostat evolution
        ]
    
    This is passed directly to diffrax as the ODE/SDE drift term.
    """
    velocity_field: eqx.Module      # Your model (f)
    config: ThermostatConfig = eqx.field(static=True)
    state_dim: int = eqx.field(static=True)

    def __init__(self, velocity_field: eqx.Module, state_dim: int,
                 config: ThermostatConfig = None):
        self.velocity_field = velocity_field
        self.state_dim = state_dim
        self.config = config or ThermostatConfig(
            Q=compute_thermal_mass(state_dim, 0.1)
        )

    def __call__(self, t, y, args=None):
        """
        Compute augmented dynamics for [h, ξ].
        
        Args:
            t: Current time
            y: Augmented state [h_1, ..., h_n, ξ] of shape [state_dim + 1]
            args: Optional
            
        Returns:
            dy/dt: [dh/dt, dξ/dt] of shape [state_dim + 1]
        """
        # Split augmented state
        h = y[:self.state_dim]
        xi = y[self.state_dim]

        # Compute raw velocity from your model
        raw_velocity = self.velocity_field(t, h, args)

        # Kinetic energy: |ḣ|²
        kinetic_energy = jnp.sum(raw_velocity ** 2)

        # Damped velocity: f(h,θ) - ξ·h
        dh_dt = raw_velocity - xi * h

        # Optional Rayleigh dissipation: additional v²-proportional damping
        # This preferentially damps HIGH-FREQUENCY oscillations
        if self.config.rayleigh_coeff > 0:
            speed = jnp.sqrt(kinetic_energy + 1e-8)
            dh_dt = dh_dt - self.config.rayleigh_coeff * speed * raw_velocity

        # Thermostat dynamics: dξ/dt = (1/Q)(|ḣ|² - kT)
        dxi_dt = (1.0 / self.config.Q) * (kinetic_energy - self.config.kT_target)

        # Clamp ξ dynamics to prevent runaway
        xi_clamped = jnp.clip(xi, self.config.xi_min, self.config.xi_max)
        # If ξ is at boundary and pushing further, zero the derivative
        dxi_dt = jnp.where(
            (xi_clamped == self.config.xi_max) & (dxi_dt > 0), 0.0, dxi_dt
        )
        dxi_dt = jnp.where(
            (xi_clamped == self.config.xi_min) & (dxi_dt < 0), 0.0, dxi_dt
        )

        # Assemble augmented derivative
        dy_dt = jnp.concatenate([dh_dt, jnp.array([dxi_dt])])
        return dy_dt

    def make_initial_state(self, h0: jnp.ndarray) -> jnp.ndarray:
        """Augment initial hidden state with thermostat variable ξ."""
        xi0 = jnp.array([self.config.xi_init])
        return jnp.concatenate([h0, xi0])

    def extract_state(self, y: jnp.ndarray) -> tuple:
        """Split augmented state back into (h, ξ)."""
        h = y[:self.state_dim]
        xi = y[self.state_dim]
        return h, xi

    def get_diagnostics(self, t, y, args=None) -> ThermostatState:
        """Extract diagnostic info at a given state."""
        h, xi = self.extract_state(y)
        raw_velocity = self.velocity_field(t, h, args)
        kinetic_energy = jnp.sum(raw_velocity ** 2)
        temperature = kinetic_energy / max(self.state_dim, 1)
        return ThermostatState(
            xi=float(xi),
            kinetic_energy=float(kinetic_energy),
            temperature=float(temperature),
        )
