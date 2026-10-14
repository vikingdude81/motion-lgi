"""
SDE Solver: The full motion-based inference system.

Combines all three components:
    1. Neural ODE (velocity field) — the "drift"
    2. Nosé-Hoover thermostat — adaptive damping
    3. QRNG/PRNG noise — stochastic exploration ("diffusion")

The full SDE:
    dh = [f(h,θ) - ξ·h]·dt + σ(T_zone)·dW
    dξ = (1/Q)(|ḣ|² - kT)·dt

where:
    - f(h,θ) is your velocity field (model)
    - ξ is the Nosé-Hoover friction
    - σ(T_zone) is the noise amplitude from the thermal gradient
    - dW is the Wiener process (QRNG or PRNG)

Uses diffrax's EulerHeun solver for strong-order-1 SDE convergence.

Stage 3-4 of the research plan.
"""

import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax
import lineax as lx
from typing import NamedTuple, Optional, Callable

from src.ode.thermostat import NoseHooverDynamics, ThermostatConfig
from src.model.velocity_field import MLPVelocityField, ResNetVelocityField


class SDEConfig(NamedTuple):
    """Configuration for the full SDE system."""
    state_dim: int = 2
    hidden_dim: int = 128
    t0: float = 0.0
    t1: float = 1.0
    dt0: float = 0.01          # Smaller steps for SDE stability
    max_steps: int = 512
    # Thermostat
    kT_target: float = 0.1
    thermostat_Q: float = None  # Auto-computed if None
    rayleigh_coeff: float = 0.01
    # Noise
    noise_sigma: float = 0.1   # Base noise amplitude (σ)
    thermal_zone: str = "MID"  # CORE / MID / EDGE


# Thermal zone multipliers for σ
THERMAL_ZONES = {
    "CORE": 1.0,    # Hot — full exploration
    "MID": 0.3,     # Warm — refinement
    "EDGE": 0.05,   # Cold — convergence
}


class SDEDiffusion(eqx.Module):
    """
    Diffusion term for the SDE: σ(T_zone) · dW
    
    This defines the noise amplitude. In the augmented state [h, ξ],
    noise is applied ONLY to h — the thermostat ξ evolves deterministically.
    
    The noise amplitude σ is set by:
        σ_effective = σ_base * thermal_zone_multiplier
    
    When QRNG is connected, the Wiener increments dW come from the 
    quantum entropy stream instead of PRNG.
    """
    sigma: float = eqx.field(static=True)
    state_dim: int = eqx.field(static=True)

    def __init__(self, sigma: float, state_dim: int):
        self.sigma = sigma
        self.state_dim = state_dim

    def __call__(self, t, y, args=None):
        """
        Returns the diffusion matrix as a lineax DiagonalLinearOperator.
        
        For diagonal noise (independent noise per dimension):
            Diagonal vector of shape [state_dim + 1]
            where the last element (ξ) gets zero noise.
        """
        h_noise = jnp.ones(self.state_dim) * self.sigma
        xi_noise = jnp.array([0.0])  # No noise on thermostat
        diagonal = jnp.concatenate([h_noise, xi_noise])
        return lx.DiagonalLinearOperator(diagonal)


class MotionInference(eqx.Module):
    """
    Full motion-based inference system.
    
    This is the core module that replaces a standard forward pass.
    Instead of:
        output = model(input)
    
    You do:
        output = motion_system(input)  # internally integrates an SDE
    
    The SDE solver adaptively controls:
        - How "long" to think (integration steps)
        - How much to damp (thermostat)
        - How much to explore (noise)
    """
    drift: NoseHooverDynamics
    diffusion: SDEDiffusion
    input_proj: eqx.nn.Linear
    output_proj: eqx.nn.Linear
    config: SDEConfig = eqx.field(static=True)

    def __init__(self, config: SDEConfig, *, key: jax.random.PRNGKey,
                 velocity_field=None,
                 input_dim: int = 2, output_dim: int = 2):
        k1, k2, k3 = jax.random.split(key, 3)
        self.config = config

        # Velocity field — use provided one or default to ResNetVelocityField
        if velocity_field is None:
            velocity_field = ResNetVelocityField(
                state_dim=config.state_dim,
                hidden_dim=config.hidden_dim,
                key=k1,
            )

        # Thermostat wrapping the velocity field
        Q = config.thermostat_Q or (config.state_dim * config.kT_target)
        thermo_config = ThermostatConfig(
            kT_target=config.kT_target,
            Q=Q,
            rayleigh_coeff=config.rayleigh_coeff,
        )
        self.drift = NoseHooverDynamics(
            velocity_field=velocity_field,
            state_dim=config.state_dim,
            config=thermo_config,
        )

        # Diffusion (noise)
        zone_mult = THERMAL_ZONES.get(config.thermal_zone, 0.3)
        effective_sigma = config.noise_sigma * zone_mult
        self.diffusion = SDEDiffusion(effective_sigma, config.state_dim)

        # I/O projections
        self.input_proj = eqx.nn.Linear(input_dim, config.state_dim, key=k2)
        self.output_proj = eqx.nn.Linear(config.state_dim, output_dim, key=k3)

    def __call__(self, x: jnp.ndarray, *,
                 key: jax.random.PRNGKey,
                 entropy_source=None,
                 return_diagnostics: bool = False):
        """
        Run motion-based inference.
        
        Args:
            x: Input [input_dim]
            key: PRNG key for SDE noise (used when entropy_source is None)
            entropy_source: Optional EntropySource (QRNGJsonSource etc.).
                If provided, the JAX key is derived from quantum entropy
                via qrng_to_jax_key() — this is the Stage 4 Entropic Bridge.
            return_diagnostics: If True, return trajectory and thermostat history
            
        Returns:
            output: Final output [output_dim]
            diagnostics: Dict with trajectory, xi_history, energy_history
        """
        from src.entropy.qrng_source import qrng_to_jax_key
        if entropy_source is not None:
            key = qrng_to_jax_key(entropy_source)
        # Project input to state space
        h0 = jax.nn.gelu(self.input_proj(x))

        # Augment with thermostat variable
        y0 = self.drift.make_initial_state(h0)

        # Set up SDE terms (deterministic ODE path when sigma == 0:
        # EulerHeun rejects non-MultiTerm inputs, so auto-select Tsit5)
        drift_term = diffrax.ODETerm(self.drift)
        effective_sigma = self.config.noise_sigma * THERMAL_ZONES.get(
            getattr(self.config, "thermal_zone", "CORE"), 1.0)
        if effective_sigma > 0.0:
            diffusion_term = diffrax.ControlTerm(
                self.diffusion,
                diffrax.VirtualBrownianTree(
                    t0=self.config.t0,
                    t1=self.config.t1,
                    tol=self.config.dt0 / 2,
                    shape=(self.config.state_dim + 1,),  # augmented dim
                    key=key,
                ),
            )
            terms = diffrax.MultiTerm(drift_term, diffusion_term)
            solver = diffrax.EulerHeun()  # strong-order-1 SDE convergence
        else:
            terms = drift_term
            solver = diffrax.Tsit5()

        # Save trajectory if diagnostics requested
        if return_diagnostics:
            saveat = diffrax.SaveAt(
                ts=jnp.linspace(self.config.t0, self.config.t1, 100)
            )
        else:
            saveat = diffrax.SaveAt(t1=True)

        solution = diffrax.diffeqsolve(
            terms=terms,
            solver=solver,
            t0=self.config.t0,
            t1=self.config.t1,
            dt0=self.config.dt0,
            y0=y0,
            saveat=saveat,
            max_steps=self.config.max_steps,
        )

        # Extract final state
        y_final = solution.ys[-1] if return_diagnostics else solution.ys[0]
        h_final, xi_final = self.drift.extract_state(y_final)

        # Project to output
        output = self.output_proj(h_final)

        if return_diagnostics:
            trajectory = solution.ys
            h_traj = trajectory[:, :self.config.state_dim]
            xi_traj = trajectory[:, self.config.state_dim]

            # Compute kinetic energy along trajectory
            compute_ke = lambda y: jnp.sum(
                self.drift.velocity_field(0.0, y[:self.config.state_dim]) ** 2
            )
            ke_traj = jax.vmap(compute_ke)(trajectory)

            diagnostics = {
                "h_trajectory": h_traj,      # [T, state_dim]
                "xi_trajectory": xi_traj,     # [T] — thermostat friction over time
                "kinetic_energy": ke_traj,    # [T] — should converge to kT_target
                "final_xi": float(xi_final),
                "final_ke": float(ke_traj[-1]),
                "thermal_zone": self.config.thermal_zone,
            }
            return output, diagnostics

        return output, None


# =============================================================================
# Demo: Full SDE system on spiral dataset
# =============================================================================

def demo_sde_inference(seed: int = 42):
    """
    Demonstrate the full motion-based inference system.
    
    This creates the SDE system, runs inference on sample points,
    and prints thermostat diagnostics.
    """
    from src.ode.neural_ode import make_spiral_dataset

    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)

    # Generate data
    X, y = make_spiral_dataset(200, noise=0.3, key=k1)

    # Create motion inference system
    config = SDEConfig(
        state_dim=16,
        hidden_dim=64,
        noise_sigma=0.1,
        thermal_zone="MID",
        kT_target=0.1,
        rayleigh_coeff=0.01,
    )
    system = MotionInference(config, key=k2)

    print("=" * 60)
    print("Stage 3: Full SDE Motion Inference")
    print("=" * 60)
    print(f"  Thermal zone: {config.thermal_zone}")
    print(f"  Noise σ (effective): {config.noise_sigma * THERMAL_ZONES[config.thermal_zone]:.4f}")
    print(f"  Target temperature: {config.kT_target}")
    print()

    # Run inference with diagnostics on a few samples
    for i in [0, 50, 200, 250]:
        inference_key = jax.random.PRNGKey(i)
        output, diag = system(
            X[i], key=inference_key, return_diagnostics=True
        )
        print(f"  Sample {i:3d} (label={y[i]}):")
        print(f"    Output: [{output[0]:.3f}, {output[1]:.3f}]")
        print(f"    Final ξ: {diag['final_xi']:.4f}")
        print(f"    Final KE: {diag['final_ke']:.4f} "
              f"(target: {config.kT_target})")
        print(f"    ξ range: [{float(diag['xi_trajectory'].min()):.3f}, "
              f"{float(diag['xi_trajectory'].max()):.3f}]")
        print()

    # Compare thermal zones
    print("Thermal Zone Comparison:")
    for zone in ["CORE", "MID", "EDGE"]:
        zone_config = config._replace(thermal_zone=zone)
        zone_system = MotionInference(zone_config, key=k2)
        output, diag = zone_system(
            X[0], key=jax.random.PRNGKey(0), return_diagnostics=True
        )
        ke_std = float(jnp.std(diag['kinetic_energy']))
        print(f"  {zone:5s}: σ_eff={zone_config.noise_sigma * THERMAL_ZONES[zone]:.4f}, "
              f"KE_std={ke_std:.4f}, final_ξ={diag['final_xi']:.4f}")


if __name__ == "__main__":
    demo_sde_inference()
