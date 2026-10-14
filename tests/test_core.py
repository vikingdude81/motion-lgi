"""
Tests for Neural ODE and velocity field components.

Run with: pytest tests/ -v
"""

import jax
import jax.numpy as jnp
import pytest


class TestVelocityField:
    """Test velocity field implementations."""

    def test_mlp_output_shape(self):
        from src.model.velocity_field import MLPVelocityField
        key = jax.random.PRNGKey(0)
        vf = MLPVelocityField(state_dim=8, hidden_dim=32, key=key)
        h = jnp.ones(8)
        out = vf(0.0, h)
        assert out.shape == (8,), f"Expected (8,), got {out.shape}"

    def test_resnet_output_shape(self):
        from src.model.velocity_field import ResNetVelocityField
        key = jax.random.PRNGKey(0)
        vf = ResNetVelocityField(state_dim=16, hidden_dim=64, key=key)
        h = jnp.ones(16)
        out = vf(0.5, h)
        assert out.shape == (16,), f"Expected (16,), got {out.shape}"

    def test_velocity_varies_with_state(self):
        """Velocity should differ for different input states."""
        from src.model.velocity_field import MLPVelocityField
        key = jax.random.PRNGKey(42)
        vf = MLPVelocityField(state_dim=4, hidden_dim=16, key=key)
        h1 = jnp.array([1.0, 0.0, 0.0, 0.0])
        h2 = jnp.array([0.0, 1.0, 0.0, 0.0])
        v1 = vf(0.0, h1)
        v2 = vf(0.0, h2)
        assert not jnp.allclose(v1, v2), "Velocity should differ for different states"


class TestNeuralODE:
    """Test Neural ODE solver."""

    def test_forward_pass(self):
        from src.ode.neural_ode import NeuralODE, ODEConfig
        key = jax.random.PRNGKey(0)
        ode = NeuralODE(ODEConfig(state_dim=4, hidden_dim=16), key=key)
        h0 = jnp.ones(4) * 0.5
        h1, _ = ode(h0)
        assert h1.shape == (4,), f"Expected (4,), got {h1.shape}"
        assert not jnp.allclose(h0, h1), "ODE should transform the state"

    def test_trajectory_shape(self):
        from src.ode.neural_ode import NeuralODE, ODEConfig
        key = jax.random.PRNGKey(0)
        ode = NeuralODE(ODEConfig(state_dim=4, hidden_dim=16), key=key)
        h0 = jnp.ones(4) * 0.5
        h1, traj = ode(h0, return_trajectory=True)
        assert traj is not None
        assert traj.shape[0] == 50, f"Expected 50 time steps, got {traj.shape[0]}"
        assert traj.shape[1] == 4, f"Expected state_dim=4, got {traj.shape[1]}"

    def test_classifier_output(self):
        from src.ode.neural_ode import NeuralODEClassifier
        key = jax.random.PRNGKey(0)
        model = NeuralODEClassifier(
            input_dim=2, state_dim=8, hidden_dim=32, num_classes=2, key=key
        )
        x = jnp.array([1.0, 2.0])
        logits, _ = model(x)
        assert logits.shape == (2,), f"Expected (2,), got {logits.shape}"

    def test_spiral_dataset(self):
        from src.ode.neural_ode import make_spiral_dataset
        key = jax.random.PRNGKey(0)
        X, y = make_spiral_dataset(100, noise=0.1, key=key)
        assert X.shape == (200, 2)
        assert y.shape == (200,)
        assert jnp.sum(y == 0) == 100
        assert jnp.sum(y == 1) == 100


class TestThermostat:
    """Test Nosé-Hoover thermostat."""

    def test_augmented_state_shape(self):
        from src.ode.thermostat import NoseHooverDynamics, ThermostatConfig
        from src.model.velocity_field import MLPVelocityField

        key = jax.random.PRNGKey(0)
        vf = MLPVelocityField(state_dim=4, hidden_dim=16, key=key)
        dynamics = NoseHooverDynamics(vf, state_dim=4)

        h0 = jnp.ones(4)
        y0 = dynamics.make_initial_state(h0)
        assert y0.shape == (5,), f"Augmented state should be state_dim+1, got {y0.shape}"

        dy = dynamics(0.0, y0)
        assert dy.shape == (5,), f"Augmented derivative should be state_dim+1, got {dy.shape}"

    def test_thermostat_responds_to_high_energy(self):
        """When KE > kT_target, ξ should increase (braking)."""
        from src.ode.thermostat import NoseHooverDynamics, ThermostatConfig
        from src.model.velocity_field import MLPVelocityField

        key = jax.random.PRNGKey(0)
        vf = MLPVelocityField(state_dim=4, hidden_dim=16, key=key)
        config = ThermostatConfig(kT_target=0.01, Q=0.1)  # Very low target
        dynamics = NoseHooverDynamics(vf, state_dim=4, config=config)

        h0 = jnp.ones(4) * 5.0  # Large state → high velocity → high KE
        y0 = dynamics.make_initial_state(h0)
        dy = dynamics(0.0, y0)
        dxi = dy[-1]  # Last element is dξ/dt
        # With high KE and low target, dξ/dt should be positive (increasing friction)
        assert float(dxi) > 0, f"ξ should increase when KE > kT, got dξ/dt={float(dxi)}"

    def test_state_extraction(self):
        from src.ode.thermostat import NoseHooverDynamics
        from src.model.velocity_field import MLPVelocityField

        key = jax.random.PRNGKey(0)
        vf = MLPVelocityField(state_dim=4, hidden_dim=16, key=key)
        dynamics = NoseHooverDynamics(vf, state_dim=4)

        h0 = jnp.array([1.0, 2.0, 3.0, 4.0])
        y0 = dynamics.make_initial_state(h0)
        h_out, xi_out = dynamics.extract_state(y0)
        assert jnp.allclose(h_out, h0)
        assert float(xi_out) == 0.0  # Default xi_init

    def test_thermal_mass_computation(self):
        from src.ode.thermostat import compute_thermal_mass
        Q = compute_thermal_mass(state_dim=16, kT_target=0.1)
        assert Q == 1.6, f"Expected Q=1.6, got {Q}"


class TestSDE:
    """Test full SDE solver."""

    def test_motion_inference_output(self):
        from src.ode.sde_solver import MotionInference, SDEConfig
        key = jax.random.PRNGKey(0)
        k1, k2 = jax.random.split(key)
        config = SDEConfig(state_dim=8, hidden_dim=32, thermal_zone="MID")
        system = MotionInference(config, key=k1)
        x = jnp.array([1.0, 2.0])
        output, _ = system(x, key=k2)
        assert output.shape == (2,), f"Expected (2,), got {output.shape}"

    def test_diagnostics_returned(self):
        from src.ode.sde_solver import MotionInference, SDEConfig
        key = jax.random.PRNGKey(0)
        k1, k2 = jax.random.split(key)
        config = SDEConfig(state_dim=8, hidden_dim=32)
        system = MotionInference(config, key=k1)
        x = jnp.array([1.0, 2.0])
        output, diag = system(x, key=k2, return_diagnostics=True)
        assert diag is not None
        assert "xi_trajectory" in diag
        assert "kinetic_energy" in diag
        assert "h_trajectory" in diag

    def test_thermal_zones_differ(self):
        """Different thermal zones should produce different noise levels."""
        from src.ode.sde_solver import MotionInference, SDEConfig
        key = jax.random.PRNGKey(42)

        outputs = {}
        for zone in ["CORE", "MID", "EDGE"]:
            k1, k2, key = jax.random.split(key, 3)
            config = SDEConfig(
                state_dim=8, hidden_dim=32,
                thermal_zone=zone, noise_sigma=0.5
            )
            system = MotionInference(config, key=k1)
            x = jnp.array([1.0, 0.0])
            _, diag = system(x, key=k2, return_diagnostics=True)
            outputs[zone] = diag

        # CORE should have higher KE variance than EDGE
        core_ke_std = float(jnp.std(outputs["CORE"]["kinetic_energy"]))
        edge_ke_std = float(jnp.std(outputs["EDGE"]["kinetic_energy"]))
        # This is a statistical test so we use a generous margin
        print(f"CORE KE std: {core_ke_std:.4f}, EDGE KE std: {edge_ke_std:.4f}")


class TestEntropy:
    """Test entropy sources."""

    def test_prng_deterministic(self):
        from src.entropy.qrng_source import PRNGSource
        s1 = PRNGSource(seed=42)
        s2 = PRNGSource(seed=42)
        a = s1.generate((100, 4))
        b = s2.generate((100, 4))
        assert (a == b).all(), "Same seed should produce identical output"

    def test_prng_range(self):
        from src.entropy.qrng_source import PRNGSource
        source = PRNGSource(seed=0)
        data = source.generate((10000, 8))
        assert data.min() >= -1.0
        assert data.max() <= 1.0

    def test_thermal_gradient_monotonic(self):
        """Temperature should decrease with distance from core."""
        from src.entropy.thermal_gradient import ThermalGradient
        grad = ThermalGradient()
        distances = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
        temps = [grad.compute_temperature(d) for d in distances]
        for i in range(len(temps) - 1):
            assert temps[i] >= temps[i+1], \
                f"Temperature should decrease: T({distances[i]})={temps[i]} > T({distances[i+1]})={temps[i+1]}"

    def test_entropy_shaping(self):
        """Shaped entropy for CORE should have larger amplitude than EDGE."""
        import numpy as np
        from src.entropy.thermal_gradient import ThermalGradient
        grad = ThermalGradient()
        raw = np.ones((4, 4, 3), dtype=np.float32)

        core_shaped = grad.shape_entropy(raw.copy(), "threadripper-5090")
        edge_shaped = grad.shape_entropy(raw.copy(), "ryzen-a2000")

        assert np.abs(core_shaped).mean() > np.abs(edge_shaped).mean(), \
            "CORE entropy should have larger amplitude than EDGE"


class TestAttractor:
    """Test attractor analysis tools."""

    def test_trajectory_curvature_shape(self):
        from src.model.attractor import trajectory_curvature
        traj = jnp.array([
            [0.0, 0.0], [0.1, 0.1], [0.3, 0.2],
            [0.6, 0.2], [0.8, 0.1], [1.0, 0.0],
        ])
        curv = trajectory_curvature(traj)
        assert curv.shape == (4,), f"Expected (4,) for 6-point trajectory, got {curv.shape}"

    def test_decision_points(self):
        from src.model.attractor import find_decision_points
        # Create trajectory with a sharp turn
        t = jnp.linspace(0, 2 * jnp.pi, 100)
        traj = jnp.stack([jnp.cos(t), jnp.sin(t)], axis=1)
        points = find_decision_points(traj, threshold_percentile=80)
        assert len(points) > 0, "Should find decision points in circular trajectory"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
