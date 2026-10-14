"""
Energy Monitoring: Track kinetic and potential energy during inference.

In the motion paradigm:
    - Kinetic Energy = |ḣ|² (speed of state evolution)
    - Potential Energy = loss landscape value at current state
    - Total Energy = KE + PE (should be roughly conserved by thermostat)

The fluctuation-dissipation theorem ties noise and damping:
    ⟨KE⟩ = (state_dim / 2) × kT

Monitoring energy validates that the thermostat and thermal gradient
are working correctly.
"""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass, field


@dataclass
class EnergySnapshot:
    """Energy state at a single time point."""
    t: float
    kinetic: float
    potential: float
    total: float
    xi: float
    temperature_estimate: float


class EnergyMonitor:
    """
    Tracks energy balance during SDE inference.
    
    Use this to verify:
        1. KE converges to kT_target (thermostat working)
        2. Total energy doesn't diverge (system stable)
        3. PE decreases over time (inference progressing)
        4. Energy fluctuations match expected σ (noise calibrated)
    """

    def __init__(self, state_dim: int, kT_target: float = 0.1):
        self.state_dim = state_dim
        self.kT_target = kT_target
        self.history: list = []

    def record(self, t: float, h: jnp.ndarray, velocity: jnp.ndarray,
               xi: float, potential: float = 0.0):
        """Record an energy snapshot."""
        ke = float(jnp.sum(velocity ** 2))
        temp_estimate = ke / max(self.state_dim, 1)

        self.history.append(EnergySnapshot(
            t=t,
            kinetic=ke,
            potential=potential,
            total=ke + potential,
            xi=xi,
            temperature_estimate=temp_estimate,
        ))

    def get_summary(self) -> Dict:
        """Summarize the energy history."""
        if not self.history:
            return {"status": "no data"}

        kes = [s.kinetic for s in self.history]
        xis = [s.xi for s in self.history]
        temps = [s.temperature_estimate for s in self.history]

        return {
            "n_snapshots": len(self.history),
            "ke_mean": float(np.mean(kes)),
            "ke_std": float(np.std(kes)),
            "ke_final": kes[-1],
            "kT_target": self.kT_target,
            "kT_measured": float(np.mean(temps[-len(temps)//4:])),
            "xi_mean": float(np.mean(xis)),
            "xi_final": xis[-1],
            "thermostat_error": abs(
                float(np.mean(temps[-len(temps)//4:])) - self.kT_target
            ),
            "energy_stable": float(np.std(kes[-len(kes)//4:])) < self.kT_target * 2,
        }

    def check_fluctuation_dissipation(self) -> Dict:
        """
        Verify the fluctuation-dissipation relation holds.
        
        At equilibrium: ⟨KE⟩ = (state_dim / 2) × kT
        
        If this doesn't hold, the thermal gradient or thermostat
        is miscalibrated.
        """
        if len(self.history) < 10:
            return {"status": "insufficient data"}

        # Use last quarter as "equilibrium"
        n = len(self.history)
        equil = self.history[3 * n // 4:]
        ke_equil = np.mean([s.kinetic for s in equil])
        expected_ke = (self.state_dim / 2.0) * self.kT_target

        ratio = ke_equil / expected_ke if expected_ke > 0 else float('inf')

        return {
            "measured_ke": ke_equil,
            "expected_ke": expected_ke,
            "ratio": ratio,
            "fdt_holds": 0.5 < ratio < 2.0,  # Within factor of 2
            "diagnosis": (
                "OK" if 0.5 < ratio < 2.0
                else "Too hot — reduce noise or increase damping"
                if ratio > 2.0
                else "Too cold — increase noise or reduce damping"
            ),
        }

    def reset(self):
        """Clear history for a new run."""
        self.history = []
