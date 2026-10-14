"""
Thermal Gradient: Non-uniform noise distribution across the cluster.

The Boltzmann thermal envelope:
    T(r) = T_core · exp(-r² / 2σ²)

where r is topological distance from the core and σ controls falloff.

Three concentric zones:
    CORE (5090): Hot — exploration, binding, phase transitions
    MID  (3060/4070): Warm — adaptive refinement  
    EDGE (A2000): Cold — convergence, final output

The hub generates SHAPED entropy: raw QRNG × thermal envelope.
Each node receives entropy pre-scaled for its zone.

This module also handles the feedback loop: nodes report their
local thermostat ξ back to the hub, which adjusts the gradient
dynamically (meta-thermostat).
"""

import numpy as np
from typing import Dict, NamedTuple, Optional
from dataclasses import dataclass, field
import time


class ThermalZone(NamedTuple):
    """A node's thermal zone configuration."""
    name: str               # "CORE" / "MID" / "EDGE"
    distance: float         # Topological distance from core (0.0 = core)
    sigma_multiplier: float # Noise scaling factor
    node_id: str           # Cluster node identifier


@dataclass
class ThermalGradientConfig:
    """Configuration for the thermal gradient system."""
    T_core: float = 1.0             # Core temperature (maximum noise)
    sigma_falloff: float = 1.5      # Gaussian falloff parameter
    min_temperature: float = 0.01   # Floor temperature (even EDGE gets some noise)
    feedback_interval_ms: int = 100 # How often nodes report ξ back to hub
    meta_thermostat_gain: float = 0.1  # How fast hub adjusts gradient


# Default cluster topology matching Alex's hardware
DEFAULT_TOPOLOGY: Dict[str, ThermalZone] = {
    "threadripper-5090": ThermalZone("CORE", 0.0, 1.0, "threadripper-5090"),
    "xeon-3060":         ThermalZone("MID",  1.0, 0.3, "xeon-3060"),
    "ryzen-4070":        ThermalZone("MID",  1.2, 0.3, "ryzen-4070"),
    "ryzen-a2000":       ThermalZone("EDGE", 2.5, 0.05, "ryzen-a2000"),
}


class ThermalGradient:
    """
    Manages the thermal gradient across the cluster.
    
    The hub uses this to shape raw entropy before broadcasting.
    Nodes use it to understand their thermal context.
    """

    def __init__(self, config: ThermalGradientConfig = None,
                 topology: Dict[str, ThermalZone] = None):
        self.config = config or ThermalGradientConfig()
        self.topology = topology or DEFAULT_TOPOLOGY

        # Dynamic temperature adjustments from feedback
        self._T_core_effective = self.config.T_core
        self._node_xi_reports: Dict[str, float] = {}
        self._last_adjustment = time.time()

    def compute_temperature(self, distance: float) -> float:
        """
        Compute temperature at a given topological distance.
        
        T(r) = T_core · exp(-r² / 2σ²)
        
        This is the Boltzmann envelope.
        """
        T = self._T_core_effective * np.exp(
            -distance ** 2 / (2 * self.config.sigma_falloff ** 2)
        )
        return max(T, self.config.min_temperature)

    def get_zone_temperature(self, node_id: str) -> float:
        """Get the current temperature for a specific node."""
        if node_id not in self.topology:
            raise ValueError(f"Unknown node: {node_id}. "
                           f"Known: {list(self.topology.keys())}")
        zone = self.topology[node_id]
        return self.compute_temperature(zone.distance)

    def shape_entropy(self, raw_entropy: np.ndarray,
                      node_id: str) -> np.ndarray:
        """
        Shape raw entropy for a specific node.
        
        raw_entropy × sqrt(T(node)) = shaped_entropy
        
        We use sqrt because in the SDE, σ is the diffusion coefficient
        and σ² = 2·kT in the fluctuation-dissipation relation.
        """
        T = self.get_zone_temperature(node_id)
        sigma = np.sqrt(2 * T)
        return raw_entropy * sigma

    def shape_entropy_all(self, raw_entropy: np.ndarray) -> Dict[str, np.ndarray]:
        """Shape entropy for all nodes in the topology."""
        shaped = {}
        for node_id in self.topology:
            shaped[node_id] = self.shape_entropy(raw_entropy.copy(), node_id)
        return shaped

    # =========================================================================
    # Meta-Thermostat: Feedback from nodes adjusts the gradient
    # =========================================================================

    def receive_xi_report(self, node_id: str, xi_value: float):
        """
        Process a thermostat ξ report from a node.
        
        Nodes periodically (every ~100ms) send their local ξ value.
        The hub uses this to adjust the gradient:
            - If core ξ is saturated (too high) → lower T_core
            - If edge ξ is near zero (frozen) → widen σ_falloff
        """
        self._node_xi_reports[node_id] = xi_value

    def adjust_gradient(self):
        """
        Meta-thermostat: adjust the thermal gradient based on node feedback.
        
        Called periodically by the hub.
        """
        if not self._node_xi_reports:
            return

        now = time.time()
        dt = now - self._last_adjustment
        if dt < self.config.feedback_interval_ms / 1000:
            return
        self._last_adjustment = now

        gain = self.config.meta_thermostat_gain

        # Check core nodes
        core_xis = [
            xi for nid, xi in self._node_xi_reports.items()
            if self.topology.get(nid, ThermalZone("", 0, 0, "")).name == "CORE"
        ]
        if core_xis:
            avg_core_xi = np.mean(core_xis)
            # If core damping is too high, the core is too hot
            if avg_core_xi > 2.0:
                self._T_core_effective *= (1.0 - gain * dt)
            # If core damping is very low, the core might be too cold
            elif avg_core_xi < 0.1:
                self._T_core_effective *= (1.0 + gain * dt)

        # Check edge nodes
        edge_xis = [
            xi for nid, xi in self._node_xi_reports.items()
            if self.topology.get(nid, ThermalZone("", 0, 0, "")).name == "EDGE"
        ]
        if edge_xis:
            avg_edge_xi = np.mean(edge_xis)
            # If edge is completely frozen, widen the gradient
            if avg_edge_xi < 0.01:
                self.config.sigma_falloff *= (1.0 + 0.01 * dt)

        # Clamp
        self._T_core_effective = np.clip(
            self._T_core_effective, 0.01, 10.0
        )

    def get_status(self) -> dict:
        """Get current gradient status for monitoring."""
        status = {
            "T_core_effective": self._T_core_effective,
            "T_core_config": self.config.T_core,
            "sigma_falloff": self.config.sigma_falloff,
            "node_temperatures": {},
            "node_xi_reports": dict(self._node_xi_reports),
        }
        for node_id, zone in self.topology.items():
            status["node_temperatures"][node_id] = {
                "zone": zone.name,
                "distance": zone.distance,
                "temperature": self.compute_temperature(zone.distance),
                "sigma": np.sqrt(2 * self.compute_temperature(zone.distance)),
            }
        return status
