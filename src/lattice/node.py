"""
LGI Node: An individual inference node in the distributed lattice.

Each node:
    1. Receives entropy from the ZMQ backbone (subscriber)
    2. Runs local SDE inference with Nosé-Hoover thermostat
    3. Reports thermostat ξ back to the hub
    4. Can hand off trajectory state to other nodes

The node wraps the SDE solver with network I/O and provides
the interface for cluster orchestration.
"""

import jax
import jax.numpy as jnp
import numpy as np
import time
from typing import Optional, Dict, Any
from dataclasses import dataclass, field

from src.entropy.zmq_backbone import EntropySubscriber, BackboneConfig
from src.entropy.qrng_source import QRNGNetworkSource
from src.ode.sde_solver import MotionInference, SDEConfig, THERMAL_ZONES


@dataclass
class NodeConfig:
    """Configuration for an LGI node."""
    node_id: str = "node-0"
    thermal_zone: str = "MID"
    hub_address: str = "localhost"
    # SDE config
    state_dim: int = 16
    hidden_dim: int = 64
    kT_target: float = 0.1
    noise_sigma: float = 0.1
    # Feedback
    xi_report_interval: float = 0.1  # seconds
    # Model
    model_path: Optional[str] = None  # Path to frozen model weights
    # Input/output dims (default to state_dim if not set)
    input_dim: Optional[int] = None
    output_dim: Optional[int] = None


class LGINode:
    """
    A single node in the Lattice Grid Inference system.
    
    Lifecycle:
        node = LGINode(config)
        node.initialize(key)
        node.connect()         # Connect to entropy hub
        node.infer(input)      # Run motion-based inference
        node.disconnect()
    """

    def __init__(self, config: NodeConfig):
        self.config = config
        self._initialized = False
        self._connected = False
        self._inference_count = 0
        self._total_inference_time = 0.0
        self._last_xi_report = 0.0
        self._last_xi_value = 0.0

    def initialize(self, key: jax.random.PRNGKey, velocity_field=None):
        """Initialize the SDE inference system."""
        input_dim = self.config.input_dim or self.config.state_dim
        output_dim = self.config.output_dim or self.config.state_dim
        sde_config = SDEConfig(
            state_dim=self.config.state_dim,
            hidden_dim=self.config.hidden_dim,
            kT_target=self.config.kT_target,
            noise_sigma=self.config.noise_sigma,
            thermal_zone=self.config.thermal_zone,
        )
        self.sde_system = MotionInference(
            sde_config, key=key,
            velocity_field=velocity_field,
            input_dim=input_dim,
            output_dim=output_dim,
        )
        self._qrng_source = QRNGNetworkSource()
        self._initialized = True
        print(f"[{self.config.node_id}] Initialized: zone={self.config.thermal_zone}, "
              f"state_dim={self.config.state_dim}")

    def connect(self):
        """Connect to the entropy hub via ZMQ."""
        if not self._initialized:
            raise RuntimeError("Call initialize() first")

        self._subscriber = EntropySubscriber(
            hub_address=self.config.hub_address,
            zone=self.config.thermal_zone,
            node_id=self.config.node_id,
        )
        self._subscriber.start()
        self._connected = True

    def disconnect(self):
        """Disconnect from the entropy hub."""
        if self._connected:
            self._subscriber.stop()
            self._connected = False

    def infer(self, x: jnp.ndarray, *,
              key: jax.random.PRNGKey,
              return_diagnostics: bool = False) -> Dict[str, Any]:
        """
        Run motion-based inference on input x.
        
        Args:
            x: Input tensor
            key: PRNG key (used as fallback if no ZMQ entropy available)
            return_diagnostics: Include trajectory diagnostics
            
        Returns:
            Dict with 'output', 'xi', 'inference_time', and optionally diagnostics
        """
        if not self._initialized:
            raise RuntimeError("Node not initialized")

        start = time.monotonic()

        # Ingest network entropy if connected
        if self._connected:
            network_entropy = self._subscriber.get_entropy()
            if network_entropy is not None:
                self._qrng_source.ingest(network_entropy)

        # Run SDE inference
        output, diagnostics = self.sde_system(
            x, key=key, return_diagnostics=return_diagnostics
        )

        elapsed = time.monotonic() - start
        self._inference_count += 1
        self._total_inference_time += elapsed

        # Extract ξ for feedback
        if diagnostics is not None:
            self._last_xi_value = diagnostics['final_xi']

        # Report ξ to hub periodically
        now = time.time()
        if (self._connected and
                now - self._last_xi_report > self.config.xi_report_interval):
            self._subscriber.report_xi(self._last_xi_value)
            self._last_xi_report = now

        result = {
            'output': output,
            'xi': self._last_xi_value,
            'inference_time_ms': elapsed * 1000,
            'packet_counter': (
                self._subscriber.get_packet_counter()
                if self._connected else -1
            ),
        }
        if return_diagnostics and diagnostics is not None:
            result['diagnostics'] = diagnostics

        return result

    def get_status(self) -> Dict[str, Any]:
        """Get node status for monitoring."""
        avg_time = (
            self._total_inference_time / max(self._inference_count, 1)
        ) * 1000
        return {
            'node_id': self.config.node_id,
            'zone': self.config.thermal_zone,
            'connected': self._connected,
            'inference_count': self._inference_count,
            'avg_inference_ms': avg_time,
            'last_xi': self._last_xi_value,
        }

    # =========================================================================
    # Trajectory Handoff: Pass state between nodes
    # =========================================================================

    def export_trajectory_state(self) -> Dict[str, Any]:
        """
        Export current trajectory state for handoff to another node.
        
        When a trajectory needs to continue on a different node
        (e.g., CORE → MID transition), this packages the state.
        """
        return {
            'node_id': self.config.node_id,
            'zone': self.config.thermal_zone,
            'xi': self._last_xi_value,
            'packet_counter': (
                self._subscriber.get_packet_counter()
                if self._connected else -1
            ),
            'timestamp': time.time(),
        }
