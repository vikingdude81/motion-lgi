"""
Cluster: Multi-node LGI orchestration.

Manages the lifecycle of multiple LGI nodes and the entropy hub.
Handles trajectory handoffs between thermal zones.

Topology:
    CORE (hot) → MID (warm) → EDGE (cold)
    
Trajectories start at the CORE for maximum exploration,
transition to MID for refinement, and finish at EDGE for convergence.
"""

import jax
import jax.numpy as jnp
from typing import Dict, List, Optional
from dataclasses import dataclass

from src.lattice.node import LGINode, NodeConfig
from src.entropy.zmq_backbone import EntropyHub, BackboneConfig
from src.entropy.thermal_gradient import ThermalGradient, ThermalGradientConfig
from src.entropy.qrng_source import EntropySource, PRNGSource


@dataclass
class ClusterConfig:
    """Configuration for the full LGI cluster."""
    nodes: List[NodeConfig] = None
    hub_address: str = "0.0.0.0"
    backbone: BackboneConfig = None
    gradient: ThermalGradientConfig = None

    def __post_init__(self):
        if self.nodes is None:
            # Default: single-node local testing
            self.nodes = [
                NodeConfig(
                    node_id="local-core",
                    thermal_zone="CORE",
                    hub_address="localhost",
                )
            ]
        if self.backbone is None:
            self.backbone = BackboneConfig()
        if self.gradient is None:
            self.gradient = ThermalGradientConfig()


class LGICluster:
    """
    Manages the full distributed LGI system.
    
    Usage:
        config = ClusterConfig(nodes=[...])
        cluster = LGICluster(config)
        cluster.start(key)
        
        result = cluster.infer(input, key)
        
        cluster.stop()
    """

    def __init__(self, config: ClusterConfig,
                 entropy_source: EntropySource = None):
        self.config = config
        self.entropy_source = entropy_source or PRNGSource()
        self.nodes: Dict[str, LGINode] = {}
        self.hub: Optional[EntropyHub] = None

    def start(self, key: jax.random.PRNGKey):
        """Initialize and connect all nodes."""
        # Start entropy hub
        gradient = ThermalGradient(self.config.gradient)
        self.hub = EntropyHub(
            config=self.config.backbone,
            entropy_source=self.entropy_source,
            gradient=gradient,
        )
        self.hub.start()

        # Initialize nodes
        keys = jax.random.split(key, len(self.config.nodes))
        for i, node_config in enumerate(self.config.nodes):
            node = LGINode(node_config)
            node.initialize(keys[i])
            node.connect()
            self.nodes[node_config.node_id] = node

        print(f"\n[CLUSTER] Started with {len(self.nodes)} nodes")

    def stop(self):
        """Shut down all nodes and the hub."""
        for node in self.nodes.values():
            node.disconnect()
        if self.hub:
            self.hub.stop()
        print("[CLUSTER] Stopped")

    def infer(self, x: jnp.ndarray, *,
              key: jax.random.PRNGKey,
              pipeline: List[str] = None) -> dict:
        """
        Run inference through the cluster.
        
        Args:
            x: Input tensor
            key: PRNG key
            pipeline: List of node IDs to route through.
                      If None, uses all nodes in zone order.
                      
        Returns:
            Final output and aggregated diagnostics
        """
        if pipeline is None:
            # Default: route through zones in order
            zone_order = {"CORE": 0, "MID": 1, "EDGE": 2}
            pipeline = sorted(
                self.nodes.keys(),
                key=lambda nid: zone_order.get(
                    self.nodes[nid].config.thermal_zone, 1
                )
            )

        current_input = x
        results = []

        for i, node_id in enumerate(pipeline):
            node = self.nodes[node_id]
            step_key = jax.random.fold_in(key, i)
            result = node.infer(
                current_input, key=step_key, return_diagnostics=True
            )
            results.append(result)
            current_input = result['output']

        return {
            'output': current_input,
            'pipeline': pipeline,
            'steps': results,
            'total_time_ms': sum(r['inference_time_ms'] for r in results),
        }

    def get_status(self) -> dict:
        """Get cluster-wide status."""
        return {
            'num_nodes': len(self.nodes),
            'nodes': {
                nid: node.get_status()
                for nid, node in self.nodes.items()
            },
            'gradient': self.hub.gradient.get_status() if self.hub else None,
        }


# =============================================================================
# Preset configurations for common setups
# =============================================================================

def single_node_config() -> ClusterConfig:
    """Single-node config for local development on 5090."""
    return ClusterConfig(
        nodes=[
            NodeConfig(
                node_id="local-5090",
                thermal_zone="CORE",
                state_dim=16,
                hidden_dim=64,
            ),
        ],
    )


def home_cluster_config() -> ClusterConfig:
    """Full home cluster configuration."""
    return ClusterConfig(
        nodes=[
            NodeConfig(
                node_id="threadripper-5090",
                thermal_zone="CORE",
                hub_address="localhost",
                state_dim=32,
                hidden_dim=128,
            ),
            NodeConfig(
                node_id="xeon-3060",
                thermal_zone="MID",
                hub_address="192.168.1.100",  # Update with actual IP
                state_dim=32,
                hidden_dim=128,
            ),
            NodeConfig(
                node_id="ryzen-4070",
                thermal_zone="MID",
                hub_address="192.168.1.100",
                state_dim=32,
                hidden_dim=128,
            ),
            NodeConfig(
                node_id="ryzen-a2000",
                thermal_zone="EDGE",
                hub_address="192.168.1.100",
                state_dim=32,
                hidden_dim=64,
            ),
        ],
    )
