"""
Trajectory Diagnostics: Logging and visualization for inference trajectories.

Provides tools to:
    - Log trajectory data during inference
    - Visualize 2D/3D trajectories with attractor basins
    - Plot thermostat ξ dynamics over time
    - Compare QRNG vs PRNG trajectory statistics
"""

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from typing import Dict, List, Optional
from pathlib import Path
import json
import time


class TrajectoryLogger:
    """
    Logs trajectory data for analysis.
    
    Collects:
        - Hidden state trajectories h(t)
        - Thermostat ξ(t) over time
        - Kinetic energy KE(t) 
        - Decision point locations (high curvature)
    """

    def __init__(self, save_dir: str = "./logs"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.runs: List[Dict] = []

    def log_run(self, diagnostics: dict, label: str = "",
                metadata: dict = None):
        """Log a single inference run's diagnostics."""
        entry = {
            "timestamp": time.time(),
            "label": label,
            "final_xi": diagnostics.get("final_xi", 0),
            "final_ke": diagnostics.get("final_ke", 0),
            "thermal_zone": diagnostics.get("thermal_zone", "unknown"),
        }
        if metadata:
            entry.update(metadata)

        # Store numpy arrays separately (not JSON-serializable)
        if "h_trajectory" in diagnostics:
            entry["_h_traj"] = np.array(diagnostics["h_trajectory"])
        if "xi_trajectory" in diagnostics:
            entry["_xi_traj"] = np.array(diagnostics["xi_trajectory"])
        if "kinetic_energy" in diagnostics:
            entry["_ke_traj"] = np.array(diagnostics["kinetic_energy"])

        self.runs.append(entry)

    def save(self, filename: str = "trajectory_log.npz"):
        """Save logged data to disk."""
        arrays = {}
        metadata = []
        for i, run in enumerate(self.runs):
            meta = {k: v for k, v in run.items() if not k.startswith("_")}
            metadata.append(meta)
            for k, v in run.items():
                if k.startswith("_"):
                    arrays[f"run{i}_{k[1:]}"] = v

        np.savez(
            self.save_dir / filename,
            metadata=json.dumps(metadata),
            **arrays
        )
        print(f"Saved {len(self.runs)} trajectory runs to {self.save_dir / filename}")


def plot_trajectories_2d(trajectories: List[np.ndarray],
                         labels: Optional[List[int]] = None,
                         title: str = "Inference Trajectories",
                         save_path: str = None):
    """
    Plot 2D trajectories showing flow through state space.
    
    Each trajectory is colored by time: blue (start) → red (end).
    This visualizes how inference "flows" from input to output.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    cmap = plt.cm.coolwarm

    for i, traj in enumerate(trajectories):
        # Only plot first 2 dims (PCA if higher-dimensional)
        points = traj[:, :2] if traj.shape[1] > 2 else traj
        segments = np.stack([points[:-1], points[1:]], axis=1)

        # Color by time
        colors = np.linspace(0, 1, len(segments))
        lc = LineCollection(segments, cmap=cmap, alpha=0.6, linewidth=1.5)
        lc.set_array(colors)
        ax.add_collection(lc)

        # Mark start and end
        color = f"C{labels[i] if labels else i}"
        ax.plot(*points[0], 'o', color=color, markersize=8, zorder=5)
        ax.plot(*points[-1], 's', color=color, markersize=8, zorder=5)

    ax.set_title(title)
    ax.set_xlabel("State dim 0")
    ax.set_ylabel("State dim 1")
    ax.autoscale()
    ax.set_aspect('equal')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    plt.show()


def plot_thermostat_dynamics(xi_trajectories: List[np.ndarray],
                             ke_trajectories: List[np.ndarray],
                             kT_target: float = 0.1,
                             labels: List[str] = None,
                             save_path: str = None):
    """
    Plot thermostat ξ and kinetic energy over inference time.
    
    Key things to verify:
        1. ξ self-regulates (rises when oscillating, drops when settled)
        2. KE converges toward kT_target
        3. No meta-oscillation of ξ itself (would mean Q is too small)
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for i, (xi, ke) in enumerate(zip(xi_trajectories, ke_trajectories)):
        t = np.linspace(0, 1, len(xi))
        label = labels[i] if labels else f"Run {i}"
        ax1.plot(t, xi, alpha=0.7, label=label)
        ax2.plot(t, ke, alpha=0.7, label=label)

    ax1.set_ylabel("ξ (friction)")
    ax1.set_title("Nosé-Hoover Thermostat Dynamics")
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_ylabel("Kinetic Energy |ḣ|²")
    ax2.set_xlabel("Inference Time t")
    ax2.axhline(y=kT_target, color='r', linestyle='--', alpha=0.5,
                label=f"kT_target = {kT_target}")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_thermal_zone_comparison(zone_diagnostics: Dict[str, dict],
                                 save_path: str = None):
    """
    Compare behavior across thermal zones.
    
    Shows how CORE/MID/EDGE zones produce different trajectory
    characteristics — wider exploration vs tighter convergence.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    zone_colors = {"CORE": "red", "MID": "orange", "EDGE": "blue"}

    for ax, (zone, diag) in zip(axes, zone_diagnostics.items()):
        color = zone_colors.get(zone, "gray")

        if "_ke_traj" in diag:
            t = np.linspace(0, 1, len(diag["_ke_traj"]))
            ax.plot(t, diag["_ke_traj"], color=color, alpha=0.7)
            ax.fill_between(t, 0, diag["_ke_traj"], color=color, alpha=0.1)

        ax.set_title(f"{zone} Zone")
        ax.set_xlabel("Time")
        ax.set_ylabel("Kinetic Energy")
        ax.set_ylim(bottom=0)

    plt.suptitle("Thermal Zone Kinetic Energy Profiles")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
