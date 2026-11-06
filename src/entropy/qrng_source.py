"""
Entropy Sources: QRNG and PRNG backends for the stochastic noise.

Stage 3: Start with PRNG (mathematically identical to QRNG for validation)
Stage 4: Swap to actual QRNG and test Entropic Bridge hypothesis

The key question: does genuine quantum noise produce measurably
different trajectory statistics than deterministic PRNG?

This module provides a unified interface so the rest of the system
doesn't need to know which source is active.
"""

import json
import glob
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, List, Union, TYPE_CHECKING
from pathlib import Path

if TYPE_CHECKING:
    import jax  # only referenced in the "jax.random.PRNGKey" string annotation


class EntropySource(ABC):
    """Abstract base class for entropy sources."""

    @abstractmethod
    def generate(self, shape: tuple, dtype=np.float32) -> np.ndarray:
        """Generate entropy array of given shape, uniform in [-1, 1]."""
        ...

    @abstractmethod
    def name(self) -> str:
        """Human-readable name for logging."""
        ...

    @property
    def is_quantum(self) -> bool:
        """Whether this source produces genuine quantum randomness."""
        return False


class PRNGSource(EntropySource):
    """
    NumPy PRNG entropy source.
    
    Deterministic — same seed produces same sequence.
    Use for Stage 3 validation and reproducible experiments.
    """
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self._seed = seed

    def generate(self, shape: tuple, dtype=np.float32) -> np.ndarray:
        return self.rng.uniform(-1, 1, size=shape).astype(dtype)

    def name(self) -> str:
        return f"PRNG(seed={self._seed})"


class QRNGFileSource(EntropySource):
    """
    QRNG entropy from a pre-generated file.
    
    For use with hardware QRNG devices that dump entropy to disk.
    Reads from a binary file of raw float32 values.
    
    Compatible with your Entropic Bridge setup — just point it
    at the HWRNG output file.
    """
    def __init__(self, filepath: str, loop: bool = True):
        self.filepath = Path(filepath)
        self.loop = loop
        self._offset = 0

        if not self.filepath.exists():
            raise FileNotFoundError(
                f"QRNG file not found: {filepath}. "
                "Generate with your HWRNG device first."
            )

        self._data = np.fromfile(filepath, dtype=np.float32)
        if self._data.max() > 1.0 or self._data.min() < -1.0:
            # Normalize to [-1, 1] if raw bytes
            self._data = (self._data - self._data.mean()) / (self._data.std() + 1e-8)
            self._data = np.clip(self._data, -1, 1)

    def generate(self, shape: tuple, dtype=np.float32) -> np.ndarray:
        n_needed = int(np.prod(shape))
        if self._offset + n_needed > len(self._data):
            if self.loop:
                self._offset = 0
            else:
                raise RuntimeError("QRNG file exhausted and loop=False")

        chunk = self._data[self._offset:self._offset + n_needed]
        self._offset += n_needed
        return chunk.reshape(shape).astype(dtype)

    def name(self) -> str:
        return f"QRNG(file={self.filepath.name})"

    @property
    def is_quantum(self) -> bool:
        return True


class QRNGNetworkSource(EntropySource):
    """
    QRNG entropy received via ZMQ from the entropy hub.
    
    This is the "subscriber" side of the ZMQ entropy backbone.
    It receives pre-shaped entropy packets from the hub node
    (which has the actual QRNG device attached).
    
    See zmq_backbone.py for the hub/subscriber setup.
    """
    def __init__(self, buffer_size: int = 1024 * 1024):
        self._buffer = np.zeros(buffer_size, dtype=np.float32)
        self._write_pos = 0
        self._read_pos = 0
        self._buffer_size = buffer_size

    def ingest(self, data: np.ndarray):
        """Called by ZMQ subscriber to push new entropy into buffer."""
        flat = data.flatten()
        n = len(flat)
        end = self._write_pos + n
        if end <= self._buffer_size:
            self._buffer[self._write_pos:end] = flat
        else:
            # Wrap around
            overflow = end - self._buffer_size
            self._buffer[self._write_pos:] = flat[:n - overflow]
            self._buffer[:overflow] = flat[n - overflow:]
        self._write_pos = end % self._buffer_size

    def generate(self, shape: tuple, dtype=np.float32) -> np.ndarray:
        n_needed = int(np.prod(shape))
        # Read from ring buffer
        if self._read_pos + n_needed <= self._buffer_size:
            chunk = self._buffer[self._read_pos:self._read_pos + n_needed].copy()
        else:
            part1 = self._buffer[self._read_pos:].copy()
            part2_len = n_needed - len(part1)
            part2 = self._buffer[:part2_len].copy()
            chunk = np.concatenate([part1, part2])
        self._read_pos = (self._read_pos + n_needed) % self._buffer_size
        return chunk.reshape(shape).astype(dtype)

    def name(self) -> str:
        return "QRNG(network/ZMQ)"

    @property
    def is_quantum(self) -> bool:
        return True


# Helios source names that are genuine quantum hardware
_QUANTUM_SOURCES = {
    "quantum_hardware_256bit",
    "anu_qrng_vacuum_fluctuation",
    "ibm_quantum_superconducting",
    "outshift_qrng_api",
}


class QRNGJsonSource(EntropySource):
    """
    QRNG entropy from helios-trajectory-analysis JSON stream files.

    Reads the ``floats`` field (values in [0, 1]) from one or more JSON
    stream files and rescales to [-1, 1] for injection into the SDE.

    Supports glob patterns so the full QHW corpus can be loaded at once:

        QRNGJsonSource("path/to/qrng_streams/qrng_stream_qhw_*.json")
        QRNGJsonSource("path/to/qrng_streams/anuqrngvacuumfl_*.json")

    When the loaded pool is exhausted it loops back to the start (loop=True)
    or raises RuntimeError (loop=False).
    """

    def __init__(self, path: Union[str, Path], loop: bool = True):
        pattern = str(path)
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(
                f"No JSON stream files found matching: {pattern}"
            )

        floats_pool: List[float] = []
        detected_source: Optional[str] = None

        for fp in files:
            with open(fp, "r") as fh:
                d = json.load(fh)
            floats_pool.extend(d.get("floats", []))
            if detected_source is None:
                detected_source = d.get("source", "unknown")

        # Rescale [0, 1] → [-1, 1]
        self._data = (2.0 * np.array(floats_pool, dtype=np.float32) - 1.0)
        self._offset = 0
        self._loop = loop
        self._source_name = detected_source or "unknown"
        self._n_files = len(files)

    def generate(self, shape: tuple, dtype=np.float32) -> np.ndarray:
        n_needed = int(np.prod(shape))
        if self._offset + n_needed > len(self._data):
            if self._loop:
                self._offset = 0
            else:
                raise RuntimeError(
                    f"QRNGJsonSource exhausted ({len(self._data)} floats, "
                    f"loop=False)"
                )
        chunk = self._data[self._offset : self._offset + n_needed]
        self._offset += n_needed
        return chunk.reshape(shape).astype(dtype)

    def name(self) -> str:
        return f"QRNG(json/{self._source_name}, {self._n_files} files, {len(self._data)} samples)"

    @property
    def is_quantum(self) -> bool:
        return self._source_name in _QUANTUM_SOURCES

    @property
    def n_samples(self) -> int:
        return len(self._data)


# =============================================================================
# QRNG → JAX PRNGKey bridge
# =============================================================================

def qrng_to_jax_key(source: EntropySource) -> "jax.random.PRNGKey":
    """
    Derive a JAX PRNGKey seeded from quantum entropy.

    Consumes 8 floats from the source, packs them as bytes, hashes
    with xxhash-style folding to produce two uint32 values, and wraps
    them as a JAX key.  This is the bridge point where quantum randomness
    enters the diffrax VirtualBrownianTree.

    Args:
        source: Any EntropySource (QRNGJsonSource, QRNGFileSource, etc.)

    Returns:
        jax.random.PRNGKey — seeded from ``source``
    """
    import jax
    raw = source.generate((8,))                       # 8 floats from QRNG
    raw_bytes = raw.tobytes()                          # 32 bytes
    # Fold 32 bytes → two uint32 seeds via simple FNV-1a mixing
    seed_a, seed_b = _fold_bytes_to_uint32_pair(raw_bytes)
    return jax.random.PRNGKey(int(seed_a) ^ (int(seed_b) << 1))


def _fold_bytes_to_uint32_pair(data: bytes):
    """FNV-1a fold of arbitrary bytes → (uint32, uint32)."""
    FNV_PRIME = 16777619
    FNV_MASK = 0xFFFFFFFF

    h1 = 2166136261
    h2 = 2166136261 ^ 0xDEADBEEF

    for i, b in enumerate(data):
        if i % 2 == 0:
            h1 = ((h1 ^ b) * FNV_PRIME) & FNV_MASK
        else:
            h2 = ((h2 ^ b) * FNV_PRIME) & FNV_MASK
    return np.uint32(h1), np.uint32(h2)


# =============================================================================
# Entropic Bridge: Statistical comparison of QRNG vs PRNG
# =============================================================================

def compare_entropy_sources(source_a: EntropySource, source_b: EntropySource,
                            n_samples: int = 10000, dim: int = 16):
    """
    Compare two entropy sources statistically.
    
    This is the core of the Entropic Bridge hypothesis test.
    Run the same SDE with two different noise sources and compare
    the trajectory distributions using Mann-Whitney U.
    
    Args:
        source_a: First entropy source (e.g., PRNG)
        source_b: Second entropy source (e.g., QRNG)
        n_samples: Number of samples to generate
        dim: Dimension of each sample
        
    Returns:
        Dict with statistical comparison results
    """
    from scipy import stats

    samples_a = source_a.generate((n_samples, dim))
    samples_b = source_b.generate((n_samples, dim))

    results = {
        "source_a": source_a.name(),
        "source_b": source_b.name(),
        "n_samples": n_samples,
        "dim": dim,
    }

    # Per-dimension Mann-Whitney U test
    u_stats = []
    p_values = []
    for d in range(dim):
        u, p = stats.mannwhitneyu(
            samples_a[:, d], samples_b[:, d],
            alternative='two-sided'
        )
        u_stats.append(u)
        p_values.append(p)

    results["mann_whitney_u"] = u_stats
    results["p_values"] = p_values
    results["significant_dims"] = sum(1 for p in p_values if p < 0.05)
    results["mean_p"] = float(np.mean(p_values))

    # Autocorrelation comparison (PRNG has structure, QRNG shouldn't)
    for name, samples in [("a", samples_a), ("b", samples_b)]:
        flat = samples.flatten()
        autocorr = np.correlate(flat[:1000] - flat[:1000].mean(),
                                flat[:1000] - flat[:1000].mean(),
                                mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        autocorr /= autocorr[0]
        results[f"autocorr_lag1_{name}"] = float(autocorr[1])
        results[f"autocorr_lag10_{name}"] = float(autocorr[10])

    return results
