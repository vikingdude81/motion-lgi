"""Steady-state throughput (model already loaded): GPU batched vs the same port on CPU.
Reports seconds per offset (= 4 pairs = 32 xi solves x 100 Tsit5 steps) and extrapolates the full run."""
import time

import numpy as np
import torch

import xi_sim as X

X.setup_numerics()
cell = "s4w"
_, ckpt, bin_name = X.CELLS[cell]
stream = X.get_stream(bin_name)
offs_all = X.offsets_for(bin_name, 8 + 96)[8:]
TOTAL_OFFSETS = 4 * 96


def timed(device, n, chunk):
    m = X.load_model(ckpt, device)
    X.compute_offsets(m, stream, offs_all[:2], device, chunk=chunk)       # warmup / kernel compile
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    X.compute_offsets(m, stream, offs_all[:n], device, chunk=chunk)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    return dt, dt / n


for chunk in (8, 24, 48, 96):
    dt, per = timed("cuda", 96, chunk)
    print(f"GPU chunk={chunk:3d}: 96 offsets in {dt:6.1f}s = {per:.3f} s/offset "
          f"-> full run ({TOTAL_OFFSETS} offsets) ~{per * TOTAL_OFFSETS / 60:.1f} min", flush=True)
print("peak GPU mem GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))

dt, per = timed("cpu", 4, 4)
print(f"CPU (same port, torch CPU, {torch.get_num_threads()} threads): 4 offsets in {dt:.1f}s = {per:.2f} s/offset "
      f"-> full run ~{per * TOTAL_OFFSETS / 3600:.1f} h")
