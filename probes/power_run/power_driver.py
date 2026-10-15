#!/usr/bin/env python3
"""
Sharded, resumable power-run driver for the xi-friction 2x2 (bearer x stream) experiment.

Design contract: you provide a SIM MODULE (the original friction code, adapted)
that exposes:

    def measure_pair(spec: dict, device: str) -> dict:
        # spec = one row of the manifest, e.g.
        #   {"pair_id": "b1_self_0042", "bearer": "b1", "stream": "self", "seed": 42, ...}
        # returns a dict that MUST contain at least:
        #   {"pair_id":..., "bearer":..., "stream":..., "seed":..., "xi": <float>}
        # plus any extra fields you want preserved (friction events, diagnostics).

    # OPTIONAL, strongly preferred for GPU:
    def measure_pairs_batch(specs: list[dict], device: str) -> list[dict]:
        # vectorized across pairs (batched ODE integration). If present and
        # --batch is passed, the driver feeds whole shards in one call.

Usage:
    python power_driver.py --sim my_sim_module --manifest pairs.csv --shard 0 --nshards 48 --device cuda
    python power_driver.py --sim my_sim_module --manifest pairs.csv --all --nshards 48 --device cpu --workers 12

Resume: completed pair_ids are read from existing shard JSONL files and skipped.
"""
import argparse
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor


def load_done(outdir):
    done = set()
    for fn in os.listdir(outdir):
        if fn.endswith(".jsonl"):
            with open(os.path.join(outdir, fn)) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        done.add(json.loads(line)["pair_id"])
                    except (json.JSONDecodeError, KeyError):
                        pass  # tolerate truncated last line from a crash
    return done


def shard_ids(manifest_ids, shard, nshards):
    return [pid for i, pid in enumerate(manifest_ids) if i % nshards == shard]


def read_manifest(path):
    import csv
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            # coerce numeric-looking fields
            for k, v in list(row.items()):
                try:
                    row[k] = int(v)
                except (ValueError, TypeError):
                    try:
                        row[k] = float(v)
                    except (ValueError, TypeError):
                        pass
            rows.append(row)
    return rows


def run_shard(args, shard):
    sim = importlib.import_module(args.sim)
    rows = read_manifest(args.manifest)
    ids = shard_ids([r["pair_id"] for r in rows], shard, args.nshards)
    rows = [r for r in rows if r["pair_id"] in set(ids)]
    done = load_done(args.outdir)
    rows = [r for r in rows if r["pair_id"] not in done]
    if not rows:
        return shard, 0, 0.0

    outpath = os.path.join(args.outdir, f"shard_{shard:03d}.jsonl")
    t0 = time.time()
    n = 0
    with open(outpath, "a", buffering=1) as out:
        if args.batch and hasattr(sim, "measure_pairs_batch"):
            for i in range(0, len(rows), args.batch):
                chunk = rows[i : i + args.batch]
                for rec in sim.measure_pairs_batch(chunk, args.device):
                    out.write(json.dumps(rec) + "\n")
                    n += 1
        else:
            if args.batch:
                print(f"[shard {shard}] sim has no measure_pairs_batch; falling back to per-pair", flush=True)
            for spec in rows:
                rec = sim.measure_pair(spec, args.device)
                out.write(json.dumps(rec) + "\n")
                n += 1
    dt = time.time() - t0
    return shard, n, dt


def _worker(args_shard):
    return run_shard(*args_shard)


def benchmark(args):
    """Time 8 pairs on cuda vs cpu (per-pair path) and print the winner."""
    sim = importlib.import_module(args.sim)
    rows = read_manifest(args.manifest)[:8]
    results = {}
    for dev in ["cuda", "cpu"]:
        if dev == "cuda":
            try:
                import torch
                if not torch.cuda.is_available():
                    print("cuda not available, skipping")
                    continue
            except ImportError:
                print("torch not installed, skipping cuda bench")
                continue
        t0 = time.time()
        if hasattr(sim, "measure_pairs_batch"):
            sim.measure_pairs_batch(rows, dev)
        else:
            for r in rows:
                sim.measure_pair(r, dev)
        results[dev] = time.time() - t0
        print(f"bench 8 pairs on {dev}: {results[dev]:.1f}s", flush=True)
    if len(results) == 2:
        best = min(results, key=results.get)
        print(f"RECOMMEND device={best} ({results[best]/results['cpu']:.2f}x of cpu per-pair)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, help="importable module name exposing measure_pair(spec, device)")
    ap.add_argument("--manifest", required=True, help="CSV with pair_id,bearer,stream,seed,... columns")
    ap.add_argument("--outdir", default="power_results")
    ap.add_argument("--shard", type=int)
    ap.add_argument("--nshards", type=int, default=48)
    ap.add_argument("--all", action="store_true", help="run all shards (CPU multiprocess)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="auto", choices=["cuda", "cpu", "auto"])
    ap.add_argument("--batch", type=int, default=0, help="pairs per batched call (GPU path)")
    ap.add_argument("--bench", action="store_true", help="benchmark 8 pairs cuda vs cpu and exit")
    args = ap.parse_args()

    if args.device == "auto":
        try:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            args.device = "cpu"
    print(f"device={args.device}", flush=True)

    os.makedirs(args.outdir, exist_ok=True)
    if args.bench:
        sys.exit(benchmark(args))

    rows = read_manifest(args.manifest)
    ids = [r["pair_id"] for r in rows]
    done = load_done(args.outdir)
    remaining = [i for i in ids if i not in done]
    print(f"manifest={len(ids)} done={len(ids)-len(remaining)} remaining={len(remaining)}", flush=True)

    if args.all:
        todo = [s for s in range(args.nshards)
                if any(pid in set(remaining) for pid in shard_ids(ids, s, args.nshards))]
        if args.device == "cuda" and args.workers > 1:
            print("WARNING: >1 worker on cuda will contend for VRAM; prefer --workers 1 --batch 64 on GPU", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for shard, n, dt in ex.map(_worker, [(args, s) for s in todo]):
                print(f"[shard {shard:03d}] {n} pairs in {dt:.0f}s ({dt/max(n,1):.1f}s/pair)", flush=True)
        print(f"ALL DONE in {time.time()-t0:.0f}s", flush=True)
    else:
        if args.shard is None:
            ap.error("--shard N required unless --all")
        shard, n, dt = run_shard(args, args.shard)
        print(f"[shard {shard:03d}] {n} pairs in {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
