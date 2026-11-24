# -*- coding: utf-8 -*-
"""L5-DEV bearer surgery battery (see PRE_REG.md, same directory).

Applies the pre-registered arms (present/erased/sham/random/xplant) to the
M3_grown_in and M2b_adapted_retrofit checkpoints produced by
run_l5_construction_order.py, and writes paired per-sample NLL arrays plus
derived metrics to <out_dir>/battery.json.

Usage:
  python devcohort_battery.py --results_dir <seed_out_dir> --device cuda [--max_val 1000]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
L5 = Path(r"C:/Users/akbon/AppData/Local/hermes/workspace/consciousness_research/l5_experiment")
REPO = Path(r"C:/Users/akbon/OneDrive/Documents/GitHub/harmonic-field-consciousness"
            "/NanoGPT/spectral_transformer")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(L5))

from language_dataset import LanguageConfig, TinyStoriesDataset
from spectral_model import SpectralConfig
from sediment_channel import L5Transformer

MEM_RANK, MEM_SLOTS = 64, 512


def build_model(ck, device):
    cfg = ck["config"]
    spec = SpectralConfig(
        vocab_size=cfg["vocab_size"], n_embd=cfg["n_embd"], n_head=cfg["n_head"],
        n_layer=cfg["n_layer"], block_size=cfg["block_size"],
        dropout=cfg.get("dropout", 0.1), use_grl=False, grl_layers=None,
        max_forbidden_rank=cfg.get("max_forbidden_rank", 16))
    m = L5Transformer(spec, use_memory=ck["use_memory"],
                      mem_rank=MEM_RANK, mem_slots=MEM_SLOTS, mem_mode="sediment")
    m.load_state_dict(ck["model_state_dict"])
    return m.to(device)


@torch.no_grad()
def per_sample_nll(model, ds, device, max_samples, batch_size=32):
    model.eval()
    nlls = []
    n = min(len(ds), max_samples)
    for start in range(0, n, batch_size):
        xs, ys = [], []
        for i in range(start, min(start + batch_size, n)):
            item = ds[i]
            xs.append(item[0]); ys.append(item[1])
        x = torch.stack(xs).to(device); y = torch.stack(ys).to(device)
        logits, _ = model(x)
        losses = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1),
            ignore_index=-100, reduction="none").reshape(y.shape)
        mask = (y != -100).float()
        per = (losses * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        nlls.extend(per.cpu().tolist())
    return np.array(nlls)


def table_of(model):
    ch = model.memory
    return {"keys": ch.keys.detach().clone(), "vals": ch.vals.detach().clone(),
            "gate": float(ch.gate.item()), "n_written": int(ch.n_written.item())}


def set_table(model, keys, vals):
    with torch.no_grad():
        model.memory.keys.copy_(keys)
        model.memory.vals.copy_(vals)


def battery_arm(model, ds, device, max_val):
    """Run all arms on one model; returns dict of per-sample arrays + stats."""
    out = {}
    orig = table_of(model)
    zero = torch.zeros_like(orig["keys"])
    out["present"] = per_sample_nll(model, ds, device, max_val)
    set_table(model, zero, torch.zeros_like(orig["vals"]))
    out["erased"] = per_sample_nll(model, ds, device, max_val)
    # sham: restore original
    set_table(model, orig["keys"], orig["vals"])
    out["sham"] = per_sample_nll(model, ds, device, max_val)
    # random: content-free noise at record scale
    g = torch.Generator(device=orig["keys"].device).manual_seed(999)
    dev_k = orig["keys"].device
    rk = torch.randn(orig["keys"].shape, generator=g, device=dev_k) * orig["keys"].std()
    rv = torch.randn(orig["vals"].shape, generator=g, device=dev_k) * orig["keys"].std()
    set_table(model, rk.to(device), rv.to(device))
    out["random"] = per_sample_nll(model, ds, device, max_val)
    # restore for downstream stats
    set_table(model, orig["keys"], orig["vals"])
    out["table_stats"] = {k: (v if not torch.is_tensor(v) else
                              {"shape": list(v.shape), "std": float(v.std()),
                               "absmean": float(v.abs().mean())})
                          for k, v in orig.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_val", type=int, default=1000)
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    rd = Path(args.results_dir)

    cfg_data = LanguageConfig(max_stories=10000, poison_fraction=0.0, block_size=256)
    _, val_dl = TinyStoriesDataset.create_dataloaders(cfg_data, batch_size=32)
    ds = val_dl.dataset

    ck3 = rd / "M3_grown_in" / "best_model.pt"
    ck2b = rd / "M2b_adapted_retrofit" / "best_model.pt"
    if not (ck3.exists() and ck2b.exists()):
        print(f"[battery] missing checkpoints in {rd}", flush=True)
        sys.exit(2)

    t0 = time.time()
    m3 = build_model(torch.load(ck3, weights_only=False, map_location=dev), dev)
    m2b = build_model(torch.load(ck2b, weights_only=False, map_location=dev), dev)

    b3 = battery_arm(m3, ds, dev, args.max_val)
    b2b = battery_arm(m2b, ds, dev, args.max_val)

    # transplants: content only
    t3, t2b = table_of(m3), table_of(m2b)
    set_table(m2b, t3["keys"], t3["vals"])
    b2b["xplant"] = per_sample_nll(m2b, ds, dev, args.max_val)   # M3 record -> M2b host
    set_table(m3, t2b["keys"], t2b["vals"])
    b3["xplant"] = per_sample_nll(m3, ds, dev, args.max_val)     # M2b record -> M3 host

    def summarize(b, label):
        d = {}
        for arm, arr in b.items():
            if arm == "table_stats":
                d[arm] = arr; continue
            d[arm] = float(arr.mean())
        d["delta_tax"] = d["erased"] - d["present"]
        d["delta_sham"] = d["sham"] - d["present"]
        d["delta_rescue_xplant"] = d["erased"] - d["xplant"]
        d["delta_rescue_random"] = d["erased"] - d["random"]
        d["_arrays"] = {k: v.tolist() for k, v in b.items() if k != "table_stats"}
        print(f"[battery] {label}: present={d['present']:.4f} erased={d['erased']:.4f} "
              f"sham_d={d['delta_sham']:+.6f} xplant={d['xplant']:.4f} "
              f"tax={d['delta_tax']:+.4f} rescue_x={d['delta_rescue_xplant']:+.4f} "
              f"rescue_r={d['delta_rescue_random']:+.4f}", flush=True)
        return d

    result = {"meta": {"results_dir": str(rd), "device": dev,
                       "max_val": args.max_val, "battery_minutes": (time.time()-t0)/60,
                       "protocol": "L5-DEV PRE_REG.md 2026-11-24"},
              "M3": summarize(b3, "M3_grown_in"),
              "M2b": summarize(b2b, "M2b_retrofit")}
    out = rd / "battery.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[battery] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
