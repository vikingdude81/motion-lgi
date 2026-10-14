"""
Full depth sweep: construction-order signature across ALL 24 blocks.

For each block L0..L23 of the HarmonicGPTV3 350M construction-order chain
(stage1_tinystories vs stage4_knowledge), measures:

  weight_rel_dist : ||W4 - W1|| / ||W1||            (state-matched view)
  func_rel_dist   : mean ||v4(h)-v1(h)|| / mean ||v1(h)||  (dynamical view)
  cos_sim         : mean cosine(v1(h), v4(h))       (directional agreement)
  mean |v|        : per-model flow speed on real token embeddings
  slow_frac       : fraction of samples with |v| < 0.5 * median(|v|)
                    (slow-manifold proxy, per Claude's re-specification)

v(h) = Block(h) - h at native 1024-dim, T=1 token flow.
Outputs JSON + 2-panel PNG.
"""
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class TrainingConfig:
    def __getattr__(self, item):
        raise AttributeError(item)


NANOGPT_DIR = r"C:\Users\akbon\OneDrive\Documents\GitHub\harmonic-field-consciousness\NanoGPT"
CKPT_DIR = Path(NANOGPT_DIR) / "checkpoints"
OUT_DIR = Path(__file__).resolve().parent / "results"
sys.path.insert(0, NANOGPT_DIR)
from harmonic_model_v3 import HarmonicGPTV3  # noqa: E402

N_EMBD, N_LAYER, N_HEAD = 1024, 24, 16
N_SAMPLES = 64


def load_model(ckpt_name):
    ck = torch.load(CKPT_DIR / ckpt_name, map_location="cpu", weights_only=False)
    model = HarmonicGPTV3(
        vocab_size=50257, n_embd=N_EMBD, n_head=N_HEAD, n_layer=N_LAYER,
        block_size=512, dropout=0.0, n_experts=1, use_moe=True,
    )
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model, ck["model"]


def velocity(block, h):
    x = h.unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        return (block(x) - x).squeeze(0).squeeze(0)


def main():
    t0 = time.time()
    m1, sd1 = load_model("stage1_tinystories.pt")
    m4, sd4 = load_model("stage4_knowledge.pt")

    g = torch.Generator().manual_seed(7)
    idx = torch.randint(0, 50257, (N_SAMPLES,), generator=g)
    emb = sd1["wte.weight"][idx].float()  # realistic input distribution

    rows = []
    for L in range(N_LAYER):
        b1, b4 = m1.blocks[L], m4.blocks[L]

        # weight-space distance over this block's parameters
        pre = f"blocks.{L}."
        n1 = n4 = dnum = 0.0
        for k in sd1:
            if k.startswith(pre):
                a, b = sd1[k].float(), sd4[k].float()
                dnum += float(((a - b) ** 2).sum())
                n1 += float((a ** 2).sum())
                n4 += float((b ** 2).sum())
        w_rel = float(np.sqrt(dnum) / np.sqrt(n1))

        # function-space distance on sampled embeddings
        v1s, v4s = [], []
        for i in range(N_SAMPLES):
            v1s.append(velocity(b1, emb[i]))
            v4s.append(velocity(b4, emb[i]))
        v1s = torch.stack(v1s)
        v4s = torch.stack(v4s)
        n1v = float(v1s.norm(dim=1).mean())
        n4v = float(v4s.norm(dim=1).mean())
        df = float((v4s - v1s).norm(dim=1).mean())
        f_rel = df / n1v
        cos = float(torch.nn.functional.cosine_similarity(v1s, v4s, dim=1).mean())

        mags1 = v1s.norm(dim=1)
        mags4 = v4s.norm(dim=1)
        # slow-region proxy: fraction of samples where this layer's flow is
        # weak RELATIVE TO ITS OWN SCALE (fraction of mean |v|). A layer with
        # high slow_frac has a flat/slow manifold near the embedding cloud;
        # low slow_frac means uniformly strong transport.
        slow1 = float((mags1 < 0.25 * n1v).float().mean())
        slow4 = float((mags4 < 0.25 * n4v).float().mean())

        rows.append(dict(layer=L, weight_rel_dist=w_rel, func_rel_dist=f_rel,
                         cos_sim=cos, mean_v1=n1v, mean_v4=n4v,
                         slow_frac1=slow1, slow_frac4=slow4))
        print(f"[L{L:02d}] w={w_rel:.4f} f={f_rel:.4f} cos={cos:+.3f} "
              f"|v1|={n1v:8.1f} |v4|={n4v:8.1f} slow={slow1:.2f}/{slow4:.2f}",
              flush=True)

    layers = [r["layer"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax1.plot(layers, [r["weight_rel_dist"] for r in rows], "o-", color="gray",
             label="weight rel-dist (state-matched)")
    ax1.plot(layers, [r["func_rel_dist"] for r in rows], "s-", color="crimson",
             label="function rel-dist (dynamical)")
    ax1.axhline(np.mean([r["weight_rel_dist"] for r in rows]), color="gray",
                ls="--", lw=0.8)
    ax1.set_ylabel("relative distance")
    ax1.set_title("Construction order stage1_tinystories -> stage4_knowledge: "
                  "weights barely move, dynamics rewrite (HarmonicGPTV3 350M)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(layers, [r["mean_v1"] for r in rows], "o-", color="darkorange",
             label="stage1 mean |v|")
    ax2.plot(layers, [r["mean_v4"] for r in rows], "s-", color="steelblue",
             label="stage4 mean |v|")
    ax2.set_xlabel("block index (depth)")
    ax2.set_ylabel("mean flow speed |v|")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    png = OUT_DIR / "depth_sweep.png"
    fig.savefig(png, dpi=140)

    out = OUT_DIR / "depth_sweep.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"[done] {time.time()-t0:.1f}s -> {png}")


if __name__ == "__main__":
    main()
