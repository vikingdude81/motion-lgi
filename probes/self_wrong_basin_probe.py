"""
Probe #1 — self-vs-wrong basin separation (Bearer hypothesis #1).

Protocol (faithful to constitutive-gpt wrong-bearer):
  context   = 32 tokens from a document stream
  SELF      = the actual next tokens (same-source continuation)
  WRONG     = tokens spliced from a far offset (different document,
              i.e. another instance's record)

The live continuation token flows through ONE transformer block with
frozen-context attention (its query attends to the context keys/values
plus itself; continuation-to-continuation attention is omitted by design).
Context hidden states are causal-invariant to the continuation, so self
and wrong conditions share EXACTLY the same context K/V — only the live
token state differs.

Measures per layer:
  surprise ratio   mean|v_wrong| / mean|v_self|        (all 24 layers)
  separation       d(T)/d(0) of paired self/wrong ODE trajectories
                   >1 = different basins, <1 = same basin   (subset layers)
  xi signature     thermostat xi_final, self vs wrong         (subset layers)

Also runs stage1_tinystories on the tinystories stream for the
construction-order contrast (does the self-advantage depend on
which corpus the bearer was raised on?).

CPU-only, Strata-safe.
"""
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
import diffrax
import equinox as eqx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nanogpt_xi_probe import TrainingConfig  # noqa: F401  (unpickle stub)

NANOGPT_DIR = r"C:\Users\akbon\OneDrive\Documents\GitHub\harmonic-field-consciousness\NanoGPT"
CKPT_DIR = Path(NANOGPT_DIR) / "checkpoints"
DATA_DIR = Path(NANOGPT_DIR) / "data"
OUT_DIR = Path(__file__).resolve().parent / "results"

N_EMBD, N_LAYER, N_HEAD = 1024, 24, 16
HEAD_DIM = N_EMBD // N_HEAD
CTX_LEN = 32
N_POS = 4            # continuation positions used (0..3)
N_PAIRS = 8          # context/wrong splice pairs
SEP_LAYERS = [4, 10, 12, 20]
WRONG_OFFSET = 5000  # splice distance (tokens) — different document


def load_model(ckpt_name):
    ck = torch.load(CKPT_DIR / ckpt_name, map_location="cpu", weights_only=False)
    from harmonic_model_v3 import HarmonicGPTV3
    model = HarmonicGPTV3(
        vocab_size=50257, n_embd=N_EMBD, n_head=N_HEAD, n_layer=N_LAYER,
        block_size=512, dropout=0.0, n_experts=1, use_moe=True,
    )
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


def capture_block_inputs(model, tokens):
    """Forward once; return list of (T, C) block-input states per layer."""
    states = []
    hooks = []
    for blk in model.blocks:
        hooks.append(blk.register_forward_pre_hook(
            lambda _m, inp: states.append(inp[0].detach())))
    x = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return states  # each (1, T, C)


def ctx_qkv(attn, ctx):
    """Precompute context K/V for one block's attention. ctx: (Tc, C)."""
    cn = attn.ln1(ctx) if hasattr(attn, "ln1") else None
    return cn


def ctx_velocity(block, ln1, attn, ffwd, h, ctx_k, ctx_v):
    """Block residual velocity v(h) with frozen context attention.
    h: (C,) live token state; ctx_k/ctx_v: (Tc, nh, hd) frozen."""
    x = h.view(1, 1, N_EMBD)                             # (1, 1, C)
    xn = ln1(x)
    qkv = attn.c_attn(xn)                                # (1, 1, 3C)
    q = qkv[0, :, :N_EMBD].view(1, N_HEAD, HEAD_DIM)
    k = qkv[0, :, N_EMBD:2 * N_EMBD].view(1, N_HEAD, HEAD_DIM)
    v = qkv[0, :, 2 * N_EMBD:].view(1, N_HEAD, HEAD_DIM)
    K = torch.cat([ctx_k, k], dim=0)                     # (Tc+1, nh, hd)
    V = torch.cat([ctx_v, v], dim=0)
    att = torch.einsum("lhd,thd->hlt", q, K) / np.sqrt(HEAD_DIM)
    att = F.softmax(att, dim=-1)
    out = torch.einsum("hlt,thd->lhd", att, V).reshape(1, N_EMBD)
    out = attn.c_proj(out).view(1, 1, N_EMBD)
    x2 = x + out
    x3 = x2 + ffwd(block.ln2(x2))
    return (x3 - x).squeeze(0).squeeze(0)


def make_ctx_cache(model, states, layer):
    """Frozen context K/V at a given block from captured block inputs."""
    blk = model.blocks[layer]
    attn = blk.attn
    cn = blk.ln1(states[layer][0, :CTX_LEN])
    qkv = attn.c_attn(cn)
    k = qkv[:, N_EMBD:2 * N_EMBD].view(CTX_LEN, N_HEAD, HEAD_DIM)
    v = qkv[:, 2 * N_EMBD:].view(CTX_LEN, N_HEAD, HEAD_DIM)
    return k, v


class NativeCtxVF(eqx.Module):
    _f: callable = eqx.field(static=True)

    def __call__(self, t, h, args=None):
        return self._f(h)


def make_native_ctx_vf(model, states, layer):
    blk = model.blocks[layer]
    k_ctx, v_ctx = make_ctx_cache(model, states, layer)

    @torch.no_grad()
    def _torch_v(x_np):
        h = torch.tensor(np.asarray(x_np), dtype=torch.float32)
        out = ctx_velocity(blk, blk.ln1, blk.attn, blk.ffwd, h, k_ctx, v_ctx)
        return out.numpy()

    def forward_fn(x_jax):
        out_shape = jax.ShapeDtypeStruct(x_jax.shape, x_jax.dtype)
        return jax.pure_callback(
            lambda x: jnp.array(_torch_v(np.asarray(x))),
            out_shape,
            x_jax,
            vmap_method="sequential",
        )

    return NativeCtxVF(forward_fn)


def torch_v(model, states, layer, h):
    blk = model.blocks[layer]
    k_ctx, v_ctx = make_ctx_cache(model, states, layer)
    return ctx_velocity(blk, blk.ln1, blk.attn, blk.ffwd, h, k_ctx, v_ctx)


def euler_flow(vf_fn, h0, t1=1.0, dt=0.01):
    h = h0.clone()
    d0 = None
    for _ in range(int(t1 / dt)):
        with torch.no_grad():
            h = h + dt * vf_fn(h)
    return h


def run_pair(model, states_self, states_wrong, layer, pos):
    """Surprise + separation + xi for one (layer, position) pair."""
    blk = model.blocks[layer]
    k_ctx, v_ctx = make_ctx_cache(model, states_self, layer)

    def vf(h):
        return ctx_velocity(blk, blk.ln1, blk.attn, blk.ffwd, h, k_ctx, v_ctx)

    hs = states_self[layer][0, CTX_LEN + pos]
    hw = states_wrong[layer][0, CTX_LEN + pos]
    with torch.no_grad():
        vs, vw = vf(hs), vf(hw)
    speed_s, speed_w = float(vs.norm()), float(vw.norm())

    # separation: paired pure-ODE flow, same frozen context
    hsT, hwT = euler_flow(vf, hs), euler_flow(vf, hw)
    d0 = float((hs - hw).norm())
    dT = float((hsT - hwT).norm())
    sep = dT / max(d0, 1e-8)
    return speed_s, speed_w, sep, d0, dT


def xi_signature(model, states, layer, pos, kT):
    """Thermostat ODE run (sigma=0) for one live token; returns xi_final."""
    vf = make_native_ctx_vf(model, states, layer)
    Q = 0.001 * N_EMBD * kT
    from src.ode.thermostat import ThermostatConfig, NoseHooverDynamics
    drift = NoseHooverDynamics(velocity_field=vf, state_dim=N_EMBD,
        config=ThermostatConfig(kT_target=kT, Q=Q, rayleigh_coeff=0.0))
    blk = model.blocks[layer]
    k_ctx, v_ctx = make_ctx_cache(model, states, layer)
    h0 = states[layer][0, CTX_LEN + pos].numpy().astype(np.float32)
    y0 = drift.make_initial_state(jnp.asarray(h0))
    sol = diffrax.diffeqsolve(diffrax.ODETerm(drift), diffrax.Tsit5(),
        0.0, 1.0, 0.01, y0, saveat=diffrax.SaveAt(t1=True), max_steps=500)
    return float(sol.ys[0, N_EMBD])


def run_stream(model_name, ckpt, bin_name, pair_lo=0, pair_hi=None, n_total=None):
    print(f"\n=== {model_name} on {bin_name} pairs [{pair_lo}:{pair_hi}] ===", flush=True)
    model = load_model(ckpt)
    bin_path = DATA_DIR / bin_name
    if not bin_path.exists():
        bin_path = Path(NANOGPT_DIR) / bin_name  # tinystories bin lives at repo root
    stream = np.fromfile(bin_path, dtype=np.uint16)
    rng = np.random.RandomState(11)
    n_total = n_total or N_PAIRS
    # prefix-stable: first k offsets identical regardless of n_total,
    # so shards and cross-bearer cells stay paired by index.
    offsets = rng.randint(100, len(stream) - 2 * WRONG_OFFSET,
                          size=n_total)[pair_lo:pair_hi if pair_hi is not None else n_total]

    # surprise ratio across ALL layers
    speed_s = np.zeros(N_LAYER)
    speed_w = np.zeros(N_LAYER)
    sep_by_layer = {L: [] for L in SEP_LAYERS}
    xi_by_layer = {L: {"self": [], "wrong": []} for L in SEP_LAYERS}

    for oi, off in enumerate(offsets):
        toks_self = list(stream[off:off + CTX_LEN + N_POS].astype(np.int64))
        woff = off + WRONG_OFFSET
        toks_wrong = (list(stream[off:off + CTX_LEN].astype(np.int64)) +
                      list(stream[woff:woff + N_POS].astype(np.int64)))
        st_s = capture_block_inputs(model, toks_self)
        st_w = capture_block_inputs(model, toks_wrong)
        # causal check: context states must be identical between conditions
        assert torch.allclose(st_s[12][0, :CTX_LEN], st_w[12][0, :CTX_LEN], atol=1e-4)

        for L in range(N_LAYER):
            blk = model.blocks[L]
            kc, vc = make_ctx_cache(model, st_s, L)
            for p in range(N_POS):
                hs = st_s[L][0, CTX_LEN + p]
                hw = st_w[L][0, CTX_LEN + p]
                with torch.no_grad():
                    speed_s[L] += float(ctx_velocity(blk, blk.ln1, blk.attn, blk.ffwd, hs, kc, vc).norm())
                    speed_w[L] += float(ctx_velocity(blk, blk.ln1, blk.attn, blk.ffwd, hw, kc, vc).norm())
        for L in SEP_LAYERS:
            for p in range(N_POS):
                ss, sw, sep, d0, dT = run_pair(model, st_s, st_w, L, p)
                sep_by_layer[L].append(sep)
            # xi: kT from this layer's self-condition KE
            kc, vc = make_ctx_cache(model, st_s, L)
            blk = model.blocks[L]
            with torch.no_grad():
                ke = float(np.mean([
                    float(ctx_velocity(blk, blk.ln1, blk.attn, blk.ffwd,
                        st_s[L][0, CTX_LEN + p], kc, vc).norm()) ** 2
                    for p in range(N_POS)]))
            for p in range(N_POS):
                xi_by_layer[L]["self"].append(xi_signature(model, st_s, L, p, ke))
                xi_by_layer[L]["wrong"].append(xi_signature(model, st_w, L, p, ke))
        print(f"  pair {oi} done", flush=True)

    ratio = speed_w / speed_s
    print(f"[surprise] mean |v_wrong|/|v_self| over layers: {ratio.mean():.3f}")
    for L in SEP_LAYERS:
        s = sep_by_layer[L]
        xs, xw = xi_by_layer[L]["self"], xi_by_layer[L]["wrong"]
        print(f"[L{L:02d}] sep d(T)/d(0) = {np.mean(s):.3f} +- {np.std(s):.3f} | "
              f"xi self {np.mean(xs):+.3f} wrong {np.mean(xw):+.3f}")
    return {"model": model_name, "speed_s": speed_s.tolist(),
            "speed_w": speed_w.tolist(),
            "ratio_by_layer": ratio.tolist(),
            "sep": {str(L): sep_by_layer[L] for L in SEP_LAYERS},
            "xi": {str(L): xi_by_layer[L] for L in SEP_LAYERS}}


CELLS = {
    "s4w": ("stage4_knowledge", "stage4_knowledge.pt", "wikipedia.tokens.bin"),
    "s4t": ("stage4_knowledge", "stage4_knowledge.pt", "tinystories.tokens.bin"),
    "s1t": ("stage1_tinystories", "stage1_tinystories.pt", "tinystories.tokens.bin"),
    "s1w": ("stage1_tinystories", "stage1_tinystories.pt", "wikipedia.tokens.bin"),
}


def main():
    t0 = time.time()
    # --- sharded mode: one cell, one pair-range, one worker process ---
    if "--cell" in sys.argv:
        cell = sys.argv[sys.argv.index("--cell") + 1]
        k, n = map(int, sys.argv[sys.argv.index("--shard") + 1].split("/"))
        n_total = int(sys.argv[sys.argv.index("--npairs") + 1]) if "--npairs" in sys.argv else N_PAIRS
        chunk = (n_total + n - 1) // n
        lo, hi = k * chunk, min((k + 1) * chunk, n_total)
        if lo >= hi:
            return
        name, ckpt, bin_name = CELLS[cell]
        res = run_stream(name, ckpt, bin_name, pair_lo=lo, pair_hi=hi, n_total=n_total)
        shard_dir = OUT_DIR / "shards"
        shard_dir.mkdir(exist_ok=True)
        (shard_dir / f"{cell}_shard{k}of{n}.json").write_text(json.dumps(res, indent=2))
        print(f"[done] {time.time()-t0:.1f}s -> shards/{cell}_shard{k}of{n}.json")
        return
    if "--cross" in sys.argv:
        # 2x2 off-diagonal cells: bearer-vs-stream confound test.
        # Same seed/pairs per stream as the diagonal runs, so each stream
        # is a paired comparison across bearers.
        res4t = run_stream("stage4_knowledge", "stage4_knowledge.pt",
                           "tinystories.tokens.bin")
        res1w = run_stream("stage1_tinystories", "stage1_tinystories.pt",
                           "wikipedia.tokens.bin")
        (OUT_DIR / "self_wrong_cross.json").write_text(json.dumps(
            {"stage4_on_tinystories": res4t, "stage1_on_wikipedia": res1w},
            indent=2))
        print(f"[done] {time.time()-t0:.1f}s -> {OUT_DIR/'self_wrong_cross.json'}")
        return
    res4 = run_stream("stage4_knowledge", "stage4_knowledge.pt", "wikipedia.tokens.bin")
    res1 = run_stream("stage1_tinystories", "stage1_tinystories.pt", "tinystories.tokens.bin")

    (OUT_DIR / "self_wrong_basin.json").write_text(
        json.dumps({"stage4": res4, "stage1": res1}, indent=2))

    fig, ax = plt.subplots(figsize=(9, 5))
    layers = list(range(N_LAYER))
    ax.plot(layers, res4["ratio_by_layer"], "s-", color="steelblue",
            label="stage4_knowledge (wikipedia stream)")
    ax.plot(layers, res1["ratio_by_layer"], "o-", color="darkorange",
            label="stage1_tinystories (tinystories stream)")
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("block index")
    ax.set_ylabel("mean |v_wrong| / |v_self|")
    ax.set_title("Wrong-bearer surprise in the flow: spliced continuation "
                 "vs same-source continuation")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "self_wrong_basin.png", dpi=140)
    print(f"[done] {time.time()-t0:.1f}s -> {OUT_DIR/'self_wrong_basin.png'}")


if __name__ == "__main__":
    main()
