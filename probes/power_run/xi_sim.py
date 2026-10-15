"""
Batched GPU port of the xi-friction measurement (motion-lgi/probes/self_wrong_basin_probe.py).

What is ported (and nothing else):
  xi_signature(): Nose-Hoover thermostat ODE (sigma=0) through ONE frozen-context NanoGPT block,
  integrated with diffrax Tsit5, ConstantStepSize dt=0.01 over t in [0,1] (exactly 100 steps).
  Thermostat: Q = 0.001*N_EMBD*kT with kT = mean_p |v(h_self_p)|^2 of the SELF condition at that
  layer; xi in [-2, 5] with the same boundary-zeroing as thermostat.py; rayleigh_coeff = 0.

Physics is NOT changed. What changes is execution: all (position x condition) systems of an offset,
and many offsets, are integrated at once as (O, P, C) tensors. Per-offset frozen context K/V is
shared by broadcasting, never copied. SimpleMoE has n_experts=1 so rows are independent.

Pairs: one pair = (corpus offset, position p in 0..3). xi is per layer in SEP_LAYERS; the pair-level
xi used by the audit is the mean over those layers.

Module contract for power_driver.py: measure_pair(spec, device) / measure_pairs_batch(specs, device).
"""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
NANOGPT_DIR = r"C:\Users\akbon\OneDrive\Documents\GitHub\harmonic-field-consciousness\NanoGPT"
CKPT_DIR = Path(NANOGPT_DIR) / "checkpoints"
DATA_DIR = Path(NANOGPT_DIR) / "data"

N_EMBD, N_LAYER, N_HEAD = 1024, 24, 16
HEAD_DIM = N_EMBD // N_HEAD
CTX_LEN = 32
N_POS = 4
SEP_LAYERS = [4, 10, 12, 20]
WRONG_OFFSET = 5000
RNG_SEED = 11
DT, NSTEPS = 0.01, 100
XI_MIN, XI_MAX = -2.0, 5.0

# cell -> (model name, checkpoint, token stream)  [same table as the pilot probe]
CELLS = {
    "s4w": ("stage4_knowledge", "stage4_knowledge.pt", "wikipedia.tokens.bin"),
    "s4t": ("stage4_knowledge", "stage4_knowledge.pt", "tinystories.tokens.bin"),
    "s1t": ("stage1_tinystories", "stage1_tinystories.pt", "tinystories.tokens.bin"),
    "s1w": ("stage1_tinystories", "stage1_tinystories.pt", "wikipedia.tokens.bin"),
}
NATIVE = {"s4w", "s1t"}      # checkpoint matches corpus
FOREIGN = {"s4t", "s1w"}     # mismatched (the cross-swap cells)


def setup_numerics():
    """The pilot ran strict float32 on CPU. TF32 on GPU would silently be ~1e-3 relative error."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# ----------------------------------------------------------------------------- data / model

_stream_cache = {}
_model_cache = {}


def get_stream(bin_name):
    if bin_name not in _stream_cache:
        p = DATA_DIR / bin_name
        if not p.exists():
            p = Path(NANOGPT_DIR) / bin_name
        _stream_cache[bin_name] = np.memmap(p, dtype=np.uint16, mode="r")
    return _stream_cache[bin_name]


def offsets_for(bin_name, n_total, lo=0, hi=None):
    """Prefix-stable offsets, identical scheme to the pilot: RandomState(11).randint(...)[lo:hi]."""
    stream = get_stream(bin_name)
    rng = np.random.RandomState(RNG_SEED)
    offs = rng.randint(100, len(stream) - 2 * WRONG_OFFSET, size=n_total)
    return offs[lo:hi if hi is not None else n_total]


def build_tokens(stream, offs):
    """(B, CTX_LEN+N_POS) self and wrong token matrices (wrong = same ctx, spliced continuation)."""
    ts, tw = [], []
    for off in offs:
        off = int(off)
        ctx = stream[off:off + CTX_LEN].astype(np.int64)
        ts.append(np.concatenate([ctx, stream[off + CTX_LEN:off + CTX_LEN + N_POS].astype(np.int64)]))
        woff = off + WRONG_OFFSET
        tw.append(np.concatenate([ctx, stream[woff:woff + N_POS].astype(np.int64)]))
    return np.stack(ts), np.stack(tw)


class _TrainingConfigStub:
    """Checkpoints were pickled with a TrainingConfig living in __main__ of the training script."""
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        if isinstance(s, dict):
            self.__dict__.update(s)


def load_model(ckpt_name, device):
    key = (ckpt_name, str(device))
    if key in _model_cache:
        return _model_cache[key]
    sys.path.insert(0, NANOGPT_DIR)
    import __main__
    if not hasattr(__main__, "TrainingConfig"):
        __main__.TrainingConfig = _TrainingConfigStub
    from harmonic_model_v3 import HarmonicGPTV3
    ck = torch.load(CKPT_DIR / ckpt_name, map_location="cpu", weights_only=False)
    model = HarmonicGPTV3(vocab_size=50257, n_embd=N_EMBD, n_head=N_HEAD, n_layer=N_LAYER,
                          block_size=512, dropout=0.0, n_experts=1, use_moe=True)
    model.load_state_dict(ck["model"], strict=True)
    del ck
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    while len(_model_cache) >= 2:     # both checkpoints fit on a 32 GB card (~1.4 GB each, fp32)
        _model_cache.pop(next(iter(_model_cache)))
    _model_cache[key] = model
    return model


@torch.no_grad()
def capture_block_inputs(model, tokens_np, layers, device, bs=64):
    """Block-input residual states at `layers` for every sequence -> {L: (B, T, C) float32}."""
    out = {L: [] for L in layers}
    for i in range(0, len(tokens_np), bs):
        x = torch.as_tensor(tokens_np[i:i + bs], dtype=torch.long, device=device)
        hooks = []
        for L in layers:
            hooks.append(model.blocks[L].register_forward_pre_hook(
                lambda _m, inp, L=L: out[L].append(inp[0].detach())))
        model(x)
        for h in hooks:
            h.remove()
    return {L: torch.cat(v, 0) for L, v in out.items()}


# ----------------------------------------------------------------------------- velocity / ODE

def ctx_kv(blk, states):
    """Frozen context K/V from block-input states (B, CTX_LEN, C) -> (B, CTX_LEN, nh, hd) each."""
    B = states.shape[0]
    cn = blk.ln1(states)
    qkv = blk.attn.c_attn(cn)
    k = qkv[..., N_EMBD:2 * N_EMBD].reshape(B, CTX_LEN, N_HEAD, HEAD_DIM)
    v = qkv[..., 2 * N_EMBD:].reshape(B, CTX_LEN, N_HEAD, HEAD_DIM)
    return k.contiguous(), v.contiguous()


def velocity(blk, h, K, V):
    """Block residual velocity with frozen-context attention. h: (O, P, C); K,V: (O, Tc, nh, hd).
    Mirrors ctx_velocity(): query attends to ctx keys + its own key; returns x3 - x."""
    O, P, C = h.shape
    xn = blk.ln1(h)
    qkv = blk.attn.c_attn(xn)
    q = qkv[..., :C].reshape(O, P, N_HEAD, HEAD_DIM)
    k = qkv[..., C:2 * C].reshape(O, P, N_HEAD, HEAD_DIM)
    v = qkv[..., 2 * C:].reshape(O, P, N_HEAD, HEAD_DIM)
    scale = 1.0 / np.sqrt(HEAD_DIM)
    s_ctx = torch.einsum("ophd,othd->opht", q, K) * scale
    s_self = (q * k).sum(-1, keepdim=True) * scale
    att = F.softmax(torch.cat([s_ctx, s_self], dim=-1), dim=-1)
    out = torch.einsum("opht,othd->ophd", att[..., :CTX_LEN], V) + att[..., CTX_LEN:] * v
    out = blk.attn.c_proj(out.reshape(O, P, C))
    x2 = h + out
    x3 = x2 + blk.ffwd(blk.ln2(x2))
    return x3 - h


_TABLEAU = None


def tableau(dtype, device):
    global _TABLEAU
    if _TABLEAU is None:
        _TABLEAU = json.load(open(HERE / "tsit5_tableau.json"))
    t = _TABLEAU
    return ([torch.tensor(r, dtype=dtype, device=device) for r in t["a_lower"]],
            torch.tensor(t["b_sol"], dtype=dtype, device=device))


@torch.no_grad()
def xi_solve(blk, H0, K, V, kT, dtype):
    """Integrate the Nose-Hoover system y=[h, xi] for every system at once.
    H0: (O, P, C); K,V: (O, Tc, nh, hd); kT: (O,) thermostat target. Returns xi_final (O, P)."""
    O, P, C = H0.shape
    dev = H0.device
    invQ = (1.0 / (0.001 * C * kT.to(torch.float64))).to(dtype).view(O, 1)
    kT_ = kT.to(dtype).view(O, 1)
    zero = torch.zeros((), dtype=dtype, device=dev)

    def f(h, xi):
        v = velocity(blk, h, K, V)
        ke = (v * v).sum(-1)
        dh = v - xi.unsqueeze(-1) * h
        dxi = invQ * (ke - kT_)
        xc = xi.clamp(XI_MIN, XI_MAX)
        dxi = torch.where((xc == XI_MAX) & (dxi > 0), zero, dxi)
        dxi = torch.where((xc == XI_MIN) & (dxi < 0), zero, dxi)
        return dh, dxi

    a_lower, b_sol = tableau(dtype, dev)
    h = H0.to(dtype).clone()
    xi = torch.zeros(O, P, dtype=dtype, device=dev)
    dt = torch.tensor(DT, dtype=dtype, device=dev)
    k1 = f(h, xi)
    for _ in range(NSTEPS):
        ks = [k1]
        for i in range(6):                       # stages 2..7
            a = a_lower[i]
            yh = h + dt * sum(a[j] * ks[j][0] for j in range(i + 1))
            yx = xi + dt * sum(a[j] * ks[j][1] for j in range(i + 1))
            ks.append(f(yh, yx))
        h = h + dt * sum(b_sol[j] * ks[j][0] for j in range(7))
        xi = xi + dt * sum(b_sol[j] * ks[j][1] for j in range(7))
        k1 = ks[6]                                # FSAL: last stage evaluated at y_{n+1}
    return xi


@torch.no_grad()
def compute_offsets(model, stream, offs, device, dtype=torch.float32, chunk=48, layers=SEP_LAYERS):
    """xi for every (offset, position, layer) under self and wrong.
    Returns dict with xi_self, xi_wrong: (n_off, N_POS, n_layers) float64, plus a causality flag."""
    n = len(offs)
    xs = np.zeros((n, N_POS, len(layers)))
    xw = np.zeros((n, N_POS, len(layers)))
    causal_ok = True
    for c0 in range(0, n, chunk):
        o = offs[c0:c0 + chunk]
        tok_s, tok_w = build_tokens(stream, o)
        St = capture_block_inputs(model, tok_s, layers, device)
        Sw = capture_block_inputs(model, tok_w, layers, device)
        for li, L in enumerate(layers):
            blk = model.blocks[L]
            if dtype == torch.float64:
                blk = copy.deepcopy(blk).double()
            ss, sw = St[L].to(dtype), Sw[L].to(dtype)
            causal_ok &= bool(torch.allclose(ss[:, :CTX_LEN], sw[:, :CTX_LEN], atol=1e-4))
            K, V = ctx_kv(blk, ss[:, :CTX_LEN])
            Hs, Hw = ss[:, CTX_LEN:CTX_LEN + N_POS], sw[:, CTX_LEN:CTX_LEN + N_POS]
            v_self = velocity(blk, Hs, K, V)
            # pilot: ke = mean_p float(norm)**2 computed in float64 from float32 norms
            ke = (v_self.norm(dim=-1).to(torch.float64) ** 2).mean(dim=1)
            xi = xi_solve(blk, torch.cat([Hs, Hw], dim=1), K, V, ke, dtype)
            xi = xi.to(torch.float64).cpu().numpy()
            xs[c0:c0 + len(o), :, li] = xi[:, :N_POS]
            xw[c0:c0 + len(o), :, li] = xi[:, N_POS:]
    return {"xi_self": xs, "xi_wrong": xw, "causal_ok": causal_ok, "layers": list(layers)}


def run_cell(cell, lo, hi, n_total, device, dtype=torch.float32, chunk=48):
    """Offsets [lo:hi) of a cell drawn from an n_total-long prefix-stable sequence."""
    _, ckpt, bin_name = CELLS[cell]
    model = load_model(ckpt, device)
    stream = get_stream(bin_name)
    offs = offsets_for(bin_name, n_total, lo, hi)
    res = compute_offsets(model, stream, offs, device, dtype, chunk)
    res["offsets"] = offs
    return res


# ----------------------------------------------------------------------------- driver contract

def _resolve_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


_offset_cache = {}   # (cell, n_total, offset_idx, device) -> (xi_self[N_POS,L], xi_wrong[N_POS,L])


def measure_pairs_batch(specs, device):
    """specs: manifest rows with pair_id, bearer(native|foreign), stream(self|wrong), seed (unique pair id),
    plus cell, offset_idx, pos, n_total. Every distinct (cell, offset) is computed ONCE (batched across the
    missing offsets of the call, cached across calls), then the requested rows are returned."""
    setup_numerics()
    device = _resolve_device(device)
    dtype = torch.float32
    by_cell = {}
    for s in specs:
        by_cell.setdefault(s["cell"], []).append(s)
    out = []
    for cell, rows in by_cell.items():
        n_total = int(rows[0]["n_total"])
        need = sorted({int(r["offset_idx"]) for r in rows
                       if (cell, n_total, int(r["offset_idx"]), str(device)) not in _offset_cache})
        if need:
            _, ckpt, bin_name = CELLS[cell]
            model = load_model(ckpt, device)
            stream = get_stream(bin_name)
            offs_all = offsets_for(bin_name, n_total)
            res = compute_offsets(model, stream, offs_all[need], device, dtype)
            for i, oi in enumerate(need):
                _offset_cache[(cell, n_total, oi, str(device))] = (res["xi_self"][i], res["xi_wrong"][i])
        for r in rows:
            xs, xw = _offset_cache[(cell, n_total, int(r["offset_idx"]), str(device))]
            p = int(r["pos"])
            per_layer = (xs if r["stream"] == "self" else xw)[p]
            out.append({"pair_id": r["pair_id"], "bearer": r["bearer"], "stream": r["stream"],
                        "seed": r["seed"], "xi": float(per_layer.mean()),
                        "xi_layers": [float(x) for x in per_layer], "cell": cell,
                        "offset_idx": int(r["offset_idx"]), "pos": p, "device": str(device)})
    return out


def measure_pair(spec, device):
    return measure_pairs_batch([spec], device)[0]
