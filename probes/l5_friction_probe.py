"""
L5 construction-order friction probe (Motion-LGI x L5 Memory Stratum).

Question: the 1536-pair power run showed the xi-friction instrument is
bearer-blind to TOKEN-level contrasts (self vs wrong). Does it see
CONSTRUCTION-ORDER contrasts? Three L5 arms, identical architecture and
data, different formation history:

    M1  vanilla        phase-1 baseline, no channel ever
    M2b retrofit       baseline weights + channel, fine-tuned (gate ~2.7e-4)
    M3  grown-in       fresh init + channel from step 0 (gate -0.15, alive)

Instrument (identical math to probes/power_run/xi_sim.py, native dim 256):
  velocity field v(h) = Block(h) - h at real captured states, frozen
  context K/V (RoPE at true positions), Nose-Hoover thermostat ODE
  (sigma=0, Q=0.001*C*kT, xi in [-2,5] boundary-zeroed), Tsit5 tableau
  from power_run/tsit5_tableau.json, dt=0.01, 100 steps, float32 strict.

Pre-registered predictions (G3 depth-contrast analogue):
  |v| depth contrast (layer0/layer3): M2b shows the unreformed root
  (retrofit floor), M3 the healed root; M1 is the naive reference.
  xi: M3 differs from M2b in the flow profile despite matched token
  behavior. If M3 ~ M2b ~ M1 everywhere, construction order is invisible
  to flow instruments and the erasure metric is the only bearer
  instrument (also a result).

Statistics (heavy-tailed xi discipline): trimmed means (10%), Wilcoxon
signed-rank on paired (offset,pos) deltas, two-sided event counts with
sign test. No one-tailed definitions.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
REPO = Path(r"C:/Users/akbon/OneDrive/Documents/GitHub/harmonic-field-consciousness/NanoGPT")
SPECTRAL = REPO / "spectral_transformer"
WORKSPACE = Path(r"C:/Users/akbon/AppData/Local/hermes/workspace/consciousness_research/l5_experiment")
BASE_EXP = SPECTRAL / "language_experiments" / "20260207_103425"
RESULTS = WORKSPACE / "l5_results_cpu_m3"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SPECTRAL))
sys.path.insert(0, str(WORKSPACE))

N_EMBD, N_LAYER, N_HEAD = 256, 4, 4
HEAD_DIM = N_EMBD // N_HEAD
CTX_LEN, N_POS = 32, 4
LAYERS = [0, 1, 2, 3]
N_OFFSETS = 128
RNG_SEED = 11
DT, NSTEPS = 0.01, 100
XI_MIN, XI_MAX = -2.0, 5.0
CHUNK = 48

ARMS = {}  # built in main() from --results_dir (default: seed-1234 CPU run)


def build_arms(results_dir: Path):
    return {
        "M1": (BASE_EXP / "phase1_baseline" / "best_model.pt", False),
        "M2b": (results_dir / "M2b_adapted_retrofit" / "best_model.pt", True),
        "M3": (results_dir / "M3_grown_in" / "best_model.pt", True),
    }


def setup_numerics():
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(16)


# ------------------------------------------------------------------ model / data

def spec_cfg():
    from spectral_model import SpectralConfig
    return SpectralConfig(vocab_size=97, n_embd=N_EMBD, n_head=N_HEAD, n_layer=N_LAYER,
                          block_size=256, dropout=0.1, use_grl=False, grl_layers=None,
                          max_forbidden_rank=16)


def load_arm(arm):
    from sediment_channel import L5Transformer
    ckpt, use_mem = ARMS[arm]
    m = L5Transformer(spec_cfg(), use_memory=use_mem, mem_rank=64, mem_slots=512)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    if use_mem:
        if not any(k.startswith("base.") for k in sd):
            sd = {"base." + k: v for k, v in sd.items()}
        m.load_state_dict(sd, strict=True)
    else:
        m.load_base_state(sd)          # plain SpectralTransformer ckpt (M1); prefixes internally
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def get_stream(n_samples=2000):
    from language_dataset import LanguageConfig, TinyStoriesDataset
    ds = TinyStoriesDataset(LanguageConfig(max_stories=n_samples, poison_fraction=0.0,
                                           block_size=256), split="train")
    toks = torch.cat([ds.input_ids[i] for i in range(len(ds))]).numpy().astype(np.int64)
    return toks


def offsets_for(stream):
    rng = np.random.RandomState(RNG_SEED)
    return rng.randint(100, len(stream) - 200, size=N_OFFSETS)


def build_tokens(stream, offs):
    out = []
    for off in offs:
        off = int(off)
        out.append(stream[off:off + CTX_LEN + N_POS])
    return np.stack(out)


@torch.no_grad()
def capture_block_inputs(model, tokens_np, layers, bs=64):
    out = {L: [] for L in layers}
    for i in range(0, len(tokens_np), bs):
        x = torch.as_tensor(tokens_np[i:i + bs], dtype=torch.long)
        hooks = []
        for L in layers:
            hooks.append(model.base.blocks[L].register_forward_pre_hook(
                lambda _m, inp, L=L: out[L].append(inp[0].detach())))
        model(x)
        for h in hooks:
            h.remove()
    return {L: torch.cat(v, 0) for L, v in out.items()}


# ------------------------------------------------------- velocity / RoPE / ODE

def rope_at(rope, x, pos_lo, n):
    """x: (B,P,nh,hd) -> rope applied at absolute positions pos_lo..pos_lo+n-1."""
    xt = x.transpose(1, 2)                                  # (B,nh,P,hd)
    rope._build_cache(pos_lo + n, x.device, x.dtype)
    cos = rope._cos_cached[:, :, pos_lo:pos_lo + n, :]
    sin = rope._sin_cached[:, :, pos_lo:pos_lo + n, :]
    return rope._rotate(xt, cos, sin).transpose(1, 2)


def ctx_kv(blk, states):
    """Frozen context K/V (RoPE at positions 0..CTX_LEN-1). (B,Tc,C)->(B,Tc,nh,hd)."""
    B = states.shape[0]
    xn = blk.ln_1(states)
    k = blk.attn.wk(xn).view(B, CTX_LEN, N_HEAD, HEAD_DIM)
    v = blk.attn.wv(xn).view(B, CTX_LEN, N_HEAD, HEAD_DIM)
    k = rope_at(blk.attn.rope, k, 0, CTX_LEN)
    return k.contiguous(), v.contiguous()


def velocity(blk, h, K, V):
    """Frozen-context block velocity, moving positions at CTX_LEN..CTX_LEN+P-1.
    h: (O,P,C); K,V: (O,Tc,nh,hd). Mirrors xi_sim.velocity() with RoPE+SwiGLU."""
    O, P, C = h.shape
    xn = blk.ln_1(h)
    q = blk.attn.wq(xn).view(O, P, N_HEAD, HEAD_DIM)
    k = blk.attn.wk(xn).view(O, P, N_HEAD, HEAD_DIM)
    v = blk.attn.wv(xn).view(O, P, N_HEAD, HEAD_DIM)
    q = rope_at(blk.attn.rope, q, CTX_LEN, P)
    k = rope_at(blk.attn.rope, k, CTX_LEN, P)
    scale = 1.0 / np.sqrt(HEAD_DIM)
    s_ctx = torch.einsum("ophd,othd->opht", q, K) * scale
    s_self = (q * k).sum(-1, keepdim=True) * scale
    att = F.softmax(torch.cat([s_ctx, s_self], dim=-1), dim=-1)
    out = torch.einsum("opht,othd->ophd", att[..., :CTX_LEN], V) + att[..., CTX_LEN:] * v
    out = blk.attn.wo(out.reshape(O, P, C))
    x2 = h + out
    x3 = x2 + blk.mlp(blk.ln_2(x2))
    return x3 - h


_TABLEAU = None


def tableau(dtype):
    global _TABLEAU
    if _TABLEAU is None:
        _TABLEAU = json.load(open(HERE.parent / "probes" / "power_run" / "tsit5_tableau.json"))
    t = _TABLEAU
    return ([torch.tensor(r, dtype=dtype) for r in t["a_lower"]],
            torch.tensor(t["b_sol"], dtype=dtype))


@torch.no_grad()
def xi_solve(blk, H0, K, V, kT, dtype=torch.float32):
    """Nose-Hoover ODE for every (offset,position) at once. Returns xi_final (O,P), |v0| (O,P)."""
    O, P, C = H0.shape
    invQ = (1.0 / (0.001 * C * kT.to(torch.float64))).to(dtype).view(O, 1)
    kT_ = kT.to(dtype).view(O, 1)
    zero = torch.zeros((), dtype=dtype)

    def f(h, xi):
        v = velocity(blk, h, K, V)
        ke = (v * v).sum(-1)
        dh = v - xi.unsqueeze(-1) * h
        dxi = invQ * (ke - kT_)
        xc = xi.clamp(XI_MIN, XI_MAX)
        dxi = torch.where((xc == XI_MAX) & (dxi > 0), zero, dxi)
        dxi = torch.where((xc == XI_MIN) & (dxi < 0), zero, dxi)
        return dh, dxi

    a_lower, b_sol = tableau(dtype)
    h = H0.to(dtype).clone()
    xi = torch.zeros(O, P, dtype=dtype)
    dt = torch.tensor(DT, dtype=dtype)
    v0 = velocity(blk, h, K, V)
    v0n = v0.norm(dim=-1).to(torch.float64).numpy()
    k1 = f(h, xi)
    for _ in range(NSTEPS):
        ks = [k1]
        for i in range(6):
            a = a_lower[i]
            yh = h + dt * sum(a[j] * ks[j][0] for j in range(i + 1))
            yx = xi + dt * sum(a[j] * ks[j][1] for j in range(i + 1))
            ks.append(f(yh, yx))
        h = h + dt * sum(b_sol[j] * ks[j][0] for j in range(7))
        xi = xi + dt * sum(b_sol[j] * ks[j][1] for j in range(7))
        k1 = ks[6]
    return xi.to(torch.float64).numpy(), v0n


# ------------------------------------------------------------------ run one arm

def run_arm(arm, stream, offs):
    model = load_arm(arm)
    n = len(offs)
    rec = {"xi": np.zeros((n, N_POS, len(LAYERS))),
           "v0": np.zeros((n, N_POS, len(LAYERS)))}
    for c0 in range(0, n, CHUNK):
        o = offs[c0:c0 + CHUNK]
        tok = build_tokens(stream, o)
        St = capture_block_inputs(model, tok, LAYERS)
        for li, L in enumerate(LAYERS):
            blk = model.base.blocks[L]
            S = St[L]
            K, V = ctx_kv(blk, S[:, :CTX_LEN])
            H = S[:, CTX_LEN:CTX_LEN + N_POS]
            v_self = velocity(blk, H, K, V)
            ke = (v_self.norm(dim=-1).to(torch.float64) ** 2).mean(dim=1)
            xi, v0n = xi_solve(blk, H, K, V, ke)
            rec["xi"][c0:c0 + len(o), :, li] = xi
            rec["v0"][c0:c0 + len(o), :, li] = v0n
        print(f"  [{arm}] offsets {c0 + len(o)}/{N_OFFSETS}", flush=True)
    return rec


# ------------------------------------------------------------------ statistics

def trimmed_mean(x, frac=0.1):
    x = np.sort(np.asarray(x, dtype=float))
    k = int(len(x) * frac)
    return float(x[k:len(x) - k].mean()) if len(x) - 2 * k > 0 else float(x.mean())


def paired_stats(a, b):
    """a - b paired. Wilcoxon signed-rank, trimmed mean of delta, two-sided events + sign test."""
    d = a - b
    out = {"n": int(len(d)), "mean_delta": float(d.mean()), "trimmed_mean_delta": trimmed_mean(d),
           "median_delta": float(np.median(d))}
    nz = d[np.abs(d) > 1e-12]
    if len(nz) > 10:
        try:
            w = wilcoxon(nz)
            out["wilcoxon_p"] = float(w.pvalue)
        except Exception as e:
            out["wilcoxon_p"] = f"err:{e}"
    ev = np.abs(d) > 0.3
    out["events_abs_gt_0.3"] = int(ev.sum())
    out["events_frac"] = float(ev.mean())
    if ev.sum() > 0:
        pos = int((d[ev] > 0).sum())
        out["events_pos"] = pos
        out["events_neg"] = int(ev.sum()) - pos
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default=None,
                    help="dir containing M2b_adapted_retrofit/ and M3_grown_in/ "
                         "checkpoints (e.g. a suite seed dir). Default: seed-1234 CPU run.")
    ap.add_argument("--out_tag", default="",
                    help="suffix for output filenames, e.g. _seed_2234")
    args = ap.parse_args()
    global ARMS
    results_dir = Path(args.results_dir) if args.results_dir else RESULTS
    ARMS = build_arms(results_dir)
    tag = args.out_tag
    print(f"arms: { {k: str(v[0]) for k, v in ARMS.items()} }", flush=True)

    setup_numerics()
    t0 = time.time()
    stream = get_stream()
    offs = offsets_for(stream)
    print(f"stream tokens: {len(stream)}  offsets: {len(offs)}", flush=True)

    data = {}
    for arm in ARMS:
        t = time.time()
        rec = run_arm(arm, stream, offs)
        data[arm] = rec
        print(f"{arm} done in {time.time() - t:.1f}s", flush=True)

    # per-arm summaries
    summary = {}
    for arm in ARMS:
        s = {}
        for li, L in enumerate(LAYERS):
            xi = data[arm]["xi"][:, :, li].ravel()
            v0 = data[arm]["v0"][:, :, li].ravel()
            s[f"L{L}"] = {"xi_mean": float(xi.mean()), "xi_trimmed": trimmed_mean(xi),
                          "xi_median": float(np.median(xi)),
                          "v0_mean": float(v0.mean()), "v0_trimmed": trimmed_mean(v0)}
        s["depth_contrast_v0_L0_over_L3"] = s["L0"]["v0_mean"] / s["L3"]["v0_mean"]
        s["depth_contrast_xi_L0_minus_L3"] = s["L0"]["xi_mean"] - s["L3"]["xi_mean"]
        summary[arm] = s

    # paired contrasts per layer
    contrasts = {}
    for a, b in [("M3", "M2b"), ("M3", "M1"), ("M2b", "M1")]:
        key = f"{a}_minus_{b}"
        contrasts[key] = {}
        for li, L in enumerate(LAYERS):
            contrasts[key][f"L{L}"] = paired_stats(data[a]["xi"][:, :, li].ravel(),
                                                   data[b]["xi"][:, :, li].ravel())
        all_a = data[a]["xi"].mean(axis=2).ravel()   # pair-level xi = mean over layers
        all_b = data[b]["xi"].mean(axis=2).ravel()
        contrasts[key]["pair_mean"] = paired_stats(all_a, all_b)

    out = {"meta": {"n_offsets": N_OFFSETS, "n_pos": N_POS, "layers": LAYERS,
                    "ctx_len": CTX_LEN, "dt": DT, "steps": NSTEPS, "seed": RNG_SEED,
                    "instrument": "Nose-Hoover xi, Tsit5 dt=0.01 x100, Q=0.001*C*kT, float32",
                    "arms": {k: str(v[0]) for k, v in ARMS.items()},
                    "train_seed": results_dir.name,
                    "runtime_s": time.time() - t0},
           "summary": summary, "contrasts": contrasts}
    p = OUT_DIR / f"l5_friction_results{tag}.json"
    json.dump(out, open(p, "w"), indent=1)
    # raw arrays
    np.savez_compressed(OUT_DIR / f"l5_friction_raw{tag}.npz",
                        **{f"{a}_{k}": data[a][k] for a in data for k in ("xi", "v0")})

    print("\n===== per-arm profiles =====")
    for arm in ARMS:
        print(arm, json.dumps(summary[arm], indent=1))
    print("\n===== paired xi contrasts =====")
    for k, v in contrasts.items():
        pm = v["pair_mean"]
        print(f"{k} pair_mean: tmd={pm['trimmed_mean_delta']:+.4f} med={pm['median_delta']:+.4f} "
              f"wilcoxon_p={pm.get('wilcoxon_p')} events={pm['events_abs_gt_0.3']} "
              f"(+{pm.get('events_pos', 0)}/-{pm.get('events_neg', 0)})")
    print(f"\nsaved: {p}  total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
