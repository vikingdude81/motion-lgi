"""
NanoGPT-as-velocity-field crossover probe (Motion-LGI x Bearer Theory).

Takes single transformer blocks from the construction-order checkpoint chain
(stage1_tinystories -> stage4_knowledge, same 350M architecture, different
training history), treats each block's residual as a vector field

    dh/dt = Block(h) - h

at NATIVE dimension (1024, no random projection), and measures:

  1. xi signature: does the Nose-Hoover thermostat brake (xi>0) or
     anti-damp (xi<0)?  [presence-tax analogue: xi modulates flow without
     touching weights]
  2. presence-tax effect: endpoint displacement with thermostat ON vs OFF.
  3. basin structure: fixed points of v(h)=0, stability by perturbation
     growth (derivative-free), basin counts.
  4. construction-order signature: weight distance vs function distance vs
     basin-structure distance between stage1 and stage4 blocks.
     History-bearing vs state-matched.

CPU-only, Strata-safe (no GPU touched).
"""
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ode.thermostat import NoseHooverDynamics, ThermostatConfig
from src.ode.sde_solver import SDEDiffusion

CKPT_DIR = Path(r"C:\Users\akbon\OneDrive\Documents\GitHub\harmonic-field-consciousness\NanoGPT\checkpoints")
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------- torch stubs
@dataclass
class TrainingConfig:
    def __getattr__(self, item):
        raise AttributeError(item)


NANOGPT_DIR = r"C:\Users\akbon\OneDrive\Documents\GitHub\harmonic-field-consciousness\NanoGPT"
sys.path.insert(0, NANOGPT_DIR)
from harmonic_model_v3 import HarmonicGPTV3


def load_block(ckpt_name: str, layer: int):
    """Load one transformer block from a stage checkpoint (CPU, frozen)."""
    ck = torch.load(CKPT_DIR / ckpt_name, map_location="cpu", weights_only=False)
    sd = ck["model"]
    n_embd = sd["wte.weight"].shape[1]
    model = HarmonicGPTV3(vocab_size=50257, n_embd=n_embd, n_head=16,
                          n_layer=24, block_size=512, dropout=0.0,
                          n_experts=1, use_moe=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.blocks[layer], sd, n_embd


# ------------------------------------------------------- native velocity field
def make_native_vf(block):
    """Block residual as velocity field at native dim (no projections)."""

    @torch.no_grad()
    def _torch_v(x_np):
        x_t = torch.from_numpy(x_np.copy()).unsqueeze(0).unsqueeze(0)
        out = block(x_t).squeeze(0).squeeze(0)
        return (out - x_t.squeeze(0).squeeze(0)).numpy()

    def forward_fn(x_jax):
        out_shape = jax.ShapeDtypeStruct(x_jax.shape, x_jax.dtype)
        return jax.pure_callback(
            lambda x: jnp.array(_torch_v(np.asarray(x))),
            out_shape, x_jax, vmap_method="sequential",
        )

    class NativeVF(eqx.Module):
        _f: callable = eqx.field(static=True)

        def __call__(self, t, h, args=None):
            return self._f(h)

    return NativeVF(forward_fn)


def torch_v(block, h_t):
    out = block(h_t.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
    return out - h_t


# ------------------------------------------------------------------ SDE runs
def run_sde(vf, h0, state_dim, kT_target, sigma, zone_mult, t1=1.0, dt0=0.01,
            thermostat=True):
    # Q with coupling timescale tau=0.03: the auto-Q (N*kT) is far too
    # inertial at 1024-dim / KE~4000 scale (xi never moves within t=1).
    Q = 0.001 * state_dim * kT_target
    tcfg = ThermostatConfig(kT_target=kT_target, Q=Q, rayleigh_coeff=0.01)
    drift = NoseHooverDynamics(velocity_field=vf, state_dim=state_dim,
                               config=tcfg)

    class RawDrift(eqx.Module):
        _vf: callable = eqx.field(static=True)

        def __call__(self, t, y, args=None):
            return self._vf(t, y)

    if not thermostat:
        drift = RawDrift(vf)
        y0 = h0
    else:
        y0 = drift.make_initial_state(h0)

    if sigma <= 0.0:
        # pure ODE: identical path for thermo ON/OFF -> displacement is
        # attributable purely to the thermostat (presence tax)
        terms = diffrax.ODETerm(drift)
    elif thermostat:
        diffusion = SDEDiffusion(sigma * zone_mult, state_dim)
        terms = diffrax.MultiTerm(
            diffrax.ODETerm(drift),
            diffrax.ControlTerm(diffusion, diffrax.VirtualBrownianTree(
                t0=0.0, t1=t1, tol=dt0 / 2, shape=(state_dim + 1,),
                key=jax.random.PRNGKey(0))),
        )
    else:
        class DiffH(eqx.Module):
            sigma: float = eqx.field(static=True)
            d: int = eqx.field(static=True)

            def __call__(self, t, y, args=None):
                import lineax as lx
                return lx.DiagonalLinearOperator(jnp.ones(self.d) * self.sigma)
        terms = diffrax.MultiTerm(
            diffrax.ODETerm(drift),
            diffrax.ControlTerm(DiffH(sigma * zone_mult, state_dim),
                                diffrax.VirtualBrownianTree(
                                    t0=0.0, t1=t1, tol=dt0 / 2,
                                    shape=(state_dim,), key=jax.random.PRNGKey(0))),
        )

    saveat = diffrax.SaveAt(ts=jnp.linspace(0.0, t1, 100))
    solver = diffrax.Tsit5() if sigma <= 0.0 else diffrax.EulerHeun()
    sol = diffrax.diffeqsolve(terms, solver, 0.0, t1, dt0,
                              y0, saveat=saveat, max_steps=int(t1 / dt0) + 64)
    ys = np.asarray(sol.ys)
    if thermostat:
        h_final = ys[-1, :state_dim]
        xi = ys[:, state_dim]
        return h_final, xi
    return ys[-1], None


# ------------------------------------------------------------- fixed points
def find_fixed_points_torch(block, n_embd, seeds, n_steps=200, lr=0.05):
    fps = []
    for h0 in seeds:
        h = h0.clone().requires_grad_(True)
        opt = torch.optim.Adam([h], lr=lr)
        for _ in range(n_steps):
            opt.zero_grad()
            v = torch_v(block, h)
            loss = (v ** 2).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = torch_v(block, h)
            if float((v ** 2).sum().sqrt()) < 0.5:
                dup = any(float((h - f).norm()) < 0.5 for f in fps)
                if not dup:
                    fps.append(h.clone())
    return fps


def stability_torch(block, fp, n_embd, eps=1e-3, n_steps=200, dt=0.01):
    key = torch.Generator().manual_seed(0)
    d0 = torch.randn(n_embd, generator=key)
    d0 = d0 / d0.norm() * eps
    a = fp.clone()
    b = fp.clone() + d0
    growth = []
    for step in range(n_steps):
        with torch.no_grad():
            a = a + dt * torch_v(block, a)
            b = b + dt * torch_v(block, b)
        if step % 20 == 0:
            growth.append(float((b - a).norm()) / eps)
    final_growth = growth[-1]
    return {"growth_ratio": final_growth, "growth_curve": growth,
            "stability": "stable" if final_growth < 1.0 else "unstable/saddle"}


# --------------------------------------------------------------------- main
def main():
    layer = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    results = {"layer": layer, "models": {}}

    blocks = {}
    for name in ["stage1_tinystories.pt", "stage4_knowledge.pt"]:
        t0 = time.time()
        block, sd, n_embd = load_block(name, layer)
        blocks[name] = (block, sd, n_embd)
        print(f"[load] {name} block {layer}: n_embd={n_embd} "
              f"({time.time()-t0:.1f}s)")

    # calibration: natural KE scale from real token embeddings
    block1, sd1, n_embd = blocks["stage1_tinystories.pt"]
    g = torch.Generator().manual_seed(7)
    idx = torch.randint(0, sd1["wte.weight"].shape[0], (64,), generator=g)
    emb = sd1["wte.weight"][idx]  # [64, n_embd]
    with torch.no_grad():
        ke1 = torch.stack([(torch_v(block1, e) ** 2).sum() for e in emb])
    block4 = blocks["stage4_knowledge.pt"][0]
    with torch.no_grad():
        ke4 = torch.stack([(torch_v(block4, e) ** 2).sum() for e in emb])
    kT = float(ke1.mean())
    print(f"[calib] natural KE scale: stage1={float(ke1.mean()):.3f} "
          f"(std {float(ke1.std()):.3f}), stage4={float(ke4.mean()):.3f}")
    results["calibration"] = {
        "ke_stage1_mean": float(ke1.mean()), "ke_stage1_std": float(ke1.std()),
        "ke_stage4_mean": float(ke4.mean()), "ke_stage4_std": float(ke4.std()),
        "kT_target": kT,
    }

    # SDE runs: xi signature (3 seeds, CORE noise) + presence-tax ODE
    # control (sigma=0: same path, thermostat ON vs OFF)
    vf1, vf4 = make_native_vf(block1), make_native_vf(block4)
    kTs = {"stage1_tinystories.pt": float(ke1.mean()),
           "stage4_knowledge.pt": float(ke4.mean())}
    for name, vf in [("stage1_tinystories.pt", vf1),
                     ("stage4_knowledge.pt", vf4)]:
        kT_m = kTs[name]
        runs = []
        for seed in range(3):
            h0 = emb[seed].numpy().astype(np.float32)
            t0 = time.time()
            h_on, xi = run_sde(vf, jnp.array(h0), n_embd, kT_m,
                               sigma=0.1, zone_mult=1.0)
            # presence-tax control: deterministic ODE, thermostat ON vs OFF
            h_tax_on, xi_ode = run_sde(vf, jnp.array(h0), n_embd, kT_m,
                                       sigma=0.0, zone_mult=1.0)
            h_tax_off, _ = run_sde(vf, jnp.array(h0), n_embd, kT_m,
                                   sigma=0.0, zone_mult=1.0, thermostat=False)
            disp = float(np.linalg.norm(h_tax_on - h_tax_off))
            runs.append({
                "seed": seed,
                "xi_final": float(xi[-1]),
                "xi_mean": float(xi.mean()),
                "xi_max": float(xi.max()),
                "xi_min": float(xi.min()),
                "ode_xi_final": float(xi_ode[-1]),
                "tax_displacement": disp,
                "tax_disp_rel": disp / float(np.linalg.norm(h_tax_off)),
                "endpoint_norm": float(np.linalg.norm(h_on)),
                "h0_norm": float(np.linalg.norm(h0)),
                "secs": round(time.time() - t0, 1),
            })
            print(f"[sde] {name} seed{seed}: xi_final={runs[-1]['xi_final']:+.3f} "
                  f"xi_range=[{runs[-1]['xi_min']:+.3f},{runs[-1]['xi_max']:+.3f}] "
                  f"ode_xi={runs[-1]['ode_xi_final']:+.3f} "
                  f"tax_disp={disp:.3f} ({runs[-1]['secs']}s)")
        results["models"][name] = {"sde_runs": runs, "kT_used": kT_m}

    # fixed points + stability (shared seeds)
    seeds = [emb[i] * 0.5 for i in range(8)]
    for name, (block, _, _) in [("stage1_tinystories.pt", blocks["stage1_tinystories.pt"]),
                                ("stage4_knowledge.pt", blocks["stage4_knowledge.pt"])]:
        fps = find_fixed_points_torch(block, n_embd, seeds, n_steps=400, lr=0.2)
        stab = [stability_torch(block, fp, n_embd) for fp in fps]
        n_stable = sum(1 for s in stab if s["stability"] == "stable")
        results["models"][name]["fixed_points"] = {
            "found": len(fps), "stable": n_stable,
            "growth_ratios": [s["growth_ratio"] for s in stab],
        }
        print(f"[fp] {name}: {len(fps)} fixed points, {n_stable} stable, "
              f"growth={[round(s['growth_ratio'],2) for s in stab]}")

    # construction-order distances (same layer, different history)
    with torch.no_grad():
        b1p = dict(block1.named_parameters())
        b4p = dict(block4.named_parameters())
        wnum = sum(float((b4p[k] - b1p[k]).norm()) ** 2 for k in b1p) ** 0.5
        wden = sum(float(b1p[k].norm()) ** 2 for k in b1p) ** 0.5
        v1 = torch.stack([torch_v(block1, e) for e in emb])
        v4 = torch.stack([torch_v(block4, e) for e in emb])
        fdist = float((v4 - v1).norm(dim=1).mean())
        fscale = float(v1.norm(dim=1).mean())
    results["construction_order"] = {
        "weight_rel_distance": wnum / wden,
        "function_distance": fdist,
        "function_scale": fscale,
        "function_rel_distance": fdist / fscale,
    }
    print(f"[order] weight_rel_dist={wnum/wden:.4f} "
          f"function_rel_dist={fdist/fscale:.4f}")

    out = OUT_DIR / f"nanogpt_xi_probe_layer{layer}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
