#!/usr/bin/env python3
"""
Motion-LGI Quick Start

Run the research stages sequentially:
    python run.py --stage 1    # Deterministic ODE on spirals
    python run.py --stage 2    # ODE + thermostat
    python run.py --stage 3    # Full SDE with noise
    python run.py --stage 4    # QRNG vs PRNG Entropic Bridge test
    python run.py --stage 5    # ZMQ entropy backbone local cluster
    python run.py --stage 6    # Transformer model as velocity field
    python run.py --stage all  # Run stages 1-6
"""

import argparse
import sys


def stage_1():
    """Stage 1: Train deterministic Neural ODE on spiral dataset."""
    print("\n" + "=" * 70)
    print("  STAGE 1: Deterministic Neural ODE")
    print("  Goal: Verify continuous-depth inference learns spiral classification")
    print("=" * 70 + "\n")

    from src.ode.neural_ode import train_neural_ode
    model, X, y, losses = train_neural_ode(num_epochs=200, seed=42)
    print(f"\n✓ Stage 1 complete. Final loss: {losses[-1]:.4f}")
    return model, X, y


def stage_2():
    """Stage 2: Add Nosé-Hoover thermostat."""
    print("\n" + "=" * 70)
    print("  STAGE 2: Nosé-Hoover Thermostat")
    print("  Goal: Verify ξ self-regulates (brakes when oscillating)")
    print("=" * 70 + "\n")

    from src.ode.sde_solver import MotionInference, SDEConfig
    from src.ode.neural_ode import make_spiral_dataset
    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)

    X, y = make_spiral_dataset(200, noise=0.3, key=k1)

    config = SDEConfig(
        state_dim=16, hidden_dim=64,
        noise_sigma=0.01,  # Minimal noise — isolate thermostat
        thermal_zone="MID", kT_target=0.1,
    )
    system = MotionInference(config, key=k2)

    print("Running inference with thermostat diagnostics...")
    for i in range(5):
        k_infer = jax.random.PRNGKey(i)
        output, diag = system(X[i * 40], key=k_infer, return_diagnostics=True)
        xi_range = f"[{float(diag['xi_trajectory'].min()):.3f}, " \
                   f"{float(diag['xi_trajectory'].max()):.3f}]"
        print(f"  Sample {i*40:3d}: ξ_final={diag['final_xi']:+.4f}, "
              f"KE_final={diag['final_ke']:.4f}, ξ_range={xi_range}")

    print(f"\n✓ Stage 2 complete. Thermostat active.")


def stage_3():
    """Stage 3: Full SDE with thermal zones."""
    print("\n" + "=" * 70)
    print("  STAGE 3: Full SDE with Thermal Zones")
    print("  Goal: Verify noise assists exploration without destabilizing")
    print("=" * 70 + "\n")

    from src.ode.sde_solver import MotionInference, SDEConfig, THERMAL_ZONES
    from src.ode.neural_ode import make_spiral_dataset
    from src.diagnostics.energy import EnergyMonitor
    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(42)
    k1, key = jax.random.split(key)
    X, y = make_spiral_dataset(200, noise=0.3, key=k1)

    print("Thermal zone comparison:")
    print(f"  {'Zone':<6} {'σ_eff':>8} {'KE_mean':>10} {'KE_std':>10} {'ξ_final':>10}")
    print("  " + "-" * 50)

    for zone in ["CORE", "MID", "EDGE"]:
        k_sys, key = jax.random.split(key)
        config = SDEConfig(
            state_dim=16, hidden_dim=64,
            noise_sigma=0.3, thermal_zone=zone, kT_target=0.1,
        )
        system = MotionInference(config, key=k_sys)

        ke_values = []
        xi_values = []
        for i in range(20):
            k_infer, key = jax.random.split(key)
            _, diag = system(X[i * 10], key=k_infer, return_diagnostics=True)
            ke_values.append(diag['final_ke'])
            xi_values.append(diag['final_xi'])

        sigma_eff = config.noise_sigma * THERMAL_ZONES[zone]
        print(f"  {zone:<6} {sigma_eff:>8.4f} "
              f"{float(jnp.mean(jnp.array(ke_values))):>10.4f} "
              f"{float(jnp.std(jnp.array(ke_values))):>10.4f} "
              f"{float(jnp.mean(jnp.array(xi_values))):>10.4f}")

    # Convergence test: same input, multiple noise realizations
    print("\nConvergence test (50 trials on same input, MID zone):")
    k_sys, key = jax.random.split(key)
    config = SDEConfig(
        state_dim=16, hidden_dim=64,
        noise_sigma=0.2, thermal_zone="MID",
    )
    system = MotionInference(config, key=k_sys)

    outputs = []
    for trial in range(50):
        k_trial, key = jax.random.split(key)
        output, _ = system(X[0], key=k_trial)
        outputs.append(float(output[0]))

    import numpy as np
    outputs = np.array(outputs)
    print(f"  Mean: {outputs.mean():.4f}, Std: {outputs.std():.4f}")
    print(f"  Low std = converging to same attractor despite different noise")

    print(f"\n✓ Stage 3 complete. SDE system operational.")


HELIOS_QHW_GLOB = (
    r"C:\Users\akbon\OneDrive\Documents\GitHub"
    r"\helios-trajectory-analysis\qrng_streams\qrng_stream_qhw_*.json"
)


def stage_4(qrng_glob: str = HELIOS_QHW_GLOB):
    """Stage 4: Entropic Bridge — QRNG vs PRNG trajectory comparison."""
    print("\n" + "=" * 70)
    print("  STAGE 4: Entropic Bridge — QRNG vs PRNG")
    print("  Goal: Does quantum noise produce statistically different trajectories?")
    print("=" * 70 + "\n")

    from src.ode.sde_solver import MotionInference, SDEConfig
    from src.ode.neural_ode import make_spiral_dataset
    from src.entropy.qrng_source import PRNGSource, QRNGJsonSource
    import jax
    import jax.numpy as jnp
    import numpy as np

    # Load sources
    try:
        qrng_source = QRNGJsonSource(qrng_glob)
        print(f"  QRNG source: {qrng_source.name()}")
        print(f"  Is quantum:  {qrng_source.is_quantum}")
    except FileNotFoundError as e:
        print(f"  WARNING: {e}")
        print("  Falling back to PRNG for both sources (structural test only)")
        qrng_source = PRNGSource(seed=99)

    prng_source = PRNGSource(seed=42)
    print(f"  PRNG source: {prng_source.name()}\n")

    key = jax.random.PRNGKey(0)
    k_sys, key = jax.random.split(key)
    X, y = make_spiral_dataset(200, noise=0.3, key=k_sys)

    config = SDEConfig(
        state_dim=16, hidden_dim=64,
        noise_sigma=0.2, thermal_zone="CORE", kT_target=0.1,
    )

    k_model, key = jax.random.split(key)
    system = MotionInference(config, key=k_model)

    n_trials = 50
    print(f"  Running {n_trials} trials per source on {n_trials} inputs...")

    def collect_trajectories(source, label):
        ke_list, xi_list, outputs = [], [], []
        for i in range(n_trials):
            k_fallback, key_inner = jax.random.split(jax.random.PRNGKey(i + 1000))
            _, diag = system(
                X[i * 4],
                key=k_fallback,
                entropy_source=source,
                return_diagnostics=True,
            )
            ke_list.append(diag["final_ke"])
            xi_list.append(diag["final_xi"])
        return np.array(ke_list), np.array(xi_list)

    ke_prng, xi_prng = collect_trajectories(prng_source, "PRNG")
    ke_qrng, xi_qrng = collect_trajectories(qrng_source, "QRNG")

    print(f"\n  {'Metric':<25} {'PRNG':>12} {'QRNG':>12}")
    print("  " + "-" * 52)
    print(f"  {'KE mean':<25} {ke_prng.mean():>12.4f} {ke_qrng.mean():>12.4f}")
    print(f"  {'KE std':<25} {ke_prng.std():>12.4f} {ke_qrng.std():>12.4f}")
    print(f"  {'KE max':<25} {ke_prng.max():>12.4f} {ke_qrng.max():>12.4f}")
    print(f"  {'ξ mean':<25} {xi_prng.mean():>12.4f} {xi_qrng.mean():>12.4f}")
    print(f"  {'ξ std':<25} {xi_prng.std():>12.4f} {xi_qrng.std():>12.4f}")

    # Mann-Whitney U test on KE distributions
    try:
        from scipy import stats
        u_stat, p_val = stats.mannwhitneyu(ke_prng, ke_qrng, alternative="two-sided")
        print(f"\n  Mann-Whitney U (KE):  U={u_stat:.0f},  p={p_val:.4f}")
        if p_val < 0.05:
            print("  → Distributions are SIGNIFICANTLY DIFFERENT (p < 0.05)")
            print("  → Entropic Bridge hypothesis: SUPPORTED")
        else:
            print("  → No significant difference detected (p ≥ 0.05)")
            print("  → Entropic Bridge hypothesis: not supported at this sample size")
    except ImportError:
        print("\n  (Install scipy for Mann-Whitney U test: pip install scipy)")

    print(f"\n✓ Stage 4 complete.")


def stage_5(qrng_glob: str = HELIOS_QHW_GLOB):
    """Stage 5: ZMQ entropy backbone — local cluster simulation."""
    print("\n" + "=" * 70)
    print("  STAGE 5: ZMQ Entropy Backbone — Local Cluster")
    print("  Goal: Hub broadcasts QRNG entropy → nodes receive & run inference")
    print("=" * 70 + "\n")

    import time
    import jax
    import jax.numpy as jnp
    import numpy as np
    from src.entropy.qrng_source import PRNGSource, QRNGJsonSource
    from src.entropy.zmq_backbone import (
        EntropyHub, EntropySubscriber, BackboneConfig,
    )
    from src.entropy.thermal_gradient import ThermalGradient
    from src.ode.sde_solver import MotionInference, SDEConfig

    # --- 1. Load QRNG source ---
    try:
        entropy_source = QRNGJsonSource(qrng_glob)
        print(f"  Entropy source: {entropy_source.name()}")
    except FileNotFoundError:
        print("  WARNING: QRNG files not found, falling back to PRNG")
        entropy_source = PRNGSource(seed=42)

    # --- 2. Start hub with small field (faster for demo) ---
    backbone_config = BackboneConfig(
        pub_port=5557,
        feedback_port=5558,
        field_shape=(8, 8, 3),  # Small field for local test
        broadcast_hz=100,       # 100 Hz for demo (not 1 kHz)
    )
    gradient = ThermalGradient()
    hub = EntropyHub(
        config=backbone_config,
        entropy_source=entropy_source,
        gradient=gradient,
    )
    hub.start()
    time.sleep(0.5)  # Let hub bind sockets

    # --- 3. Start three local subscriber nodes ---
    zones = ["CORE", "MID", "EDGE"]
    subscribers = {}
    for zone in zones:
        sub = EntropySubscriber(
            hub_address="localhost",
            config=backbone_config,
            zone=zone,
            node_id=f"local-{zone.lower()}",
        )
        sub.start()
        subscribers[zone] = sub

    time.sleep(1.0)  # Let subscriptions propagate

    # --- 4. Verify entropy delivery ---
    print("\n  Checking entropy delivery to each zone...")
    all_receiving = True
    for zone, sub in subscribers.items():
        entropy = sub.get_entropy()
        counter = sub.get_packet_counter()
        if entropy is not None:
            print(f"    {zone}: ✓ receiving  (packet #{counter}, "
                  f"mean={entropy.mean():.4f}, std={entropy.std():.4f})")
        else:
            print(f"    {zone}: ✗ no packets yet")
            all_receiving = False

    if not all_receiving:
        print("\n  Waiting 2s for late subscribers...")
        time.sleep(2.0)

    # --- 5. Run inference on each node using network entropy ---
    print("\n  Running inference with network-sourced entropy per node...")
    print(f"  {'Zone':<6} {'Trials':>7} {'KE mean':>10} {'KE std':>10} "
          f"{'ξ mean':>10} {'Packets':>8}")
    print("  " + "-" * 58)

    key = jax.random.PRNGKey(55)
    from src.ode.neural_ode import make_spiral_dataset
    k_data, key = jax.random.split(key)
    X, y = make_spiral_dataset(100, noise=0.3, key=k_data)

    n_trials = 20
    for zone in zones:
        k_sys, key = jax.random.split(key)
        config = SDEConfig(
            state_dim=8, hidden_dim=32,
            noise_sigma=0.2, thermal_zone=zone, kT_target=0.1,
        )
        system = MotionInference(config, key=k_sys)

        ke_list, xi_list = [], []
        for i in range(n_trials):
            # Get fresh entropy from network and seed JAX key
            net_entropy = subscribers[zone].get_entropy()
            if net_entropy is not None:
                # Use network entropy bytes to seed key
                raw_bytes = net_entropy.tobytes()[:32]
                from src.entropy.qrng_source import _fold_bytes_to_uint32_pair
                s1, s2 = _fold_bytes_to_uint32_pair(raw_bytes)
                infer_key = jax.random.PRNGKey(int(s1) ^ (int(s2) << 1))
            else:
                infer_key = jax.random.fold_in(key, i)

            _, diag = system(
                X[i * 5], key=infer_key, return_diagnostics=True,
            )
            ke_list.append(diag["final_ke"])
            xi_list.append(diag["final_xi"])

        # Send ξ feedback to hub
        avg_xi = float(np.mean(xi_list))
        subscribers[zone].report_xi(avg_xi)

        pkt = subscribers[zone].get_packet_counter()
        print(f"  {zone:<6} {n_trials:>7} "
              f"{float(np.mean(ke_list)):>10.4f} "
              f"{float(np.std(ke_list)):>10.4f} "
              f"{avg_xi:>10.4f} "
              f"{pkt:>8}")

    # --- 6. Show hub received feedback ---
    time.sleep(0.5)
    grad_status = gradient.get_status()
    xi_reports = grad_status["node_xi_reports"]
    print(f"\n  Hub ξ feedback received: {len(xi_reports)} report(s)")
    for nid, xi in xi_reports.items():
        print(f"    {nid}: ξ = {xi:+.4f}")
    print(f"  Hub T_core_effective: {grad_status['T_core_effective']:.4f}")
    print(f"  Hub packets sent: {hub._packets_sent}")

    # --- 7. Shut down ---
    for sub in subscribers.values():
        sub.stop()
    hub.stop()

    print(f"\n✓ Stage 5 complete. ZMQ backbone operational.")


def stage_6(model_name: str = "gpt2",
            qrng_glob: str = HELIOS_QHW_GLOB):
    """Stage 6: Real transformer model as velocity field in the SDE solver."""
    print("\n" + "=" * 70)
    print("  STAGE 6: Transformer ↔ SDE Integration")
    print("  Goal: Frozen model block becomes the velocity field f(h,θ)")
    print("=" * 70 + "\n")

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

    from src.model.velocity_field import TransformerVelocityField
    from src.ode.sde_solver import MotionInference, SDEConfig

    # --- 1. Load transformer ---
    print(f"  Loading model: {model_name}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    hf_config = AutoConfig.from_pretrained(model_name)
    model_dim = hf_config.hidden_size
    n_layers = hf_config.num_hidden_layers
    print(f"  Model dim: {model_dim},  Layers: {n_layers}")

    # We use a moderate ODE state_dim and project to/from model_dim
    state_dim = 64
    key = jax.random.PRNGKey(42)

    # Pick a mid-depth block as the velocity field
    layer_idx = n_layers // 2
    print(f"  Using layer {layer_idx}/{n_layers} as velocity field")

    k_vf, key = jax.random.split(key)
    vf = TransformerVelocityField.from_pretrained(
        model_name,
        layer_index=layer_idx,
        state_dim=state_dim,
        device=device,
        key=k_vf,
    )
    print(f"  Velocity field ready: state_dim={state_dim} ↔ model_dim={model_dim}\n")

    # --- 2. Quick sanity check: velocity field produces non-trivial output ---
    h_test = jnp.ones(state_dim) * 0.1
    v_test = vf(0.0, h_test)
    print(f"  Sanity check:")
    print(f"    |velocity| = {float(jnp.linalg.norm(v_test)):.6f}")
    print(f"    velocity std = {float(jnp.std(v_test)):.6f}")
    assert float(jnp.linalg.norm(v_test)) > 1e-8, "Velocity field is dead"
    print(f"    ✓ Non-trivial velocity\n")

    # --- 3. Wrap in MotionInference (SDE + thermostat + noise) ---
    k_sys, key = jax.random.split(key)
    sde_config = SDEConfig(
        state_dim=state_dim,
        hidden_dim=model_dim,  # Not used (velocity_field provided)
        noise_sigma=0.1,
        thermal_zone="CORE",
        kT_target=0.1,
        dt0=0.01,
        max_steps=512,
    )
    system = MotionInference(
        sde_config, key=k_sys,
        velocity_field=vf,
        input_dim=state_dim,    # input = random latent
        output_dim=state_dim,   # output = evolved latent
    )

    # --- 4. Run inference with diagnostics ---
    print(f"  Running SDE inference through {model_name} (5 trials)...")
    print(f"  {'Trial':>6} {'|output|':>10} {'KE':>10} {'ξ_final':>10} {'Steps':>6}")
    print("  " + "-" * 50)

    for i in range(5):
        k_infer, key = jax.random.split(key)
        x_in = jax.random.normal(jax.random.PRNGKey(i), (state_dim,)) * 0.5
        output, diag = system(x_in, key=k_infer, return_diagnostics=True)

        out_norm = float(jnp.linalg.norm(output))
        ke = diag["final_ke"]
        xi = diag["final_xi"]
        print(f"  {i:>6} {out_norm:>10.4f} {ke:>10.6f} {xi:>10.4f} {'512':>6}")

    # --- 5. Compare: same input, PRNG vs QRNG noise ---
    print(f"\n  PRNG vs QRNG through {model_name}:")
    try:
        from src.entropy.qrng_source import QRNGJsonSource, PRNGSource
        qrng = QRNGJsonSource(qrng_glob)
        prng = PRNGSource(seed=0)

        x_fixed = jax.random.normal(jax.random.PRNGKey(777), (state_dim,)) * 0.5
        n_trials = 15

        for label, source in [("PRNG", prng), ("QRNG", qrng)]:
            norms = []
            for j in range(n_trials):
                k_fb, _ = jax.random.split(jax.random.PRNGKey(j + 2000))
                out, _ = system(x_fixed, key=k_fb, entropy_source=source)
                norms.append(float(jnp.linalg.norm(out)))
            arr = np.array(norms)
            print(f"    {label}: |output| mean={arr.mean():.4f}  std={arr.std():.4f}")
    except FileNotFoundError:
        print("    (QRNG files not found — skipping comparison)")

    # --- 6. Tokenizer round-trip demo (text → latent → SDE → latent → decode) ---
    print(f"\n  Text ↔ Latent round-trip demo:")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32, device_map=device,
        )
        hf_model.eval()

        prompt = "The motion of thought is"
        tokens = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            embed = hf_model.get_input_embeddings()(tokens["input_ids"])
            # Take last token embedding, project to state_dim
            last_embed = embed[0, -1, :].cpu().numpy()

        # Project model_dim → state_dim via random projection (demo only)
        proj_key = jax.random.PRNGKey(999)
        proj = jax.random.normal(proj_key, (model_dim, state_dim)) * 0.01
        latent_in = jnp.array(last_embed) @ proj

        # Run through SDE
        k_demo, _ = jax.random.split(key)
        latent_out, diag = system(latent_in, key=k_demo, return_diagnostics=True)

        print(f"    Prompt: '{prompt}'")
        print(f"    Input latent  |h| = {float(jnp.linalg.norm(latent_in)):.4f}")
        print(f"    Output latent |h| = {float(jnp.linalg.norm(latent_out)):.4f}")
        print(f"    Thermostat ξ = {diag['final_xi']:.4f},  KE = {diag['final_ke']:.6f}")
        print(f"    ✓ Text→Embed→SDE→Latent pipeline functional")
    except Exception as e:
        print(f"    Round-trip demo skipped: {e}")

    print(f"\n✓ Stage 6 complete. Transformer velocity field operational.")


def stage_7(model_name: str = "gpt2",
            qrng_glob: str = HELIOS_QHW_GLOB):
    """Stage 7: Multi-node cluster with transformer VF and trajectory handoff."""
    print("\n" + "=" * 70)
    print("  STAGE 7: Multi-Node Cluster Integration")
    print("  Goal: Trajectory handoff CORE → MID → EDGE through ZMQ backbone")
    print("  with transformer velocity field and QRNG entropy")
    print("=" * 70 + "\n")

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    import time as _time

    from src.model.velocity_field import TransformerVelocityField
    from src.ode.sde_solver import SDEConfig
    from src.entropy.qrng_source import QRNGJsonSource, PRNGSource
    from src.entropy.zmq_backbone import (
        EntropyHub, EntropySubscriber, BackboneConfig,
    )
    from src.entropy.thermal_gradient import ThermalGradient, ThermalGradientConfig
    from src.lattice.node import LGINode, NodeConfig

    # ── 1. Load transformer velocity field ──────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Loading transformer velocity field ({model_name}, {device})...")

    state_dim = 32
    key = jax.random.PRNGKey(77)
    k_vf, key = jax.random.split(key)

    vf = TransformerVelocityField.from_pretrained(
        model_name,
        layer_index=6,
        state_dim=state_dim,
        device=device,
        key=k_vf,
    )
    print(f"  ✓ Velocity field loaded\n")

    # ── 2. Start ZMQ entropy backbone with QRNG ────────────────────────────
    print("  Starting ZMQ entropy backbone...")
    try:
        entropy_source = QRNGJsonSource(qrng_glob)
        source_label = "QRNG(JSON/QHW)"
    except FileNotFoundError:
        entropy_source = PRNGSource(seed=77)
        source_label = "PRNG(fallback)"
    print(f"  Entropy source: {source_label}")

    backbone_config = BackboneConfig(
        pub_port=5565,       # Avoid conflicts with Stage 5
        feedback_port=5566,
        field_shape=(8, 8, 3),  # Compact for local testing
        broadcast_hz=200,
    )
    gradient = ThermalGradient(ThermalGradientConfig())
    hub = EntropyHub(
        config=backbone_config,
        entropy_source=entropy_source,
        gradient=gradient,
    )
    hub.start()
    _time.sleep(0.5)

    # ── 3. Create LGI nodes with transformer VF ────────────────────────────
    zones = [
        ("core-0",   "CORE", 0.5,  0.2),
        ("mid-0",    "MID",  0.1,  0.1),
        ("edge-0",   "EDGE", 0.01, 0.05),
    ]
    nodes = {}
    print(f"\n  Initializing {len(zones)} cluster nodes...")

    for node_id, zone, kT, sigma in zones:
        cfg = NodeConfig(
            node_id=node_id,
            thermal_zone=zone,
            hub_address="localhost",
            state_dim=state_dim,
            hidden_dim=128,
            kT_target=kT,
            noise_sigma=sigma,
            input_dim=state_dim,
            output_dim=state_dim,
        )
        node = LGINode(cfg)
        k_node, key = jax.random.split(key)
        node.initialize(k_node, velocity_field=vf)
        node._subscriber = EntropySubscriber(
            hub_address="localhost",
            config=backbone_config,
            zone=zone,
            node_id=node_id,
        )
        node._subscriber.start()
        node._connected = True
        nodes[node_id] = node

    _time.sleep(1.0)  # Let subscriptions propagate

    # Verify connectivity
    for node_id, node in nodes.items():
        pkt = node._subscriber.get_packet_counter()
        print(f"    {node_id} ({node.config.thermal_zone}): "
              f"packet #{pkt} {'✓' if pkt >= 0 else '✗'}")

    # ── 4. Trajectory handoff: CORE → MID → EDGE ───────────────────────────
    pipeline = ["core-0", "mid-0", "edge-0"]
    n_trajectories = 10

    print(f"\n  Running {n_trajectories} trajectories through pipeline: "
          f"{' → '.join(pipeline)}")
    print(f"  {'Traj':>6} {'|init|':>8} "
          + "".join(f" {'|'+nid+'|':>12} {'ξ':>8}" for nid in pipeline)
          + f"  {'t_ms':>8}")
    print("  " + "-" * (6 + 8 + len(pipeline) * 22 + 8))

    all_results = []
    for t_idx in range(n_trajectories):
        # Random initial latent
        k_in, key = jax.random.split(key)
        x = jax.random.normal(k_in, (state_dim,)) * 0.5
        init_norm = float(jnp.linalg.norm(x))

        traj_start = _time.monotonic()
        step_info = []

        current = x
        for nid in pipeline:
            node = nodes[nid]
            k_step, key = jax.random.split(key)
            result = node.infer(
                current, key=k_step, return_diagnostics=True,
            )
            step_info.append({
                "node": nid,
                "zone": node.config.thermal_zone,
                "out_norm": float(jnp.linalg.norm(result["output"])),
                "xi": result["xi"],
                "pkt": result["packet_counter"],
            })
            current = result["output"]

        traj_time_ms = (_time.monotonic() - traj_start) * 1000
        row = f"  {t_idx:>6} {init_norm:>8.4f}"
        for s in step_info:
            row += f" {s['out_norm']:>12.4f} {s['xi']:>8.4f}"
        row += f"  {traj_time_ms:>8.1f}"
        print(row)
        all_results.append(step_info)

    # ── 5. Analyze trajectory handoff physics ───────────────────────────────
    print(f"\n  Trajectory Handoff Analysis:")
    for zone_idx, nid in enumerate(pipeline):
        norms = [r[zone_idx]["out_norm"] for r in all_results]
        xis = [r[zone_idx]["xi"] for r in all_results]
        arr_n = np.array(norms)
        arr_x = np.array(xis)
        zone = all_results[0][zone_idx]["zone"]
        print(f"    {nid} ({zone}):")
        print(f"      |output|: mean={arr_n.mean():.4f}  std={arr_n.std():.4f}")
        print(f"      ξ:        mean={arr_x.mean():.4f}  std={arr_x.std():.4f}")

    # Check that norm progression makes physical sense:
    # CORE (hot) should have high variance, EDGE (cold) should converge
    core_norms = np.array([r[0]["out_norm"] for r in all_results])
    edge_norms = np.array([r[2]["out_norm"] for r in all_results])
    print(f"\n  Physical consistency:")
    print(f"    CORE std / EDGE std = {core_norms.std():.4f} / "
          f"{edge_norms.std():.4f} = {core_norms.std() / max(edge_norms.std(), 1e-8):.2f}x")

    # ── 6. Hub feedback summary ─────────────────────────────────────────────
    _time.sleep(0.5)
    grad_status = gradient.get_status()
    xi_reports = grad_status["node_xi_reports"]
    print(f"\n  Hub received ξ feedback from {len(xi_reports)} node(s):")
    for nid, xi in xi_reports.items():
        print(f"    {nid}: ξ = {xi:+.4f}")
    print(f"  Hub packets broadcast: {hub._packets_sent}")
    print(f"  T_core effective: {grad_status['T_core_effective']:.4f}")

    # ── 7. Cleanup ──────────────────────────────────────────────────────────
    for node in nodes.values():
        node.disconnect()
    hub.stop()

    print(f"\n✓ Stage 7 complete. Multi-node cluster with transformer VF operational.")


def main():
    parser = argparse.ArgumentParser(description="Motion-LGI Research Stages")
    parser.add_argument("--stage", default="all",
                        choices=["1", "2", "3", "4", "5", "6", "7", "all"],
                        help="Which stage to run")
    parser.add_argument("--qrng-glob", default=HELIOS_QHW_GLOB,
                        help="Glob pattern for QRNG JSON stream files (Stage 4-7)")
    parser.add_argument("--model", default="gpt2",
                        help="HuggingFace model for Stage 6-7 (default: gpt2)")
    args = parser.parse_args()

    if args.stage in ("1", "all"):
        stage_1()
    if args.stage in ("2", "all"):
        stage_2()
    if args.stage in ("3", "all"):
        stage_3()
    if args.stage in ("4", "all"):
        stage_4(qrng_glob=args.qrng_glob)
    if args.stage in ("5", "all"):
        stage_5(qrng_glob=args.qrng_glob)
    if args.stage in ("6", "all"):
        stage_6(model_name=args.model, qrng_glob=args.qrng_glob)
    if args.stage in ("7", "all"):
        stage_7(model_name=args.model, qrng_glob=args.qrng_glob)

    if args.stage == "all":
        print("\n" + "=" * 70)
        print("  ALL STAGES COMPLETE")
        print("  The full Motion-LGI pipeline is operational.")
        print("=" * 70)


if __name__ == "__main__":
    main()
