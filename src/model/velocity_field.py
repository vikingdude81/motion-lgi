"""
Velocity Field: The neural network that defines the "speed and direction" of thought.

In standard inference: input → layer1 → layer2 → ... → output (discrete jumps)
In motion inference: input → continuous flow governed by dh/dt = f(h,θ)

The velocity field IS your model. Your existing 1B geometry-based model
becomes `f` — the function the ODE solver calls repeatedly to evolve state.
"""

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
from typing import Optional


class MLPVelocityField(eqx.Module):
    """
    Simple MLP velocity field for toy problems (Stage 1-2).
    
    This defines the vector field f(t, h, args) that the ODE solver integrates.
    For every point h in state space, this returns the "velocity" — which 
    direction and how fast the state should move.
    
    Replace this with your 1B model block at Stage 6.
    """
    layers: list
    activation: callable = eqx.field(static=True)

    def __init__(self, state_dim: int, hidden_dim: int = 128,
                 num_hidden: int = 2, *, key: jax.random.PRNGKey):
        keys = jax.random.split(key, num_hidden + 1)

        self.layers = []
        # Input projection
        self.layers.append(eqx.nn.Linear(state_dim, hidden_dim, key=keys[0]))
        # Hidden layers
        for i in range(num_hidden - 1):
            self.layers.append(eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[i + 1]))
        # Output projection (same dim as input — velocity lives in state space)
        self.layers.append(eqx.nn.Linear(hidden_dim, state_dim, key=keys[-1]))

        self.activation = jax.nn.tanh

    def __call__(self, t, h, args=None):
        """
        Compute velocity at state h and time t.
        
        Args:
            t: Current "computational time" (depth). Can be used for
               time-dependent dynamics but often ignored in basic setups.
            h: Current hidden state [state_dim]
            args: Optional additional arguments (e.g., conditioning)
            
        Returns:
            dh/dt: Velocity vector [state_dim] — direction and magnitude of flow
        """
        x = h
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        # Final layer: no activation — velocity can be any magnitude/direction
        x = self.layers[-1](x)
        return x


class ResNetVelocityField(eqx.Module):
    """
    Residual velocity field — better for deeper dynamics.
    
    The residual connection means f(t,h) = h + g(h), which biases
    the system toward small perturbations. This is more stable for
    long integration times and prevents the velocity from exploding.
    """
    net: eqx.nn.MLP
    scale: jnp.ndarray  # Learnable output scaling

    def __init__(self, state_dim: int, hidden_dim: int = 128,
                 depth: int = 2, *, key: jax.random.PRNGKey):
        k1, k2 = jax.random.split(key)
        self.net = eqx.nn.MLP(
            in_size=state_dim + 1,  # +1 for time
            out_size=state_dim,
            width_size=hidden_dim,
            depth=depth,
            activation=jax.nn.gelu,
            key=k1,
        )
        # Start with small velocities
        self.scale = jnp.ones(state_dim) * 0.1

    def __call__(self, t, h, args=None):
        # Concatenate time as input — allows time-varying dynamics
        t_broadcast = jnp.array([t])
        x = jnp.concatenate([h, t_broadcast])
        return self.net(x) * self.scale


class FrozenModelVelocityField(eqx.Module):
    """
    Wrapper for using your existing trained model as a velocity field.
    
    Stage 6: Your 1B geometry-based safety model becomes f(h,θ).
    The model's forward pass defines "given this hidden state, 
    here's the direction to move."
    
    The weights stay FROZEN — the SDE wrapper adds damping and 
    noise between solver calls.
    
    Usage:
        # Load your trained model
        model_block = load_your_1b_model_block()
        
        # Wrap it as a velocity field
        vf = FrozenModelVelocityField(model_block)
        
        # Pass to ODE solver
        solution = solve_neural_ode(vf, initial_state, t_span)
    """
    # Placeholder — replace with your actual model type
    forward_fn: callable = eqx.field(static=True)
    input_proj: Optional[eqx.nn.Linear]
    output_proj: Optional[eqx.nn.Linear]

    def __init__(self, forward_fn: callable,
                 model_dim: int = None, state_dim: int = None,
                 *, key: jax.random.PRNGKey = None):
        """
        Args:
            forward_fn: Your model's forward pass (frozen, no gradients)
            model_dim: Your model's internal dimension
            state_dim: The ODE state dimension (may differ from model_dim)
            key: PRNG key for projection layers
        """
        self.forward_fn = forward_fn

        if model_dim and state_dim and model_dim != state_dim and key is not None:
            k1, k2 = jax.random.split(key)
            self.input_proj = eqx.nn.Linear(state_dim, model_dim, key=k1)
            self.output_proj = eqx.nn.Linear(model_dim, state_dim, key=k2)
        else:
            self.input_proj = None
            self.output_proj = None

    def __call__(self, t, h, args=None):
        x = h
        if self.input_proj is not None:
            x = self.input_proj(x)

        # Your model's forward pass — called repeatedly by the ODE solver
        # This is where your 1B model's weights define the velocity
        velocity = self.forward_fn(x)

        if self.output_proj is not None:
            velocity = self.output_proj(velocity)

        return velocity


class TransformerVelocityField(eqx.Module):
    """
    Adapter that wraps a HuggingFace transformer block as a velocity field.

    Stage 6: The model's hidden-state residual becomes the ODE velocity:

        velocity = TransformerBlock(h) - h

    This is the natural fit because modern transformer blocks already
    compute residuals (pre-norm + attention + FFN + residual), so the
    "movement" the block produces IS the velocity in state space.

    Supports any ``transformers.AutoModelForCausalLM`` with frozen weights.
    The JAX↔PyTorch bridge uses ``jax.dlpack`` for zero-copy transfers
    on GPU (falls back to numpy on CPU).

    Usage::

        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained("your-model")
        vf = TransformerVelocityField.from_pretrained(
            "your-model", layer_index=12, state_dim=32, key=key,
        )
        # Now usable with NoseHooverDynamics / MotionInference
    """
    _forward_fn: callable = eqx.field(static=True)
    _model_dim: int = eqx.field(static=True)
    _state_dim: int = eqx.field(static=True)
    input_proj: eqx.nn.Linear
    output_proj: eqx.nn.Linear
    _scale: jnp.ndarray

    def __init__(self, forward_fn: callable, model_dim: int, state_dim: int,
                 *, key: jax.random.PRNGKey):
        k1, k2 = jax.random.split(key)
        self._forward_fn = forward_fn
        self._model_dim = model_dim
        self._state_dim = state_dim
        self.input_proj = eqx.nn.Linear(state_dim, model_dim, key=k1)
        self.output_proj = eqx.nn.Linear(model_dim, state_dim, key=k2)
        # Small initial scale — prevents early velocity explosion
        self._scale = jnp.ones(state_dim) * 0.1

    def __call__(self, t, h, args=None):
        """ODE velocity field interface: f(t, h) → dh/dt."""
        # Project ODE state → model dim
        x = self.input_proj(h)
        # Run frozen transformer block and compute residual velocity
        velocity_model = self._forward_fn(x)
        # Project back → ODE state dim
        velocity = self.output_proj(velocity_model) * self._scale
        return velocity

    # ----- convenience constructors -----

    @staticmethod
    def from_pretrained(model_name_or_path: str, *,
                        layer_index: int = -1,
                        state_dim: int = 32,
                        device: str = "cpu",
                        key: jax.random.PRNGKey):
        """
        Load a single transformer block from a HuggingFace model.

        Args:
            model_name_or_path: HuggingFace model ID or local path.
            layer_index: Which transformer block to use as the velocity
                field.  -1 = last block.
            state_dim: Dimension of the ODE hidden state.
            device: ``"cpu"`` or ``"cuda"``.
            key: JAX PRNG key for the projection layers.

        Returns:
            TransformerVelocityField ready for use with the SDE solver.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoConfig

        config = AutoConfig.from_pretrained(model_name_or_path)
        model_dim = config.hidden_size

        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.float32,
            device_map=device,
        )
        hf_model.eval()
        for p in hf_model.parameters():
            p.requires_grad_(False)

        # Extract the target transformer block
        blocks = _extract_transformer_blocks(hf_model, config)
        if layer_index < 0:
            layer_index = len(blocks) + layer_index
        block = blocks[layer_index]

        # Build a pure-function closure the ODE solver can call.
        # We use jax.pure_callback so the PyTorch call happens at
        # *runtime*, not during JAX's abstract tracing pass.
        _block_device = next(block.parameters()).device

        @torch.no_grad()
        def _torch_forward_pretrained(x_np):
            x_torch = torch.from_numpy(x_np.copy()).to(device=_block_device)
            x_torch = x_torch.unsqueeze(0).unsqueeze(0)  # [1, 1, model_dim]
            out = block(x_torch)[0]                       # [1, 1, model_dim]
            residual = (out.squeeze(0).squeeze(0) - x_torch.squeeze(0).squeeze(0))
            return residual.cpu().numpy()

        def forward_fn(x_jax: jnp.ndarray) -> jnp.ndarray:
            out_shape = jax.ShapeDtypeStruct(x_jax.shape, x_jax.dtype)
            return jax.pure_callback(
                lambda x: jnp.array(_torch_forward_pretrained(np.asarray(x))),
                out_shape,
                x_jax,
                vmap_method='sequential',
            )

        return TransformerVelocityField(
            forward_fn, model_dim=model_dim, state_dim=state_dim, key=key,
        )

    @staticmethod
    def from_block(block, model_dim: int, state_dim: int, *,
                   device: str = "cpu", key: jax.random.PRNGKey):
        """Wrap an already-loaded ``nn.Module`` transformer block."""
        import torch

        _block_device = (device if isinstance(device, str)
                        else next(block.parameters()).device)

        @torch.no_grad()
        def _torch_forward_block(x_np):
            x_torch = torch.from_numpy(x_np.copy()).to(device=_block_device)
            x_torch = x_torch.unsqueeze(0).unsqueeze(0)
            out = block(x_torch)[0]
            residual = (out.squeeze(0).squeeze(0) - x_torch.squeeze(0).squeeze(0))
            return residual.cpu().numpy()

        def forward_fn(x_jax: jnp.ndarray) -> jnp.ndarray:
            out_shape = jax.ShapeDtypeStruct(x_jax.shape, x_jax.dtype)
            return jax.pure_callback(
                lambda x: jnp.array(_torch_forward_block(np.asarray(x))),
                out_shape,
                x_jax,
                vmap_method='sequential',
            )

        return TransformerVelocityField(
            forward_fn, model_dim=model_dim, state_dim=state_dim, key=key,
        )


def _extract_transformer_blocks(model, config) -> list:
    """
    Extract the list of transformer blocks from a HuggingFace model.

    Handles GPT-2/GPTNeoX/LLaMA/Mistral/Qwen/Phi/Gemma model families:

    - ``model.transformer.h``       (GPT-2)
    - ``model.gpt_neox.layers``     (GPTNeoX / Pythia)
    - ``model.model.layers``        (LLaMA / Mistral / Qwen / Gemma)
    """
    for attr_chain in [
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "layers"),
    ]:
        obj = model
        try:
            for attr in attr_chain:
                obj = getattr(obj, attr)
            return list(obj)
        except AttributeError:
            continue
    raise ValueError(
        f"Cannot find transformer blocks in {type(model).__name__}. "
        f"Supported: GPT-2, GPTNeoX/Pythia, LLaMA, Mistral, Qwen, Phi, Gemma."
    )
