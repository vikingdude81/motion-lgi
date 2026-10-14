"""Inspect NanoGPT checkpoints for the Motion-LGI crossover probe."""
import torch
from pathlib import Path
from dataclasses import dataclass, field

@dataclass
class TrainingConfig:
    """Stub to satisfy unpickling of stage checkpoints."""
    def __getattr__(self, item):
        raise AttributeError(item)

CKPT_DIR = Path(r"C:\Users\akbon\OneDrive\Documents\GitHub\harmonic-field-consciousness\NanoGPT\checkpoints")

for name in ["best.pt", "stage1_tinystories.pt", "stage4_knowledge.pt"]:
    ck = torch.load(CKPT_DIR / name, map_location="cpu", weights_only=False)
    print(name, "| keys:", list(ck.keys())[:6], "| iter:", ck.get("iter_num"))
    print("  model_args:", ck.get("model_args"))
    sd = ck["model"]
    n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
    print("  n_params:", n)
    print("  sample keys:", list(sd.keys())[:5])
    # find block structure
    blocks = sorted({k.split(".")[1] for k in sd if k.split(".")[0] in ("blocks", "transformer") and k.split(".")[1].isdigit()}, key=int)
    prefix = "blocks" if any(k.startswith("blocks.") for k in sd) else "transformer"
    print("  n_blocks:", len(blocks), "| block0 params:", [k for k in sd if k.startswith(f"{prefix}.{blocks[0]}.")][:6])
    cfg = ck.get("config")
    if cfg is not None:
        print("  config:", {k: v for k, v in vars(cfg).items() if isinstance(v, (int, float, str, bool))} if hasattr(cfg, "__dict__") else cfg)
