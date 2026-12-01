"""Read generator weights shared by training initialization and CLI inference."""
from pathlib import Path

import torch
from safetensors.torch import load_file


def load_generator_state(path, *, use_ema=False, require_ema=False):
    path = Path(path)
    if path.is_dir():
        shards = sorted(path.glob("*.safetensors"))
        if not shards:
            raise ValueError(f"No safetensors weights in {path}; convert DCP checkpoints to .pt first")
        state = {}
        for shard in shards:
            state.update(load_file(str(shard), device="cpu"))
    elif path.suffix == ".safetensors":
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)

    if use_ema and "generator_ema" in state:
        state = state["generator_ema"]
    elif use_ema and require_ema:
        raise ValueError(f"--use_ema requested, but {path} has no generator_ema weights")
    elif "generator" in state:
        state = state["generator"]
    elif "model" in state:
        state = state["model"]

    state = {key.replace("_fsdp_wrapped_module.", "")
             .replace("_checkpoint_wrapped_module.", "")
             .replace("_orig_mod.", ""): value for key, value in state.items()}
    # Raw Wan checkpoints omit the WanDiffusionWrapper's `model.` prefix.
    if state and not any(key.startswith("model.") for key in state):
        state = {f"model.{key}": value for key, value in state.items()}
    return state
