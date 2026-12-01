"""Lazy JIT loader for the hand-written CUDA al_cl_y forward kernel. Disable entirely with ``MONARCH_FAST_CUDA=0``."""

from __future__ import annotations

import os
import threading
import warnings
from pathlib import Path

import torch

_SRC = Path(__file__).parent / "csrc" / "al_cl_y_fwd.cu"
_lock = threading.Lock()
_state: dict = {}


def _arch_flag() -> str:
    major, minor = torch.cuda.get_device_capability()
    # mma.sync m16n8k16 + ldmatrix.trans need sm_80; the "a" (arch-specific)
    # suffix exists from sm_90 on and is required to emit sm_100 ldmatrix.
    suffix = "a" if major >= 9 else ""
    cc = f"{major}{minor}"
    return f"-gencode=arch=compute_{cc}{suffix},code=sm_{cc}{suffix}"


def load():
    """Return the compiled module, or ``None`` if it is not usable here."""
    if os.environ.get("MONARCH_FAST_CUDA", "1") == "0" or not torch.cuda.is_available():
        return None
    capability = torch.cuda.get_device_capability()
    if capability in _state:
        return _state[capability]
    with _lock:
        if capability in _state:
            return _state[capability]
        mod = None
        if os.environ.get("MONARCH_FAST_CUDA", "1") != "0" and torch.cuda.is_available():
            try:
                major, _ = torch.cuda.get_device_capability()
                if major < 8:
                    raise RuntimeError(f"sm_{major}x is below the sm_80 requirement")
                from torch.utils.cpp_extension import load as _load
                mod = _load(
                    name=f"monarch_rt_al_cl_y_fwd_sm{capability[0]}{capability[1]}",
                    sources=[str(_SRC)],
                    extra_cuda_cflags=["-O3", "--use_fast_math", _arch_flag()],
                    verbose=False,
                )
            except Exception as exc:                      # pragma: no cover
                warnings.warn(f"Monarch CUDA al_cl_y forward unavailable; using Triton: "
                              f"{type(exc).__name__}: {exc}", RuntimeWarning)
                mod = None
        _state[capability] = mod
        return mod
