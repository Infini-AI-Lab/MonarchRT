"""Optimized single-refinement inference. Autograd and block-causal training are handled by ``attention.py`` and ``_autograd.py``."""

from __future__ import annotations

import os

import torch
import triton

from ._layout import _get_rearrange_fns
from . import _cuda
from .triton.inference import _al_cl_y_fwd, _z_fwd

# ---------------------------------------------------------------------------
# Launch configuration (all overridable via MONARCH_FAST_<name> for tuning).
# ---------------------------------------------------------------------------

_DEFAULTS = {
    "Q_FRAME_CHUNK": 0,
    "FT": 1,
    "AL_CL_Y_BLOCK_J": 32, # >32 pushes Triton onto tcgen05 -> 512 TMEM cols -> 1 CTA/SM
    "AL_CL_Y_BLOCK_L": 0,
    "AL_CL_Y_UNROLL_A": 3, # unrolled allows independent MMA accumulator chains
    "AL_CL_Y_WARPS": 2,
    "AL_CL_Y_STAGES": 1,
    "Z_MAX_I": 128,
    "Z_BLOCK_FK": 0,
    "Z_WARPS": 4,
    "Z_STAGES": 2,
}


def _cfg(name):
    env = os.environ.get(f"MONARCH_FAST_{name}")
    return _DEFAULTS[name] if env is None else int(env)


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _monarch_fwd(q6: torch.Tensor, k_view: torch.Tensor, v_view: torch.Tensor,
                 sm_scale: float) -> torch.Tensor:
    with torch.cuda.device(q6.device):
        return _monarch_fwd_on_device(q6, k_view, v_view, sm_scale)


def _monarch_fwd_on_device(q6, k_view, v_view, sm_scale):
    chunk = _cfg("Q_FRAME_CHUNK")
    if chunk < 0:
        raise ValueError("MONARCH_FAST_Q_FRAME_CHUNK must be nonnegative (0 = full)")
    if chunk == 0 or chunk >= q6.shape[1]:
        return _monarch_fwd_full(q6, k_view, v_view, sm_scale)
    z = torch.empty_like(q6)
    for start in range(0, q6.shape[1], chunk):
        q_part = q6[:, start:start + chunk].contiguous()
        part = _monarch_fwd_full(q_part, k_view, v_view, sm_scale)
        z[:, start:start + chunk].copy_(part)
        del part, q_part
    return z


def _monarch_fwd_full(q6: torch.Tensor, k_view: torch.Tensor, v_view: torch.Tensor,
                     sm_scale: float) -> torch.Tensor:
    """q6: (b, a, i, j, h, d) contiguous;  k/v: (b, S, h, d) with S = f*i*j."""
    B, A, K1, J, H, D = q6.shape
    if k_view.shape != v_view.shape or k_view.shape[0] != B or k_view.shape[2:] != (H, D):
        raise ValueError("Monarch Q/K/V batch, head, and channel dimensions must match")
    if any(t.dtype != q6.dtype or t.device != q6.device for t in (k_view, v_view)):
        raise ValueError("Monarch Q/K/V must share a dtype and device")
    # The optimized Triton kernel shares K/V strides and assumes packed heads.
    if (k_view.stride() != v_view.stride() or k_view.stride(-1) != 1
            or k_view.stride(-2) != D):
        k_view = k_view.contiguous()
        v_view = v_view.contiguous()
    S = k_view.shape[1]
    if S % (K1 * J):
        raise NotImplementedError(f"kv length {S} is not a multiple of {K1}*{J}")
    F = S // (K1 * J)
    FK = F * K1

    n_rows = B * H * A * FK * J
    i64 = n_rows * D > 2 ** 31 - 1     # switch the row offsets to 64-bit

    dtype, dev = q6.dtype, q6.device
    aL = torch.empty((n_rows, D), device=dev, dtype=dtype)
    yv = torch.empty((n_rows, D), device=dev, dtype=dtype)
    cL = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    z = torch.empty_like(q6)

    ext = _cuda.load() if (D == 128 and dtype == torch.bfloat16
                               and q6.is_contiguous() and k_view.is_contiguous()
                               and v_view.is_contiguous()
                               and max(q6.numel(), k_view.numel(), v_view.numel()) < 2**31) else None
    if ext is not None and ext.al_cl_y_fwd_tile_for(J) == 0:
        ext = None
    if ext is not None:
        ext.al_cl_y_fwd(q6, k_view, v_view, aL, yv, cL,
                   sm_scale * 1.4426950408889634, H, A, F, K1, J)
        q_scale = sm_scale
    else:
        BLOCK_J = max(16, min(_cfg("AL_CL_Y_BLOCK_J"), _next_pow2(J)))
        FT = min(_cfg("FT"), F)
        _al_cl_y_fwd[(K1 * H, triton.cdiv(F, FT), B)](
            q6, k_view, v_view, aL, yv, cL,
            sm_scale ** 0.5,
            q6.stride(0), q6.stride(1), q6.stride(2), q6.stride(3), q6.stride(4),
            k_view.stride(0), k_view.stride(1), k_view.stride(2),
            H=H, A=A, F=F, K1=K1, J=J, D=D, FT=FT,
            BLOCK_J=BLOCK_J, BLOCK_L=_cfg("AL_CL_Y_BLOCK_L") or max(16, _next_pow2(J)),
            NJ=triton.cdiv(J, BLOCK_J), UNROLL_A=_cfg("AL_CL_Y_UNROLL_A"), I64=i64,
            num_warps=_cfg("AL_CL_Y_WARPS"), num_stages=_cfg("AL_CL_Y_STAGES"),
        )
        q_scale = sm_scale ** 0.5

    # Splitting i makes every tile re-read the whole (F*K1, D) intermediate, so
    # keep it to one tile unless the monarch block is taller than Z_MAX_I.
    BLOCK_I = max(16, min(_next_pow2(K1), _cfg("Z_MAX_I")))
    # A wide key tile only performs well when the query tile is small, past
    # BLOCK_I=32 the pair no longer fits enough blocks per SM and 64 wins by 15-25%
    BLOCK_FK = _cfg("Z_BLOCK_FK") or (128 if BLOCK_I <= 32 else 64)
    _z_fwd[(J, B * H * A, triton.cdiv(K1, BLOCK_I))](
        q6, aL, yv, cL, z,
        q_scale,
        q6.stride(0), q6.stride(1), q6.stride(2), q6.stride(3), q6.stride(4),
        H=H, A=A, F=F, K1=K1, J=J, D=D,
        BLOCK_I=BLOCK_I, BLOCK_FK=BLOCK_FK, I64=i64,
        num_warps=_cfg("Z_WARPS"), num_stages=_cfg("Z_STAGES"),
    )
    return z

def _check_inference(tensors):
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise NotImplementedError("Use the public monarch_rt API for attention with gradients")


@torch.library.custom_op("monarch_rt::fast_attention_cache", mutates_args=("k_cache", "v_cache"))
def monarch_attn_with_kv_cache(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                               new_k: torch.Tensor, new_v: torch.Tensor,
                               start_idx: int, end_idx: int, f_tied: int, h_reduce: int,
                               w_reduce: int, h: int, w: int,
                               sm_scale: float | None = None, num_iters: int = 1) -> torch.Tensor:
    """Forward-only drop-in for ``monarch_attn.monarch_attn_with_kv_cache``."""
    if num_iters != 1:
        raise NotImplementedError("Monarch single-refinement inference only implements num_iters=1")
    _check_inference((q, k_cache, v_cache, new_k, new_v))

    b, _seq, nh, d = q.shape
    if sm_scale is None:
        sm_scale = d ** -0.5

    rearrange_fn, return_fn = _get_rearrange_fns(q, f_tied, h_reduce, w_reduce, h, w)
    q6 = rearrange_fn(q).contiguous()
    k_cache[:, start_idx:end_idx, :, :] = rearrange_fn(new_k).reshape(b, -1, nh, d)
    v_cache[:, start_idx:end_idx, :, :] = rearrange_fn(new_v).reshape(b, -1, nh, d)

    return return_fn(_monarch_fwd(q6, k_cache, v_cache, sm_scale)).contiguous()


@torch.library.custom_op("monarch_rt::fast_attention", mutates_args=())
def monarch_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                 f_tied: int, h_reduce: int, w_reduce: int, h: int, w: int,
                 sm_scale: float | None = None, block_causal_size: int | None = None,
                 num_iters: int = 1) -> torch.Tensor:
    if num_iters != 1 or block_causal_size is not None:
        raise NotImplementedError("Monarch single-refinement inference only implements the plain forward")
    _check_inference((q, k, v))
    b, _qs, nh, d = q.shape
    if sm_scale is None:
        sm_scale = d ** -0.5
    rearrange_fn, return_fn = _get_rearrange_fns(q, f_tied, h_reduce, w_reduce, h, w)
    q6 = rearrange_fn(q).contiguous()
    kf = rearrange_fn(k).reshape(b, -1, nh, d).contiguous()
    vf = rearrange_fn(v).reshape(b, -1, nh, d).contiguous()
    return return_fn(_monarch_fwd(q6, kf, vf, sm_scale)).contiguous()


__all__ = ["monarch_attn", "monarch_attn_with_kv_cache"]


@monarch_attn.register_fake
def _fake_attention(q, k, v, f_tied, h_reduce, w_reduce, h, w,
                    sm_scale=None, block_causal_size=None, num_iters=1):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


@monarch_attn_with_kv_cache.register_fake
def _fake_attention_cache(q, k_cache, v_cache, new_k, new_v,
                          start_idx, end_idx, f_tied, h_reduce, w_reduce, h, w,
                          sm_scale=None, num_iters=1):
    return torch.empty_like(q, memory_format=torch.contiguous_format)
