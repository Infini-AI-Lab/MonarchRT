import os

import torch

from . import _inference
from ._autograd import _attention_no_cache, _attention_with_cache
from ._iterative import monarch_attn_slow
from ._layout import _get_rearrange_fns


def _use_inference(tensors, num_iters, block_causal_size=None):
    backend = os.environ.get("MONARCH_ATTN_BACKEND", "auto").lower()
    if backend not in ("auto", "triton", "fast"):
        raise ValueError("MONARCH_ATTN_BACKEND must be auto, triton, or fast")
    q = tensors[0]
    # All calls that need gradients use the Triton autograd path.
    return (backend != "triton" and num_iters == 1 and block_causal_size is None
            and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
            and q.shape[-1] in (16, 32, 64, 128, 256)
            and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)))


def monarch_attn(q, k, v, f_tied, h_reduce, w_reduce, h, w, sm_scale=None, block_causal_size=None, num_iters=1):
    if _use_inference((q, k, v), num_iters, block_causal_size):
        return _inference.monarch_attn(
            q, k, v, f_tied, h_reduce, w_reduce, h, w,
            sm_scale, block_causal_size, num_iters,
        )
    b, qs, nh, d = q.shape
    ks = k.shape[1]
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    rearrange_fn, return_fn = _get_rearrange_fns(q, f_tied, h_reduce, w_reduce, h, w)
    q = rearrange_fn(q).contiguous()
    k = rearrange_fn(k).contiguous()
    v = rearrange_fn(v).contiguous()

    causal_block_size = 0
    if block_causal_size is not None:
        assert qs % block_causal_size == 0, f"block_causal_size ({block_causal_size}) must divide sequence length ({qs})"
        assert ks == qs, "currently only support causal attention with kv length equal to q length"
        assert block_causal_size % (q.shape[2] * q.shape[3]) == 0, "block_causal_size must align with Monarch block sizes"
        causal_block_size = block_causal_size // (q.shape[2] * q.shape[3])
        assert num_iters == 1, "causal currently only supported for num_iters=1"

    if num_iters == 1:
        z = _attention_no_cache.apply(q, k, v, sm_scale, causal_block_size, torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad))
    else:
        z = monarch_attn_slow(q, k, v, sm_scale, num_iters=num_iters)
    z = return_fn(z)
    return z


def monarch_attn_with_kv_cache(q, k_cache, v_cache, new_k, new_v, start_idx, end_idx, f_tied, h_reduce, w_reduce, h, w, sm_scale=None, num_iters=1):
    if _use_inference((q, k_cache, v_cache, new_k, new_v), num_iters):
        return _inference.monarch_attn_with_kv_cache(
            q, k_cache, v_cache, new_k, new_v, start_idx, end_idx,
            f_tied, h_reduce, w_reduce, h, w, sm_scale, num_iters,
        )
    b, _, nh, d = q.shape
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    rearrange_fn, return_fn = _get_rearrange_fns(q, f_tied, h_reduce, w_reduce, h, w)
    q = rearrange_fn(q).contiguous()
    new_k = rearrange_fn(new_k).reshape(b, -1, nh, d)
    new_v = rearrange_fn(new_v).reshape(b, -1, nh, d)
    if num_iters == 1:
        grad_enabled = torch.is_grad_enabled() and (q.requires_grad or k_cache.requires_grad or v_cache.requires_grad or new_k.requires_grad or new_v.requires_grad)
        grad_only_new_kv = grad_enabled and not (k_cache.requires_grad or v_cache.requires_grad) # only new KV gets gradients in Self-Forcing training
        z = _attention_with_cache.apply(q, k_cache, v_cache, new_k, new_v, start_idx, end_idx, sm_scale, grad_enabled, grad_only_new_kv)
    else:
        k_cache[:, start_idx:end_idx, :, :] = new_k
        v_cache[:, start_idx:end_idx, :, :] = new_v
        block_b1, block_b2 = q.shape[2], q.shape[3]
        k_cache = k_cache.view(b, -1, block_b1, block_b2, nh, d)
        v_cache = v_cache.view(b, -1, block_b1, block_b2, nh, d)
        z = monarch_attn_slow(q, k_cache, v_cache, sm_scale, num_iters=num_iters)
    z = return_fn(z)
    return z


__all__ = ["monarch_attn", "monarch_attn_with_kv_cache"]
