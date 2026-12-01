"""Independent PyTorch attention references used for correctness checks."""
import torch
from einops import rearrange

from monarch_rt._layout import _get_rearrange_fns

def monarch_attn_ref_op(Q, K, V, sm_scale):
    b, a, i, j, h, _ = Q.shape
    block_b1, block_b2 = i, j
    f = K.size(-5)

    sm_scale_sqrt = sm_scale ** 0.5
    Q = Q * sm_scale_sqrt
    K = K * sm_scale_sqrt

    L = torch.eye(block_b1, device=Q.device, dtype=Q.dtype).view(1, 1, 1, 1, 1, block_b1, block_b1).expand(b, h, a, f, block_b2, block_b1, block_b1) # (b, h, a, f, j, k, i)

    aR = torch.einsum("bhafjki,baijhd->bafkjhd", L, Q)
    bR = torch.einsum("bafkjhd,bfklhd->bhafkjl", aR, K)

    cR = L.sum(dim=-1, dtype=torch.float32).unsqueeze(-1).transpose(-2, -3) # (b, h, a, f, k, j, 1)
    z = bR.to(torch.float32) * (1.0 / (cR))
    z = z - z.amax(dim=-1, keepdim=True)
    R = torch.softmax(z, dim=-1).to(Q.dtype)

    aL = torch.einsum("bhafkjl,bfklhd->bafjkhd", R, K)
    bL = torch.einsum("bafjkhd,baijhd->bhafjki", aL, Q)
    logz = torch.logsumexp(z, dim=-1, keepdim=True) # (b, h, a, f, k, j, 1)
    cL = (R * (z - logz)).sum(dim=-1, keepdim=True).transpose(-2, -3) # (b, h, a, f, j, k, 1)
    L = rearrange(bL - cL, "b h a f j k i -> b h a j i (f k)")
    L = torch.softmax(L, dim=-1).to(Q.dtype)
    L = rearrange(L, "b h a j i (f k) -> b h a f j k i", f=f, k=block_b1)

    out = torch.einsum("bhafkjl,bfklhd->bafjkhd", R, V)
    out = torch.einsum("bhafjki,bafjkhd->baijhd", L, out)
    return out

def monarch_attn_causal_ref(q, k, v, f_tied, h_reduce, w_reduce, h, w, block_causal_size, sm_scale=None):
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

    outs = []
    for i in range(0, q.shape[1], causal_block_size):
        curr_q = q[:, i:i+causal_block_size, :, :, :, :]
        curr_k = k[:, :i+causal_block_size, :, :, :, :]
        curr_v = v[:, :i+causal_block_size, :, :, :, :]
        out = monarch_attn_ref_op(curr_q, curr_k, curr_v, sm_scale)
        outs.append(out)
    out = torch.cat(outs, dim=1)
    out = return_fn(out)
    return out

def monarch_attn_with_kv_cache_ref(q, k_cache, v_cache, new_k, new_v, start_idx, end_idx, f_tied, h_reduce, w_reduce, h, w, sm_scale=None, grad_only_new_kv=False):
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    rearrange_fn, return_fn = _get_rearrange_fns(q, f_tied, h_reduce, w_reduce, h, w)
    q = rearrange_fn(q)
    b, _, block_b1, block_b2, h, d = q.shape

    new_k = rearrange_fn(new_k).reshape(b, -1, h, d)
    new_v = rearrange_fn(new_v).reshape(b, -1, h, d)
    k_cache[:, start_idx:end_idx, :, :] = new_k
    v_cache[:, start_idx:end_idx, :, :] = new_v
    if not grad_only_new_kv:
        k_cache.retain_grad()
        v_cache.retain_grad()
    k_cache = k_cache.view(b, -1, block_b1, block_b2, h, d)
    v_cache = v_cache.view(b, -1, block_b1, block_b2, h, d)

    out = monarch_attn_ref_op(q, k_cache, v_cache, sm_scale)
    return return_fn(out)
