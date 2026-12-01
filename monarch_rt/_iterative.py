"""Fallback PyTorch implementation for multiple Monarch refinement iterations."""
import torch
from einops import rearrange

def monarch_attn_slow(Q, K, V, sm_scale, num_iters=1):
    b, a, i, j, h, _ = Q.shape
    block_b1, block_b2 = i, j
    k, l = block_b1, block_b2
    f = K.shape[-5]

    sm_scale_sqrt = sm_scale ** 0.5
    Q = Q * sm_scale_sqrt
    K = K * sm_scale_sqrt

    aR = Q.clone().unsqueeze(-5).expand(-1, -1, f, -1, -1, -1, -1) # (b, a, f, k, j, h, d)
    cR = torch.ones((b, h, a, f, k, j, 1), device=Q.device, dtype=Q.dtype) # (b, h, a, f, k, j, 1)

    for _ in range(num_iters - 1):
        bR = torch.einsum("bafkjhd,bfklhd->bhafkjl", aR, K)
        z = bR.to(torch.float32) * (1.0 / (cR + 1e-6)).clamp_max(1e4)
        z = z - z.amax(dim=-1, keepdim=True)
        R = torch.softmax(z, dim=-1).to(Q.dtype)
        aL = torch.einsum("bhafkjl,bfklhd->bafjkhd", R, K)
        logz = torch.logsumexp(z, dim=-1, keepdim=True) # (b, h, a, f, k, j, 1)
        cL = (R * (z - logz)).sum(dim=-1, keepdim=True).transpose(-2, -3) # (b, h, a, f, j, k, 1)

        bL = torch.einsum("bafjkhd,baijhd->bhafjki", aL, Q)
        L = rearrange(bL - cL, "b h a f j k i -> b h a j i (f k)")
        L = torch.softmax(L, dim=-1).to(Q.dtype)
        L = rearrange(L, "b h a j i (f k) -> b h a f j k i", f=f, k=k)

        aR = torch.einsum("bhafjki,baijhd->bafkjhd", L, Q)
        cR = L.sum(dim=-1, dtype=torch.float32).unsqueeze(-1).transpose(-2, -3) # (b, h, a, f, k, j, 1)

    bR = torch.einsum("bafkjhd,bfklhd->bhafkjl", aR, K)
    z = bR.to(torch.float32) * (1.0 / (cR + 1e-6)).clamp_max(1e4)
    z = z - z.amax(dim=-1, keepdim=True)
    R = torch.softmax(z, dim=-1).to(Q.dtype)
    aL = torch.einsum("bhafkjl,bfklhd->bafjkhd", R, K)
    logz = torch.logsumexp(z, dim=-1, keepdim=True) # (b, h, a, f, k, j, 1)
    cL = (R * (z - logz)).sum(dim=-1, keepdim=True).transpose(-2, -3) # (b, h, a, f, j, k, 1)
    Y = torch.einsum("bhafkjl,bfklhd->bafjkhd", R, V)

    bL = torch.einsum("bafjkhd,baijhd->bhafjki", aL, Q)
    L = rearrange(bL - cL, "b h a f j k i -> b h a j i (f k)")
    L = torch.softmax(L, dim=-1).to(Q.dtype)
    L = rearrange(L, "b h a j i (f k) -> b h a f j k i", f=f, k=k)

    out = torch.einsum("bhafjki,bafjkhd->baijhd", L, Y)

    return out
