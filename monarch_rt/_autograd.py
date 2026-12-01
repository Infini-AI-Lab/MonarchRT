"""Autograd execution for ordinary, block-causal, and cached attention."""
import torch
import triton

from .triton.al_cl_y import al_cl_y_fwd, al_cl_y_bwd
from .triton.z import z_fwd, z_bwd, z_bwd_preprocess

class _attention_with_cache(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k_cache, v_cache, new_k, new_v, start_idx, end_idx, sm_scale, grad_enabled, grad_only_new_kv):
        b, a, block_b1, block_b2, h, d = q.shape

        k_cache[:, start_idx:end_idx, :, :] = new_k
        v_cache[:, start_idx:end_idx, :, :] = new_v

        k_cache = k_cache.view(b, -1, block_b1, block_b2, h, d)
        v_cache = v_cache.view(b, -1, block_b1, block_b2, h, d)
        f = k_cache.shape[1]

        sm_scale_sqrt = sm_scale ** 0.5

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device="cuda")
        triton.set_allocator(alloc_fn)

        # TODO: probably make this tunable/dependent on memory constraints (temporary hardcoded sizes to use less memory but have roughly same speed as non-streaming implementation)
        Q_FRAME_CHUNK = 1
        KV_FRAME_CHUNK = f

        aL = torch.empty((b, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1, h, d), device=q.device, dtype=q.dtype) # (b, a, f, j, k, h, d)
        cL = torch.empty((b, h, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1), device=q.device, dtype=torch.float32)  # (b, h, a, f, j, k)
        y = torch.empty((b, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1, h, d), device=q.device, dtype=q.dtype) # (b, a, f, j, k, h, d)
        z = torch.empty((b, a, block_b1, block_b2, h, d), device=q.device, dtype=q.dtype) # (b, a, i, j, h, d)
        if grad_enabled:
            z_lse = torch.empty((b, h, a, block_b2, block_b1), device=q.device, dtype=torch.float32) # (b, h, a, j, i)
        elif KV_FRAME_CHUNK < f:
            z_lse = torch.empty((b, h, Q_FRAME_CHUNK, block_b2, block_b1), device=q.device, dtype=torch.float32) # (b, h, a, j, i)
        else:
            z_lse = None

        assert k_cache.stride() == v_cache.stride(), "current implementation assumes same strides for k and v"
        for q_frame_start in range(0, a, Q_FRAME_CHUNK):
            curr_q_frames = min(Q_FRAME_CHUNK, a - q_frame_start)
            for kv_frame_start in range(0, f, KV_FRAME_CHUNK):
                curr_kv_frames = min(KV_FRAME_CHUNK, f - kv_frame_start)
                al_cl_y_fwd(
                    b, h, a, f,
                    q_frame_start, kv_frame_start,
                    curr_q_frames, curr_kv_frames,
                    q, k_cache, v_cache,
                    aL, cL, y, None,
                    sm_scale_sqrt,
                    Q_FRAME_CHUNK, KV_FRAME_CHUNK,
                    block_b1, block_b2, d,
                    CAUSAL_BLOCK_SIZE=0,
                )
                z_fwd(
                    b, h, a, f,
                    q_frame_start, kv_frame_start,
                    curr_q_frames, curr_kv_frames,
                    aL, cL,
                    q, y,
                    z, z_lse,
                    sm_scale_sqrt,
                    Q_FRAME_CHUNK, KV_FRAME_CHUNK,
                    block_b1, block_b2, d,
                    IS_FIRST_ITER=(kv_frame_start == 0),
                    OUTPUT_FULL_LSE=grad_enabled,
                    OUTPUT_PARTIAL_LSE=(not grad_enabled and kv_frame_start + KV_FRAME_CHUNK < f),
                    CAUSAL_BLOCK_SIZE=0,
                )

        if grad_enabled:
            ctx.save_for_backward(q, k_cache, v_cache, z, z_lse)
            ctx.sm_scale_sqrt = sm_scale_sqrt
            ctx.start_idx = start_idx
            ctx.end_idx = end_idx
            ctx.grad_only_new_kv = grad_only_new_kv

        return z

    @staticmethod
    def backward(ctx, grad_z):
        q, k, v, z, z_lse = ctx.saved_tensors
        sm_scale_sqrt = ctx.sm_scale_sqrt

        b, a, block_b1, block_b2, h, d = z.shape
        f = k.shape[1]

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device="cuda")
        triton.set_allocator(alloc_fn)

        z_d = torch.empty_like(z_lse)
        z_bwd_preprocess(
            b, h, a,
            z, grad_z, z_d,
            block_b1,
            block_b2,
            d,
        )

        Q_FRAME_CHUNK = 1
        KV_FRAME_CHUNK = f

        aL = torch.empty((b, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1, h, d), device=q.device, dtype=q.dtype) # (b, a, f, j, k, h, d)
        cL = torch.empty((b, h, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1), device=q.device, dtype=torch.float32)  # (b, h, a, f, j, k)
        y = torch.empty((b, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1, h, d), device=q.device, dtype=q.dtype) # (b, a, f, j, k, h, d)
        al_cl_y_lse = torch.empty((b, h, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b1, block_b2), device=q.device, dtype=torch.float32)

        grad_aL = torch.empty_like(aL)
        grad_cL = torch.empty_like(cL)
        grad_q = torch.zeros_like(q, dtype=torch.float32) # float32 for atomic add
        grad_y = torch.empty_like(y)
        al_cl_y_d = torch.empty_like(al_cl_y_lse)

        if ctx.grad_only_new_kv:
            assert ctx.start_idx % (block_b1 * block_b2) == 0 and ctx.end_idx % (block_b1 * block_b2) == 0, "implementation currently doesn't support partial kv gradient for misaligned indices"
            kv_start_frame = ctx.start_idx // (block_b1 * block_b2)
            kv_end_frame = ctx.end_idx // (block_b1 * block_b2)
            grad_k = torch.zeros((b, kv_end_frame - kv_start_frame, block_b1, block_b2, h, d), device=k.device, dtype=k.dtype)
            grad_v = torch.zeros((b, kv_end_frame - kv_start_frame, block_b1, block_b2, h, d), device=v.device, dtype=v.dtype)
        else:
            kv_start_frame = 0
            kv_end_frame = f
            grad_k = torch.empty_like(k)
            grad_v = torch.empty_like(v)

        for q_frame_start in range(0, a, Q_FRAME_CHUNK):
            curr_q_frames = min(Q_FRAME_CHUNK, a - q_frame_start)
            for kv_frame_start in range(0, f, KV_FRAME_CHUNK):
                curr_kv_frames = min(KV_FRAME_CHUNK, f - kv_frame_start)

                al_cl_y_fwd(
                    b, h, a, f,
                    q_frame_start, kv_frame_start,
                    curr_q_frames, curr_kv_frames,
                    q, k, v,
                    aL, cL, y,
                    al_cl_y_lse,
                    sm_scale_sqrt,
                    Q_FRAME_CHUNK, KV_FRAME_CHUNK,
                    block_b1, block_b2, d,
                    CAUSAL_BLOCK_SIZE=0,
                )

                z_bwd(
                    b, h, a, f,
                    q_frame_start, kv_frame_start,
                    curr_q_frames, curr_kv_frames,
                    aL, cL,
                    q, y,
                    grad_aL, grad_cL,
                    grad_q, grad_y,
                    grad_z, z_lse,
                    z_d, al_cl_y_d,
                    sm_scale_sqrt,
                    Q_FRAME_CHUNK, KV_FRAME_CHUNK,
                    block_b1, block_b2, d,
                    CAUSAL_BLOCK_SIZE=0,
                )

                al_cl_y_bwd(
                    b, h, a, f,
                    q_frame_start, kv_frame_start,
                    curr_q_frames, curr_kv_frames,
                    kv_start_frame, kv_end_frame,
                    q, k, v,
                    grad_q, grad_k, grad_v,
                    grad_aL, grad_cL, grad_y,
                    al_cl_y_lse, al_cl_y_d,
                    sm_scale_sqrt,
                    Q_FRAME_CHUNK, KV_FRAME_CHUNK,
                    block_b1, block_b2, d,
                    IS_FIRST_ITER=(q_frame_start == 0),
                    PARTIAL_KV_GRAD=ctx.grad_only_new_kv,
                    CAUSAL_BLOCK_SIZE=0,
                )

        grad_k = grad_k.view(b, -1, h, d)
        grad_v = grad_v.view(b, -1, h, d)
        if ctx.grad_only_new_kv:
            grad_k_cache, grad_v_cache = None, None
        else:
            grad_k_cache, grad_v_cache = grad_k, grad_v
            grad_k = grad_k_cache[:, ctx.start_idx:ctx.end_idx, :, :]
            grad_v = grad_v_cache[:, ctx.start_idx:ctx.end_idx, :, :]

        return grad_q.to(q.dtype), grad_k_cache, grad_v_cache, grad_k, grad_v, None, None, None, None, None

class _attention_no_cache(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sm_scale, causal_block_size, grad_enabled):
        b, a, block_b1, block_b2, h, d = q.shape
        f = k.shape[1]

        sm_scale_sqrt = sm_scale ** 0.5

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device="cuda")
        triton.set_allocator(alloc_fn)

        Q_FRAME_CHUNK = 1
        KV_FRAME_CHUNK = f

        aL = torch.empty((b, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1, h, d), device=q.device, dtype=q.dtype) # (b, a, f, j, k, h, d)
        cL = torch.empty((b, h, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1), device=q.device, dtype=torch.float32)  # (b, h, a, f, j, k)
        y = torch.empty((b, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1, h, d), device=q.device, dtype=q.dtype) # (b, a, f, j, k, h, d)
        z = torch.empty((b, a, block_b1, block_b2, h, d), device=q.device, dtype=q.dtype) # (b, a, i, j, h, d)
        if grad_enabled:
            z_lse = torch.empty((b, h, a, block_b2, block_b1), device=q.device, dtype=torch.float32) # (b, h, a, j, i)
        elif KV_FRAME_CHUNK < f:
            z_lse = torch.empty((b, h, Q_FRAME_CHUNK, block_b2, block_b1), device=q.device, dtype=torch.float32) # (b, h, a, j, i)
        else:
            z_lse = None

        assert k.stride() == v.stride(), "current implementation assumes same strides for k and v"
        for q_frame_start in range(0, a, Q_FRAME_CHUNK):
            curr_q_frames = min(Q_FRAME_CHUNK, a - q_frame_start)
            for kv_frame_start in range(0, f, KV_FRAME_CHUNK):
                curr_kv_frames = min(KV_FRAME_CHUNK, f - kv_frame_start)
                al_cl_y_fwd(
                    b, h, a, f,
                    q_frame_start, kv_frame_start,
                    curr_q_frames, curr_kv_frames,
                    q, k, v,
                    aL, cL, y, None,
                    sm_scale_sqrt,
                    Q_FRAME_CHUNK, KV_FRAME_CHUNK,
                    block_b1, block_b2, d,
                    CAUSAL_BLOCK_SIZE=causal_block_size,
                )
                z_fwd(
                    b, h, a, f,
                    q_frame_start, kv_frame_start,
                    curr_q_frames, curr_kv_frames,
                    aL, cL,
                    q, y,
                    z, z_lse,
                    sm_scale_sqrt,
                    Q_FRAME_CHUNK, KV_FRAME_CHUNK,
                    block_b1, block_b2, d,
                    IS_FIRST_ITER=(kv_frame_start == 0),
                    OUTPUT_FULL_LSE=grad_enabled,
                    OUTPUT_PARTIAL_LSE=(not grad_enabled and kv_frame_start + KV_FRAME_CHUNK < f),
                    CAUSAL_BLOCK_SIZE=causal_block_size,
                )

        if grad_enabled:
            ctx.save_for_backward(q, k, v, z, z_lse)
            ctx.sm_scale_sqrt = sm_scale_sqrt
            ctx.causal_block_size = causal_block_size

        return z

    @staticmethod
    def backward(ctx, grad_z):
        q, k, v, z, z_lse = ctx.saved_tensors
        sm_scale_sqrt = ctx.sm_scale_sqrt
        causal_block_size = ctx.causal_block_size

        b, a, block_b1, block_b2, h, d = z.shape
        f = k.shape[1]

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device="cuda")
        triton.set_allocator(alloc_fn)

        z_d = torch.empty_like(z_lse)
        z_bwd_preprocess(
            b, h, a,
            z, grad_z, z_d,
            block_b1,
            block_b2,
            d,
        )

        Q_FRAME_CHUNK = 1
        KV_FRAME_CHUNK = f

        aL = torch.empty((b, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1, h, d), device=q.device, dtype=q.dtype) # (b, a, f, j, k, h, d)
        cL = torch.empty((b, h, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1), device=q.device, dtype=torch.float32)  # (b, h, a, f, j, k)
        y = torch.empty((b, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b2, block_b1, h, d), device=q.device, dtype=q.dtype) # (b, a, f, j, k, h, d)
        al_cl_y_lse = torch.empty((b, h, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b1, block_b2), device=q.device, dtype=torch.float32)

        grad_aL = torch.empty_like(aL)
        grad_cL = torch.empty_like(cL)
        grad_q = torch.zeros_like(q, dtype=torch.float32) # float32 for atomic add
        grad_y = torch.empty_like(y)
        al_cl_y_d = torch.empty_like(al_cl_y_lse)

        grad_k = torch.empty_like(k)
        grad_v = torch.empty_like(v)

        for q_frame_start in range(0, a, Q_FRAME_CHUNK):
            curr_q_frames = min(Q_FRAME_CHUNK, a - q_frame_start)
            for kv_frame_start in range(0, f, KV_FRAME_CHUNK):
                curr_kv_frames = min(KV_FRAME_CHUNK, f - kv_frame_start)

                al_cl_y_fwd(
                    b, h, a, f,
                    q_frame_start, kv_frame_start,
                    curr_q_frames, curr_kv_frames,
                    q, k, v,
                    aL, cL, y,
                    al_cl_y_lse,
                    sm_scale_sqrt,
                    Q_FRAME_CHUNK, KV_FRAME_CHUNK,
                    block_b1, block_b2, d,
                    CAUSAL_BLOCK_SIZE=causal_block_size
                )

                z_bwd(
                    b, h, a, f,
                    q_frame_start, kv_frame_start,
                    curr_q_frames, curr_kv_frames,
                    aL, cL,
                    q, y,
                    grad_aL, grad_cL,
                    grad_q, grad_y,
                    grad_z, z_lse,
                    z_d, al_cl_y_d,
                    sm_scale_sqrt,
                    Q_FRAME_CHUNK, KV_FRAME_CHUNK,
                    block_b1, block_b2, d,
                    CAUSAL_BLOCK_SIZE=causal_block_size,
                )

                al_cl_y_bwd(
                    b, h, a, f,
                    q_frame_start, kv_frame_start,
                    curr_q_frames, curr_kv_frames,
                    0, f,
                    q, k, v,
                    grad_q, grad_k, grad_v,
                    grad_aL, grad_cL, grad_y,
                    al_cl_y_lse, al_cl_y_d,
                    sm_scale_sqrt,
                    Q_FRAME_CHUNK, KV_FRAME_CHUNK,
                    block_b1, block_b2, d,
                    IS_FIRST_ITER=(q_frame_start == 0),
                    PARTIAL_KV_GRAD=False,
                    CAUSAL_BLOCK_SIZE=causal_block_size,
                )

        return grad_q.to(q.dtype), grad_k, grad_v, None, None, None
