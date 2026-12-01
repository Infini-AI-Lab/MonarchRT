"""Original large-shape kernel checks: python -m tests.smoke_attention.

These run full autotuning and may require substantial GPU memory. Use the small
unittest regression suite for routine development checks.
"""
import torch

from monarch_rt import monarch_attn, monarch_attn_with_kv_cache
from .reference import monarch_attn_causal_ref, monarch_attn_with_kv_cache_ref

def run_kv_cache_test(dtype, B, A, F, block_b1, block_b2, H, D, new_f, partial_kv_grad, device="cuda"):
    print(f"Testing dtype={dtype}, B={B}, A={A}, F={F}, block_b1={block_b1}, block_b2={block_b2}, H={H}, D={D}, new_f={new_f}, partial_kv_grad={partial_kv_grad}")
    q = torch.randn(B, A * block_b1 * block_b2, H, D, device=device, dtype=dtype, requires_grad=True)
    k_cache = torch.randn(B, F * block_b1 * block_b2, H, D, device=device, dtype=dtype, requires_grad=False)
    v_cache = torch.randn(B, F * block_b1 * block_b2, H, D, device=device, dtype=dtype, requires_grad=False)
    new_k = torch.randn(B, new_f * block_b1 * block_b2, H, D, device=device, dtype=dtype, requires_grad=True)
    new_v = torch.randn(B, new_f * block_b1 * block_b2, H, D, device=device, dtype=dtype, requires_grad=True)

    q1 = q.clone().detach().requires_grad_(True)
    k_cache1 = k_cache.clone().detach().requires_grad_(not partial_kv_grad)
    v_cache1 = v_cache.clone().detach().requires_grad_(not partial_kv_grad)
    new_k1 = new_k.clone().detach().requires_grad_(True)
    new_v1 = new_v.clone().detach().requires_grad_(True)

    q2 = q.clone().detach().requires_grad_(True)
    k_cache2 = k_cache.clone().detach().requires_grad_(False)
    v_cache2 = v_cache.clone().detach().requires_grad_(False)
    new_k2 = new_k.clone().detach().requires_grad_(True)
    new_v2 = new_v.clone().detach().requires_grad_(True)

    start_idx = k_cache.shape[1] - new_k.shape[1]
    end_idx = k_cache.shape[1]

    sm_scale = D ** -0.5

    out_triton = monarch_attn_with_kv_cache(q1, k_cache1, v_cache1, new_k1, new_v1, start_idx, end_idx, 1, 1, 1, block_b1, block_b2, sm_scale)
    out_ref = monarch_attn_with_kv_cache_ref(q2, k_cache2, v_cache2, new_k2, new_v2, start_idx, end_idx, 1, 1, 1, block_b1, block_b2, sm_scale)

    atol = 1e-2 if dtype is torch.bfloat16 else 1e-3
    rtol = 1e-2 if dtype is torch.bfloat16 else 1e-3

    fw_ok = torch.allclose(out_triton, out_ref, atol=atol, rtol=rtol)
    print("  forward allclose:", fw_ok)

    dout = torch.randn_like(out_triton)
    out_triton.backward(dout)
    out_ref.backward(dout)

    bwd_q_ok = torch.allclose(q1.grad, q2.grad, atol=atol, rtol=rtol)
    bwd_k_ok = torch.allclose(new_k1.grad, new_k2.grad, atol=atol, rtol=rtol)
    bwd_v_ok = torch.allclose(new_v1.grad, new_v2.grad, atol=atol, rtol=rtol)
    print("  backward q allclose:", bwd_q_ok)
    print("  backward k allclose:", bwd_k_ok)
    print("  backward v allclose:", bwd_v_ok)

    if not partial_kv_grad:
        bwd_kcache_ok = torch.allclose(k_cache1.grad, k_cache2.grad, atol=atol, rtol=rtol)
        bwd_vcache_ok = torch.allclose(v_cache1.grad, v_cache2.grad, atol=atol, rtol=rtol)
        print("  backward k_cache allclose:", bwd_kcache_ok)
        print("  backward v_cache allclose:", bwd_vcache_ok)
        return fw_ok and bwd_q_ok and bwd_k_ok and bwd_v_ok and bwd_kcache_ok and bwd_vcache_ok

    return fw_ok and bwd_q_ok and bwd_k_ok and bwd_v_ok

def run_causal_test(dtype, B, F, block_b1, block_b2, H, D, device="cuda"):
    print(f"Testing dtype={dtype}, B={B}, F={F}, block_b1={block_b1}, block_b2={block_b2}, H={H}, D={D}")
    q = torch.randn(B, F * block_b1 * block_b2, H, D, device=device, dtype=dtype)
    k = torch.randn(B, F * block_b1 * block_b2, H, D, device=device, dtype=dtype)
    v = torch.randn(B, F * block_b1 * block_b2, H, D, device=device, dtype=dtype)

    q1 = q.clone().detach().requires_grad_(True)
    k1 = k.clone().detach().requires_grad_(True)
    v1 = v.clone().detach().requires_grad_(True)

    q2 = q.clone().detach().requires_grad_(True)
    k2 = k.clone().detach().requires_grad_(True)
    v2 = v.clone().detach().requires_grad_(True)

    sm_scale = D ** -0.5

    out_triton = monarch_attn_causal_ref(q1, k1, v1, 1, 1, 1, block_b1, block_b2, block_b1 * block_b2, sm_scale)
    out_ref = monarch_attn(q2, k2, v2, 1, 1, 1, block_b1, block_b2, sm_scale, block_b1 * block_b2)

    atol = 2e-2 if dtype is torch.bfloat16 else 2e-3
    rtol = 2e-2 if dtype is torch.bfloat16 else 2e-3

    fw_ok = torch.allclose(out_triton, out_ref, atol=atol, rtol=rtol)
    print("  forward allclose:", fw_ok)

    dout = torch.randn_like(out_triton)
    out_triton.backward(dout)
    out_ref.backward(dout)

    bwd_q_ok = torch.allclose(q1.grad, q2.grad, atol=atol, rtol=rtol)
    bwd_k_ok = torch.allclose(k1.grad, k2.grad, atol=atol, rtol=rtol)
    bwd_v_ok = torch.allclose(v1.grad, v2.grad, atol=atol, rtol=rtol)
    print("  backward q allclose:", bwd_q_ok)
    print("  backward k allclose:", bwd_k_ok)
    print("  backward v allclose:", bwd_v_ok)

    return fw_ok and bwd_q_ok and bwd_k_ok and bwd_v_ok

def run_tests():
    if not torch.cuda.is_available():
        print("CUDA not available, skipping tests.")
        return
    device = "cuda"
    torch.manual_seed(0)

    print("Running KV cache tests...")

    shapes = [
        (1, 3, 21, 30, 52, 12, 128, 3),
        (2, 3, 21, 30, 52, 12, 128, 3),
    ]
    for dtype in (torch.float16, torch.bfloat16):
        for B, A, F, block_b1, block_b2, H, D, new_f in shapes:
            for partial_kv_grad in (False, True):
                ok = run_kv_cache_test(dtype, B, A, F, block_b1, block_b2, H, D, new_f, partial_kv_grad=partial_kv_grad, device=device)
                print("  -> test passed:", ok)

    print("Running causal tests...")

    shapes = [
        (1, 21, 30, 52, 12, 128),
        (2, 21, 30, 52, 12, 128),
    ]
    for dtype in (torch.float16, torch.bfloat16):
        for B, F, block_b1, block_b2, H, D in shapes:
            ok = run_causal_test(dtype, B, F, block_b1, block_b2, H, D, device=device)
            print("  -> test passed:", ok)


if __name__ == "__main__":
    run_tests()
