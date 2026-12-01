"""Triton al_cl_y forward and backward kernels."""
from types import SimpleNamespace
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from ._common import _supports_host_descriptor, _maybe_make_tensor_desc, _min, _max

def _init_al_cl_y_fwd_descs(Z, H, A, F, A_CHUNK, F_CHUNK, HEAD_DIM, block_b1, block_b2, aR, k, v, aL, y):
    ZAF = Z * A_CHUNK * F_CHUNK
    ZFK = Z * F * block_b1
    ZAK = Z * A * block_b1
    hd_stride = H * HEAD_DIM
    jhd_stride = block_b2 * hd_stride
    khd_stride = block_b1 * hd_stride
    jkhd_stride = block_b2 * khd_stride

    descs = SimpleNamespace()
    if _supports_host_descriptor():
        descs.aR = TensorDescriptor(
            aR,
            shape=[ZAK, block_b2, H, HEAD_DIM],
            strides=[jhd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1]
        )
        descs.k = TensorDescriptor(
            k,
            shape=[ZFK, block_b2, H, HEAD_DIM],
            strides=[jhd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1]
        )
        descs.v = TensorDescriptor(
            v,
            shape=[ZFK, block_b2, H, HEAD_DIM],
            strides=[jhd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1]
        )
        descs.aL = TensorDescriptor(
            aL,
            shape=[ZAF, block_b2, block_b1, H, HEAD_DIM],
            strides=[jkhd_stride, khd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.y = TensorDescriptor(
            y,
            shape=[ZAF, block_b2, block_b1, H, HEAD_DIM],
            strides=[jkhd_stride, khd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
    else:
        descs.aR = aR
        descs.k = k
        descs.v = v
        descs.aL = aL
        descs.y = y

    return descs

def _al_cl_y_fwd_pre_hook(nargs):
    BLOCK_J = nargs["BLOCK_J"]
    BLOCK_L = nargs["BLOCK_L"]
    HEAD_DIM = nargs["HEAD_DIM"]
    if not isinstance(nargs["ar_ptr"], TensorDescriptor):
        return
    nargs["ar_ptr"].block_shape = [1, BLOCK_J, 1, HEAD_DIM]
    nargs["k_ptr"].block_shape = [1, BLOCK_L, 1, HEAD_DIM]
    nargs["v_ptr"].block_shape = [1, BLOCK_L, 1, HEAD_DIM]
    nargs["al_ptr"].block_shape = [1, BLOCK_J, 1, 1, HEAD_DIM]
    nargs["y_ptr"].block_shape = [1, BLOCK_J, 1, 1, HEAD_DIM]

configs = [
    triton.Config({'BLOCK_J': BJ, 'BLOCK_L': BL}, num_stages=s, num_warps=w, pre_hook=_al_cl_y_fwd_pre_hook) \
    for BJ in [16, 32, 64, 128]\
    for BL in [16, 32, 64, 128]\
    for s in [2, 3, 4] \
    for w in [4, 8]\
]

def keep(conf):
    BLOCK_J = conf.kwargs["BLOCK_J"]
    BLOCK_L = conf.kwargs["BLOCK_L"]
    return not (torch.cuda.get_device_capability()[0] == 9 and BLOCK_J * BLOCK_L < 128 * 128
                and conf.num_warps == 8)


def _prune_configs(configs, named_args, **kwargs):
    return [conf for conf in configs if keep(conf)]

@triton.autotune(configs=configs, prune_configs_by={"early_config_prune": _prune_configs}, key=["A_CHUNK", "F_CHUNK", "block_b1", "block_b2", "HEAD_DIM", "OUTPUT_LSE", "CAUSAL_BLOCK_SIZE"], cache_results=True)
@triton.jit
def _al_cl_y_fwd(Z, H, A, F,
                 a_start, f_start,
                 curr_num_a, curr_num_f,
                 ar_ptr,
                 k_ptr, v_ptr,
                 al_ptr, cl_ptr,
                 y_ptr, out_lse_ptr,
                 kv_stride_z,
                 sm_scale_sqrt,
                 A_CHUNK: tl.constexpr,
                 F_CHUNK: tl.constexpr,
                 block_b1: tl.constexpr,
                 block_b2: tl.constexpr,
                 HEAD_DIM: tl.constexpr,
                 OUTPUT_LSE: tl.constexpr,
                 CAUSAL_BLOCK_SIZE: tl.constexpr,
                 BLOCK_J: tl.constexpr,
                 BLOCK_L: tl.constexpr,
                 ):
    start_j = tl.program_id(0) * BLOCK_J
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H
    off_afk = tl.program_id(2)
    off_k = off_afk % block_b1
    off_f = (off_afk // block_b1) % curr_num_f + f_start
    off_a = off_afk // (block_b1 * curr_num_f) + a_start

    if CAUSAL_BLOCK_SIZE > 0:
        if (off_a // CAUSAL_BLOCK_SIZE) < (off_f // CAUSAL_BLOCK_SIZE):
            return

    off_zaf = (off_z * A_CHUNK + (off_a - a_start)) * F_CHUNK + (off_f - f_start)
    ZAF = Z * A_CHUNK * F_CHUNK
    off_zfk = off_z * kv_stride_z + off_f * block_b1 + off_k
    ZFK = Z * F * block_b1

    off_zak = (off_z * A + off_a) * block_b1 + off_k
    ZAK = Z * A * block_b1

    hd_stride = H * HEAD_DIM
    jhd_stride = block_b2 * hd_stride

    desc_ar = _maybe_make_tensor_desc(
        ar_ptr,
        shape=[ZAK, block_b2, H, HEAD_DIM],
        strides=[jhd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_J, 1, HEAD_DIM]
    )
    desc_k = _maybe_make_tensor_desc(
        k_ptr,
        shape=[ZFK, block_b2, H, HEAD_DIM],
        strides=[jhd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_L, 1, HEAD_DIM]
    )
    desc_v = _maybe_make_tensor_desc(
        v_ptr,
        shape=[ZFK, block_b2, H, HEAD_DIM],
        strides=[jhd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_L, 1, HEAD_DIM]
    )
    khd_stride = block_b1 * hd_stride
    jkhd_stride = block_b2 * khd_stride
    desc_al = _maybe_make_tensor_desc(
        al_ptr,
        shape=[ZAF, block_b2, block_b1, H, HEAD_DIM],
        strides=[jkhd_stride, khd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_J, 1, 1, HEAD_DIM]
    )
    desc_y = _maybe_make_tensor_desc(
        y_ptr,
        shape=[ZAF, block_b2, block_b1, H, HEAD_DIM],
        strides=[jkhd_stride, khd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_J, 1, 1, HEAD_DIM]
    )
    ZHAF = Z * H * A * F
    off_zhaf = ((off_z * H + off_h) * A_CHUNK + (off_a - a_start)) * F_CHUNK + (off_f - f_start)
    kj_stride = block_b1 * block_b2
    cl_ptrs = cl_ptr + (off_zhaf * kj_stride
                        + off_k) + (start_j + tl.arange(0, BLOCK_J)) * block_b1
    if OUTPUT_LSE:
        desc_lse = tl.make_block_ptr(
            out_lse_ptr,
            shape=[ZHAF, block_b1, block_b2],
            strides=[kj_stride, block_b2, 1],
            block_shape=[1, 1, BLOCK_J],
            order=[2, 1, 0],
            offsets=[0, 0, 0],
        )

    dtype = desc_ar.dtype

    sm_scale_sqrt = sm_scale_sqrt.to(dtype)
    al_acc = tl.zeros([BLOCK_J, HEAD_DIM], dtype=tl.float32)
    y_acc = tl.zeros([BLOCK_J, HEAD_DIM], dtype=tl.float32)
    cl_acc = tl.zeros([BLOCK_J], dtype=tl.float32)
    l_j = tl.zeros([BLOCK_J], dtype=tl.float32)
    m_j = tl.full([BLOCK_J], dtype=tl.float32, value=float("-inf"))

    ar_j = desc_ar.load([off_zak, start_j, off_h, 0]).reshape(BLOCK_J, HEAD_DIM)
    ar_j = ar_j * sm_scale_sqrt
    l_range = tl.arange(0, BLOCK_L)

    for l in tl.static_range(0, block_b2, BLOCK_L):
        l_mask = l_range + l < block_b2

        k_l = desc_k.load([off_zfk, l, off_h, 0]).reshape(BLOCK_L, HEAD_DIM) * sm_scale_sqrt
        v_l = desc_v.load([off_zfk, l, off_h, 0]).reshape(BLOCK_L, HEAD_DIM)
        k_l = tl.where(l_mask[:, None], k_l, 0.0)
        v_l = tl.where(l_mask[:, None], v_l, 0.0)

        br_jl = tl.dot(ar_j, k_l.T) * 1.44269504 # log2(e)
        z_jl = tl.where(l_mask[None, :], br_jl, float("-inf"))

        m_jl = tl.maximum(m_j, tl.max(z_jl, 1))
        z_jl = z_jl - m_jl[:, None]
        p = tl.math.exp2(z_jl)
        l_jl = tl.sum(p, 1)

        alpha = tl.math.exp2(m_j - m_jl)
        al_acc = al_acc * alpha[:, None]
        cl_acc = cl_acc * alpha + tl.sum(br_jl * p, 1)
        y_acc = y_acc * alpha[:, None]

        p = p.to(dtype)
        al_acc = tl.dot(p, k_l, al_acc)
        y_acc = tl.dot(p, v_l, y_acc)

        l_j = l_j * alpha + l_jl
        m_j = m_jl

    al_acc = al_acc / l_j[:, None]
    desc_al.store([off_zaf, start_j, off_k, off_h, 0], al_acc.to(dtype).reshape(1, BLOCK_J, 1, 1, HEAD_DIM))

    y_acc = y_acc / l_j[:, None]
    desc_y.store([off_zaf, start_j, off_k, off_h, 0], y_acc.to(dtype).reshape(1, BLOCK_J, 1, 1, HEAD_DIM))

    lse = m_j + tl.log2(l_j)
    cl_acc = cl_acc / l_j - lse # keep cL in log2 space
    tl.store(cl_ptrs, cl_acc, start_j + tl.arange(0, BLOCK_J) < block_b2)

    if OUTPUT_LSE:
        tl.store(desc_lse.advance([off_zhaf, off_k, start_j]), lse.reshape(1, 1, BLOCK_J), boundary_check=(2,))

@torch.library.custom_op("monarch_rt::al_cl_y_fwd", mutates_args=("aL", "cL", "y", "al_cl_y_lse"))
def al_cl_y_fwd(
    b: int, h: int, a: int, f: int,
    q_frame_start: int, kv_frame_start: int,
    curr_q_frames: int, curr_kv_frames: int,
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    aL: torch.Tensor, cL: torch.Tensor, y: torch.Tensor,
    al_cl_y_lse: Optional[torch.Tensor],
    sm_scale_sqrt: float,
    Q_FRAME_CHUNK: int, KV_FRAME_CHUNK: int,
    block_b1: int, block_b2: int, d: int,
    CAUSAL_BLOCK_SIZE: int
) -> None:
    def _al_cl_y_grid(META):
        return (triton.cdiv(block_b2, META["BLOCK_J"]), b * h, curr_q_frames * curr_kv_frames * block_b1)
    al_cl_y_fwd_descs = _init_al_cl_y_fwd_descs(b, h, a, f, Q_FRAME_CHUNK, KV_FRAME_CHUNK, d, block_b1, block_b2, q, k, v, aL, y)
    _al_cl_y_fwd[_al_cl_y_grid](
        b, h, a, f,
        q_frame_start, kv_frame_start,
        curr_q_frames, curr_kv_frames,
        al_cl_y_fwd_descs.aR,
        al_cl_y_fwd_descs.k, al_cl_y_fwd_descs.v,
        al_cl_y_fwd_descs.aL, cL,
        al_cl_y_fwd_descs.y, al_cl_y_lse,
        k.stride(0) // (block_b2 * h * d),
        sm_scale_sqrt,
        Q_FRAME_CHUNK,
        KV_FRAME_CHUNK,
        block_b1,
        block_b2,
        d,
        OUTPUT_LSE=(al_cl_y_lse is not None),
        CAUSAL_BLOCK_SIZE=CAUSAL_BLOCK_SIZE,
    )

@al_cl_y_fwd.register_fake
def _(
    b: int, h: int, a: int, f: int,
    q_frame_start: int, kv_frame_start: int,
    curr_q_frames: int, curr_kv_frames: int,
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    aL: torch.Tensor, cL: torch.Tensor, y: torch.Tensor,
    al_cl_y_lse: Optional[torch.Tensor],
    sm_scale_sqrt: float,
    Q_FRAME_CHUNK: int, KV_FRAME_CHUNK: int,
    block_b1: int, block_b2: int, d: int,
    CAUSAL_BLOCK_SIZE: int
) -> None:
    pass


def _init_al_cl_y_bwd_descs(Z, H, A, F, A_CHUNK, F_CHUNK, HEAD_DIM, block_b1, block_b2, q, k, v, grad_q, grad_k, grad_v, grad_aL, grad_y, lse, d):
    HD = H * HEAD_DIM
    KHD = block_b1 * HD
    ZH = Z * H
    jhd_stride = block_b2 * HD
    kjhd_stride = block_b1 * jhd_stride
    fkjhd_stride = F_CHUNK * kjhd_stride
    afkjhd_stride = A_CHUNK * fkjhd_stride
    akjhd_stride = A * kjhd_stride
    lhd_stride = jhd_stride
    klhd_stride = kjhd_stride
    kj_stride = block_b1 * block_b2
    fkj_stride = F_CHUNK * kj_stride
    afkj_stride = A_CHUNK * fkj_stride

    descs = SimpleNamespace()
    if _supports_host_descriptor():
        descs.aR = TensorDescriptor(
            q,
            shape=[Z, A, block_b1, block_b2, HD],
            strides=[akjhd_stride, kjhd_stride, jhd_stride, HD, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.grad_q = TensorDescriptor(
            grad_q,
            shape=[Z, A, block_b1, block_b2, HD],
            strides=[akjhd_stride, kjhd_stride, jhd_stride, HD, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.k = TensorDescriptor(
            k,
            shape=[Z, F, block_b1, block_b2, HD],
            strides=[k.stride(0), klhd_stride, lhd_stride, HD, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.grad_k = TensorDescriptor(
            grad_k,
            shape=[Z, grad_k.shape[1], block_b1, block_b2, HD],
            strides=[grad_k.shape[1] * klhd_stride, klhd_stride, lhd_stride, HD, 1],
            block_shape=[1, 1, 1, 1, HEAD_DIM]
        )
        descs.v = TensorDescriptor(
            v,
            shape=[Z, F, block_b1, block_b2, HD],
            strides=[v.stride(0), klhd_stride, lhd_stride, HD, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.grad_v = TensorDescriptor(
            grad_v,
            shape=[Z, grad_v.shape[1], block_b1, block_b2, HD],
            strides=[grad_v.shape[1] * klhd_stride, klhd_stride, lhd_stride, HD, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.grad_aL = TensorDescriptor(
            grad_aL,
            shape=[Z, A_CHUNK, F_CHUNK, block_b2, KHD],
            strides=[afkjhd_stride, fkjhd_stride, kjhd_stride, KHD, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.grad_y = TensorDescriptor(
            grad_y,
            shape=[Z, A_CHUNK, F_CHUNK, block_b2, KHD],
            strides=[afkjhd_stride, fkjhd_stride, kjhd_stride, KHD, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        # TMA requires 16-byte alignment for leading strides
        descs.lse = TensorDescriptor(
            lse,
            shape=[ZH, A_CHUNK, F_CHUNK, block_b1, block_b2],
            strides=[afkj_stride, fkj_stride, kj_stride, block_b2, 1],
            block_shape=[1, 1, 1, 1, 1]
        ) if block_b2 % 16 == 0 else lse
        descs.d = TensorDescriptor(
            d,
            shape=[ZH, A_CHUNK, F_CHUNK, block_b1, block_b2],
            strides=[afkj_stride, fkj_stride, kj_stride, block_b2, 1],
            block_shape=[1, 1, 1, 1, 1]
        ) if block_b2 % 16 == 0 else d
    else:
        descs.aR = q
        descs.grad_q = grad_q
        descs.k = k
        descs.grad_k = grad_k
        descs.v = v
        descs.grad_v = grad_v
        descs.grad_aL = grad_aL
        descs.grad_y = grad_y
        descs.lse = lse
        descs.d = d

    return descs

_dq_backup = None
_dk_backup = None
_dv_backup = None
def _al_cl_y_bwd_pre_hook(nargs):
    BLOCK_J = nargs["BLOCK_J"]
    BLOCK_L = nargs["BLOCK_L"]
    HEAD_DIM = nargs["HEAD_DIM"]
    global _dq_backup, _dk_backup, _dv_backup

    if not isinstance(nargs["ar_ptr"], TensorDescriptor):
        if _dq_backup is not None:
            nargs["dq_ptr"].copy_(_dq_backup)
            nargs["dk_ptr"].copy_(_dk_backup)
            nargs["dv_ptr"].copy_(_dv_backup)
        return
    if _dq_backup is not None:
        nargs["dq_ptr"].base.copy_(_dq_backup)
        nargs["dk_ptr"].base.copy_(_dk_backup)
        nargs["dv_ptr"].base.copy_(_dv_backup)

    nargs["ar_ptr"].block_shape = [1, 1, 1, BLOCK_J, HEAD_DIM]
    nargs["dq_ptr"].block_shape = [1, 1, 1, BLOCK_J, HEAD_DIM]
    nargs["k_ptr"].block_shape = [1, 1, 1, BLOCK_L, HEAD_DIM]
    nargs["dk_ptr"].block_shape = [1, 1, 1, BLOCK_L, HEAD_DIM]
    nargs["v_ptr"].block_shape = [1, 1, 1, BLOCK_L, HEAD_DIM]
    nargs["dv_ptr"].block_shape = [1, 1, 1, BLOCK_L, HEAD_DIM]
    nargs["dal_ptr"].block_shape = [1, 1, 1, BLOCK_J, HEAD_DIM]
    nargs["dy_ptr"].block_shape = [1, 1, 1, BLOCK_J, HEAD_DIM]
    if isinstance(nargs["lse_ptr"], TensorDescriptor):
        nargs["lse_ptr"].block_shape = [1, 1, 1, 1, BLOCK_J]
    if isinstance(nargs["d_ptr"], TensorDescriptor):
        nargs["d_ptr"].block_shape = [1, 1, 1, 1, BLOCK_J]

configs = [
    triton.Config({'BLOCK_J': BJ, 'BLOCK_L': BL}, num_stages=s, num_warps=w, pre_hook=_al_cl_y_bwd_pre_hook) \
    for BJ in [16, 32]#, 64, 128]\
    for BL in [16, 32]#, 64, 128]\
    for s in [1, 2, 3, 4] \
    for w in [4, 8]\
]


_alcly_bwd_evaluated_configs = set()
def _start_alcly_bwd_evaluate(A_CHUNK, F_CHUNK, block_b1, block_b2, HEAD_DIM, IS_FIRST_ITER, PARTIAL_KV_GRAD, CAUSAL_BLOCK_SIZE, dtype):
    global _alcly_bwd_evaluated_configs
    config = (A_CHUNK, F_CHUNK, block_b1, block_b2, HEAD_DIM, IS_FIRST_ITER, PARTIAL_KV_GRAD, CAUSAL_BLOCK_SIZE, dtype)
    if config in _alcly_bwd_evaluated_configs:
        return False
    _alcly_bwd_evaluated_configs.add(config)
    return True

@triton.autotune(configs=configs, prune_configs_by={"early_config_prune": _prune_configs}, key=["A_CHUNK", "F_CHUNK", "block_b1", "block_b2", "HEAD_DIM", "PARTIAL_KV_GRAD", "CAUSAL_BLOCK_SIZE"], cache_results=True)
@triton.jit
def _al_cl_y_bwd(Z, H, A, F,
                 a_start, f_start,
                 curr_num_a, curr_num_f,
                 ar_ptr,
                 k_ptr, v_ptr,
                 dal_ptr, dcl_ptr, dy_ptr,
                 lse_ptr, d_ptr,
                 dq_ptr,
                 dk_ptr, dv_ptr,
                 kv_stride_z,
                 kv_grad_start_f, kv_grad_end_f,
                 sm_scale_sqrt,
                 A_CHUNK: tl.constexpr,
                 F_CHUNK: tl.constexpr,
                 block_b1: tl.constexpr,
                 block_b2: tl.constexpr,
                 HEAD_DIM: tl.constexpr,
                 IS_FIRST_ITER: tl.constexpr,
                 PARTIAL_KV_GRAD: tl.constexpr,
                 CAUSAL_BLOCK_SIZE: tl.constexpr,
                 BLOCK_J: tl.constexpr,
                 BLOCK_L: tl.constexpr,
                 ):
    start_l = tl.program_id(0) * BLOCK_L
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H
    off_fk = tl.program_id(2)
    off_f = off_fk // block_b1
    off_f_mod = off_f + f_start
    off_k = off_fk % block_b1

    kv_grad_enable = not PARTIAL_KV_GRAD or (off_f_mod >= kv_grad_start_f and off_f_mod < kv_grad_end_f)

    HD = H * HEAD_DIM
    KHD = block_b1 * HD
    ZH = Z * H

    off_hd = off_h * HEAD_DIM
    off_khd = off_k * HD + off_hd

    jhd_stride = block_b2 * HD
    kjhd_stride = block_b1 * jhd_stride
    fkjhd_stride = F_CHUNK * kjhd_stride
    afkjhd_stride = A_CHUNK * fkjhd_stride
    akjhd_stride = A * kjhd_stride

    desc_ar = _maybe_make_tensor_desc(
        ar_ptr,
        shape=[Z, A, block_b1, block_b2, HD],
        strides=[akjhd_stride, kjhd_stride, jhd_stride, HD, 1],
        block_shape=[1, 1, 1, BLOCK_J, HEAD_DIM]
    )
    desc_dq = _maybe_make_tensor_desc(
        dq_ptr,
        shape=[Z, A, block_b1, block_b2, HD],
        strides=[akjhd_stride, kjhd_stride, jhd_stride, HD, 1],
        block_shape=[1, 1, 1, BLOCK_J, HEAD_DIM]
    )
    lhd_stride = jhd_stride
    klhd_stride = kjhd_stride
    fklhd_stride = (kv_grad_end_f - kv_grad_start_f) * kjhd_stride if PARTIAL_KV_GRAD else F * kjhd_stride
    desc_k = _maybe_make_tensor_desc(
        k_ptr,
        shape=[Z, F, block_b1, block_b2, HD],
        strides=[kv_stride_z, klhd_stride, lhd_stride, HD, 1],
        block_shape=[1, 1, 1, BLOCK_L, HEAD_DIM]
    )
    desc_dk = _maybe_make_tensor_desc(
        dk_ptr,
        shape=[Z, (kv_grad_end_f - kv_grad_start_f) if PARTIAL_KV_GRAD else F, block_b1, block_b2, HD],
        strides=[fklhd_stride, klhd_stride, lhd_stride, HD, 1],
        block_shape=[1, 1, 1, BLOCK_L, HEAD_DIM]
    )
    desc_v = _maybe_make_tensor_desc(
        v_ptr,
        shape=[Z, F, block_b1, block_b2, HD],
        strides=[kv_stride_z, klhd_stride, lhd_stride, HD, 1],
        block_shape=[1, 1, 1, BLOCK_L, HEAD_DIM]
    )
    desc_dv = _maybe_make_tensor_desc(
        dv_ptr,
        shape=[Z, (kv_grad_end_f - kv_grad_start_f) if PARTIAL_KV_GRAD else F, block_b1, block_b2, HD],
        strides=[fklhd_stride, klhd_stride, lhd_stride, HD, 1],
        block_shape=[1, 1, 1, BLOCK_L, HEAD_DIM]
    )
    desc_dal = _maybe_make_tensor_desc(
        dal_ptr,
        shape=[Z, A_CHUNK, F_CHUNK, block_b2, KHD],
        strides=[afkjhd_stride, fkjhd_stride, kjhd_stride, KHD, 1],
        block_shape=[1, 1, 1, BLOCK_J, HEAD_DIM]
    )
    desc_dy = _maybe_make_tensor_desc(
        dy_ptr,
        shape=[Z, A_CHUNK, F_CHUNK, block_b2, KHD],
        strides=[afkjhd_stride, fkjhd_stride, kjhd_stride, KHD, 1],
        block_shape=[1, 1, 1, BLOCK_J, HEAD_DIM]
    )
    kj_stride = block_b1 * block_b2
    fkj_stride = F_CHUNK * kj_stride
    afkj_stride = A_CHUNK * fkj_stride
    cl_off = (off_hz * afkj_stride + off_f * kj_stride + off_k) + (tl.arange(0, BLOCK_J) * block_b1)
    dcl_ptrs = dcl_ptr + cl_off
    desc_lse = tl.make_block_ptr(
        lse_ptr,
        shape=[ZH, A_CHUNK, F_CHUNK, block_b1, block_b2],
        strides=[afkj_stride, fkj_stride, kj_stride, block_b2, 1],
        block_shape=[1, 1, 1, 1, BLOCK_J],
        order=[4, 3, 2, 1, 0],
        offsets=[0, 0, 0, 0, 0],
    ) if not isinstance(lse_ptr, tl.tensor_descriptor) else lse_ptr
    desc_d = tl.make_block_ptr(
        d_ptr,
        shape=[ZH, A_CHUNK, F_CHUNK, block_b1, block_b2],
        strides=[afkj_stride, fkj_stride, kj_stride, block_b2, 1],
        block_shape=[1, 1, 1, 1, BLOCK_J],
        order=[4, 3, 2, 1, 0],
        offsets=[0, 0, 0, 0, 0],
    ) if not isinstance(d_ptr, tl.tensor_descriptor) else d_ptr

    dtype = desc_ar.dtype

    j_range = tl.arange(0, BLOCK_J)
    l_mask = (start_l + tl.arange(0, BLOCK_L)) < block_b2

    dk_acc = tl.zeros([BLOCK_L, HEAD_DIM], dtype=tl.float32)
    dv_acc = tl.zeros([BLOCK_L, HEAD_DIM], dtype=tl.float32)

    sm_scale_sqrt = sm_scale_sqrt.to(dtype)
    k_l = desc_k.load([off_z, off_f_mod, off_k, start_l, off_hd]).reshape(BLOCK_L, HEAD_DIM) * sm_scale_sqrt
    k_l = tl.where(l_mask[:, None], k_l, 0.0)
    v_l = desc_v.load([off_z, off_f_mod, off_k, start_l, off_hd]).reshape(BLOCK_L, HEAD_DIM)

    if CAUSAL_BLOCK_SIZE > 0:
        a_lim = _max(0, _min(curr_num_a, (off_f_mod // CAUSAL_BLOCK_SIZE) * CAUSAL_BLOCK_SIZE - a_start))
        dcl_ptrs += a_lim * fkj_stride
    else:
        a_lim = 0

    for a in tl.range(a_lim, curr_num_a):
        for j in tl.static_range(0, block_b2, BLOCK_J):
            j_mask = j_range + j < block_b2

            ar_j = desc_ar.load([off_z, a + a_start, off_k, j, off_hd]).reshape(BLOCK_J, HEAD_DIM) * sm_scale_sqrt
            if isinstance(lse_ptr, tl.tensor_descriptor):
                lse_j = desc_lse.load([off_hz, a, off_f, off_k, j]).reshape(BLOCK_J)
            else:
                lse_j = tl.load(desc_lse.advance([off_hz, a, off_f, off_k, j]), boundary_check=(4,)).reshape(BLOCK_J)

            br_jl = tl.dot(ar_j, k_l.T) * 1.44269504
            s_jl = br_jl - lse_j[:, None] # scale br by log2(e) (lse already scaled)
            p = tl.math.exp2(s_jl)

            dcl_j = tl.load(dcl_ptrs + j * block_b1, mask=j_mask)
            dp = dcl_j[:, None] * (1 + s_jl * 0.693147181)

            dy_j = desc_dy.load([off_z, a, off_f, j, off_khd]).reshape(BLOCK_J, HEAD_DIM)
            dp = tl.dot(dy_j, v_l.T, dp)

            dal_j = desc_dal.load([off_z, a, off_f, j, off_khd]).reshape(BLOCK_J, HEAD_DIM)
            dp = tl.dot(dal_j, k_l.T, dp)

            if isinstance(desc_d, tl.tensor_descriptor):
                d_j = desc_d.load([off_hz, a, off_f, off_k, j]).reshape(BLOCK_J)
            else:
                d_j = tl.load(desc_d.advance([off_hz, a, off_f, off_k, j]), boundary_check=(4,)).reshape(BLOCK_J)
            ds_jl = p * (dp - d_j[:, None])

            ds_jl = tl.where(l_mask[None, :], ds_jl.to(dtype), 0.0)
            dar_j = tl.dot(ds_jl, k_l) * sm_scale_sqrt
            desc_dq.atomic_add([off_z, a + a_start, off_k, j, off_hd], dar_j.reshape(1, 1, 1, BLOCK_J, HEAD_DIM))

            if kv_grad_enable:
                ar_j = tl.where(j_mask[:, None], ar_j, 0.0)
                ds_jl = tl.where(j_mask[:, None], ds_jl, 0.0)
                dk_acc = tl.dot(ds_jl.T, ar_j, dk_acc)

                pT = tl.where(j_mask[:, None], p.to(dtype), 0.0).T
                dal_j = tl.where(j_mask[:, None], dal_j, 0.0)
                dk_acc = tl.dot(pT, dal_j, dk_acc)
                dy_j = tl.where(j_mask[:, None], dy_j, 0.0)
                dv_acc = tl.dot(pT, dy_j, dv_acc)

        dcl_ptrs += fkj_stride

    if kv_grad_enable:
        dk_acc = dk_acc * sm_scale_sqrt
        if not IS_FIRST_ITER:
            dk_acc += desc_dk.load([off_z, off_f_mod - kv_grad_start_f if PARTIAL_KV_GRAD else off_f_mod, off_k, start_l, off_hd]).reshape(BLOCK_L, HEAD_DIM).to(tl.float32)
            dv_acc += desc_dv.load([off_z, off_f_mod - kv_grad_start_f if PARTIAL_KV_GRAD else off_f_mod, off_k, start_l, off_hd]).reshape(BLOCK_L, HEAD_DIM).to(tl.float32)
        desc_dk.store([off_z, off_f_mod - kv_grad_start_f if PARTIAL_KV_GRAD else off_f_mod, off_k, start_l, off_hd], dk_acc.to(dtype).reshape(1, 1, 1, BLOCK_L, HEAD_DIM))
        desc_dv.store([off_z, off_f_mod - kv_grad_start_f if PARTIAL_KV_GRAD else off_f_mod, off_k, start_l, off_hd], dv_acc.to(dtype).reshape(1, 1, 1, BLOCK_L, HEAD_DIM))

@torch.library.custom_op("monarch_rt::al_cl_y_bwd", mutates_args=("grad_q", "grad_k", "grad_v"))
def al_cl_y_bwd(
    b: int, h: int, a: int, f: int,
    q_frame_start: int, kv_frame_start: int,
    curr_q_frames: int, curr_kv_frames: int,
    kv_grad_start_f: int, kv_grad_end_f: int,
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor,
    grad_aL: torch.Tensor, grad_cL: torch.Tensor, grad_y: torch.Tensor,
    al_cl_y_lse: torch.Tensor, al_cl_y_d: torch.Tensor,
    sm_scale_sqrt: float,
    Q_FRAME_CHUNK: int, KV_FRAME_CHUNK: int,
    block_b1: int, block_b2: int, d: int,
    IS_FIRST_ITER: bool,
    PARTIAL_KV_GRAD: bool,
    CAUSAL_BLOCK_SIZE: int
) -> None:
    def _al_cl_y_bwd_grid(META):
        return (triton.cdiv(block_b2, META["BLOCK_L"]), b * h, curr_kv_frames * block_b1)
    al_cl_y_bwd_descs = _init_al_cl_y_bwd_descs(b, h, a, f, Q_FRAME_CHUNK, KV_FRAME_CHUNK, d, block_b1, block_b2, q, k, v, grad_q, grad_k, grad_v, grad_aL, grad_y, al_cl_y_lse, al_cl_y_d)

    global _dq_backup, _dk_backup, _dv_backup
    if _start_alcly_bwd_evaluate(Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b1, block_b2, IS_FIRST_ITER, d, PARTIAL_KV_GRAD, CAUSAL_BLOCK_SIZE, q.dtype):
        _dq_backup = grad_q.clone()
        _dk_backup = grad_k.clone()
        _dv_backup = grad_v.clone()

    _al_cl_y_bwd[_al_cl_y_bwd_grid](
        b, h, a, f,
        q_frame_start, kv_frame_start,
        curr_q_frames, curr_kv_frames,
        al_cl_y_bwd_descs.aR,
        al_cl_y_bwd_descs.k, al_cl_y_bwd_descs.v,
        al_cl_y_bwd_descs.grad_aL, grad_cL, al_cl_y_bwd_descs.grad_y,
        al_cl_y_bwd_descs.lse, al_cl_y_bwd_descs.d,
        al_cl_y_bwd_descs.grad_q,
        al_cl_y_bwd_descs.grad_k, al_cl_y_bwd_descs.grad_v,
        k.stride(0),
        kv_grad_start_f, kv_grad_end_f,
        sm_scale_sqrt,
        Q_FRAME_CHUNK,
        KV_FRAME_CHUNK,
        block_b1,
        block_b2,
        d,
        IS_FIRST_ITER=IS_FIRST_ITER,
        PARTIAL_KV_GRAD=PARTIAL_KV_GRAD,
        CAUSAL_BLOCK_SIZE=CAUSAL_BLOCK_SIZE,
    )

    _dq_backup = None
    _dk_backup = None
    _dv_backup = None

@al_cl_y_bwd.register_fake
def _(
    b: int, h: int, a: int, f: int,
    q_frame_start: int, kv_frame_start: int,
    curr_q_frames: int, curr_kv_frames: int,
    kv_grad_start_f: int, kv_grad_end_f: int,
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor,
    grad_aL: torch.Tensor, grad_cL: torch.Tensor, grad_y: torch.Tensor,
    al_cl_y_lse: torch.Tensor, al_cl_y_d: torch.Tensor,
    sm_scale_sqrt: float,
    Q_FRAME_CHUNK: int, KV_FRAME_CHUNK: int,
    block_b1: int, block_b2: int, d: int,
    IS_FIRST_ITER: bool,
    PARTIAL_KV_GRAD: bool,
    CAUSAL_BLOCK_SIZE: int
) -> None:
    pass
