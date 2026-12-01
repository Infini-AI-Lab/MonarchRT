"""Triton z forward and backward kernels."""
from types import SimpleNamespace
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from ._common import _supports_host_descriptor, _maybe_make_tensor_desc, _min, _max

_dq_backup = None

def _init_z_fwd_descs(Z, H, A, F, A_CHUNK, F_CHUNK, HEAD_DIM, block_b1, block_b2, aL, y, q, z, cL):
    ZA = Z * A
    ZA_mod = Z * A_CHUNK
    HD = H * HEAD_DIM
    khd_stride = block_b1 * HD
    jkhd_stride = block_b2 * khd_stride
    fjkhd_stride = F_CHUNK * jkhd_stride
    jhd_stride = block_b2 * HD
    ijhd_stride = jkhd_stride
    ZHA = ZA_mod * H
    jk_stride = block_b2 * block_b1
    fjk_stride = F_CHUNK * jk_stride

    descs = SimpleNamespace()
    if _supports_host_descriptor():
        descs.aL = TensorDescriptor(
            aL,
            shape=[ZA_mod, F_CHUNK, block_b2, block_b1, HD],
            strides=[fjkhd_stride, jkhd_stride, khd_stride, HD, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.y = TensorDescriptor(
            y,
            shape=[ZA_mod, F_CHUNK, block_b2, block_b1, HD],
            strides=[fjkhd_stride, jkhd_stride, khd_stride, HD, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.q = TensorDescriptor(
            q,
            shape=[ZA, block_b1, block_b2, H, HEAD_DIM],
            strides=[ijhd_stride, jhd_stride, HD, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.z = TensorDescriptor(
            z,
            shape=[ZA, block_b1, block_b2, H, HEAD_DIM],
            strides=[ijhd_stride, jhd_stride, HD, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        # TMA requires 16-byte alignment for leading strides
        descs.cL = TensorDescriptor(
            cL,
            shape=[ZHA, F_CHUNK, block_b2, block_b1],
            strides=[fjk_stride, jk_stride, block_b1, 1],
            block_shape=[1, 1, 1, 1]
        ) if (block_b1 * cL.element_size()) % 16 == 0 else cL
    else:
        descs.aL = aL
        descs.y = y
        descs.q = q
        descs.z = z
        descs.cL = cL

    return descs

_z_backup = None
_z_lse_backup = None
def _z_fwd_pre_hook(nargs):
    BLOCK_K = nargs["BLOCK_K"]
    BLOCK_I = nargs["BLOCK_I"]
    HEAD_DIM = nargs["HEAD_DIM"]
    if _z_lse_backup is not None:
        nargs["out_lse_ptr"].copy_(_z_lse_backup)
    if not isinstance(nargs["al_ptr"], TensorDescriptor):
        if _z_backup is not None:
            nargs["z_ptr"].copy_(_z_backup)
        return
    if _z_backup is not None:
        nargs["z_ptr"].base.copy_(_z_backup)
    nargs["al_ptr"].block_shape = [1, 1, 1, BLOCK_K, HEAD_DIM]
    nargs["y_ptr"].block_shape = [1, 1, 1, BLOCK_K, HEAD_DIM]
    nargs["q_ptr"].block_shape = [1, BLOCK_I, 1, 1, HEAD_DIM]
    nargs["z_ptr"].block_shape = [1, BLOCK_I, 1, 1, HEAD_DIM]
    if isinstance(nargs["cl_ptr"], TensorDescriptor):
        nargs["cl_ptr"].block_shape = [1, 1, 1, BLOCK_K]

configs = [
    triton.Config({'BLOCK_I': BI, 'BLOCK_K': BK}, num_stages=s, num_warps=w, pre_hook=_z_fwd_pre_hook) \
    for BI in [16, 32, 64, 128]\
    for BK in [16, 32, 64, 128]\
    for s in [2, 3, 4] \
    for w in [4, 8]\
]

def keep(conf):
    BLOCK_I = conf.kwargs["BLOCK_I"]
    BLOCK_K = conf.kwargs["BLOCK_K"]
    return not (torch.cuda.get_device_capability()[0] == 9 and BLOCK_I * BLOCK_K < 128 * 128
                and conf.num_warps == 8)


def _prune_configs(configs, named_args, **kwargs):
    return [conf for conf in configs if keep(conf)]

_z_fwd_evaluated_configs = set()
def _start_z_fwd_evaluate(IS_FIRST_ITER, A_CHUNK, F_CHUNK, block_b1, block_b2, HEAD_DIM, OUTPUT_FULL_LSE, OUTPUT_PARTIAL_LSE, CAUSAL_BLOCK_SIZE, dtype):
    global _z_fwd_evaluated_configs
    config = (IS_FIRST_ITER, A_CHUNK, F_CHUNK, block_b1, block_b2, HEAD_DIM, OUTPUT_FULL_LSE, OUTPUT_PARTIAL_LSE, CAUSAL_BLOCK_SIZE, dtype)
    if config in _z_fwd_evaluated_configs:
        return False
    _z_fwd_evaluated_configs.add(config)
    return True

@triton.autotune(configs=configs, prune_configs_by={"early_config_prune": _prune_configs}, key=["IS_FIRST_ITER", "A_CHUNK", "F_CHUNK", "block_b1", "block_b2", "HEAD_DIM", "OUTPUT_FULL_LSE", "OUTPUT_PARTIAL_LSE", "CAUSAL_BLOCK_SIZE"], cache_results=True)
@triton.jit
def _z_fwd(Z, H, A, F,
           a_start, f_start,
           curr_num_a, curr_num_f,
           al_ptr, cl_ptr,
           q_ptr, y_ptr,
           z_ptr, out_lse_ptr,
           sm_scale_sqrt,
           IS_FIRST_ITER: tl.constexpr,
           A_CHUNK: tl.constexpr,
           F_CHUNK: tl.constexpr,
           block_b1: tl.constexpr,
           block_b2: tl.constexpr,
           HEAD_DIM: tl.constexpr,
           OUTPUT_FULL_LSE: tl.constexpr,
           OUTPUT_PARTIAL_LSE: tl.constexpr,
           CAUSAL_BLOCK_SIZE: tl.constexpr,
           BLOCK_K: tl.constexpr,
           BLOCK_I: tl.constexpr,
           ):
    start_i = tl.program_id(0) * BLOCK_I
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H
    off_hd = off_h * HEAD_DIM
    off_aj = tl.program_id(2)
    off_a = off_aj // block_b2 + a_start
    off_j = off_aj % block_b2
    off_za = off_z * A + off_a
    off_za_mod = off_z * A_CHUNK + (off_a - a_start)
    off_zha_mod = off_hz * A_CHUNK + (off_a - a_start)

    ZA = Z * A
    ZA_mod = Z * A_CHUNK
    HD = H * HEAD_DIM
    khd_stride = block_b1 * HD
    jkhd_stride = block_b2 * khd_stride
    fjkhd_stride = F_CHUNK * jkhd_stride
    desc_al = _maybe_make_tensor_desc(
        al_ptr,
        shape=[ZA_mod, F_CHUNK, block_b2, block_b1, HD],
        strides=[fjkhd_stride, jkhd_stride, khd_stride, HD, 1],
        block_shape=[1, 1, 1, BLOCK_K, HEAD_DIM]
    )
    desc_y = _maybe_make_tensor_desc(
        y_ptr,
        shape=[ZA_mod, F_CHUNK, block_b2, block_b1, HD],
        strides=[fjkhd_stride, jkhd_stride, khd_stride, HD, 1],
        block_shape=[1, 1, 1, BLOCK_K, HEAD_DIM]
    )
    jhd_stride = block_b2 * HD
    ijhd_stride = jkhd_stride
    desc_q = _maybe_make_tensor_desc(
        q_ptr,
        shape=[ZA, block_b1, block_b2, H, HEAD_DIM],
        strides=[ijhd_stride, jhd_stride, HD, HEAD_DIM, 1],
        block_shape=[1, BLOCK_I, 1, 1, HEAD_DIM]
    )
    desc_z = _maybe_make_tensor_desc(
        z_ptr,
        shape=[ZA, block_b1, block_b2, H, HEAD_DIM],
        strides=[ijhd_stride, jhd_stride, HD, HEAD_DIM, 1],
        block_shape=[1, BLOCK_I, 1, 1, HEAD_DIM]
    )
    ZHA = ZA_mod * H
    jk_stride = block_b2 * block_b1
    fjk_stride = F_CHUNK * jk_stride
    desc_cl = tl.make_block_ptr(
        cl_ptr,
        shape=[ZHA, F_CHUNK, block_b2, block_b1],
        strides=[fjk_stride, jk_stride, block_b1, 1],
        block_shape=[1, 1, 1, BLOCK_K],
        order=[3, 2, 1, 0],
        offsets=[0, 0, 0, 0],
    ) if not isinstance(cl_ptr, tl.tensor_descriptor) else cl_ptr
    ji_stride = jk_stride
    if OUTPUT_FULL_LSE or OUTPUT_PARTIAL_LSE or (not IS_FIRST_ITER):
        if OUTPUT_FULL_LSE:
            ZHA = ZA * H
            off_zha = off_hz * A + off_a
        desc_lse = tl.make_block_ptr(
            out_lse_ptr,
            shape=[ZHA, block_b2, block_b1],
            strides=[ji_stride, block_b1, 1],
            block_shape=[1, 1, BLOCK_I],
            order=[2, 1, 0],
            offsets=[0, 0, 0],
        )

    dtype = desc_al.dtype

    if IS_FIRST_ITER:
        z_acc = tl.zeros([BLOCK_I, HEAD_DIM], dtype=tl.float32)
        l_i = tl.zeros([BLOCK_I], dtype=tl.float32)
        m_i = tl.full([BLOCK_I], dtype=tl.float32, value=float("-inf"))
    else:
        z_acc = desc_z.load([off_za, start_i, off_j, off_h, 0]).reshape(BLOCK_I, HEAD_DIM).to(tl.float32)
        l_i = tl.full([BLOCK_I], dtype=tl.float32, value=1.0)
        m_i = tl.load(desc_lse.advance([off_zha if OUTPUT_FULL_LSE else off_zha_mod, off_j, start_i]), boundary_check=(2,)).reshape(BLOCK_I).to(tl.float32)

    sm_scale_sqrt = sm_scale_sqrt.to(dtype)
    q_i = desc_q.load([off_za, start_i, off_j, off_h, 0]).reshape(BLOCK_I, HEAD_DIM)
    q_i = q_i * sm_scale_sqrt
    k_range = tl.arange(0, BLOCK_K)

    if CAUSAL_BLOCK_SIZE > 0:
        f_lim = _min(curr_num_f, _max(0, (off_a // CAUSAL_BLOCK_SIZE + 1) * CAUSAL_BLOCK_SIZE - f_start))
    else:
        f_lim = curr_num_f

    for f in tl.range(0, f_lim):
        for k in tl.static_range(0, block_b1, BLOCK_K):
            k_mask = k_range + k < block_b1
            al_k = desc_al.load([off_za_mod, f, off_j, k, off_hd]).reshape(BLOCK_K, HEAD_DIM)
            if isinstance(desc_cl, tl.tensor_descriptor):
                cl_k = desc_cl.load([off_zha_mod, f, off_j, k]).reshape(BLOCK_K) # already in log2 space
            else:
                cl_k = tl.load(desc_cl.advance([off_zha_mod, f, off_j, k]), boundary_check=(3,)).reshape(BLOCK_K)
            y_k = desc_y.load([off_za_mod, f, off_j, k, off_hd]).reshape(BLOCK_K, HEAD_DIM)
            y_k = tl.where(k_mask[:, None], y_k, 0.0)

            bl_ik = tl.dot(q_i, al_k.T) * 1.44269504 # log2(e)
            z_ik = tl.where(k_mask[None, :], bl_ik - cl_k[None, :], float("-inf"))

            m_ik = tl.maximum(m_i, tl.max(z_ik, 1))
            z_ik = z_ik - m_ik[:, None]
            p = tl.math.exp2(z_ik)
            l_ik = tl.sum(p, 1)

            alpha = tl.math.exp2(m_i - m_ik)
            z_acc = z_acc * alpha[:, None]

            p = p.to(dtype)
            z_acc = tl.dot(p, y_k, z_acc)

            l_i = l_i * alpha + l_ik
            m_i = m_ik

    z_acc = z_acc / l_i[:, None]
    desc_z.store([off_za, start_i, off_j, off_h, 0], z_acc.to(dtype).reshape(1, BLOCK_I, 1, 1, HEAD_DIM))

    if OUTPUT_FULL_LSE or OUTPUT_PARTIAL_LSE:
        lse = m_i + tl.math.log2(l_i)
        tl.store(desc_lse.advance([off_zha if OUTPUT_FULL_LSE else off_zha_mod, off_j, start_i]), lse.reshape(1, 1, BLOCK_I), boundary_check=(2,))

@torch.library.custom_op("monarch_rt::z_fwd", mutates_args=("z", "z_lse"))
def z_fwd(
    b: int, h: int, a: int, f: int,
    q_frame_start: int, kv_frame_start: int,
    curr_q_frames: int, curr_kv_frames: int,
    aL: torch.Tensor, cL: torch.Tensor,
    q: torch.Tensor, y: torch.Tensor,
    z: torch.Tensor,
    z_lse: Optional[torch.Tensor],
    sm_scale_sqrt: float,
    Q_FRAME_CHUNK: int, KV_FRAME_CHUNK: int,
    block_b1: int, block_b2: int, d: int,
    IS_FIRST_ITER: bool,
    OUTPUT_FULL_LSE: bool,
    OUTPUT_PARTIAL_LSE: bool,
    CAUSAL_BLOCK_SIZE: int
) -> None:
    def _z_grid(META):
        return (triton.cdiv(block_b1, META["BLOCK_I"]), b * h, curr_q_frames * block_b2)
    z_fwd_descs = _init_z_fwd_descs(b, h, a, f, Q_FRAME_CHUNK, KV_FRAME_CHUNK, d, block_b1, block_b2, aL, y, q, z, cL)
    global _z_backup, _z_lse_backup
    if _start_z_fwd_evaluate(IS_FIRST_ITER, Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b1, block_b2, d, OUTPUT_FULL_LSE, OUTPUT_PARTIAL_LSE, CAUSAL_BLOCK_SIZE, q.dtype):
        _z_backup = z.clone()
    _z_fwd[_z_grid](
        b, h, a, f,
        q_frame_start, kv_frame_start,
        curr_q_frames, curr_kv_frames,
        z_fwd_descs.aL, z_fwd_descs.cL,
        z_fwd_descs.q, z_fwd_descs.y,
        z_fwd_descs.z, z_lse,
        sm_scale_sqrt,
        IS_FIRST_ITER=IS_FIRST_ITER,
        A_CHUNK=Q_FRAME_CHUNK,
        F_CHUNK=KV_FRAME_CHUNK,
        block_b1=block_b1,
        block_b2=block_b2,
        HEAD_DIM=d,
        OUTPUT_FULL_LSE=OUTPUT_FULL_LSE,
        OUTPUT_PARTIAL_LSE=OUTPUT_PARTIAL_LSE,
        CAUSAL_BLOCK_SIZE=CAUSAL_BLOCK_SIZE,
    )
    _z_backup = None
    _z_lse_backup = None

@z_fwd.register_fake
def _(
    b: int, h: int, a: int, f: int,
    q_frame_start: int, kv_frame_start: int,
    curr_q_frames: int, curr_kv_frames: int,
    aL: torch.Tensor, cL: torch.Tensor,
    q: torch.Tensor, y: torch.Tensor,
    z: torch.Tensor,
    z_lse: Optional[torch.Tensor],
    sm_scale_sqrt: float,
    IS_FIRST_ITER: bool,
    Q_FRAME_CHUNK: int, KV_FRAME_CHUNK: int,
    block_b1: int, block_b2: int, d: int,
    OUTPUT_FULL_LSE: bool,
    OUTPUT_PARTIAL_LSE: bool,
    CAUSAL_BLOCK_SIZE: int
) -> None:
    pass


configs = [
    triton.Config({'BLOCK_Q': BQ, 'BLOCK_HEAD_DIM': BHD}, num_stages=s, num_warps=w) \
    for BQ in [16, 32, 64, 128]\
    for BHD in [16, 32, 64, 128]\
    for s in [2, 3, 4] \
    for w in [4, 8]\
]

@triton.autotune(configs=configs, key=["HEAD_DIM", "block_b1", "block_b2"], cache_results=True)
@triton.jit
def _z_bwd_preprocess(A, H,
                      z_ptr, dz_ptr, d_ptr,
                      block_b1: tl.constexpr,
                      block_b2: tl.constexpr,
                      HEAD_DIM: tl.constexpr,
                      BLOCK_Q: tl.constexpr,
                      BLOCK_HEAD_DIM: tl.constexpr
                      ):
    off_z = tl.program_id(0)
    start_q = tl.program_id(1) * BLOCK_Q
    off_h = tl.program_id(2)

    q_range = tl.arange(0, BLOCK_Q) + start_q
    i_idxs = q_range % block_b1 # make i contiguous for the d store
    j_idxs = (q_range // block_b1) % block_b2
    a_idxs = q_range // (block_b2 * block_b1)
    q_mask = a_idxs < A

    z_ptr_offset = (((((off_z * A) + a_idxs) * block_b1 + i_idxs) * block_b2 + j_idxs) * H + off_h) * HEAD_DIM
    z_ptrs = z_ptr + z_ptr_offset
    dz_ptrs = dz_ptr + z_ptr_offset
    d_range = tl.arange(0, BLOCK_HEAD_DIM)

    d_ptrs = d_ptr + (((off_z * H + off_h) * A + a_idxs) * block_b2 + j_idxs) * block_b1 + i_idxs

    acc = tl.zeros([BLOCK_Q], dtype=tl.float32)
    tl.static_assert(HEAD_DIM % BLOCK_HEAD_DIM == 0, "HEAD_DIM must be multiple of BLOCK_HEAD_DIM")
    for _ in tl.static_range(0, HEAD_DIM, BLOCK_HEAD_DIM):
        z_i = tl.load(z_ptrs[:, None] + d_range[None, :], mask=q_mask[:, None])
        dz_i = tl.load(dz_ptrs[:, None] + d_range[None, :], mask=q_mask[:, None])
        acc += (z_i * dz_i).sum(1)
        d_range += BLOCK_HEAD_DIM
    tl.store(d_ptrs, acc, mask=q_mask)

@torch.library.custom_op("monarch_rt::z_bwd_preprocess", mutates_args=("z_d",))
def z_bwd_preprocess(
    b: int, h: int, a: int,
    z: torch.Tensor, grad_z: torch.Tensor,
    z_d: torch.Tensor,
    block_b1: int, block_b2: int, d: int,
) -> None:
    def grid(META):
        return (b, triton.cdiv(a * block_b1 * block_b2, META["BLOCK_Q"]), h)
    _z_bwd_preprocess[grid](
        a, h,
        z, grad_z, z_d,
        block_b1,
        block_b2,
        d,
    )

@z_bwd_preprocess.register_fake
def _(
    b: int, h: int, a: int,
    z: torch.Tensor, grad_z: torch.Tensor,
    z_d: torch.Tensor,
    block_b1: int, block_b2: int, d: int,
) -> None:
    pass


def _init_z_bwd_descs(Z, H, A, F, A_CHUNK, F_CHUNK, HEAD_DIM, block_b1, block_b2, aL, grad_aL, y, grad_y, q, grad_q, grad_z, lse, d, cL, grad_cL):
    AFJ = A_CHUNK * F_CHUNK * block_b2
    ZAFJ = Z * AFJ
    hd_stride = H * HEAD_DIM
    khd_stride = block_b1 * hd_stride
    ZA = Z * A
    jhd_stride = block_b2 * hd_stride
    ijhd_stride = block_b1 * jhd_stride
    ZHAJ = Z * H * A * block_b2
    ZHAFJ = ZAFJ * H

    descs = SimpleNamespace()
    if _supports_host_descriptor():
        descs.aL = TensorDescriptor(
            aL,
            shape=[ZAFJ, block_b1, H, HEAD_DIM],
            strides=[khd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1]
        )
        descs.grad_aL = TensorDescriptor(
            grad_aL,
            shape=[ZAFJ, block_b1, H, HEAD_DIM],
            strides=[khd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1]
        )
        descs.y = TensorDescriptor(
            y,
            shape=[ZAFJ, block_b1, H, HEAD_DIM],
            strides=[khd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1]
        )
        descs.grad_y = TensorDescriptor(
            grad_y,
            shape=[ZAFJ, block_b1, H, HEAD_DIM],
            strides=[khd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1]
        )
        descs.q = TensorDescriptor(
            q,
            shape=[ZA, block_b1, block_b2, H, HEAD_DIM],
            strides=[ijhd_stride, jhd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.grad_q = TensorDescriptor(
            grad_q,
            shape=[ZA, block_b1, block_b2, H, HEAD_DIM],
            strides=[ijhd_stride, jhd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        descs.grad_z = TensorDescriptor(
            grad_z,
            shape=[ZA, block_b1, block_b2, H, HEAD_DIM],
            strides=[ijhd_stride, jhd_stride, hd_stride, HEAD_DIM, 1],
            block_shape=[1, 1, 1, 1, 1]
        )
        # TMA requires 16-byte alignment for leading strides
        descs.lse = TensorDescriptor(
            lse,
            shape=[ZHAJ, block_b1],
            strides=[block_b1, 1],
            block_shape=[1, 1]
        ) if (block_b1 * lse.element_size()) % 16 == 0 else lse
        descs.d = TensorDescriptor(
            d,
            shape=[ZHAJ, block_b1],
            strides=[block_b1, 1],
            block_shape=[1, 1]
        ) if (block_b1 * d.element_size()) % 16 == 0 else d
        descs.cL = TensorDescriptor(
            cL,
            shape=[ZHAFJ, block_b1],
            strides=[block_b1, 1],
            block_shape=[1, 1]
        ) if (block_b1 * cL.element_size()) % 16 == 0 else cL
        descs.grad_cL = TensorDescriptor(
            grad_cL,
            shape=[ZHAFJ, block_b1],
            strides=[block_b1, 1],
            block_shape=[1, 1]
        ) if (block_b1 * grad_cL.element_size()) % 16 == 0 else grad_cL
    else:
        descs.aL = aL
        descs.grad_aL = grad_aL
        descs.y = y
        descs.grad_y = grad_y
        descs.q = q
        descs.grad_q = grad_q
        descs.grad_z = grad_z
        descs.lse = lse
        descs.d = d
        descs.cL = cL
        descs.grad_cL = grad_cL

    return descs

def _z_bwd_pre_hook(nargs):
    BLOCK_K = nargs["BLOCK_K"]
    BLOCK_I = nargs["BLOCK_I"]
    HEAD_DIM = nargs["HEAD_DIM"]
    global _dq_backup
    if not isinstance(nargs["al_ptr"], TensorDescriptor):
        if _dq_backup is not None:
            nargs["dq_ptr"].copy_(_dq_backup)
        return
    if _dq_backup is not None:
        nargs["dq_ptr"].base.copy_(_dq_backup)
    nargs["al_ptr"].block_shape = [1, BLOCK_K, 1, HEAD_DIM]
    nargs["dal_ptr"].block_shape = [1, BLOCK_K, 1, HEAD_DIM]
    nargs["y_ptr"].block_shape = [1, BLOCK_K, 1, HEAD_DIM]
    nargs["dy_ptr"].block_shape = [1, BLOCK_K, 1, HEAD_DIM]
    nargs["q_ptr"].block_shape = [1, BLOCK_I, 1, 1, HEAD_DIM]
    nargs["dq_ptr"].block_shape = [1, BLOCK_I, 1, 1, HEAD_DIM]
    nargs["dz_ptr"].block_shape = [1, BLOCK_I, 1, 1, HEAD_DIM]
    if isinstance(nargs["lse_ptr"], TensorDescriptor):
        nargs["lse_ptr"].block_shape = [1, BLOCK_I]
    if isinstance(nargs["d_ptr"], TensorDescriptor):
        nargs["d_ptr"].block_shape = [1, BLOCK_I]
    if isinstance(nargs["cl_ptr"], TensorDescriptor):
        nargs["cl_ptr"].block_shape = [1, BLOCK_K]
    if isinstance(nargs["dcl_ptr"], TensorDescriptor):
        nargs["dcl_ptr"].block_shape = [1, BLOCK_K]

configs = [
    triton.Config({'BLOCK_I': BI, 'BLOCK_K': BK}, num_stages=s, num_warps=w, pre_hook=_z_bwd_pre_hook) \
    for BI in [64, 128]\
    for BK in [32, 64, 128]\
    for s in [2, 3, 4] \
    for w in [4, 8]\
]


_z_bwd_evaluated_configs = set()
def _start_z_bwd_evaluate(A_CHUNK, F_CHUNK, block_b1, block_b2, HEAD_DIM, CAUSAL_BLOCK_SIZE, dtype):
    global _z_bwd_evaluated_configs
    config = (A_CHUNK, F_CHUNK, block_b1, block_b2, HEAD_DIM, CAUSAL_BLOCK_SIZE, dtype)
    if config in _z_bwd_evaluated_configs:
        return False
    _z_bwd_evaluated_configs.add(config)
    return True

@triton.autotune(configs=configs, prune_configs_by={"early_config_prune": _prune_configs}, key=["A_CHUNK", "F_CHUNK", "block_b1", "block_b2", "HEAD_DIM", "CAUSAL_BLOCK_SIZE"], cache_results=True)
@triton.jit
def _z_bwd(Z, H, A, F,
           a_start, f_start,
           curr_num_a, curr_num_f,
           al_ptr, cl_ptr,
           q_ptr, y_ptr,
           dz_ptr, lse_ptr, d_ptr,
           dal_ptr, dcl_ptr,
           dq_ptr, dy_ptr,
           out_d_ptr,
           sm_scale_sqrt,
           A_CHUNK: tl.constexpr,
           F_CHUNK: tl.constexpr,
           block_b1: tl.constexpr,
           block_b2: tl.constexpr,
           HEAD_DIM: tl.constexpr,
           CAUSAL_BLOCK_SIZE: tl.constexpr,
           BLOCK_K: tl.constexpr,
           BLOCK_I: tl.constexpr,
           ):
    start_k = tl.program_id(0) * BLOCK_K
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H
    off_afj = tl.program_id(2)
    off_j = off_afj % block_b2
    off_f = (off_afj // block_b2) % curr_num_f
    off_a = off_afj // (block_b2 * curr_num_f)
    off_za = off_z * A + (off_a + a_start)

    if CAUSAL_BLOCK_SIZE > 0:
        if ((off_a + a_start) // CAUSAL_BLOCK_SIZE) < ((off_f + f_start) // CAUSAL_BLOCK_SIZE):
            return

    AFJ = A_CHUNK * F_CHUNK * block_b2
    off_afj = (off_a * F_CHUNK + off_f) * block_b2 + off_j
    off_zafj = off_z * AFJ + off_afj
    off_zhaj = (off_hz * A + (off_a + a_start)) * block_b2 + off_j
    off_zhafj = off_hz * AFJ + off_afj

    ZAFJ = Z * AFJ
    hd_stride = H * HEAD_DIM
    khd_stride = block_b1 * hd_stride
    desc_al = _maybe_make_tensor_desc(
        al_ptr,
        shape=[ZAFJ, block_b1, H, HEAD_DIM],
        strides=[khd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_K, 1, HEAD_DIM]
    )
    desc_dal = _maybe_make_tensor_desc(
        dal_ptr,
        shape=[ZAFJ, block_b1, H, HEAD_DIM],
        strides=[khd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_K, 1, HEAD_DIM]
    )
    desc_y = _maybe_make_tensor_desc(
        y_ptr,
        shape=[ZAFJ, block_b1, H, HEAD_DIM],
        strides=[khd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_K, 1, HEAD_DIM]
    )
    desc_dy = _maybe_make_tensor_desc(
        dy_ptr,
        shape=[ZAFJ, block_b1, H, HEAD_DIM],
        strides=[khd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_K, 1, HEAD_DIM]
    )

    ZA = Z * A
    jhd_stride = block_b2 * hd_stride
    ijhd_stride = block_b1 * jhd_stride
    desc_q = _maybe_make_tensor_desc(
        q_ptr,
        shape=[ZA, block_b1, block_b2, H, HEAD_DIM],
        strides=[ijhd_stride, jhd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_I, 1, 1, HEAD_DIM]
    )
    desc_dq = _maybe_make_tensor_desc(
        dq_ptr,
        shape=[ZA, block_b1, block_b2, H, HEAD_DIM],
        strides=[ijhd_stride, jhd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_I, 1, 1, HEAD_DIM]
    )
    desc_dz = _maybe_make_tensor_desc(
        dz_ptr,
        shape=[ZA, block_b1, block_b2, H, HEAD_DIM],
        strides=[ijhd_stride, jhd_stride, hd_stride, HEAD_DIM, 1],
        block_shape=[1, BLOCK_I, 1, 1, HEAD_DIM]
    )
    ZHAJ = Z * H * A * block_b2
    desc_lse = tl.make_block_ptr(
        lse_ptr,
        shape=[ZHAJ, block_b1],
        strides=[block_b1, 1],
        block_shape=[1, BLOCK_I],
        order=[1, 0],
        offsets=[0, 0],
    ) if not isinstance(lse_ptr, tl.tensor_descriptor) else lse_ptr
    desc_d = tl.make_block_ptr(
        d_ptr,
        shape=[ZHAJ, block_b1],
        strides=[block_b1, 1],
        block_shape=[1, BLOCK_I],
        order=[1, 0],
        offsets=[0, 0],
    ) if not isinstance(d_ptr, tl.tensor_descriptor) else d_ptr
    ZHAFJ = ZAFJ * H
    desc_cl = tl.make_block_ptr(
        cl_ptr,
        shape=[ZHAFJ, block_b1],
        strides=[block_b1, 1],
        block_shape=[1, BLOCK_K],
        order=[1, 0],
        offsets=[0, 0],
    ) if not isinstance(cl_ptr, tl.tensor_descriptor) else cl_ptr
    desc_dcl = tl.make_block_ptr(
        dcl_ptr,
        shape=[ZHAFJ, block_b1],
        strides=[block_b1, 1],
        block_shape=[1, BLOCK_K],
        order=[1, 0],
        offsets=[0, 0],
    ) if not isinstance(dcl_ptr, tl.tensor_descriptor) else dcl_ptr

    dtype = desc_al.dtype

    dal_k_acc = tl.zeros([BLOCK_K, HEAD_DIM], dtype=tl.float32)
    dy_k_acc = tl.zeros([BLOCK_K, HEAD_DIM], dtype=tl.float32)
    dcl_k_acc = tl.zeros([BLOCK_K], dtype=tl.float32)

    al_k = desc_al.load([off_zafj, start_k, off_h, 0]).reshape(BLOCK_K, HEAD_DIM)
    y_kt = desc_y.load([off_zafj, start_k, off_h, 0]).reshape(BLOCK_K, HEAD_DIM).T
    if isinstance(desc_cl, tl.tensor_descriptor):
        cl_k = desc_cl.load([off_zhafj, start_k]).reshape(BLOCK_K) # already in log2 space
    else:
        cl_k = tl.load(desc_cl.advance([off_zhafj, start_k]), boundary_check=(1,)).reshape(BLOCK_K)
    k_mask = (start_k + tl.arange(0, BLOCK_K)) < block_b1
    al_k = tl.where(k_mask[:, None], al_k, 0.0)

    i_range = tl.arange(0, BLOCK_I)

    sm_scale_sqrt = sm_scale_sqrt.to(dtype)

    for i in tl.static_range(0, block_b1, BLOCK_I):
        i_mask = i_range + i < block_b1
        q_i = desc_q.load([off_za, i, off_j, off_h, 0]).reshape(BLOCK_I, HEAD_DIM) * sm_scale_sqrt
        dz_i = desc_dz.load([off_za, i, off_j, off_h, 0]).reshape(BLOCK_I, HEAD_DIM)
        dz_i = tl.where(i_mask[:, None], dz_i, 0.0)
        if isinstance(desc_lse, tl.tensor_descriptor):
            lse_i = desc_lse.load([off_zhaj, i]).reshape(BLOCK_I)
        else:
            lse_i = tl.load(desc_lse.advance([off_zhaj, i]), boundary_check=(1,)).reshape(BLOCK_I)
        if isinstance(desc_d, tl.tensor_descriptor):
            d_i = desc_d.load([off_zhaj, i]).reshape(BLOCK_I)
            d_i = tl.where(i_mask, d_i, 0.0)
        else:
            d_i = tl.load(desc_d.advance([off_zhaj, i]), boundary_check=(1,), padding_option="zero").reshape(BLOCK_I)

        bl_ik = tl.dot(q_i, al_k.T) * 1.44269504 # log2(e)
        s_ik = bl_ik - cl_k[None, :] - lse_i[:, None]
        s_ik = tl.where(i_mask[:, None], s_ik, float("-inf"))
        p = tl.math.exp2(s_ik)

        dp = tl.dot(dz_i, y_kt)
        ds_ik = p * (dp - d_i[:, None])
        dcl_k_acc -= ds_ik.sum(0)

        p = p.to(dtype)
        dy_k_acc = tl.dot(p.T, dz_i, dy_k_acc)

        ds_ik = ds_ik.to(dtype)
        ds_ik = tl.where(k_mask[None, :], ds_ik, 0.0)
        dq_i = tl.dot(ds_ik, al_k) * sm_scale_sqrt
        desc_dq.atomic_add([off_za, i, off_j, off_h, 0], dq_i.reshape(1, BLOCK_I, 1, 1, HEAD_DIM))

        q_i = tl.where(i_mask[:, None], q_i, 0.0)
        dal_k_acc = tl.dot(ds_ik.T, q_i, dal_k_acc)

    out_d_ptrs = out_d_ptr + ((((off_z * H + off_h) * A_CHUNK + off_a) * F_CHUNK + off_f) * block_b1 + start_k + tl.arange(0, BLOCK_K)) * block_b2 + off_j
    d = (dal_k_acc * al_k).sum(1) + (dy_k_acc * y_kt.T).sum(1) + dcl_k_acc * (1 + cl_k * 0.693147181)
    tl.store(out_d_ptrs, d, mask=k_mask)

    desc_dal.store([off_zafj, start_k, off_h, 0], dal_k_acc.reshape(1, BLOCK_K, 1, HEAD_DIM).to(dtype))
    desc_dy.store([off_zafj, start_k, off_h, 0], dy_k_acc.reshape(1, BLOCK_K, 1, HEAD_DIM).to(dtype))
    if isinstance(desc_dcl, tl.tensor_descriptor):
        desc_dcl.store([off_zhafj, start_k], dcl_k_acc.reshape(1, BLOCK_K))
    else:
        tl.store(desc_dcl.advance([off_zhafj, start_k]), dcl_k_acc.reshape(1, BLOCK_K), boundary_check=(1,))

@torch.library.custom_op("monarch_rt::z_bwd", mutates_args=("grad_aL", "grad_cL", "grad_q", "grad_y", "al_cl_y_d"))
def z_bwd(
    b: int, h: int, a: int, f: int,
    q_frame_start: int, kv_frame_start: int,
    curr_q_frames: int, curr_kv_frames: int,
    aL: torch.Tensor, cL: torch.Tensor,
    q: torch.Tensor, y: torch.Tensor,
    grad_aL: torch.Tensor, grad_cL: torch.Tensor,
    grad_q: torch.Tensor, grad_y: torch.Tensor,
    grad_z: torch.Tensor, z_lse: torch.Tensor,
    z_d: torch.Tensor, al_cl_y_d: torch.Tensor,
    sm_scale_sqrt: float,
    Q_FRAME_CHUNK: int, KV_FRAME_CHUNK: int,
    block_b1: int, block_b2: int, d: int,
    CAUSAL_BLOCK_SIZE: int
) -> None:
    def _z_bwd_grid(META):
        return (triton.cdiv(block_b1, META["BLOCK_K"]), b * h, curr_q_frames * curr_kv_frames * block_b2)
    z_bwd_descs = _init_z_bwd_descs(b, h, a, f, Q_FRAME_CHUNK, KV_FRAME_CHUNK, d, block_b1, block_b2, aL, grad_aL, y, grad_y, q, grad_q, grad_z, z_lse, z_d, cL, grad_cL)

    global _dq_backup
    if _start_z_bwd_evaluate(Q_FRAME_CHUNK, KV_FRAME_CHUNK, block_b1, block_b2, d, CAUSAL_BLOCK_SIZE, q.dtype):
        _dq_backup = grad_q.clone()
    _z_bwd[_z_bwd_grid](
        b, h, a, f,
        q_frame_start, kv_frame_start,
        curr_q_frames, curr_kv_frames,
        z_bwd_descs.aL, z_bwd_descs.cL,
        z_bwd_descs.q, z_bwd_descs.y,
        z_bwd_descs.grad_z, z_bwd_descs.lse, z_bwd_descs.d,
        z_bwd_descs.grad_aL, z_bwd_descs.grad_cL,
        z_bwd_descs.grad_q, z_bwd_descs.grad_y,
        al_cl_y_d,
        sm_scale_sqrt,
        Q_FRAME_CHUNK,
        KV_FRAME_CHUNK,
        block_b1,
        block_b2,
        d,
        CAUSAL_BLOCK_SIZE=CAUSAL_BLOCK_SIZE,
    )
    _dq_backup = None

@z_bwd.register_fake
def _(
    b: int, h: int, a: int, f: int,
    q_frame_start: int, kv_frame_start: int,
    curr_q_frames: int, curr_kv_frames: int,
    aL: torch.Tensor, cL: torch.Tensor,
    q: torch.Tensor, y: torch.Tensor,
    grad_aL: torch.Tensor, grad_cL: torch.Tensor,
    grad_q: torch.Tensor, grad_y: torch.Tensor,
    grad_z: torch.Tensor, z_lse: torch.Tensor,
    z_d: torch.Tensor, al_cl_y_d: torch.Tensor,
    sm_scale_sqrt: float,
    Q_FRAME_CHUNK: int, KV_FRAME_CHUNK: int,
    block_b1: int, block_b2: int, d: int,
    CAUSAL_BLOCK_SIZE: int
) -> None:
    pass
