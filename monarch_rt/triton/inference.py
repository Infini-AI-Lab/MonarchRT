"""Single-refinement Triton inference kernels for the shared CUDA/Triton schedule."""
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.44269504088896340736)   # log2(e)


# ---------------------------------------------------------------------------
# The al_cl_y forward pass -- row-wise (frame-width) attention.
#
# One program owns (b, h, k, f) and covers every query frame ``a`` and every
# j-tile, so K[f,k] / V[f,k] are read once per program and never re-read:
#   br = (Q[b,a,k,:,h,:] * s) @ (K[b,f,k,:,h,:] * s)^T * log2(e)     (J x J)
#   p  = exp2(br - rowmax);  al = p @ (K*s) * inv;  y = p @ V * inv
#   cl = <br, p> * inv - lse                    (inv = 1 / rowsum(p))
# ---------------------------------------------------------------------------

@triton.jit
def _al_cl_y_fwd(
    q_ptr, k_ptr, v_ptr, al_ptr, y_ptr, cl_ptr,
    sm_scale_sqrt,
    s_qb, s_qa, s_qi, s_qj, s_qh,
    s_kb, s_ks, s_kh,
    H: tl.constexpr, A: tl.constexpr, F: tl.constexpr,
    K1: tl.constexpr, J: tl.constexpr, D: tl.constexpr,
    FT: tl.constexpr, BLOCK_J: tl.constexpr, BLOCK_L: tl.constexpr,
    NJ: tl.constexpr, UNROLL_A: tl.constexpr, I64: tl.constexpr,
):
    pid0 = tl.program_id(0)          # k * H + h -- h fastest, so neighbouring
    h = pid0 % H                     # programs touch neighbouring K/V bytes
    kk = pid0 // H
    ft = tl.program_id(1)
    bb = tl.program_id(2)

    FKc: tl.constexpr = F * K1

    offs_d = tl.arange(0, D)
    offs_l = tl.arange(0, BLOCK_L)
    mask_l = offs_l < J

    for f in range(ft * FT, tl.minimum(F, ft * FT + FT)):
        kv_off = (bb * s_kb + (f * K1 + kk) * J * s_ks + h * s_kh
                  + offs_l[:, None] * s_ks + offs_d[None, :])
        k_l = tl.load(k_ptr + kv_off, mask=mask_l[:, None], other=0.0)
        scale = sm_scale_sqrt.to(k_l.dtype)
        # masked-out rows must be exactly zero: they still take part in the two
        # PV matmuls (and make br finite there, which the cl reduction needs).
        k_l = tl.where(mask_l[:, None], k_l * scale, 0.0)
        v_l = tl.where(mask_l[:, None],
                       tl.load(v_ptr + kv_off, mask=mask_l[:, None], other=0.0), 0.0)
        fk_row = f * K1 + kk

        for jt in tl.static_range(NJ):
            offs_m = jt * BLOCK_J + tl.arange(0, BLOCK_J)
            mask_m = offs_m < J
            for a in tl.range(0, A, loop_unroll_factor=UNROLL_A):
                q_off = (bb * s_qb + a * s_qa + kk * s_qi + offs_m[:, None] * s_qj
                         + h * s_qh + offs_d[None, :])
                q_a = tl.load(q_ptr + q_off, mask=mask_m[:, None], other=0.0) * scale

                br = tl.dot(q_a, tl.trans(k_l)) * LOG2E
                z = tl.where(mask_l[None, :], br, float("-inf"))
                m_j = tl.max(z, 1)
                p = tl.math.exp2(z - m_j[:, None])
                l_j = tl.sum(p, 1)
                inv = 1.0 / l_j
                cl = tl.sum(br * p, 1) * inv - (m_j + tl.math.log2(l_j))

                pb = p.to(k_l.dtype)
                al = tl.dot(pb, k_l) * inv[:, None]
                yv = tl.dot(pb, v_l) * inv[:, None]

                dst = (((bb * H + h) * A + a) * FKc + fk_row) * J + offs_m
                dstd = (dst.to(tl.int64) if I64 else dst)[:, None] * D
                tl.store(al_ptr + dstd + offs_d[None, :],
                         al.to(k_l.dtype), mask=mask_m[:, None])
                tl.store(y_ptr + dstd + offs_d[None, :],
                         yv.to(k_l.dtype), mask=mask_m[:, None])
                tl.store(cl_ptr + dst, cl, mask=mask_m)


# ---------------------------------------------------------------------------
# The z forward pass -- column-wise attention over the F*K1 (f,k) keys, one program per
# (b, h, a, j).  ``j`` is the fastest grid dimension so the J programs that
# interleave in the intermediate layout run concurrently.
# ---------------------------------------------------------------------------

@triton.jit
def _z_fwd(
    q_ptr, al_ptr, y_ptr, cl_ptr, z_ptr,
    q_scale,                         # sqrt(sm_scale) if al_cl_y forward pre-scaled K
    s_qb, s_qa, s_qi, s_qj, s_qh,    # into aL, else the full sm_scale
    H: tl.constexpr, A: tl.constexpr, F: tl.constexpr,
    K1: tl.constexpr, J: tl.constexpr, D: tl.constexpr,
    BLOCK_I: tl.constexpr, BLOCK_FK: tl.constexpr, I64: tl.constexpr,
):
    j = tl.program_id(0)
    pid1 = tl.program_id(1)          # (b*H + h)*A + a
    a = pid1 % A
    h = (pid1 // A) % H
    bb = pid1 // (A * H)
    it = tl.program_id(2)            # i-tile; only >1 when K1 > BLOCK_I

    FKc: tl.constexpr = F * K1
    base_row = (((bb * H + h) * A + a) * FKc) * J + j

    offs_i = it * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_d = tl.arange(0, D)
    offs_fk = tl.arange(0, BLOCK_FK)
    mask_i = offs_i < K1

    q_off = (bb * s_qb + a * s_qa + offs_i[:, None] * s_qi + j * s_qj
             + h * s_qh + offs_d[None, :])
    q_i = tl.load(q_ptr + q_off, mask=mask_i[:, None], other=0.0)
    q_i = q_i * q_scale.to(q_i.dtype)

    acc = tl.zeros([BLOCK_I, D], dtype=tl.float32)
    m_i = tl.full([BLOCK_I], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_I], dtype=tl.float32)

    for fk0 in tl.range(0, FKc, BLOCK_FK):
        fk = fk0 + offs_fk
        mask_fk = fk < FKc
        row = base_row + fk * J
        # row * D overflows int32 once the intermediate passes 2^31 elements
        # (it does for the widest bidirectional monarch settings)
        rowd = (row.to(tl.int64) if I64 else row)[:, None] * D
        al = tl.load(al_ptr + rowd + offs_d[None, :],
                     mask=mask_fk[:, None], other=0.0)
        yv = tl.load(y_ptr + rowd + offs_d[None, :],
                     mask=mask_fk[:, None], other=0.0)
        cl = tl.load(cl_ptr + row, mask=mask_fk, other=0.0)

        bl = tl.dot(q_i, tl.trans(al)) * LOG2E
        z = tl.where(mask_fk[None, :], bl - cl[None, :], float("-inf"))
        m_new = tl.maximum(m_i, tl.max(z, 1))
        p = tl.math.exp2(z - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(al.dtype), yv, acc)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(z_ptr + q_off, acc.to(al_ptr.dtype.element_ty), mask=mask_i[:, None])
