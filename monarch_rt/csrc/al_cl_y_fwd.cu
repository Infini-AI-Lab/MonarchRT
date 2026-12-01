// Hand-written al_cl_y forward kernel for monarch attention (row-wise / frame-width pass).
//
// One block owns (b, h, k, f) and sweeps the A query frames:
//
//   S  = Q[b,a,k,:,h,:] . K[b,f,k,:,h,:]^T          (J x J, head_dim 128)
//   z  = S * cscale + (l < J ? 0 : -BIG)            cscale = log2(e) * sm_scale
//   p  = exp2(z - rowmax);   inv = 1 / rowsum(p)
//   aL = (p . K) * inv        y = (p . V) * inv      (J x 128 each)
//   cl = <z, p> * inv - (rowmax + log2(rowsum))
//
// aL is NOT pre-scaled by sqrt(sm_scale) the way the reference kernel does it:
// the whole softmax scale is folded into `cscale`, so z forward must apply the
// full sm_scale (not its square root) to its queries.
//
// Why not Triton: Triton's codegen for this tile shape tops out near
// 215 TFLOP/s. The problem is 22680 independent 52x52 attentions, so nothing
// amortises -- every tile pays a full dot -> softmax -> dot dependency chain.
// Two things matter and neither is expressible in Triton:
//
//   * P stays in registers between the two matmuls. The m16n8k16 accumulator
//     layout of the QK^T dot is exactly the A-operand layout of the PV dot (two
//     adjacent n8 accumulator tiles supply the four A registers), so the softmax
//     output feeds the next mma with no shared-memory round trip and no
//     barrier. Triton routes it through shared memory.
//   * The two PV matmuls run one at a time. Both accumulators live
//     simultaneously in 128 registers/thread, which caps the SM at two blocks;
//     computing aL, staging it, then reusing the registers for y keeps the
//     kernel small enough to keep more blocks resident.
//
// Layout: the j/l tile width TILE is a template parameter (the next multiple of
// 16 at or above the monarch block width J, so a 13-wide block does not pay for
// a 64-wide tile), and each of its TILE/16 warps owns 16 j rows for the whole
// tile, so a warp's P slice never leaves its registers. K/V/Q live in shared memory with a
// padded row stride so ldmatrix (and ldmatrix.trans, which produces K/V as the
// (d,l)-major B operand of the PV matmuls) is conflict free. Output goes through
// the (dead) Q staging buffer so global stores are coalesced 256 B rows.
//
// All addressing is precomputed once per block: shared-memory operand addresses
// are 32-bit values plus compile-time immediates, and global offsets are 32-bit
// element indices. A first version that let the compiler recompute them spent
// 520 of its 1344 SASS instructions on address arithmetic against 128 HMMAs.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {

constexpr int DH = 128;              // head dim
constexpr int SROW = DH + 8;         // padded shared-memory row stride, in halves
constexpr int SROWB = SROW * 2;      // ... in bytes
// MTILE = number of 16-row m-tiles each warp owns.  Raising it halves the
// shared-memory traffic (each warp ldmatrix-es the whole K/V tile for its own
// rows, so half as many warps means half the smem reads) at the cost of twice
// the live accumulators.  Measured on B200: MTILE=1 0.297 ms, MTILE=2 0.301 ms
// -- this kernel is not smem-bandwidth bound, so the extra registers lose.
#ifndef MTILE
#define MTILE 1
#endif
constexpr float NEG_BIG = -1e30f;    // finite, so (-BIG)*0 == 0 rather than NaN

// The j/l tile is a template parameter: the monarch block width varies a lot
// across configurations (13 for framewise+h2w4, 40/52/72 for the others) and a
// fixed 64-wide tile wastes the MMA on the narrow ones -- at J=13 it is 24x more
// arithmetic than the problem needs.  TILE is the next multiple of 16 at or
// above J, clamped to the instantiated set.
constexpr int TILE_MIN = 16;
constexpr int TILE_MAX = 80;

#ifndef MINBLK
#define MINBLK 3
#endif

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldm_x4(uint32_t (&d)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

__device__ __forceinline__ void ldm_x4_trans(uint32_t (&d)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

// D = A*B + C with A: 16x16 bf16, B: 16x8 bf16 (k-major), C/D: 16x8 fp32
__device__ __forceinline__ void mma16816(float (&acc)[4], const uint32_t (&a)[4],
                                         const uint32_t b0, const uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fexp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float flog2(float x) {
    float r;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void sts_b32(uint32_t addr, uint32_t val) {
    asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(addr), "r"(val));
}

__device__ __forceinline__ uint4 lds_v4(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}

// stmatrix (sm_90+): stores four 8x8 b16 tiles straight out of the mma
// accumulator distribution, replacing 32 scalar st.shared per output tile.
__device__ __forceinline__ void stm_x4(uint32_t addr, uint32_t r0, uint32_t r1,
                                       uint32_t r2, uint32_t r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::
                 "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3));
#else
    (void)addr; (void)r0; (void)r1; (void)r2; (void)r3;
#endif
}

__device__ __forceinline__ void sts_v4(uint32_t addr, uint4 v) {
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" ::"r"(addr),
                 "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

template <int BM, int BN>
__global__ __launch_bounds__(BM / (16 * MTILE) * 32, MINBLK) void monarch_al_cl_y_fwd_kernel(
    const __nv_bfloat16 *__restrict__ q,   // (B, A, K1, J, H, DH)
    const __nv_bfloat16 *__restrict__ kg,  // (B, F*K1*J, H, DH)
    const __nv_bfloat16 *__restrict__ vg,
    __nv_bfloat16 *__restrict__ al,        // (B*H*A*F*K1*J, DH)
    __nv_bfloat16 *__restrict__ yo,
    float *__restrict__ cl,                // (B*H*A*F*K1*J,)
    const float cscale,
    const int H, const int A, const int F, const int K1, const int J) {
    constexpr int NWARP = BM / (16 * MTILE);
    constexpr int FILL_ROWS = NWARP * 32 / 16;   // rows per 16 B/thread pass
    constexpr int NNT = BN / 8;                  // n8 accumulator tiles of the QK dot
    constexpr int NKS = BN / 16;                 // k16 steps of the PV dots
    extern __shared__ __align__(16) char smem_raw[];
    __nv_bfloat16 *Ks = reinterpret_cast<__nv_bfloat16 *>(smem_raw);
    __nv_bfloat16 *Vs = Ks + BN * SROW;
    __nv_bfloat16 *Qs = Vs + BN * SROW;    // reused as the per-warp output stage

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int h = blockIdx.x % H;
    const int kk = blockIdx.x / H;
    const int f = blockIdx.y;
    const int bb = blockIdx.z;
    const unsigned hd = (unsigned)H * DH;

    // ---- one-time addressing -------------------------------------------
    const int lrow = tid >> 4;                        // fill row within a pass
    const unsigned lcol = (unsigned)(tid & 15) * 8;   // fill column
    const unsigned ks_fill = smem_u32(Ks) + (unsigned)lrow * SROWB + lcol * 2;
    const unsigned vs_fill = smem_u32(Vs) + (unsigned)lrow * SROWB + lcol * 2;
    const unsigned qs_fill = smem_u32(Qs) + (unsigned)lrow * SROWB + lcol * 2;
    const unsigned kv_g = ((unsigned)bb * F * K1 + (unsigned)(f * K1 + kk)) * J * hd
                          + (unsigned)h * DH + lcol;
    const unsigned q_g0 = ((unsigned)bb * A * K1 + (unsigned)kk) * J * hd
                          + (unsigned)h * DH + lcol;
    const unsigned q_stride_a = (unsigned)K1 * J * hd;

    // ldmatrix operand bases (row = lane%16, half-column = lane/16)
    const int warp_row = warp * 16 * MTILE;
    const unsigned ld_row = (unsigned)(lane & 15) * SROWB + (unsigned)(lane >> 4) * 16;
    const unsigned qa_base = smem_u32(Qs) + (unsigned)warp_row * SROWB + ld_row;
    const unsigned kb_base = smem_u32(Ks) + ld_row;
    const unsigned vb_base = smem_u32(Vs) + ld_row;

    // output staging in this warp's rows of Qs
    const unsigned owarp = smem_u32(Qs) + (unsigned)warp_row * SROWB;
    const unsigned ost_base = owarp + (unsigned)(lane >> 2) * SROWB + (unsigned)(lane & 3) * 4;
    const unsigned stm_base = owarp + (unsigned)(lane & 15) * SROWB + (unsigned)(lane >> 4) * 16;
    // read-back: 8 lanes per 64-halfword row segment -> 4 rows per store
    const unsigned ohrow = (unsigned)(lane >> 3);
    const unsigned ohcol = (unsigned)(lane & 7) * 8;
    const unsigned old_base = owarp + ohrow * SROWB + ohcol * 2;

    // softmax mask: element (nt,e) of this lane covers
    //   l = 16*(nt/2) + 8*(nt%2) + 2*(lane&3) + e
    float bias[NNT][2];
#pragma unroll
    for (int nt = 0; nt < NNT; ++nt) {
        const int l0 = (nt >> 1) * 16 + (nt & 1) * 8 + 2 * (lane & 3);
#pragma unroll
        for (int e = 0; e < 2; ++e) bias[nt][e] = (l0 + e < J) ? 0.0f : NEG_BIG;
    }
    const int mrow = warp_row + (lane >> 2);   // row of this lane's first m-tile

    // ---- K / V tile -> shared memory (52 real rows, rest zero) ----------
    {
        const uint4 zero = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int r0 = 0; r0 < BN; r0 += FILL_ROWS) {
            const int r = r0 + lrow;
            uint4 dk = zero, dv = zero;
            if (r < J) {
                dk = *reinterpret_cast<const uint4 *>(kg + kv_g + (unsigned)r * hd);
                dv = *reinterpret_cast<const uint4 *>(vg + kv_g + (unsigned)r * hd);
            }
            sts_v4(ks_fill + (unsigned)(r0 * SROWB), dk);
            sts_v4(vs_fill + (unsigned)(r0 * SROWB), dv);
        }
    }
    __syncthreads();

    for (int a = 0; a < A; ++a) {
        // ---- Q tile -> shared memory ------------------------------------
        {
            const uint4 zero = make_uint4(0, 0, 0, 0);
            const unsigned qg = q_g0 + (unsigned)a * q_stride_a;
#pragma unroll
            for (int r0 = 0; r0 < BM; r0 += FILL_ROWS) {
                const int r = r0 + lrow;
                uint4 dq = zero;
                if (r < J) dq = *reinterpret_cast<const uint4 *>(q + qg + (unsigned)r * hd);
                sts_v4(qs_fill + (unsigned)(r0 * SROWB), dq);
            }
        }
        __syncthreads();

        // ---- S = Q K^T : MTILE x 16(j) x 64(l) per warp -------------------
        // The K fragment is loaded once and fed to every m-tile, which is the
        // whole point of giving a warp more than one m-tile.
        float s[MTILE][NNT][4];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int nt = 0; nt < NNT; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) s[mt][nt][e] = 0.0f;

#pragma unroll
        for (int ks = 0; ks < DH / 16; ++ks) {
            uint32_t af[MTILE][4];
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt)
                ldm_x4(af[mt], qa_base + (unsigned)(mt * 16 * SROWB + ks * 32));
#pragma unroll
            for (int ng = 0; ng < BN / 16; ++ng) {
                uint32_t bf[4];
                ldm_x4(bf, kb_base + (unsigned)(ng * 16 * SROWB + ks * 32));
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    mma16816(s[mt][2 * ng + 0], af[mt], bf[0], bf[2]);
                    mma16816(s[mt][2 * ng + 1], af[mt], bf[1], bf[3]);
                }
            }
        }
        // Qs is dead now; each warp only ever touches its own rows of it, so it
        // doubles as the output stage without a barrier.

        // ---- softmax over l (a row is shared by the 4 lanes with equal lane>>2)
        float inv[MTILE][2], rmx[MTILE][2];
        uint32_t pf[MTILE][NKS][4];   // A operands of the PV matmuls
        const unsigned dst = (((unsigned)(bb * H + h) * A + a) * (unsigned)(F * K1)
                              + (unsigned)(f * K1 + kk)) * J;
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            float rmax0 = NEG_BIG, rmax1 = NEG_BIG;
#pragma unroll
            for (int nt = 0; nt < NNT; ++nt) {
                s[mt][nt][0] = fmaf(s[mt][nt][0], cscale, bias[nt][0]);
                s[mt][nt][1] = fmaf(s[mt][nt][1], cscale, bias[nt][1]);
                s[mt][nt][2] = fmaf(s[mt][nt][2], cscale, bias[nt][0]);
                s[mt][nt][3] = fmaf(s[mt][nt][3], cscale, bias[nt][1]);
                rmax0 = fmaxf(rmax0, fmaxf(s[mt][nt][0], s[mt][nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[mt][nt][2], s[mt][nt][3]));
            }
#pragma unroll
            for (int d = 1; d < 4; d <<= 1) {
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, d));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, d));
            }
            float sum0 = 0.f, sum1 = 0.f, num0 = 0.f, num1 = 0.f;
#pragma unroll
            for (int nt = 0; nt < NNT; ++nt) {
                // masked lanes hold -1e30: p underflows to 0 and z*p == 0 exactly
                const float p0 = fexp2(s[mt][nt][0] - rmax0);
                const float p1 = fexp2(s[mt][nt][1] - rmax0);
                const float p2 = fexp2(s[mt][nt][2] - rmax1);
                const float p3 = fexp2(s[mt][nt][3] - rmax1);
                sum0 += p0 + p1;
                sum1 += p2 + p3;
                num0 = fmaf(s[mt][nt][0], p0, fmaf(s[mt][nt][1], p1, num0));
                num1 = fmaf(s[mt][nt][2], p2, fmaf(s[mt][nt][3], p3, num1));
                const int ksx = nt >> 1, half = (nt & 1) * 2;
                pf[mt][ksx][half + 0] = pack_bf16x2(p0, p1);
                pf[mt][ksx][half + 1] = pack_bf16x2(p2, p3);
            }
#pragma unroll
            for (int d = 1; d < 4; d <<= 1) {
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, d);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, d);
                num0 += __shfl_xor_sync(0xffffffffu, num0, d);
                num1 += __shfl_xor_sync(0xffffffffu, num1, d);
            }
            inv[mt][0] = 1.0f / sum0;
            inv[mt][1] = 1.0f / sum1;
            rmx[mt][0] = rmax0;
            rmx[mt][1] = rmax1;
            if ((lane & 3) == 0) {
                const int r0 = mrow + mt * 16, r1 = r0 + 8;
                if (r0 < J) cl[dst + r0] = num0 * inv[mt][0] - (rmax0 + flog2(sum0));
                if (r1 < J) cl[dst + r1] = num1 * inv[mt][1] - (rmax1 + flog2(sum1));
            }
        }

        // ---- PV matmuls: {K,V} x {low half of d, high half} --------------
        // Four passes of 64 output columns rather than two of 128 keeps the
        // accumulator at 32 registers per m-tile.
#pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            const int which = pass >> 1;
            const int dhalf = pass & 1;
            const unsigned bbase = which ? vb_base : kb_base;
            const unsigned dhoff = (unsigned)(dhalf * (DH / 2)) * 2;
            float o[MTILE][8][4];
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) o[mt][nt][e] = 0.0f;

#pragma unroll
            for (int ks = 0; ks < BN / 16; ++ks) {
#pragma unroll
                for (int dg = 0; dg < DH / 32; ++dg) {
                    uint32_t bf[4];
                    ldm_x4_trans(bf, bbase + (unsigned)(ks * 16 * SROWB + dg * 32) + dhoff);
#pragma unroll
                    for (int mt = 0; mt < MTILE; ++mt) {
                        mma16816(o[mt][2 * dg + 0], pf[mt][ks], bf[0], bf[1]);
                        mma16816(o[mt][2 * dg + 1], pf[mt][ks], bf[2], bf[3]);
                    }
                }
            }

            // registers -> shared -> coalesced global rows.  The accumulator
            // distribution is exactly stmatrix's, so 4 stmatrix.x4 per m-tile
            // replace the 16 scalar shared stores this used to need.
            __nv_bfloat16 *gout = (which ? yo : al) + (size_t)dst * DH
                                  + (unsigned)(dhalf * (DH / 2));
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const unsigned mtoff = (unsigned)(mt * 16 * SROWB);
                const float i0 = inv[mt][0], i1 = inv[mt][1];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    stm_x4(stm_base + mtoff + dhoff + (unsigned)(g * 32),
                           pack_bf16x2(o[mt][2 * g + 0][0] * i0, o[mt][2 * g + 0][1] * i0),
                           pack_bf16x2(o[mt][2 * g + 0][2] * i1, o[mt][2 * g + 0][3] * i1),
                           pack_bf16x2(o[mt][2 * g + 1][0] * i0, o[mt][2 * g + 1][1] * i0),
                           pack_bf16x2(o[mt][2 * g + 1][2] * i1, o[mt][2 * g + 1][3] * i1));
                }
#else
#pragma unroll
                for (int nt = 0; nt < DH / 16; ++nt) {
                    sts_b32(ost_base + mtoff + dhoff + (unsigned)(nt * 16),
                            pack_bf16x2(o[mt][nt][0] * i0, o[mt][nt][1] * i0));
                    sts_b32(ost_base + mtoff + dhoff + (unsigned)(nt * 16 + 8 * SROWB),
                            pack_bf16x2(o[mt][nt][2] * i1, o[mt][nt][3] * i1));
                }
#endif
            }
            __syncwarp();
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const unsigned mtoff = (unsigned)(mt * 16 * SROWB);
                const int grow = warp_row + mt * 16;
#pragma unroll
                for (int r = 0; r < 16; r += 4) {
                    const unsigned rr = (unsigned)r + ohrow;
                    if (grow + (int)rr < J) {
                        *reinterpret_cast<uint4 *>(gout + (unsigned)(grow + rr) * DH + ohcol) =
                            lds_v4(old_base + mtoff + dhoff + (unsigned)(r * SROWB));
                    }
                }
            }
            __syncwarp();
        }
        __syncthreads();   // Qs is refilled with the next a's Q tile
    }
}

}  // namespace

// One instantiation per supported tile width.  Anything outside the set (a very
// narrow or very wide monarch block) is handled by the Triton al_cl_y forward kernel,
// whose block sizes are chosen per launch.
template <int T>
static void launch_al_cl_y_fwd_tile(const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                        const __nv_bfloat16 *v, __nv_bfloat16 *al, __nv_bfloat16 *y,
                        float *cl, float cscale, int H, int A, int F, int K1, int J,
                        int B) {
    constexpr int NTHREAD = T / (16 * MTILE) * 32;
    const size_t smem = (size_t)(3 * T) * SROW * sizeof(__nv_bfloat16);
    static bool attr_set = false;
    if (!attr_set) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(monarch_al_cl_y_fwd_kernel<T, T>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            (int)smem));
        attr_set = true;
    }
    dim3 grid((unsigned)(K1 * H), (unsigned)F, (unsigned)B);
    monarch_al_cl_y_fwd_kernel<T, T><<<grid, NTHREAD, smem, at::cuda::getCurrentCUDAStream()>>>(
        q, k, v, al, y, cl, cscale, H, A, F, K1, J);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Tile width this kernel would use for a monarch block width J, or 0 if J is
// outside the instantiated range (caller then falls back to Triton).
int64_t monarch_al_cl_y_fwd_tile(int64_t J) {
    if (J <= 0) return 0;
    int64_t t = (J + 15) / 16 * 16;
    if (t < TILE_MIN) t = TILE_MIN;
    return t <= TILE_MAX ? t : 0;
}

void monarch_al_cl_y_fwd_cuda(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                         at::Tensor &al, at::Tensor &y, at::Tensor &cl,
                         double cscale, int64_t H, int64_t A, int64_t F,
                         int64_t K1, int64_t J) {
    TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be bfloat16");
    TORCH_CHECK(q.size(-1) == DH, "head_dim must be 128");
    const int64_t tile = monarch_al_cl_y_fwd_tile(J);
    TORCH_CHECK(tile != 0, "monarch block width ", J, " has no al_cl_y forward tile");
    const int B = (int)q.size(0);
    const auto *qp = reinterpret_cast<const __nv_bfloat16 *>(q.data_ptr());
    const auto *kp = reinterpret_cast<const __nv_bfloat16 *>(k.data_ptr());
    const auto *vp = reinterpret_cast<const __nv_bfloat16 *>(v.data_ptr());
    auto *ap = reinterpret_cast<__nv_bfloat16 *>(al.data_ptr());
    auto *yp = reinterpret_cast<__nv_bfloat16 *>(y.data_ptr());
    float *cp = cl.data_ptr<float>();
    const float cs = (float)cscale;
    const int h = (int)H, a = (int)A, f = (int)F, k1 = (int)K1, j = (int)J;

    switch (tile) {
        case 16: launch_al_cl_y_fwd_tile<16>(qp, kp, vp, ap, yp, cp, cs, h, a, f, k1, j, B); break;
        case 32: launch_al_cl_y_fwd_tile<32>(qp, kp, vp, ap, yp, cp, cs, h, a, f, k1, j, B); break;
        case 48: launch_al_cl_y_fwd_tile<48>(qp, kp, vp, ap, yp, cp, cs, h, a, f, k1, j, B); break;
        case 64: launch_al_cl_y_fwd_tile<64>(qp, kp, vp, ap, yp, cp, cs, h, a, f, k1, j, B); break;
        case 80: launch_al_cl_y_fwd_tile<80>(qp, kp, vp, ap, yp, cp, cs, h, a, f, k1, j, B); break;
        default: TORCH_CHECK(false, "unsupported al_cl_y forward tile ", tile);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("al_cl_y_fwd", &monarch_al_cl_y_fwd_cuda, "monarch al_cl_y forward (row-wise attention)");
    m.def("al_cl_y_fwd_tile_for", &monarch_al_cl_y_fwd_tile, "al_cl_y forward tile width for a block width, 0 if unsupported");
}
