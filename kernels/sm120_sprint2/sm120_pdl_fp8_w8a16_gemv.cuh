// SPDX-License-Identifier: Apache-2.0
// SM120, CUDA 13. One CTA computes all M rows of 16 output columns.
// W is contiguous E4M3FN [N,K], scales are contiguous FP32 [N,K/128].
// X, residual and output are BF16. All strides count elements.
// Warp j owns KC128 consecutive scale groups starting at j * KC128.
// For every group, do eight BF16 MMAs into fresh FP32 registers and
// multiply each row's dot by its scale before the cross-warp reduction.
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

// X and W need 16-byte alignment. X stride must be a multiple of 16.
// W and S must already be available when a PDL producer is still running.
// Output must be disjoint from the inputs except for an identical addend view.
// flags & 1 enables PDL. Weight policy 0 = default, 1 = streaming, 2 =
// noncoherent with L1 no-allocate and an L2 256-byte prefetch hint.
extern "C" cudaError_t run_sm120_fp8_w8a16_gemv(
    const void* x, const void* w, const void* s, const void* addend, void* out,
    int64_t x_stride, int64_t addend_stride, int64_t out_stride,
    int M, int N, int K, int flags, int policy, cudaStream_t stream);

namespace sm120_fp8_w8a16 {

using bf16 = __nv_bfloat16;

struct Args {
  const bf16* x;
  const uint8_t* w;
  const float* s;
  const bf16* addend;
  bf16* out;
  int64_t x_stride, addend_stride, out_stride;
  int m, n;
  bool pdl;
};

struct Words {
  uint32_t v[4];
};

// Two coalesced 64-column stripes per group. Each lane reads 16 bytes
// from each stripe, so even a base aligned to only 16 bytes is legal.
template <int Policy>
__device__ __forceinline__ Words load16(const void* p) {
  Words a;
#define W8A16_LOAD16(qual)                                                \
  asm volatile("ld.global" qual ".v4.b32 {%0,%1,%2,%3}, [%4];"            \
               : "=r"(a.v[0]), "=r"(a.v[1]), "=r"(a.v[2]), "=r"(a.v[3]) \
               : "l"(p) : "memory")
  if constexpr (Policy == 0) {
    W8A16_LOAD16("");
  } else if constexpr (Policy == 1) {
    W8A16_LOAD16(".cs");
  } else {
    static_assert(Policy == 2);
    W8A16_LOAD16(".nc.L1::no_allocate.L2::256B");
  }
#undef W8A16_LOAD16
  return a;
}

// PTX 9.0 has E4M3x2 -> F16x2, but no E4M3x2 -> BF16x2. Every finite
// E4M3FN value (including subnormals) is exact in all three wider types.
// Preserve byte order: the first source of the final pack goes high.
__device__ __forceinline__ uint32_t unpack_pair(uint16_t bytes) {
  uint32_t result;
  asm("{\n\t"
      ".reg .b32 h2; .reg .b16 lo, hi; .reg .f32 a, b;\n\t"
      "cvt.rn.f16x2.e4m3x2 h2, %1;\n\t"
      "mov.b32 {lo, hi}, h2;\n\t"
      "cvt.f32.f16 a, lo;\n\t"
      "cvt.f32.f16 b, hi;\n\t"
      "cvt.rn.bf16x2.f32 %0, b, a;\n\t"
      "}" : "=r"(result) : "h"(bytes));
  return result;
}

struct WeightGroup {
  Words lo[2], hi[2];
  float s_lo, s_hi;
};

template <int Policy>
__device__ __forceinline__ WeightGroup load_group(
    const uint8_t* lo, const uint8_t* hi, const float* sl, const float* sh, int g) {
  WeightGroup w;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    w.lo[h] = load16<Policy>(lo + g * 128 + h * 64);
    w.hi[h] = load16<Policy>(hi + g * 128 + h * 64);
  }
  // Each quad reads the same scale. Keep scales cacheable across warps.
  w.s_lo = sl[g];
  w.s_hi = sh[g];
  return w;
}

// Each MMA takes four consecutive K elements per lane. The quad's K order
// is permuted identically in A and B, entirely inside this scale group.
template <int NB>
__device__ __forceinline__ void dot_group(
    float (&acc)[NB][4], const WeightGroup& w, const bf16* const (&x)[NB], int g) {
  float grp[NB][4] = {};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    Words xv[NB][2];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const bf16* p = x[b] + g * 128 + h * 64;
      xv[b][0] = load16<0>(p);
      xv[b][1] = load16<0>(p + 8);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t lo = w.lo[h].v[i], hi = w.hi[h].v[i];
      const uint32_t a0 = unpack_pair(lo), a1 = unpack_pair(hi);
      const uint32_t a2 = unpack_pair(lo >> 16), a3 = unpack_pair(hi >> 16);
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const uint32_t* v = xv[b][i / 2].v + (i % 2) * 2;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(grp[b][0]), "+f"(grp[b][1]), "+f"(grp[b][2]), "+f"(grp[b][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(v[0]), "r"(v[1]));
      }
    }
  }
#pragma unroll
  for (int b = 0; b < NB; ++b) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[b][i] = __fmaf_rn(grp[b][i], i < 2 ? w.s_lo : w.s_hi, acc[b][i]);
    }
  }
}

// XOR the two quad-position bits into the shared bank index. Both the
// fragment writes and the contiguous 32-output reads hit distinct banks.
__device__ __forceinline__ int slot(int index) {
  return index ^ ((index >> 2) & 24);
}

template <int KS, int KC128, int NB, int Policy>
__global__ void __maxnreg__(96) gemv(Args a) {
  constexpr int groups = KS * KC128;
  constexpr int K = 128 * groups;
  constexpr int outputs = NB * 8 * 16;
  __shared__ float partial[KS][outputs];

  const int tid = threadIdx.x, warp = tid >> 5;
  const int row = (tid & 31) >> 2, q = tid & 3;
  const int n0 = blockIdx.x * 16;
  // Redirect unused A and B rows to valid data. No warp diverges around MMA
  // and no invalid address is formed, even for the final one-column CTA.
  const int lo = n0 + row < a.n ? n0 + row : 0;
  const int hi = n0 + row + 8 < a.n ? n0 + row + 8 : 0;
  const uint8_t* wl = a.w + int64_t(lo) * K + q * 16;
  const uint8_t* wh = a.w + int64_t(hi) * K + q * 16;
  const float* sl = a.s + int64_t(lo) * groups;
  const float* sh = a.s + int64_t(hi) * groups;
  const int first = warp * KC128;
  WeightGroup w = load_group<Policy>(wl, wh, sl, sh, first);
  // Only W and S may be read ahead of the producer. X and addend depend on it.
  if (a.pdl) {
    if constexpr (Policy == 2) {
      // ptxas can sink noncoherent loads past the wait. Prefetch into L2
      // at 32-byte intervals (wl and wh already include q * 16).
      const int offset = first * 128 + q * 16;
      asm volatile("prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];"
                   :: "l"(wl + offset), "l"(wh + offset) : "memory");
    }
    asm volatile("griddepcontrol.launch_dependents;\n\tgriddepcontrol.wait;" ::: "memory");
  }
  const bf16* x[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const int m = row + 8 * b;
    x[b] = a.x + int64_t(m < a.m ? m : 0) * a.x_stride + q * 16;
  }
  float acc[NB][4] = {};
  // Keep just one group live. Unrolling the outer loop spills on large K.
#pragma unroll 1
  for (int c = 0; c < KC128; ++c) {
    const int g = first + c;
    dot_group(acc, w, x, g);
    if (c + 1 < KC128) w = load_group<Policy>(wl, wh, sl, sh, g + 1);
  }

  // D registers map to (N row, batch pair), then (N row + 8, same pair).
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const int base = (b * 8 + 2 * q) * 16 + row;
    partial[warp][slot(base)] = acc[b][0];
    partial[warp][slot(base + 16)] = acc[b][1];
    partial[warp][slot(base + 8)] = acc[b][2];
    partial[warp][slot(base + 24)] = acc[b][3];
  }
  __syncthreads();

  // K=256/512 may have fewer threads than outputs. Cover every row even
  // for NB=2, and apply the residual once after the fixed-order reduction.
  for (int t = tid; t < outputs; t += KS * 32) {
    const int m = t / 16, n = n0 + (t & 15);
    if (m < a.m && n < a.n) {
      const int idx = slot(t);
      float sum = partial[0][idx];
#pragma unroll
      for (int i = 1; i < KS; ++i) sum = __fadd_rn(sum, partial[i][idx]);
      if (a.addend) sum = __fadd_rn(sum, __bfloat162float(a.addend[m * a.addend_stride + n]));
      a.out[m * a.out_stride + n] = __float2bfloat16_rn(sum);
    }
  }
}

}  // namespace sm120_fp8_w8a16
