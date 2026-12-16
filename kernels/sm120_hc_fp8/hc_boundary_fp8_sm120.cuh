// SPDX-License-Identifier: Apache-2.0
// CUDA 13.0, sm_120. All tensors dense, row-major. Immutable weights must
// already be ready for PDL read-ahead. All writable ranges must be disjoint
// from each other and the inputs. Use distinct scratch for concurrent calls.
// BF16 x/x_out/normed[M,8192], norm_w[8192], inject[4,8192], y[M,2048],
// t[M,256] and the FP8 byte arrays require 32-byte alignment. BF16 mixed
// [M,2048] needs 8. FP32 gate_in/out[M,4], scales and scratch need 4.
// Combine off ignores y/gate_in/x_out. Inject off ignores inject/gate_out.
// Layout 2 or 4 takes null scratch. For 16 allocate scratch_bytes() bytes.
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

extern "C" cudaError_t run_hc_boundary_fp8_sm120(
    const void* x, const void* y, const void* gate_in, void* x_out,
    const void* norm_w, const void* down_q, const void* down_s,
    const void* up_q, const void* up_s, const void* inject, void* normed,
    void* t, void* gate_out, void* mixed, void* scratch, float eps,
    int M, int combine, int has_inject, int layout, cudaStream_t stream);
extern "C" size_t hc_boundary_fp8_scratch_bytes();

namespace hc_fp8_sm120 {
using bf16 = __nv_bfloat16;
using U = unsigned;
using Byte = unsigned char;
constexpr int H = 2048, W = 8192, R = 256, G = 128;
constexpr U FULL = 0xffffffffu;

// Layout 16 uses 16 K partitions per A tile. The optional 17th tile
// computes the four unquantized inject rows. No initialization by caller.
struct Scratch {
  float dots[17][16 * 256];
  U arrived[17];
};

struct Args {
  const bf16 *x, *y;
  const float* gate_in;
  bf16* x_out;
  const bf16* norm_w;
  const Byte* down_q;     // [256,8192]
  const float* down_s;    // [256,64]
  const Byte* up_q;       // [2048,4,256]
  const float* up_s;      // [2048,4,2]
  const bf16* inject;
  bf16 *normed, *t;
  float* gate_out;
  bf16* mixed;
  Scratch* scratch;
  float eps;
  int m;
};

__device__ __forceinline__ void trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void wait_primary() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

struct Vec { U v[8]; };

// 32-byte aligned accesses. Keep loads coherent across PDL waits.
__device__ __forceinline__ Vec read32(const void* p) {
  Vec r;
  asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                 "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
               : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void write32(void* p, Vec r) {
  asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :: "l"(p), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]),
                  "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7]) : "memory");
}
__device__ __forceinline__ float lo(U x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float hi(U x) { return __uint_as_float(x & 0xffff0000u); }
__device__ __forceinline__ U pack(float x, float y) {
  __nv_bfloat162_raw r = __floats2bfloat162_rn(x, y);
  return (U(r.y) << 16) | r.x;
}
__device__ __forceinline__ float sigmoid(float x) {
  return __frcp_rn(1.0f + expf(-x));
}
__device__ __forceinline__ float fast_sigmoid(float x) {
  float r;
  float d = 1.0f + __expf(-x);
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
  return r;
}
__device__ __forceinline__ float silu4(float x) {
  float z = x * 0.25f;
  return z * sigmoid(z);
}

// Same per-lane pair order, XOR tree, warp pairing and BF16 round points
// as boundary_norm_tile_kernel. x_out is untouched when combine is off.
template <bool Combine>
__global__ void __maxnreg__(96) boundary_norm_fp8(Args a) {
  __shared__ float square[4];
  trigger();
  int tid = threadIdx.x, ms = blockIdx.x;
  int at = ms * H + tid * 16;
  Vec w = read32(a.norm_w + (ms & 3) * H + tid * 16);
  wait_primary();
  if (a.scratch && ms == 0 && tid < 17) a.scratch->arrived[tid] = 0;
  Vec v = read32(a.x + at);
  if constexpr (Combine) {
    Vec y = read32(a.y + (ms >> 2) * H + tid * 16);
    float scale = 2.0f / (1.0f + expf(-0.25f * a.gate_in[ms]));
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v.v[i] = pack(__fmaf_rn(scale, lo(y.v[i]), lo(v.v[i])),
                    __fmaf_rn(scale, hi(y.v[i]), hi(v.v[i])));
    write32(a.x_out + at, v);
  }
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float x = lo(v.v[i]), y = hi(v.v[i]);
    sum = __fadd_rn(sum, __fadd_rn(__fmul_rn(x, x), __fmul_rn(y, y)));
  }
#pragma unroll
  for (int d = 16; d; d >>= 1)
    sum = __fadd_rn(sum, __shfl_xor_sync(FULL, sum, d));
  if (!(tid & 31)) square[tid >> 5] = sum;
  __syncthreads();
  float total = __fadd_rn(__fadd_rn(square[0], square[2]), __fadd_rn(square[1], square[3]));
  float f = rsqrtf(__fadd_rn(__fmul_rn(total, 1.f / H), a.eps));
#pragma unroll
  for (int i = 0; i < 8; ++i)
    v.v[i] = pack(__fmul_rn(__fmul_rn(lo(v.v[i]), f), __fadd_rn(1.f, lo(w.v[i]))),
                  __fmul_rn(__fmul_rn(hi(v.v[i]), f), __fadd_rn(1.f, hi(w.v[i]))));
  write32(a.normed + at, v);
}

// E4M3FN -> half -> float -> BF16 is exact even at 2^-9 and 448.
// cvt packs its first float into the HIGH half of the destination.
__device__ __forceinline__ U unpack(unsigned short bytes) {
  U x;
  asm("{ .reg .b32 h; .reg .b16 l,r; .reg .f32 f,g;\n"
      "cvt.rn.f16x2.e4m3x2 h, %1;\n"
      "mov.b32 {l,r}, h;\n"
      "cvt.f32.f16 f,l; cvt.f32.f16 g,r;\n"
      "cvt.rn.bf16x2.f32 %0,g,f; }" : "=r"(x) : "h"(bytes));
  return x;
}

struct Acc { float v[4]; };
__device__ __forceinline__ void mma(Acc& d, U a0, U a1, U a2, U a3, U b0, U b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d.v[0]), "+f"(d.v[1]), "+f"(d.v[2]), "+f"(d.v[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Warp covers a complete [16,128] A tile. Lane (r,q) loads rows r,r+8
// at K=32*q+[0,31]. Each MMA consumes 4 consecutive K per lane, the same
// permutation on A and B. All 8 MMAs stay inside one scale group.
struct Tile {
  Vec low, high;
  float s0, s1;
};
template <int K>
__device__ __forceinline__ Tile fetch(const Byte* w, const float* s, int n, int g, int q) {
  int k = g * G + q * 32;
  return {read32(w + n * K + k), read32(w + (n + 8) * K + k),
          s[n * (K/G) + g], s[(n + 8) * (K/G) + g]};
}

// B row is the batch index. Redirect inactive columns before forming
// addresses. Never mask lanes participating in an MMA or shuffle.
template <int NB, int K, bool Inject = false>
__device__ __forceinline__ void project(Acc (&d)[NB], const Tile& a,
    const bf16* x, int m, int g) {
  int r = (threadIdx.x & 31) >> 2, q = threadIdx.x & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int k = g * G + q * 32 + h * 16;
    Vec b[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      int row = r + 8 * j;
      b[j] = read32(x + (row < m ? row : 0) * K + k);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      U a0, a1, a2, a3;
      if constexpr (Inject) {
        const Vec& w = h == 0 ? a.low : a.high;
        a0 = w.v[2*i]; a2 = w.v[2*i+1]; a1 = a3 = 0;
      } else {
        U u = a.low.v[4*h+i], v = a.high.v[4*h+i];
        a0 = unpack(u); a1 = unpack(v); a2 = unpack(u >> 16); a3 = unpack(v >> 16);
      }
#pragma unroll
      for (int j = 0; j < NB; ++j)
        mma(d[j], a0, a1, a2, a3, b[j].v[2*i], b[j].v[2*i+1]);
    }
  }
  if constexpr (!Inject) {
#pragma unroll
    for (int j = 0; j < NB; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) d[j].v[i] *= i < 2 ? a.s0 : a.s1;
    }
  }
}

// Fixed binary tree. p is always at the beginning of one 16-way reduction.
template <int Stride>
__device__ __forceinline__ float tree16(const float* p) {
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = p[i * Stride];
#pragma unroll
  for (int n = 8; n; n >>= 1) {
#pragma unroll
    for (int i = 0; i < n; ++i) v[i] = __fadd_rn(v[2*i], v[2*i+1]);
  }
  return v[0];
}

// XOR bits of the batch index into the bank. For a fixed D register
// (r,2*q+parity), banks are r + 8*(q xor constant). Contiguous reads
// stay permutations of all 32 banks.
__device__ __forceinline__ int slot(int i) { return i ^ ((i >> 2) & 24); }

// 16 tiles x 16 K slices (+16 for inject). Four warps per CTA, one K128
// per warp. Last arrival merges *by slice index*, never by arrival order.
// A single acq_rel RMW per CTA publishes the partials and chains visibility
// through prior arrivals. No CTA spins or depends on concurrent scheduling.
template <int NB>
__global__ void __maxnreg__(96) boundary_down_fp8(Args a) {
  constexpr int Count = NB * 128;
  __shared__ float parts[4][Count];
  __shared__ U last;
  int tid = threadIdx.x, warp = tid >> 5, r = (tid & 31) >> 2, q = tid & 3;
  int tile = blockIdx.x;
  int slice = blockIdx.y;
  int g = 4 * slice + warp;
  bool inject = tile == 16;
  Tile w{};
  if (!inject) {
    w = fetch<W>(a.down_q, a.down_s, tile * 16 + r, g, q);
  } else if (r < 4) {
    // The same 64 bytes per lane hold both halves of a single BF16 row.
    const bf16* p = a.inject + r * W + g * G + q * 32;
    w.low = read32(p);
    w.high = read32(p + 16);
  }
  trigger();
  wait_primary();
  Acc acc[NB] = {};
  if (inject) project<NB, W, true>(acc, w, a.normed, a.m, g);
  else project<NB, W>(acc, w, a.normed, a.m, g);

#pragma unroll
  for (int j = 0; j < NB; ++j) {
    int i = j * 128 + q * 32 + r;
    parts[warp][slot(i)]      = acc[j].v[0];
    parts[warp][slot(i + 16)] = acc[j].v[1];
    parts[warp][slot(i + 8)]  = acc[j].v[2];
    parts[warp][slot(i + 24)] = acc[j].v[3];
  }
  __syncthreads();
  Scratch* s = a.scratch;
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    int i = j * 128 + tid, k = slot(i);
    float v = __fadd_rn(__fadd_rn(parts[0][k], parts[1][k]),
                        __fadd_rn(parts[2][k], parts[3][k]));
    s->dots[tile][slice * 256 + i] = v;
  }
  __syncthreads();
  if (tid == 0) {
    U old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(old) : "l"(s->arrived + tile) : "memory");
    last = old == 15;
  }
  __syncthreads();
  if (!last) return;
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    int i = j * 128 + tid, m = i >> 4, n = i & 15;
    if (m < a.m && (!inject || n < 4)) {
      float z = tree16<256>(&s->dots[tile][i]);
      if (inject) a.gate_out[m * 4 + n] = z;
      else a.t[m * R + tile * 16 + n] = __float2bfloat16_rn(silu4(z));
    }
  }
}

// Direct alternatives. 128 or 64 rank CTAs, no global scratch. Reverse
// the operands: A is normed, B has Rows live columns. The B load is indexed
// by r, but D (and therefore its two scales) is indexed by 2*q + {0,1}.
template <int NB, int Rows>
__global__ void __maxnreg__(96) boundary_down_direct_fp8(Args a) {
  static_assert(Rows == 2 || Rows == 4);
  constexpr int Count = NB * 8 * Rows;
  __shared__ float parts[16 * Count];
  int tid = threadIdx.x, warp = tid >> 5, r = (tid & 31) >> 2, q = tid & 3;
  bool inject = blockIdx.x >= R / Rows;
  int first = int(blockIdx.x) * Rows - (inject ? R : 0);
  int n = first + (r < Rows ? r : 0);
  int pair = first + (2 * q < Rows ? 2 * q : 0);
  int k0 = warp * 512 + q * 32;
  Vec w{};
  if (!inject && r < Rows) w = read32(a.down_q + n * W + k0);
  trigger();
  wait_primary();

  Acc sum{};
#pragma unroll 1
  for (int c = 0; c < 4; ++c) {
    int k = k0 + c * G;
    int g = warp * 4 + c;
    float s0 = 1.f, s1 = 1.f;
    if (!inject) {
      s0 = a.down_s[pair * 64 + g];
      s1 = a.down_s[(pair + 1) * 64 + g];
    }
    Acc d{};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int col = k + h * 16;
      Vec low = read32(a.normed + (r < a.m ? r : 0) * W + col);
      Vec high{};
      if constexpr (NB == 2)
        high = read32(a.normed + (r + 8 < a.m ? r + 8 : 0) * W + col);
      Vec b{};
      if (inject && r < Rows) b = read32(a.inject + n * W + col);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        U u = w.v[4*h+i];
        U b0 = inject ? b.v[2*i] : unpack(u);
        U b1 = inject ? b.v[2*i+1] : unpack(u >> 16);
        mma(d, low.v[2*i], high.v[2*i], low.v[2*i+1], high.v[2*i+1], b0, b1);
      }
    }
    if (!inject && r < Rows && c < 3)
      w = read32(a.down_q + n * W + k + G);
#pragma unroll
    for (int i = 0; i < 2 * NB; ++i)
      sum.v[i] = __fmaf_rn(d.v[i], (i & 1) ? s1 : s0, sum.v[i]);
  }
  if (2 * q < Rows) {
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      int i = warp * Count + (r + 8*j) * Rows + 2*q;
      parts[i] = sum.v[2*j];
      parts[i+1] = sum.v[2*j+1];
    }
  }
  __syncthreads();
  if (tid < a.m * Rows) {
    int row = tid / Rows, col = first + tid % Rows;
    float z = tree16<Count>(parts + tid);
    if (inject) a.gate_out[row * 4 + col] = z;
    else a.t[row * R + col] = __float2bfloat16_rn(silu4(z));
  }
}

// 512 CTAs. Both warps cover columns base..base+3 in packed [H,4,R].
// Each handles one K128 and then keeps one batch parity for the epilogue.
// The exchange uses lane as the innermost dimension (32 distinct banks).
template <int NB>
__global__ void __maxnreg__(96) up_mix_fp8(Args a) {
  __shared__ float exchange[2][NB][2][32];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int r = lane >> 2, q = lane & 3, base = blockIdx.x * 4;
  Tile w = fetch<R>(a.up_q, a.up_s, base * 4 + r, warp, q);
  trigger();
  wait_primary();
  Acc acc[NB] = {};
  project<NB, R>(acc, w, a.t, a.m, warp);
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    exchange[warp][j][0][lane] = acc[j].v[1 - warp];
    exchange[warp][j][1][lane] = acc[j].v[3 - warp];
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    int m = 8*j + 2*q + warp;
    int stream = r & 3;
    // Each group of four stream owners needs the same four columns.
    // D[0:2] is column r/4, D[2:4] is column r/4+2.
    const bf16* p = a.normed + (m < a.m ? m : 0) * W + stream * H + base;
    uint2 x = *reinterpret_cast<const uint2*>(p);
    float d0 = __fadd_rn(acc[j].v[warp], exchange[1 - warp][j][0][lane]);
    float d2 = __fadd_rn(acc[j].v[warp+2], exchange[1 - warp][j][1][lane]);
    float v0 = __fmul_rn(fast_sigmoid(d0), r < 4 ? lo(x.x) : hi(x.x));
    float v2 = __fmul_rn(fast_sigmoid(d2), r < 4 ? lo(x.y) : hi(x.y));
#pragma unroll
    for (int d = 4; d <= 8; d *= 2) {
      v0 = __fadd_rn(v0, __shfl_xor_sync(FULL, v0, d));
      v2 = __fadd_rn(v2, __shfl_xor_sync(FULL, v2, d));
    }
    float v1 = __shfl_xor_sync(FULL, v0, 16);
    float v3 = __shfl_xor_sync(FULL, v2, 16);
    if (r == 0 && m < a.m) {
      uint2 y = make_uint2(pack(0.25f*v0, 0.25f*v1), pack(0.25f*v2, 0.25f*v3));
      *reinterpret_cast<uint2*>(a.mixed + m * H + base) = y;
    }
  }
}
}  // namespace hc_fp8_sm120
