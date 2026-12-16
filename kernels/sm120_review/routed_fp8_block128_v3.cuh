// SPDX-License-Identifier: Apache-2.0
// One quantization per live K128 group. Same routing, scales and PDL bits as V1.
#pragma once
#include "routed_fp8_block128_sm120.cuh"

namespace sglang::routed_fp8_block128_sm120 {

struct ArgsV3 {
  Args a;
  Byte* act_q;    // [8*M,512]
  float* s_act;   // [8*M,4]
  Byte* x_q_tmp;  // [M,2048], unused if a.q
  float* sx_tmp;  // [M,16], unused if a.q
};

// One warp, one complete 128-value group, a single scale writer.
__device__ __forceinline__ void store_q128(const BF* src, Byte* dst, float* scales,
                                            int group, int lane) {
  uint2 v = reinterpret_cast<const uint2*>(src)[lane];
  float scale;
  U word = quantize4(v.x, v.y, scale);
  reinterpret_cast<U*>(dst)[32*group + lane] = word;
  if (!lane) scales[group] = scale;
}

static __global__ void quant_x_128(Args a, Byte* dst, float* scales) {
  dependency(a.flags, 1);
  int lane = threadIdx.x & 31, token = blockIdx.x;
  if (!__any_sync(Full, lane < KTop && valid(a.ids[token*KTop + lane]))) return;
  int group = token*(H/128) + threadIdx.x/32;
  store_q128(a.x + 128*group, dst, scales, group, lane);
}

static __global__ void quant_act_128(Args a, Byte* dst, float* scales) {
  dependency(a.flags, 1);
  int r = blockIdx.x;
  if (!valid(a.ids[r])) return;
  int group = r*(I/128) + threadIdx.x/32;
  store_q128(a.act + 128*group, dst, scales, group, threadIdx.x & 31);
}

// Cooperative alternative. Eight warps each write 16 rounded products for
// every live token. After the barrier a warp owns one complete group per panel.
template<Mode M, int GU, int Policy>
__global__ void gate_up_act_quant(Args a, Byte* dst, float* scales) {
  __shared__ Low s;
  __shared__ __align__(8) BF rounded[8*Groups<M>::P][128];
  int lane = threadIdx.x & 31, warp = threadIdx.x/32;
  dependency(a.flags, 1);
  Groups<M> list;
  list.init(a, s, lane);
  int u = blockIdx.x/(I/128), b = blockIdx.x%(I/128);
  if (u >= list.n) return;
  Group z = list.get(a, s, u, lane);
  if (!valid(z.e)) return;
  tile<true,true,M,GU,Policy,true>(a, z, b*8 + warp, lane, nullptr, rounded);
  __syncthreads();
#pragma unroll
  for (int p = 0; p < Groups<M>::P; ++p) {
    int r = route(z.hit[p], p, warp);
    if (r >= 0) store_q128(rounded[8*p + warp], dst, scales, r*(I/128) + b, lane);
  }
}

// V2 orientation: A is the pair of activation panels, B is W2. A quad
// now owns both its source row and its scale, so no scale shuffle is needed.
template<Mode M, int DU, int Policy>
__device__ __forceinline__ void down8_v3(const Args& a, Group z, int lane,
                                         BF (*partial)[8]) {
  static_assert(DU == 4 || DU == 8);
  constexpr int P = Groups<M>::P;
  int g = lane >> 2, t = lane & 3;
  const Byte* w = a.w2 + (z.e*H + 8*blockIdx.x + g)*I + 16*t;
  float acc[4] = {};
#pragma unroll 1
  for (int k = 0; k < I; k += 64*DU) {
    uint4 raw[DU];
#pragma unroll
    for (int i = 0; i < DU; ++i) raw[i] = load16<Policy>(w + k + 64*i);
#pragma unroll
    for (int j = 0; j < DU/2; ++j) {
      int b = k/128 + j;
      float sw = a.s2.at(z.e, blockIdx.x >> 4, b);
      B128 A[2] = {};
#pragma unroll
      for (int p = 0; p < P; ++p)
        A[p] = from_q<false,true>(a, z.hit[p], p, b, g, t);
      float d[4] = {};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const U* lo = A[0].w + 4*h;
        const U* hi = A[1].w + 4*h;
        uint4 B = transpose4(raw[2*j+h], t);
        mma(d, lo[0], hi[0], lo[1], hi[1], B.x, B.y);
        mma(d, lo[2], hi[2], lo[3], hi[3], B.z, B.w);
      }
#pragma unroll
      for (int p = 0; p < P; ++p) {
        float scale = __fmul_rn(sw, A[p].s[0]);
#pragma unroll
        for (int i = 2*p; i < 2*p+2; ++i) acc[i] = __fmaf_rn(d[i], scale, acc[i]);
      }
    }
  }
#pragma unroll
  for (int p = 0; p < P; ++p) {
    int r = route(z.hit[p], p, g);
    if (r < 0) continue;
    float prob = a.prob[r];
#pragma unroll
    for (int j = 0; j < 2; ++j)
      partial[r][2*t+j] = __float2bfloat16_rn(__fmul_rn(acc[2*p+j], prob));
  }
}

template<Mode M, int Rows, int DU, int Policy>
__global__ void
#if __CUDA_ARCH__ == 900
// CUDA 13 otherwise uses 130 registers for Verify16 on Hopper, which
// prevents a 16-warp launch. SM120 needs no register constraint.
__launch_bounds__(512)
#endif
down_combine_v3(Args a) {
  static_assert(Rows == 8 || Rows == 16);
  constexpr int MaxM = M == Single ? 1 : M == Small ? 4 : M == Verify8 ? 8 : 16;
  __shared__ Low s;
  __shared__ BF partial[MaxM*KTop][Rows];
  int lane = threadIdx.x & 31;
  dependency(a.flags, 2);
  Groups<M> list;
  list.init(a, s, lane);
  for (int u = threadIdx.x/32; u < list.n; u += blockDim.x/32) {
    Group z = list.get(a, s, u, lane);
    if (!valid(z.e)) continue;
    if constexpr (Rows == 8) down8_v3<M,DU,Policy>(a, z, lane, partial);
    else tile<false,true,M,DU,Policy>(a, z, blockIdx.x, lane, partial);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < a.m*Rows; i += blockDim.x) {
    int token = i/Rows, y = i%Rows;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < KTop; ++j) {
      int r = token*KTop + j;
      if (valid(a.ids[r])) sum = __fadd_rn(sum, __bfloat162float(partial[r][y]));
    }
    a.out[token*H + Rows*blockIdx.x + y] = __float2bfloat16_rn(sum);
  }
}

template<Mode M, int Policy, int Rows, int DU, bool Coop, int GU = M == Single ? 4 : 2>
inline cudaError_t launch_mode_v3(ArgsV3 v, cudaStream_t stream, Tactic t, int stages = 15) {
  Args a = v.a;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.stream = stream;
  if (a.flags >= 0) { cfg.attrs = &attr; cfg.numAttrs = 1; }
  cudaError_t rc;
  if (!a.q) {
    cfg.gridDim = dim3(a.m);
    cfg.blockDim = dim3(32*(H/128));
    if ((stages & 1) && (rc = cudaLaunchKernelEx(&cfg, quant_x_128, a, v.x_q_tmp, v.sx_tmp)) != cudaSuccess)
      return rc;
    a.q = v.x_q_tmp;
    a.sx = {v.sx_tmp, 0, H/128, 1};
  }
  if constexpr (Coop) {
    cfg.gridDim = dim3(a.m*KTop*(I/128));
    cfg.blockDim = dim3(8*32);
    if ((stages & 2) && (rc = cudaLaunchKernelEx(&cfg, gate_up_act_quant<M,GU,Policy>, a, v.act_q, v.s_act)) != cudaSuccess)
      return rc;
  } else {
    int tasks = a.m*KTop*(I/16);
    int budget = tasks < t.gateWarpLimit ? tasks : t.gateWarpLimit;
    cfg.gridDim = dim3((budget+t.gateWarps-1)/t.gateWarps);
    cfg.blockDim = dim3(t.gateWarps*32);
    if ((stages & 2) && (rc = cudaLaunchKernelEx(&cfg, gate_up_act<M,true,GU,Policy>, a)) != cudaSuccess)
      return rc;
    cfg.gridDim = dim3(a.m*KTop);
    cfg.blockDim = dim3(32*(I/128));
    if ((stages & 4) && (rc = cudaLaunchKernelEx(&cfg, quant_act_128, a, v.act_q, v.s_act)) != cudaSuccess)
      return rc;
  }
  a.q = v.act_q;
  a.sx = {v.s_act, 0, I/128, 1};
  cfg.gridDim = dim3(H/Rows);
  cfg.blockDim = dim3(t.downWarps*32);
  if (!(stages & 8)) return cudaSuccess;
  return cudaLaunchKernelEx(&cfg, down_combine_v3<M,Rows,DU,Policy>, a);
}

template<int Policy = 1>
inline cudaError_t launch_v3(ArgsV3 v, cudaStream_t stream, Tactic t = {1,1128,16}) {
  const Args& a = v.a;
  if (a.m < 1 || a.m > 16 || a.flags < -1 || a.flags > 3 ||
      t.gateWarps < 1 || t.gateWarps > 4 || t.gateWarpLimit < 1 ||
      t.downWarps < 1 || t.downWarps > 16 || !v.act_q || !v.s_act || !a.act ||
      (a.q ? !a.sx.data : (!a.x || !v.x_q_tmp || !v.sx_tmp)))
    return cudaErrorInvalidValue;
  // 256 CTAs, four K64 stripes in flight. The 128-CTA and DU8
  // alternatives are instantiated only by the optional benchmark.
  if (a.m == 1) return launch_mode_v3<Single,Policy,8,4,false>(v, stream, t);
  if (a.m <= 4) return launch_mode_v3<Small,Policy,8,4,false>(v, stream, t);
  if (a.m <= 8) return launch_mode_v3<Verify8,Policy,8,4,false>(v, stream, t);
  return launch_mode_v3<Verify16,Policy,8,4,false>(v, stream, t);
}

} // namespace sglang::routed_fp8_block128_sm120
