// SPDX-License-Identifier: Apache-2.0
// Design prototype derived from SGLang's routed_bf16_sm120.cuh (PR 58344).
// Standalone CUDA launch interface. Validate shapes/strides in the caller.
// E=256, H=2048, I=512, top-k=8, local & distinct per-token expert IDs.
// All matrices are row-major except scales, whose strides are in float elements.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sglang::routed_fp8_block128_sm120 {
using U = unsigned;
using Mask = unsigned long long;
using Byte = unsigned char;
using BF = __nv_bfloat16;
constexpr int H = 2048, I = 512, E = 256, KTop = 8;
constexpr U Full = 0xffffffffu;
#define RDEV __device__ __forceinline__

struct Scale {
  const float* data;
  int64_t se, sr, sk;
  RDEV float at(int e, int r, int b) const {
    return data[e*se + r*sr + b*sk];
  }
};

struct Args {
  const BF* x;             // [M,H] (may be null if q supplied)
  const Byte* q;           // optional [>=M,H]
  Scale sx;                // [>=M,16], se=0, iff q supplied
  const Byte *w13, *w2;    // [E,2I,H] and [E,H,I], raw E4M3FN
  Scale s13, s2;           // [E,8,16] and [E,16,4]
  const int* ids;          // [M,8], physical IDs
  const float* prob;       // [M,8], FP32
  BF *act, *out;           // [8M,I] scratch, [M,H] output (may alias x)
  int m, flags;            // -1 ordinary launch; else PDL early trigger bits 1,2
};

RDEV void dependency(int flags, int bit) {
  if (flags >= 0) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (flags & bit) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}
template<int Policy>
RDEV uint4 load16(const void* ptr) {
  static_assert(0 <= Policy && Policy <= 2);
  uint4 v;
#define RLOAD(mod) asm volatile("ld.global" mod ".v4.u32 {%0,%1,%2,%3}, [%4];" \
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory")
  if constexpr (Policy == 1) { RLOAD(".cs"); }
  else if constexpr (Policy == 2) { RLOAD(".nc.L1::no_allocate"); }
  else { RLOAD(""); }
#undef RLOAD
  return v;
}

// Four lanes fetch 16 bytes each. Output word s is input lane s's word t.
// Both shuffle stages must be executed by ALL lanes, even for empty columns.
RDEV uint4 transpose4(uint4 v, int t) {
  bool lo = t & 1, hi = t & 2;
  U p0 = __shfl_xor_sync(Full, lo ? v.x : v.y, 1);
  U p1 = __shfl_xor_sync(Full, lo ? v.z : v.w, 1);
  U a = lo ? p0 : v.x, b = lo ? v.y : p0;
  U c = lo ? p1 : v.z, d = lo ? v.w : p1;
  U q0 = __shfl_xor_sync(Full, hi ? a : c, 2);
  U q1 = __shfl_xor_sync(Full, hi ? b : d, 2);
  return make_uint4(hi ? q0 : a, hi ? q1 : b, hi ? c : q0, hi ? d : q1);
}
RDEV void mma(float* d, U a0,U a1,U a2,U a3,U b0,U b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
RDEV U pack4(float a, float b, float c, float d) {
  U v;
  asm("{ .reg .b16 lo, hi;\n"
      "  cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
      "  cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "  mov.b32 %0, {lo, hi}; }"
      : "=r"(v) : "f"(a), "f"(b), "f"(c), "f"(d));
  return v;
}
RDEV float silu(float v) {
  // Matches device::activation::silu<true> in the pinned SGLang header.
  float z;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(z) : "f"(v * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(z) : "f"(1.f + z));
  return v*z;
}
RDEV bool valid(int e) { return U(e) < E; }
RDEV int route(Mask hit, int p, int col) {
  int f = __ffs(int((hit >> (8*col)) & 255));
  return f ? 64*p + 8*col + f-1 : -1;
}

struct B128 {
  U w[8];     // two registers per MMA
  float s[2]; // scales for this lane's two *output* columns
};
// V3 down uses route-major rows. With the 8-row orientation, the
// consuming quad also owns the activation row and needs no scale exchange.
template<bool Up = true, bool RowScale = false>
RDEV B128 from_q(const Args& a, Mask hit, int p, int b, int g, int t) {
  B128 B{};
  constexpr int K = Up ? H : I;
  int r = route(hit,p,g);
  bool on = r >= 0;
  int token = Up ? 8*p + g : r;
#pragma unroll
  for (int h=0; h<2; ++h) {
    uint4 raw = on ? load16<0>(a.q + token*K + 128*b + 64*h + 16*t)
                   : make_uint4(0,0,0,0);
    uint4 v = transpose4(raw,t);
    B.w[4*h]=v.x; B.w[4*h+1]=v.y; B.w[4*h+2]=v.z; B.w[4*h+3]=v.w;
  }
  float s = on ? a.sx.at(0,token,b) : 0.f;
  if constexpr (RowScale) {
    B.s[0] = s;
  } else {
    B.s[0] = __shfl_sync(Full,s,4*(2*t));
    B.s[1] = __shfl_sync(Full,s,4*(2*t+1));
  }
  return B;
}

// Shared by inline and standalone quantization. All lanes own four BF16s
// from the same 128-element group, in increasing K order.
RDEV U quantize4(U v0, U v1, float& s) {
  float f0 = __uint_as_float(v0 << 16), f1 = __uint_as_float(v0 & 0xffff0000u);
  float f2 = __uint_as_float(v1 << 16), f3 = __uint_as_float(v1 & 0xffff0000u);
  float local = fmaxf(fmaxf(fabsf(f0),fabsf(f1)),fmaxf(fabsf(f2),fabsf(f3)));
  float mx = fmaxf(1.e-10f,__uint_as_float(__reduce_max_sync(Full,__float_as_uint(local))));
  s = mx * (1.f/448.f);
  float k = __fdividef(448.f,mx);
  return pack4(f0*k,f1*k,f2*k,f3*k);
}

// One whole warp processes each *live* BF16 row. Each lane owns 4 consecutive K.
// Reading a different live route for each g would invalidate the warp reduction.
template<bool Up, bool Direct>
RDEV B128 from_bf(const Args& a, Mask hit, int p, int b, int lane) {
  constexpr int K = Up ? H : I;
  int g = lane/4, t = lane%4;
  B128 B{};
  while (hit) { // warp uniform
    int r = 64*p + __ffsll(hit)-1;
    int col = (r/8)%8;
    const BF* x = (Up ? a.x : a.act) + (Up ? r/8 : r)*K + 128*b + 4*lane;
    U v0,v1;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v0), "=r"(v1) : "l"(x) : "memory");
    float s;
    U w = quantize4(v0,v1,s);
#pragma unroll
    for (int j=0; j<8; ++j) {
      U word = __shfl_sync(Full,w,4*j+t);
      if (g==col) B.w[j] = word;
    }
    if (col==2*t) B.s[0]=s;
    if (col==2*t+1) B.s[1]=s;
    if constexpr (Direct) break;
    hit &= hit-1;
  }
  return B;
}

struct Low {
  int e[32], n;
  U mask[32];
};
struct Group {
  int e;
  Mask hit[2];
};
enum Mode { Single, Small, Verify8, Verify16 };

// One CTA-shared table for M=2..4. Verify retains IDs and bitmap per warp.
// All block-wide barriers precede any divergent exit or follow the entire work loop.
template<Mode ModeM>
struct Groups {
  static constexpr int P = ModeM==Verify16 ? 2 : 1;
  int id[2*P], n;
  U words[8];
  RDEV void init(const Args& a, Low& s, int lane) {
    if constexpr (ModeM==Single) {
      n=8;
    } else if constexpr (ModeM==Small) {
      if (threadIdx.x<32) {
        int e = lane<a.m*8 ? a.ids[lane] : -1;
        U match=__match_any_sync(Full,e);
        bool leader=valid(e) && __ffs(match)==lane+1;
        U leaders=__ballot_sync(Full,leader);
        if (leader) {
          int i=__popc(leaders & ((1u<<lane)-1));
          s.e[i]=e; s.mask[i]=match;
        }
        if (!lane) s.n=__popc(leaders);
      }
      __syncthreads();
      n=s.n;
    } else {
#pragma unroll
      for (int i=0; i<2*P; ++i) {
        int r=32*i+lane;
        int e=r<a.m*8 ? a.ids[r] : -1;
        id[i]=valid(e) ? e : -1;
      }
      n=0;
#pragma unroll
      for (int w=0; w<8; ++w) {
        U bits=0;
#pragma unroll
        for (int i=0; i<2*P; ++i)
          if ((U(id[i])>>5)==U(w)) bits |= 1u<<(id[i]&31);
        words[w]=__reduce_or_sync(Full,bits);
        n+=__popc(words[w]);
      }
    }
  }
  RDEV Group get(const Args& a, const Low& s, int u, int lane) const {
    Group z{};
    if constexpr (ModeM==Single) {
      z.e=a.ids[u]; z.hit[0]=1ull<<u;
    } else if constexpr (ModeM==Small) {
      z.e=s.e[u]; z.hit[0]=s.mask[u];
    } else {
      int owner=-1, below=0;
#pragma unroll
      for (int w=0; w<8; ++w) {
        U mask=words[w];
        if (((mask>>lane)&1) && below+__popc(mask & ((1u<<lane)-1))==u)
          owner=w*32+lane;
        below+=__popc(mask);
      }
      U who=__ballot_sync(Full,owner>=0);
      z.e=__shfl_sync(Full,owner,__ffs(who)-1);
#pragma unroll
      for (int p=0; p<P; ++p) {
        U lo=__ballot_sync(Full,id[2*p]==z.e);
        U hi=__ballot_sync(Full,id[2*p+1]==z.e);
        z.hit[p]=(Mask(hi)<<32) | lo;
      }
    }
    return z;
  }
};

template<bool Up, bool Pre, Mode ModeM, int Unroll, int Policy, bool Coop=false>
RDEV void tile(const Args& a, Group z, int block, int lane, BF (*partial)[16],
               BF (*group_act)[128]=nullptr) {
  constexpr int K=Up ? H : I, R=Up ? 2*I : H, P=Groups<ModeM>::P, N=Up ? 2 : 1;
  static_assert(!Coop || Up);
  static_assert(Unroll>=2 && !(Unroll%2) && (K/64)%Unroll==0);
  int t=lane&3, g=lane>>2;
  const Byte* base=(Up ? a.w13 : a.w2) + (z.e*R + 16*block + g)*K + 16*t;
  Scale sw=Up ? a.s13 : a.s2;
  float acc[P][N][4]={};
#pragma unroll 1
  for (int k0=0; k0<K; k0+=64*Unroll) {
    uint4 raw[Unroll][N][2];
#pragma unroll
    for (int i=0; i<Unroll; ++i) {
#pragma unroll
      for (int d=0; d<N; ++d) {
        const Byte* w=base+d*I*K+k0+64*i;
        raw[i][d][0]=load16<Policy>(w);
        raw[i][d][1]=load16<Policy>(w+8*K);
      }
    }
#pragma unroll
    for (int j=0; j<Unroll/2; ++j) {
      int b=k0/128+j;
      B128 B[P];
#pragma unroll
      for (int p=0; p<P; ++p) {
        if constexpr (Pre) B[p]=from_q<Up>(a,z.hit[p],p,b,g,t);
        else B[p]=from_bf<Up,ModeM==Single>(a,z.hit[p],p,b,lane);
      }
      float tmp[P][N][4]={};
#pragma unroll
      for (int h=0; h<2; ++h) {
#pragma unroll
        for (int d=0; d<N; ++d) {
          uint4 x=transpose4(raw[2*j+h][d][0],t);
          uint4 y=transpose4(raw[2*j+h][d][1],t);
#pragma unroll
          for (int p=0; p<P; ++p) {
            if (P==2 && !z.hit[p]) continue; // uniform: same panel for the whole warp
            const U* w=B[p].w + 4*h;
            mma(tmp[p][d],x.x,y.x,x.y,y.y,w[0],w[1]);
            mma(tmp[p][d],x.z,y.z,x.w,y.w,w[2],w[3]);
          }
        }
      }
#pragma unroll
      for (int d=0; d<N; ++d) {
        float weight=sw.at(z.e,(block>>3)+d*(I/128),b);
#pragma unroll
        for (int p=0; p<P; ++p) {
          float s0=__fmul_rn(weight,B[p].s[0]), s1=__fmul_rn(weight,B[p].s[1]);
#pragma unroll
          for (int i=0; i<4; ++i)
            acc[p][d][i]=__fmaf_rn(tmp[p][d][i],(i&1) ? s1 : s0,acc[p][d][i]);
        }
      }
    }
  }
#pragma unroll
  for (int p=0; p<P; ++p) {
#pragma unroll
    for (int i=0; i<4; ++i) {
      int r=route(z.hit[p],p,2*t+(i&1));
      if (r<0) continue;
      int y=g+8*(i>>1);
      if constexpr (Up) {
        float gate=__bfloat162float(__float2bfloat16_rn(acc[p][0][i]));
        float up=__bfloat162float(__float2bfloat16_rn(acc[p][1][i]));
        BF product=__float2bfloat16_rn(silu(gate)*up);
        if constexpr (Coop) group_act[r/KTop][16*(block%8)+y]=product;
        else a.act[r*I+block*16+y]=product;
      } else {
        partial[r][y]=__float2bfloat16_rn(__fmul_rn(acc[p][0][i],a.prob[r]));
      }
    }
  }
}

template<Mode ModeM, bool Pre, int Unroll, int Policy>
__global__ void gate_up_act(Args a) {
  __shared__ Low s;
  int lane=threadIdx.x%32;
  dependency(a.flags,1);
  Groups<ModeM> list;
  list.init(a,s,lane);
  int warps=blockDim.x/32;
  for (int unit=blockIdx.x*warps + threadIdx.x/32; unit<list.n*(I/16); unit+=gridDim.x*warps) {
    auto z=list.get(a,s,unit/(I/16),lane);
    if (valid(z.e)) tile<true,Pre,ModeM,Unroll,Policy>(a,z,unit%(I/16),lane,nullptr);
  }
}

template<Mode ModeM, int Unroll, int Policy>
__global__ void down_combine(Args a) {
  constexpr int MaxM=ModeM==Single ? 1 : ModeM==Small ? 4 : ModeM==Verify8 ? 8 : 16;
  __shared__ Low s;
  __shared__ BF partial[MaxM*8][16];
  int lane=threadIdx.x%32;
  dependency(a.flags,2);
  Groups<ModeM> list;
  list.init(a,s,lane);
  for (int u=threadIdx.x/32; u<list.n; u+=blockDim.x/32) {
    auto z=list.get(a,s,u,lane);
    if (valid(z.e)) tile<false,false,ModeM,Unroll,Policy>(a,z,blockIdx.x,lane,partial);
  }
  __syncthreads();
  for (int i=threadIdx.x; i<a.m*16; i+=blockDim.x) {
    int token=i/16, row=i%16;
    float sum=0;
#pragma unroll
    for (int j=0; j<8; ++j) {
      int r=8*token+j;
      if (valid(a.ids[r])) sum=__fadd_rn(sum,__bfloat162float(partial[r][row]));
    }
    a.out[token*H + 16*blockIdx.x + row]=__float2bfloat16_rn(sum);
  }
}

struct Tactic { int gateWarps=1, gateWarpLimit=1504, downWarps=8; };

template<Mode M, int GU, int DU, int Policy>
inline cudaError_t launch_mode(Args a, cudaStream_t stream, Tactic t) {
  cudaLaunchAttribute attr{};
  attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed=1;
  cudaLaunchConfig_t cfg{};
  cfg.stream=stream;
  if (a.flags>=0) { cfg.attrs=&attr; cfg.numAttrs=1; }
  int tasks=a.m*8*(I/16);
  int budget=tasks<t.gateWarpLimit ? tasks : t.gateWarpLimit;
  cfg.gridDim=dim3((budget+t.gateWarps-1)/t.gateWarps);
  cfg.blockDim=dim3(t.gateWarps*32);
  auto gate = a.q ? gate_up_act<M,true,GU,Policy> : gate_up_act<M,false,GU,Policy>;
  auto rc=cudaLaunchKernelEx(&cfg,gate,a);
  if (rc!=cudaSuccess) return rc;
  cfg.gridDim=dim3(H/16);
  cfg.blockDim=dim3(t.downWarps*32);
  return cudaLaunchKernelEx(&cfg,down_combine<M,DU,Policy>,a);
}

// Raw launcher, not a tensor validator. See the design note for preconditions.
// GU and DU are counts of 64-element K stripes staged at once.
template<int Policy=1, int GU1=4, int GUm=2, int DU=2>
inline cudaError_t launch(Args a,cudaStream_t stream,Tactic t={}) {
  if (a.m<1 || a.m>16 || a.flags < -1 || a.flags>3 ||
      t.gateWarps<1 || t.gateWarps>4 || t.gateWarpLimit<1 ||
      t.downWarps<1 || t.downWarps>16)
    return cudaErrorInvalidValue;
  if (a.m==1) return launch_mode<Single,GU1,DU,Policy>(a,stream,t);
  if (a.m<=4) return launch_mode<Small,GUm,DU,Policy>(a,stream,t);
  if (a.m<=8) return launch_mode<Verify8,GUm,DU,Policy>(a,stream,t);
  return launch_mode<Verify16,GUm,DU,Policy>(a,stream,t);
}
#undef RDEV
} // namespace sglang::routed_fp8_block128_sm120
