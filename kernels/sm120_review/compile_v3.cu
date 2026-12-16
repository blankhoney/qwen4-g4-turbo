// SPDX-License-Identifier: Apache-2.0
#include "routed_fp8_block128_v3.cuh"
using namespace sglang::routed_fp8_block128_sm120;
static_assert(sizeof(ArgsV3) == 200 && sizeof(Tactic) == 12, "check gpu_check.py ABI");

extern "C" cudaError_t run_sm120_v3(ArgsV3 a, cudaStream_t stream, Tactic t, int policy) {
  switch (policy) {
    case 0: return launch_v3<0>(a, stream, t);
    case 1: return launch_v3<1>(a, stream, t);
    case 2: return launch_v3<2>(a, stream, t);
    default: return cudaErrorInvalidValue;
  }
}

#ifdef ROUTED_V3_BENCH
// Fixed shapes for isolated experiments. Stages: x=1, gate=2, act=4, down=8.
template<Mode M>
static cudaError_t trial(ArgsV3 a, cudaStream_t stream, Tactic t, int variant, int stages) {
  switch (variant) {
    case 0: return launch_mode_v3<M,1,8,8,false>(a, stream, t, stages);
    case 1: return launch_mode_v3<M,1,8,4,false>(a, stream, t, stages);
    case 2: return launch_mode_v3<M,1,16,8,false>(a, stream, t, stages);
    case 3: return launch_mode_v3<M,1,16,4,false>(a, stream, t, stages);
    case 4: return launch_mode_v3<M,1,8,4,true>(a, stream, t, stages);
    case 5: return launch_mode_v3<M,1,8,4,false,4>(a, stream, t, stages);
    default: return cudaErrorInvalidValue;
  }
}
extern "C" cudaError_t bench_sm120_v3(ArgsV3 a, cudaStream_t stream, Tactic t, int variant, int stages) {
  // The Verify8 16-row DU8 experiment needs >128 registers per thread.
  if (a.a.m < 1 || t.downWarps < 1 || t.downWarps > 16 ||
      (variant == 2 && t.downWarps > 12) || t.gateWarps < 1 || t.gateWarps > 4 ||
      t.gateWarpLimit < 1) return cudaErrorInvalidValue;
  if (a.a.m == 1) return trial<Single>(a, stream, t, variant, stages);
  if (a.a.m <= 4) return trial<Small>(a, stream, t, variant, stages);
  if (a.a.m <= 8) return trial<Verify8>(a, stream, t, variant, stages);
  return cudaErrorInvalidValue;
}
#endif
