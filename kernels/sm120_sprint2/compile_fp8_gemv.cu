// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -std=c++17 -arch=sm_120 -shared -Xcompiler=-fPIC compile_fp8_gemv.cu -o fp8_gemv.so
#include "sm120_pdl_fp8_w8a16_gemv.cuh"

namespace {
using namespace sm120_fp8_w8a16;

template <int KS, int KC128, int NB>
cudaError_t launch(const Args& a, int policy, cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3((static_cast<unsigned>(a.n) + 15) / 16);
  config.blockDim = dim3(KS * 32);
  config.stream = stream;
  cudaLaunchAttribute attr{};
  if (a.pdl) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
  }
  switch (policy) {
    case 0: return cudaLaunchKernelEx(&config, gemv<KS, KC128, NB, 0>, a);
    case 1: return cudaLaunchKernelEx(&config, gemv<KS, KC128, NB, 1>, a);
    case 2: return cudaLaunchKernelEx(&config, gemv<KS, KC128, NB, 2>, a);
    default: return cudaErrorInvalidValue;
  }
}

template <int NB>
cudaError_t dispatch(const Args& a, int k, int policy, cudaStream_t stream) {
  switch (k) {
    case 256:  return launch<2, 1, NB>(a, policy, stream);
    case 512:  return launch<4, 1, NB>(a, policy, stream);
    case 1024: return launch<8, 1, NB>(a, policy, stream);
    // On 188 SMs, smaller grids benefit from more warps per CTA. Once
    // there are 256 CTAs, use eight warps to reduce the cost of merging K.
    case 2048:
      if (a.n >= 4096) return launch<8, 2, NB>(a, policy, stream);
      return launch<16, 1, NB>(a, policy, stream);
    case 4096:
      if (a.n >= 4096) return launch<8, 4, NB>(a, policy, stream);
      return launch<16, 2, NB>(a, policy, stream);
    case 6144: return launch<16, 3, NB>(a, policy, stream);
    case 8192: return launch<16, 4, NB>(a, policy, stream);
    default: return cudaErrorInvalidValue;
  }
}
}  // namespace

// Asynchronous. Return the runtime launch status without synchronizing.
extern "C" cudaError_t run_sm120_fp8_w8a16_gemv(
    const void* x, const void* w, const void* s, const void* addend, void* out,
    int64_t x_stride, int64_t addend_stride, int64_t out_stride,
    int M, int N, int K, int flags, int policy, cudaStream_t stream) {
  using namespace sm120_fp8_w8a16;
  if (!x || !w || !s || !out || M < 1 || M > 16 || N < 1 ||
      x_stride % 16 || (M > 1 && out_stride < N) ||
      (M > 1 && addend == out && addend_stride != out_stride) ||
      (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % 16 ||
      reinterpret_cast<uintptr_t>(s) % alignof(float) ||
      (reinterpret_cast<uintptr_t>(addend) | reinterpret_cast<uintptr_t>(out)) % alignof(bf16)) {
    return cudaErrorInvalidValue;
  }
  const Args a{static_cast<const bf16*>(x), static_cast<const uint8_t*>(w),
               static_cast<const float*>(s), static_cast<const bf16*>(addend),
               static_cast<bf16*>(out), x_stride, addend_stride, out_stride, M, N, (flags & 1) != 0};
  return M <= 8 ? dispatch<1>(a, K, policy, stream) : dispatch<2>(a, K, policy, stream);
}
