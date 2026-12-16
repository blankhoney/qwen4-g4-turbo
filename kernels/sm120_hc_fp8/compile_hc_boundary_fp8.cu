// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -std=c++17 -arch=sm_120 -shared -Xcompiler=-fPIC compile_hc_boundary_fp8.cu -o hc_boundary_fp8.so
#include "hc_boundary_fp8_sm120.cuh"

namespace {
using namespace hc_fp8_sm120;

inline bool valid(const void* p, size_t alignment) {
  return p && !(reinterpret_cast<size_t>(p) & (alignment - 1));
}

template <int NB>
cudaError_t launch(Args a, bool combine, int layout, cudaStream_t stream) {
  cudaLaunchAttribute pdl{};
  pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.stream = stream;
  cfg.attrs = &pdl;
  cfg.numAttrs = 1;
  cfg.gridDim = dim3(a.m * 4);
  cfg.blockDim = dim3(128);
  auto norm = combine ? boundary_norm_fp8<true> : boundary_norm_fp8<false>;
  cudaError_t err = cudaLaunchKernelEx(&cfg, norm, a);
  if (err != cudaSuccess) return err;

  if (layout == 16) {
    cfg.gridDim = dim3(a.inject ? 17 : 16, 16);
    err = cudaLaunchKernelEx(&cfg, boundary_down_fp8<NB>, a);
  } else {
    cfg.gridDim = dim3((R + (a.inject ? 4 : 0)) / layout);
    cfg.blockDim = dim3(512);
    auto down = layout == 2 ? boundary_down_direct_fp8<NB, 2> : boundary_down_direct_fp8<NB, 4>;
    err = cudaLaunchKernelEx(&cfg, down, a);
  }
  if (err != cudaSuccess) return err;

  cfg.gridDim = dim3(H / 4);
  cfg.blockDim = dim3(64);
  return cudaLaunchKernelEx(&cfg, up_mix_fp8<NB>, a);
}
}  // namespace

extern "C" size_t hc_boundary_fp8_scratch_bytes() {
  return sizeof(hc_fp8_sm120::Scratch);
}

// layout = rank rows per CTA. Only 16 needs scratch. Disabled arguments
// are ignored and may be null. Return the first asynchronous launch error.
extern "C" cudaError_t run_hc_boundary_fp8_sm120(
    const void* x, const void* y, const void* gate_in, void* x_out,
    const void* norm_w, const void* down_q, const void* down_s,
    const void* up_q, const void* up_s, const void* inject, void* normed,
    void* t, void* gate_out, void* mixed, void* scratch, float eps,
    int M, int combine, int has_inject, int layout, cudaStream_t stream) {
  using namespace hc_fp8_sm120;
  if (M < 1 || M > 16 || !(eps > 0.f && eps <= 0x1.fffffep127f) ||
      (layout != 2 && layout != 4 && layout != 16) ||
      !valid(x, 32) || !valid(norm_w, 32) || !valid(normed, 32) ||
      !valid(down_q, 32) || !valid(down_s, 4) || !valid(up_q, 32) ||
      !valid(up_s, 4) || !valid(t, 32) || !valid(mixed, 8) ||
      (combine && (!valid(y, 32) || !valid(gate_in, 4) || !valid(x_out, 32))) ||
      (has_inject && (!valid(inject, 32) || !valid(gate_out, 4))) ||
      (layout == 16 && !valid(scratch, alignof(Scratch))))
    return cudaErrorInvalidValue;
  Args a{static_cast<const bf16*>(x), combine ? static_cast<const bf16*>(y) : nullptr,
         combine ? static_cast<const float*>(gate_in) : nullptr, static_cast<bf16*>(x_out),
         static_cast<const bf16*>(norm_w), static_cast<const Byte*>(down_q),
         static_cast<const float*>(down_s), static_cast<const Byte*>(up_q),
         static_cast<const float*>(up_s), has_inject ? static_cast<const bf16*>(inject) : nullptr,
         static_cast<bf16*>(normed), static_cast<bf16*>(t), static_cast<float*>(gate_out),
         static_cast<bf16*>(mixed), layout == 16 ? static_cast<Scratch*>(scratch) : nullptr, eps, M};
  return M <= 8 ? launch<1>(a, combine, layout, stream) : launch<2>(a, combine, layout, stream);
}
