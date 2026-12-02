#include "gpu_permute.hpp"
#include "gpu_permute_kernel.hpp" // permute_kernel<T, Idx>
#if defined(USE_IRIS) && defined(USE_CUDA)
#include "gpu_permute_iris.hpp" // the permute as an IRIS task (TAMM_IRIS_PERMUTE)
#endif

#include "tamm_blas.hpp"

#include <algorithm>
#include <complex>

namespace tamm::kernels::gpu {

// Decompose the host-side scale into raw {real, imag} doubles for the kernel.
template<typename T>
inline void permute_split_scale(T scale, double& re, double& im) {
  if constexpr(permute_is_complex_v<T>) {
    re = static_cast<double>(scale.real());
    im = static_cast<double>(scale.imag());
  }
  else {
    re = static_cast<double>(scale);
    im = 0.0;
  }
}

template<typename T>
inline bool permute_scale_is_one(T scale) {
  if constexpr(permute_is_complex_v<T>) { return scale.real() == 1 && scale.imag() == 0; }
  else { return scale == T{1}; }
}


template<typename T>
void permute(T* out, const T* in, int ndim, const size_t* outDims, const int* perm, T scale,
             bool accumulate, gpuStream_t& handle) {
  EXPECTS(ndim >= 0 && ndim <= permute_maxrank);
  EXPECTS(out != in); // out-of-place only; in-place permutes need a temp buffer
  if(ndim == 0) {
    // Rank-0: single element, still honors scale/accumulate.
    if(permute_scale_is_one(scale) && !accumulate) {
      gpuMemcpyAsync<T>(out, in, 1, gpuMemcpyDeviceToDevice, handle);
      return;
    }
    double scale_re, scale_im;
    permute_split_scale(scale, scale_re, scale_im);
#if defined(USE_CUDA) || defined(USE_HIP)
    // Route through the kernel for stream ordering (async, like every
    // other path through this function).
    PermuteMeta meta{};
    meta.ndim = 0;
    permute_kernel<T, uint32_t>
      <<<1, 1, 0, handle.first>>>(out, in, meta, 1, scale_re, scale_im, accumulate);
#elif defined(USE_DPCPP)
    handle.first.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
      const T y = permute_scaled<T>(in[0], scale_re, scale_im);
      out[0]    = accumulate ? permute_add<T>(out[0], y) : y;
    });
#endif
    return;
  }
  EXPECTS(outDims != nullptr && perm != nullptr);
#if defined(USE_IRIS) && defined(USE_CUDA)
  // TAMM_IRIS_PERMUTE=1: the same kernel as an IRIS task (gpu_permute_iris.cpp). Returns false,
  // having done nothing, when that path is off or doesn't apply.
  if(iris_permute::permute<T>(out, in, ndim, outDims, perm, scale, accumulate, handle)) return;
#endif

  const PermuteMeta meta  = permute_build_meta(ndim, outDims, perm);
  const size_t      total = permute_total(ndim, outDims);
  if(total == 0) return;

  double scale_re, scale_im;
  permute_split_scale(scale, scale_re, scale_im);
  if constexpr(!permute_is_complex_v<T>) { EXPECTS(scale_im == 0.0); }

  // Identity permutation with scale==1 and overwrite: pure copy, no kernel.
  if(!accumulate && permute_scale_is_one(scale) && permute_is_identity(meta)) {
    gpuMemcpyAsync<T>(out, in, total, gpuMemcpyDeviceToDevice, handle);
    return;
  }

#if defined(USE_CUDA) || defined(USE_HIP)
  // Bounded grid + stride loop (gpu_permute_kernel.hpp).
  constexpr size_t block   = permute_block;
  const size_t     nblocks = permute_nblocks(total);
  if(permute_meta_fits32(meta, total)) {
    permute_kernel<T, uint32_t>
      <<<static_cast<unsigned>(nblocks), static_cast<unsigned>(block), 0, handle.first>>>(
        out, in, meta, total, scale_re, scale_im, accumulate);
  }
  else {
    permute_kernel<T, uint64_t>
      <<<static_cast<unsigned>(nblocks), static_cast<unsigned>(block), 0, handle.first>>>(
        out, in, meta, total, scale_re, scale_im, accumulate);
  }
#elif defined(USE_DPCPP)
  if(permute_meta_fits32(meta, total)) {
    handle.first.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
      const uint32_t tid = static_cast<uint32_t>(idx[0]);
      const size_t   src = permute_src_index<uint32_t>(tid, meta);
      const T        y   = permute_scaled<T>(in[src], scale_re, scale_im);
      out[tid]           = accumulate ? permute_add<T>(out[tid], y) : y;
    });
  }
  else {
    handle.first.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
      const size_t t   = idx[0];
      const size_t src = permute_src_index<uint64_t>(t, meta);
      const T      y   = permute_scaled<T>(in[src], scale_re, scale_im);
      out[t]           = accumulate ? permute_add<T>(out[t], y) : y;
    });
  }
  // No wait: the caller's in-order queue preserves ordering, and
  // block_multiply() synchronizes before pool buffers are recycled.
#endif
}

template void permute(double* out, const double* in, int ndim, const size_t* outDims,
                      const int* perm, double scale, bool accumulate, gpuStream_t& handle);
template void permute(float* out, const float* in, int ndim, const size_t* outDims, const int* perm,
                      float scale, bool accumulate, gpuStream_t& handle);
template void permute(std::complex<double>* out, const std::complex<double>* in, int ndim,
                      const size_t* outDims, const int* perm, std::complex<double> scale,
                      bool accumulate, gpuStream_t& handle);
template void permute(std::complex<float>* out, const std::complex<float>* in, int ndim,
                      const size_t* outDims, const int* perm, std::complex<float> scale,
                      bool accumulate, gpuStream_t& handle);

} // namespace tamm::kernels::gpu
