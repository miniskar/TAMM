// IRIS host2cuda library for TAMM's GPU permute (see gpu_permute_iris.hpp). Built with nvcc into
// <prefix>/lib/tamm_permute.host2cuda.so (src/tamm/CMakeLists.txt, USE_IRIS CUDA builds) and
// loaded by IRIS's CUDA devices through IRIS_KERNEL_HOST2CUDA.
//
// block_multiply_host2cuda<T> (TAMM_IRIS_BLOCK=1) runs a whole GPU block multiply the same way.
//
// permute_host2cuda<T, Idx> is a templated host launcher: IRIS resolves the task kernel name
// "tamm::kernels::gpu::iris_permute::permute_host2cuda<double, unsigned int>" to the exported
// instance and calls it as fn(IrisSpec*, const PermuteArgs<T>*, size_t* off, size_t* ndr). It runs
// in IRIS's CUDA context and launches on the task's IRIS stream.
//
// Built with -fvisibility=hidden, exporting only the launchers: IRIS looks in this library before
// the CUDA module, so nothing else may be exported under a kernel-like name.

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <iris/iris_runtime.h>

#include <complex>
#include <cstdint>
#include <unordered_map>

#include "tamm/kernels/gpu_permute_iris.hpp"
#include "tamm/kernels/gpu_permute_kernel.hpp"

#define TAMM_HOST2CUDA_EXPORT __attribute__((visibility("default")))

namespace tamm::kernels::gpu::iris_permute {

template<typename T, typename Idx>
TAMM_HOST2CUDA_EXPORT int permute_host2cuda(IrisSpec* spec, const PermuteArgs<T>* args,
                                            size_t* /*off*/, size_t* /*ndr*/) {
  cudaStream_t stream = (spec != nullptr && spec->streams != nullptr)
                          ? reinterpret_cast<cudaStream_t*>(spec->streams)[0]
                          : cudaStream_t{};
  const StreamMemOps& ops = stream_memops();
  int                 rc  = 0;
  // async mode: start after TAMM's stream reached this permute (gpu_permute_iris.hpp).
  if(args->ready != nullptr &&
     ops.wait64(stream, reinterpret_cast<CUdeviceptr>(args->ready), args->seq,
                CU_STREAM_WAIT_VALUE_GEQ) != CUDA_SUCCESS)
    rc = 1;
  if(rc == 0) {
    permute_kernel<T, Idx><<<static_cast<unsigned>(permute_nblocks(args->total)),
                             static_cast<unsigned>(permute_block), 0, stream>>>(
      args->out, args->in, args->meta, args->total, args->scale_re, args->scale_im,
      args->accumulate != 0);
    if(cudaGetLastError() != cudaSuccess) rc = 1;
  }
  // async mode: release TAMM's stream, also after a failure (TAMM would hang otherwise; the
  // failed task stops the run when its ring slot is retired).
  if(args->done != nullptr &&
     ops.write64(stream, reinterpret_cast<CUdeviceptr>(args->done), args->seq,
                 CU_STREAM_WRITE_VALUE_DEFAULT) != CUDA_SUCCESS)
    rc = 1;
  return rc;
}

// ---- block multiply (TAMM_IRIS_BLOCK=1) --------------------------------------------------------

namespace {

template<typename T>
cudaError_t run_step(const PermuteStep& st, T* out, const T* in, cudaStream_t stream) {
  const auto nblocks = static_cast<unsigned>(permute_nblocks(st.total));
  const auto block   = static_cast<unsigned>(permute_block);
  switch(st.mode) {
    case PermuteStep::copy:
      return cudaMemcpyAsync(out, in, st.total * sizeof(T), cudaMemcpyDeviceToDevice, stream);
    case PermuteStep::kernel32:
      permute_kernel<T, uint32_t><<<nblocks, block, 0, stream>>>(out, in, st.meta, st.total, 1.0,
                                                                 0.0, false);
      return cudaGetLastError();
    case PermuteStep::kernel64:
      permute_kernel<T, uint64_t><<<nblocks, block, 0, stream>>>(out, in, st.meta, st.total, 1.0,
                                                                 0.0, false);
      return cudaGetLastError();
    default: return cudaSuccess;
  }
}

// A cuBLAS handle of the calling IRIS worker thread for its current device (and so for that
// device's IRIS context). Never destroyed: it would outlive the context at exit.
cublasHandle_t blas_handle() {
  thread_local std::unordered_map<int, cublasHandle_t> handles;
  int                                                  dev = -1;
  if(cudaGetDevice(&dev) != cudaSuccess) return nullptr;
  cublasHandle_t& h = handles[dev];
  if(h == nullptr && cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
  return h;
}

// gpu::gemm (gpu_blas.cpp): column-major C(n x m) = B(n x k) * A(k x m).
cublasStatus_t gemm(cublasHandle_t h, int n, int m, int k, const double& alpha, const double* b,
                    int ldb, const double* a, int lda, const double& beta, double* c, int ldc) {
  return cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b, ldb, a, lda, &beta, c, ldc);
}

cublasStatus_t gemm(cublasHandle_t h, int n, int m, int k, const std::complex<double>& alpha,
                    const std::complex<double>* b, int ldb, const std::complex<double>* a, int lda,
                    const std::complex<double>& beta, std::complex<double>* c, int ldc) {
  return cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
                     reinterpret_cast<const cuDoubleComplex*>(&alpha),
                     reinterpret_cast<const cuDoubleComplex*>(b), ldb,
                     reinterpret_cast<const cuDoubleComplex*>(a), lda,
                     reinterpret_cast<const cuDoubleComplex*>(&beta),
                     reinterpret_cast<cuDoubleComplex*>(c), ldc);
}

} // namespace

// The GPU part of kernels::block_multiply (permute_inputs, gemm_wrapper, permute_output in
// multiply.hpp) for each item of each group, in order, on the task's IRIS stream; per group C's
// output permute once, after its last item, and the copy back.
template<typename T>
TAMM_HOST2CUDA_EXPORT int block_multiply_host2cuda(IrisSpec* spec, const BlockMultiplyArgs<T>* a,
                                                   size_t* /*off*/, size_t* /*ndr*/) {
  cudaStream_t stream = (spec != nullptr && spec->streams != nullptr)
                          ? reinterpret_cast<cudaStream_t*>(spec->streams)[0]
                          : cudaStream_t{};
  int  rc = 0;
  auto ok = [&rc](cudaError_t e) {
    if(e != cudaSuccess) rc = 1;
  };
  cublasHandle_t h = blas_handle();
  if(h == nullptr || cublasSetStream(h, stream) != CUBLAS_STATUS_SUCCESS) {
    completion_signal(a->state, completion_failed);
    return 1;
  }
  for(size_t gi = 0; gi < a->ngroups && rc == 0; gi++) {
    const BlockGroup<T>& g = a->groups[gi];
    if(g.clear) {
      ok(cudaMemsetAsync(g.c_tmp, 0, g.csize * sizeof(T), stream));
      ok(cudaMemsetAsync(g.c_out, 0, g.csize * sizeof(T), stream));
    }
    const int          N         = g.N, M = g.M;
    const std::int64_t cbatch_ld = static_cast<std::int64_t>(M) * N;
    for(size_t it = g.first; it < g.first + g.nitems && rc == 0; it++) {
      const BlockItem<T>& b = a->items[it];
      // The scratch buffers are reused by the next item: stream order keeps that safe.
      ok(cudaMemcpyAsync(a->a_in, b.abuf, b.asize * sizeof(T), cudaMemcpyHostToDevice, stream));
      ok(cudaMemcpyAsync(a->b_in, b.bbuf, b.bsize * sizeof(T), cudaMemcpyHostToDevice, stream));
      ok(run_step(b.pa, a->a_inter, a->a_in, stream));
      ok(run_step(b.pb, a->b_inter, a->b_in, stream));

      // gemm_wrapper's loops and strides.
      const int          K          = b.K;
      const std::int64_t abatch_ld  = static_cast<std::int64_t>(M) * K;
      const std::int64_t bbatch_ld  = static_cast<std::int64_t>(K) * N;
      const std::int64_t areduce_ld = static_cast<std::int64_t>(g.B) * abatch_ld;
      const std::int64_t breduce_ld = static_cast<std::int64_t>(g.B) * bbatch_ld;
      for(std::int64_t ari = 0; ari < b.AR; ari++)
        for(std::int64_t bri = 0; bri < b.BR; bri++)
          for(std::int64_t i = 0; i < g.B; i++)
            if(gemm(h, N, M, K, g.alpha, a->b_inter + bri * breduce_ld + i * bbatch_ld, N,
                    a->a_inter + ari * areduce_ld + i * abatch_ld, K, g.beta,
                    g.c_tmp + i * cbatch_ld, N) != CUBLAS_STATUS_SUCCESS)
              rc = 1;
    }
    if(g.permute_c) ok(run_step(g.pc, g.c_out, g.c_tmp, stream));
    if(g.copy_out)
      ok(cudaMemcpyAsync(g.c_host, g.c_out, g.csize * sizeof(T), cudaMemcpyDeviceToHost, stream));
  }
  // Done when the stream is: TAMM waits on a->state, not on the IRIS task (gpu_permute_iris.hpp).
  ok(cudaStreamSynchronize(stream));
  completion_signal(a->state, rc == 0 ? completion_done : completion_failed); // a is TAMM's: last use
  return rc;
}

template int block_multiply_host2cuda<double>(IrisSpec*, const BlockMultiplyArgs<double>*, size_t*,
                                              size_t*);
template int block_multiply_host2cuda<std::complex<double>>(
  IrisSpec*, const BlockMultiplyArgs<std::complex<double>>*, size_t*, size_t*);

// Loads every permute_kernel instance of this library into the calling thread's current CUDA
// context. gpu_permute_iris.cpp calls it once, on TAMM's thread, before the first permute.
// Needed when IRIS shares TAMM's context (IRIS_CUDA_PRIMARY_CONTEXT=1) with CUDA's lazy module
// loading: otherwise the first launch loads the module while TAMM's stream is already blocked in
// a stream wait on this very kernel, and the module load and TAMM's next CUDA call deadlock.
extern "C" TAMM_HOST2CUDA_EXPORT int tamm_permute_host2cuda_preload() {
  cudaFuncAttributes a;
  int                rc = 0;
#define TAMM_PERMUTE_PRELOAD(T)                                                                  \
  rc |= cudaFuncGetAttributes(&a, permute_kernel<T, uint32_t>) != cudaSuccess;                   \
  rc |= cudaFuncGetAttributes(&a, permute_kernel<T, uint64_t>) != cudaSuccess;
  TAMM_PERMUTE_PRELOAD(double)
  TAMM_PERMUTE_PRELOAD(float)
  TAMM_PERMUTE_PRELOAD(std::complex<double>)
  TAMM_PERMUTE_PRELOAD(std::complex<float>)
#undef TAMM_PERMUTE_PRELOAD
  return rc;
}

#define TAMM_PERMUTE_HOST2CUDA(T)                                                                \
  template int permute_host2cuda<T, uint32_t>(IrisSpec*, const PermuteArgs<T>*, size_t*, size_t*); \
  template int permute_host2cuda<T, uint64_t>(IrisSpec*, const PermuteArgs<T>*, size_t*, size_t*);

TAMM_PERMUTE_HOST2CUDA(double)
TAMM_PERMUTE_HOST2CUDA(float)
TAMM_PERMUTE_HOST2CUDA(std::complex<double>)
TAMM_PERMUTE_HOST2CUDA(std::complex<float>)

#undef TAMM_PERMUTE_HOST2CUDA

} // namespace tamm::kernels::gpu::iris_permute
