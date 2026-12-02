#pragma once

// TAMM's GPU permute as an IRIS task (CUDA builds configured with -DUSE_IRIS=ON).
//
// gpu::permute<T> (gpu_permute.cpp) first calls iris_permute::permute<T> (gpu_permute_iris.cpp).
// With TAMM_IRIS_PERMUTE=1 that submits the permute as an IRIS task named by a templated host2cuda
// launcher,
//   "tamm::kernels::gpu::iris_permute::permute_host2cuda<double, unsigned int>"
// which IRIS's CUDA device finds in <prefix>/lib/tamm_permute.host2cuda.so
// (gpu_permute_iris.host2cuda.cu, loaded through IRIS_KERNEL_HOST2CUDA). IRIS calls it as
//   int fn(IrisSpec* spec, const PermuteArgs<T>* args, size_t* off, size_t* ndr)
// and it launches permute_kernel (gpu_permute_kernel.hpp) on the task's IRIS stream, in IRIS's
// CUDA context, on TAMM's device buffers (a kernel there can use memory of the primary context of
// the same GPU). All arguments travel in one host struct: IRIS's FFI path picks argument types by
// size alone, so a double scale or the 232-byte PermuteMeta can't be passed directly.
//
// Ordering with TAMM's stream (handle.first), two modes:
//   sync   TAMM's stream is synchronized, the task is submitted synchronously. The permute is
//          finished when gpu::permute returns. Simple, but every permute costs a host wait for
//          TAMM's queued work plus a full IRIS task round trip.
//   async  Nothing waits on the host. Per TAMM stream there are two 64-bit counters in pinned,
//          portable host memory, `ready` and `done`, and a sequence number s per permute:
//            TAMM stream:  write ready = s  ->  wait done >= s  ->  (TAMM's later work)
//            IRIS stream:  wait ready >= s  ->  permute_kernel  ->  write done = s
//          (CUDA stream memory operations). The permute runs after the work queued before it on
//          TAMM's stream, and TAMM's later work runs after it, exactly as with the direct launch;
//          gpu::permute returns right after the submit. The argument struct lives in a ring slot
//          that is reused only after its task completed.
//
// Run-time settings:
//   TAMM_IRIS_PERMUTE=1              use IRIS (otherwise the direct launch, unchanged)
//   TAMM_IRIS_PERMUTE_MIN=<n>        only permutes with at least n elements (default 0: all)
//   TAMM_IRIS_PERMUTE_SUBMIT=sync|async
//                                    submission mode; default async when IRIS_ASYNC=1, else sync
//   IRIS_ARCHS                       must include cuda (e.g. "nwqsim:cuda")
//   IRIS_KERNEL_HOST2CUDA            <prefix>/lib/tamm_permute.host2cuda.so
//   TAMM_IRIS_BLOCK=1                GPU block multiplies as IRIS tasks (below)
//   TAMM_IRIS_BATCH=<n>              block mode: at most n block multiplies per IRIS task
//                                    (default 0: no limit; 1: one task per block multiply)
//   TAMM_IRIS_BATCH_MB=<m>           block mode: start a new task once the queued host inputs
//                                    exceed m MiB (default 256)
//   TAMM_IRIS_STATS=1                print block multiply / GEMM / permute counts at exit
//   IRIS_ASYNC=1                     IRIS launches kernels without a context synchronize and
//                                    completes tasks from a stream callback
// If IRIS has no CUDA device for this GPU, the direct launch is used (one warning per process).
//
// IRIS is initialized on first use unless the application did so already. An application that
// initializes IRIS later must accept iris_init() reporting that IRIS is already running.

#if defined(USE_IRIS) && defined(USE_CUDA)

#include <cerrno>
#include <cstddef>
#include <climits>
#include <complex>
#include <cstdint>
#include <ctime>

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <type_traits>

#include "tamm/gpu_streams.hpp"
#include "tamm/kernels/gpu_permute.hpp"

namespace tamm::kernels::gpu::iris_permute {

// Shared by gpu_permute_iris.cpp (host compiler) and gpu_permute_iris.host2cuda.cu (nvcc): keep it
// trivially copyable and plain data.
template<typename T>
struct PermuteArgs {
  T*          out;
  const T*    in;
  PermuteMeta meta;
  size_t      total;
  double      scale_re;
  double      scale_im;
  int         accumulate;
  // async mode (null in sync mode): wait for *ready >= seq before the kernel, write *done = seq
  // after it. Device-accessible addresses of pinned portable host memory.
  const uint64_t* ready;
  uint64_t*       done;
  uint64_t        seq;
};

// CUDA stream memory operations, looked up through the runtime's driver entry points (so neither
// libtamm nor the launcher library links libcuda directly). Null when unavailable.
struct StreamMemOps {
  CUresult (*write64)(CUstream, CUdeviceptr, cuuint64_t, unsigned int) = nullptr;
  CUresult (*wait64)(CUstream, CUdeviceptr, cuuint64_t, unsigned int)  = nullptr;
  bool     ok() const { return write64 != nullptr && wait64 != nullptr; }
};

inline StreamMemOps load_stream_memops() {
  StreamMemOps                    ops;
  cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
  void*                           fn  = nullptr;
  if(cudaGetDriverEntryPointByVersion("cuStreamWriteValue64", &fn, CUDA_VERSION, cudaEnableDefault,
                                      &q) == cudaSuccess &&
     q == cudaDriverEntryPointSuccess)
    ops.write64 = reinterpret_cast<decltype(ops.write64)>(fn);
  fn = nullptr;
  if(cudaGetDriverEntryPointByVersion("cuStreamWaitValue64", &fn, CUDA_VERSION, cudaEnableDefault,
                                      &q) == cudaSuccess &&
     q == cudaDriverEntryPointSuccess)
    ops.wait64 = reinterpret_cast<decltype(ops.wait64)>(fn);
  return ops;
}

inline const StreamMemOps& stream_memops() {
  static const StreamMemOps ops = load_stream_memops();
  return ops;
}

// Runs the permute as an IRIS task and returns true, or returns false (nothing done) when the
// IRIS path is off or doesn't apply; the caller then launches directly. Same contract as
// gpu::permute (column-major, out-of-place, ordered on handle's stream).
template<typename T>
bool permute(T* out, const T* in, int ndim, const size_t* outDims, const int* perm, T scale,
             bool accumulate, gpuStream_t& handle);

// ---- block multiply as one IRIS task (TAMM_IRIS_BLOCK=1) ---------------------------------------
//
// kernels::block_multiply (multiply.hpp) on the GPU, for C, A and B of one type (double or
// complex<double>), runs a fixed sequence on TAMM's stream and then synchronizes it:
//   copy A, B to the device -> permute A, B -> GEMM(s) -> permute C.
// With TAMM_IRIS_BLOCK=1 the sequence runs in an IRIS task, named by the host2cuda launcher
//   "tamm::kernels::gpu::iris_permute::block_multiply_host2cuda<double>"
// in tamm_permute.host2cuda.so, which issues it on the task's IRIS stream (cuBLAS with its own
// handle per IRIS worker thread and device), synchronizes that stream and signals TAMM's completion
// word (CompletionState below). TAMM's wait for it replaces block_multiply's own stream
// synchronize. Device buffers come from TAMM's pool as before. Other GPU permutes still go
// through iris_permute::permute (TAMM_IRIS_PERMUTE=1) or the direct launch.
//
// One task carries a batch: an IRIS task round trip costs ~80-100 us, far more than one small
// block's GPU work. A batch is a list of C blocks (BlockGroup), each with its block multiplies
// (BlockItem, in order): what MultOp::execute_bufacc's loop over this rank's C blocks and their
// reduction loops produce (kernels::IrisBlockBatch in multiply.hpp). Per group the task clears its
// C buffers (first segment), then each item copies its A and B in, permutes them and
// GEMM-accumulates (beta) into c_tmp; after the group's last item C is permuted into c_out once,
// which is what the per-block sequence leaves there too (its output permute overwrites c_out with
// the running total), and copied to the group's host buffer. A C block can span several tasks
// (segments); its device buffers keep the running sum in between. Other callers of block_multiply
// submit one group of one item.

// One overwrite permute with scale 1 (what kernels::assign_gpu -> gpu::permute does).
struct PermuteStep {
  enum Mode : int { none = 0, copy = 1, kernel32 = 2, kernel64 = 3 };
  int         mode  = none;
  size_t      total = 0;
  PermuteMeta meta{};
};

// Same decisions as assign_gpu and gpu::permute: empty -> nothing, rank 0 or identity -> device
// copy, otherwise the kernel with 32- or 64-bit indexing.
inline PermuteStep make_permute_step(const SizeVec& sdims, const IntLabelVec& slabels,
                                     const IntLabelVec& dlabels) {
  PermuteStep  st;
  const size_t ndim  = sdims.size();
  size_t       ssize = 1;
  for(const auto& d: sdims) ssize *= static_cast<size_t>(d.value());
  if(ssize == 0) return st;
  if(ndim == 0) {
    st.mode  = PermuteStep::copy;
    st.total = 1;
    return st;
  }
  PermuteSpec spec{};
  build_permute_spec(sdims, slabels, dlabels, spec);
  st.meta  = permute_build_meta(static_cast<int>(ndim), spec.outDims, spec.perm);
  st.total = permute_total(static_cast<int>(ndim), spec.outDims);
  if(st.total == 0) return st;
  st.mode = permute_is_identity(st.meta)               ? PermuteStep::copy
            : permute_meta_fits32(st.meta, st.total) ? PermuteStep::kernel32
                                                     : PermuteStep::kernel64;
  return st;
}

// Completion of a block multiply task, owned by the submitting thread. TAMM doesn't wait on the
// IRIS task itself: IRIS's synchronous submit and iris_task_wait/iris_task_release touch the task
// object after its worker may have deleted it (AddressSanitizer: heap-use-after-free in
// Platform::TaskWait and Platform::TaskRelease; the worker's last Release() in Worker::Execute
// deletes a running task at reference count 1). The task is submitted asynchronously and left to
// IRIS to release; the launcher synchronizes its stream and then sets the state (a futex word).
enum CompletionState : int { completion_pending = 0, completion_done = 1, completion_failed = 2 };

inline void completion_signal(int* state, int value) {
  __atomic_store_n(state, value, __ATOMIC_RELEASE);
  syscall(SYS_futex, state, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

// Waits for completion_signal and returns the state; timeout_s > 0 calls on_timeout every
// timeout_s seconds while still pending.
template<typename OnTimeout>
int completion_wait(int* state, long timeout_s, OnTimeout&& on_timeout) {
  for(int spin = 0; spin < 2000; ++spin) {
    const int v = __atomic_load_n(state, __ATOMIC_ACQUIRE);
    if(v != completion_pending) return v;
    __builtin_ia32_pause();
  }
  for(;;) {
    const int v = __atomic_load_n(state, __ATOMIC_ACQUIRE);
    if(v != completion_pending) return v;
    timespec ts{timeout_s, 0};
    if(syscall(SYS_futex, state, FUTEX_WAIT_PRIVATE, completion_pending,
               timeout_s > 0 ? &ts : nullptr, nullptr, 0) != 0 &&
       errno == ETIMEDOUT &&
       __atomic_load_n(state, __ATOMIC_ACQUIRE) == completion_pending)
      on_timeout();
  }
}

// One block multiply of a batch: its host inputs and what depends on their shapes.
template<typename T>
struct BlockItem {
  const T*    abuf  = nullptr; // host inputs, alive until the task is done
  const T*    bbuf  = nullptr;
  size_t      asize = 0;
  size_t      bsize = 0;
  PermuteStep pa, pb; // a_in -> a_inter, b_in -> b_inter
  int         AR = 1, BR = 1, K = 1;
};

// One C block of a batch (one segment of it, when it spans several tasks).
template<typename T>
struct BlockGroup {
  T*          c_tmp  = nullptr; // device: GEMM result (GEMM order), accumulated with beta
  T*          c_out  = nullptr; // device: C in its own order
  T*          c_host = nullptr; // host: receives c_out when copy_out (else unused)
  size_t      csize  = 0;
  PermuteStep pc;                  // c_tmp -> c_out
  int         B = 1, M = 1, N = 1; // the C block's GEMM shape, the same for every item
  T           alpha{}, beta{};
  size_t      first = 0, nitems = 0; // its items in BlockMultiplyArgs::items
  int         clear     = 0;         // zero c_tmp and c_out first
  int         permute_c = 0;         // c_tmp -> c_out after the items
  int         copy_out  = 0;         // then c_out -> c_host
};

template<typename T>
struct BlockMultiplyArgs {
  const BlockItem<T>*  items   = nullptr; // host arrays
  const BlockGroup<T>* groups  = nullptr; // run in order
  size_t               ngroups = 0;
  size_t               nitems  = 0;
  T*   a_in    = nullptr; // device scratch, reused by every item: A, B as copied
  T*   b_in    = nullptr; //   (at least the largest asize / bsize)
  T*   a_inter = nullptr; // device scratch: A, B permuted into GEMM order
  T*   b_inter = nullptr;
  int* state   = nullptr; // completion (set by block_multiply, signalled by the launcher)
};

template<typename T>
inline constexpr bool block_supported =
  std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>;

// The IRIS device for TAMM's current GPU, or -1 when TAMM_IRIS_BLOCK is off or doesn't apply.
int block_device();

// Runs the batch as one IRIS task on IRIS device devno and returns when it is done.
template<typename T>
void block_multiply(int devno, const BlockMultiplyArgs<T>& args, gpuStream_t& handle);

// TAMM_IRIS_BATCH / TAMM_IRIS_BATCH_MB.
struct BatchLimits {
  size_t max_items = 0;          // 0: no limit
  size_t max_bytes = 256u << 20; // queued host input bytes
};
BatchLimits block_batch_limits();

// TAMM_IRIS_STATS=1: per-process counts of GPU block multiplies, their GEMMs and the GPU permutes,
// printed at exit.
void count_block_multiply(size_t ngemm);

} // namespace tamm::kernels::gpu::iris_permute

#endif // USE_IRIS && USE_CUDA
