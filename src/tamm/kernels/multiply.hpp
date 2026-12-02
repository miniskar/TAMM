#pragma once

#include "tamm/errors.hpp"
#include "tamm/kernels/assign.hpp"
#include "tamm/types.hpp"

#include <algorithm>
#include <complex>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <cstring> // for std::memset
#include <numeric>
#include <span>
#include <vector>

#include "gpu_permute.hpp"
#if defined(USE_IRIS) && defined(USE_CUDA)
#include "tamm/kernels/gpu_permute_iris.hpp"
#endif
#include "tamm/op_profiler.hpp"
#include "tamm/rmm_memory_pool.hpp"
#include "tamm/utils.hpp"
#include "tamm_blas.hpp"

#if !defined(USE_CUDA) && !defined(USE_HIP) && !defined(USE_DPCPP)
namespace tamm {
using gpuStream_t = int; // not used
}
#endif

namespace tamm {

namespace kernels {

// Device staging owned by one permute_inputs() call. Type-erased to bytes
// (the pool frees exactly size_bytes()) so block_multiply() can hold it in a
// single function-scope variable across its differently-typed branches and
// return it to the pool under the end-of-call drain.
struct GpuPermuteStaging {
  std::span<std::byte> a{};
  std::span<std::byte> b{};
};

template<typename T2, typename T3>
void copy_data_to_gpu(ExecutionHW hw, gpuStream_t& thandle, const T2* ainter_buf, size_t asize,
                      T2* ainter_buf_dev, const T3* binter_buf, size_t bsize, T3* binter_buf_dev) {
  if(hw == ExecutionHW::CPU) return;

  auto&      oprof = tamm::OpProfiler::instance();
  TimerGuard tg_copy{&oprof.multOpCopyTime};
#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
  gpuMemcpyAsync<T2>(ainter_buf_dev, ainter_buf, asize, gpuMemcpyHostToDevice, thandle);
  gpuMemcpyAsync<T3>(binter_buf_dev, binter_buf, bsize, gpuMemcpyHostToDevice, thandle);
#endif
}

template<typename T, typename T1, typename T2, typename T3>
void gemm_wrapper(ExecutionHW hw, gpuStream_t& thandle, int AR, int BR, int B, int M, int N, int K,
                  T alpha, T beta, const T2* ainter_buf, const T2* ainter_buf_dev,
                  const T3* binter_buf, const T3* binter_buf_dev, T1*& cinter_buf,
                  T1*& cinter_buf_dev) {
  // Leading dimensions stay `int`: they are passed straight to the BLAS lda/ldb/ldc
  // parameters, which are `int` in the cuBLAS/rocBLAS/MKL interfaces used here.
  int const ainter_ld = K;
  int const binter_ld = N;
  int const cinter_ld = N;

  // Batch/reduction strides are computed in int64_t. Previously these were `int`, so the
  // products below were evaluated in int arithmetic and could overflow before any
  // promotion took place. The offset *accumulation* was already 64-bit (the loop counters
  // were size_t, which promoted the int strides), so the failure is in the strides
  // themselves:
  //
  //   B=256, K=N=4096  ->  breduce_ld = B*K*N = 2^32, which wraps to exactly 0 in int.
  //
  // With BR > 1 every reduction iteration then re-reads batch 0 instead of advancing,
  // producing silently wrong results rather than a crash. M*K overflows the same way once
  // a single stride exceeds INT_MAX. Both are signed overflow, i.e. UB.
  //
  // Note the loop counters are int64_t here too, so the offsets stay exact without relying
  // on the old size_t-promotion accident.
  std::int64_t const cbatch_ld  = static_cast<std::int64_t>(M) * N;
  std::int64_t const abatch_ld  = static_cast<std::int64_t>(M) * K;
  std::int64_t const bbatch_ld  = static_cast<std::int64_t>(K) * N;
  std::int64_t const areduce_ld = static_cast<std::int64_t>(B) * abatch_ld;
  std::int64_t const breduce_ld = static_cast<std::int64_t>(B) * bbatch_ld;

  for(std::int64_t ari = 0; ari < AR; ari++) {
    for(std::int64_t bri = 0; bri < BR; bri++) {
      for(std::int64_t i = 0; i < B; i++) {
#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
        if(hw == ExecutionHW::GPU) {
          gpu::gemm(N, M, K, alpha, binter_buf_dev + bri * breduce_ld + i * bbatch_ld, binter_ld,
                    ainter_buf_dev + ari * areduce_ld + i * abatch_ld, ainter_ld, beta,
                    cinter_buf_dev + i * cbatch_ld, cinter_ld, thandle);
          continue;
        }
#endif
        cpu::gemm(M, N, K, alpha, ainter_buf + ari * areduce_ld + i * abatch_ld, ainter_ld,
                  binter_buf + bri * breduce_ld + i * bbatch_ld, binter_ld, beta,
                  cinter_buf + i * cbatch_ld, cinter_ld);

      } // for-i
    } // for-bri
  } // for-ari
}

// Buffer helpers return and consume std::span rather than a raw pointer plus a separately
// recomputed size. The span carries its own length, so a free can no longer disagree with
// its allocation -- the failure mode that silently orphans or overlaps pool blocks.
//
// An empty span is the "not allocated on this hardware path" state, replacing the previous
// convention of leaving a raw pointer null. Freeing an empty span is a no-op, so the
// conditional-free asymmetries that leaked here before are now impossible.

template<typename T>
[[nodiscard]] std::span<T> allocate_host_buffer(ExecutionHW hw, size_t buf_size) {
  if(hw == ExecutionHW::GPU) return {};
  auto& memPool = RMMMemoryManager::getInstance().getHostMemoryPool();
  return memPool.template allocate_span<T>(buf_size);
}

template<typename T>
void free_host_buffer(ExecutionHW hw, std::span<T> host_buf) {
  if(hw == ExecutionHW::GPU) return;
  auto& memPool = RMMMemoryManager::getInstance().getHostMemoryPool();
  memPool.deallocate(host_buf);
}

template<typename T>
[[nodiscard]] std::span<T> allocate_device_buffer([[maybe_unused]] ExecutionHW hw,
                                                  [[maybe_unused]] size_t      buf_size) {
  if(hw == ExecutionHW::CPU) return {};
#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
  auto& memPool = RMMMemoryManager::getInstance().getDeviceMemoryPool();
  return memPool.template allocate_span<T>(buf_size);
#else
  return {};
#endif
}

template<typename T>
void free_device_buffer([[maybe_unused]] ExecutionHW hw, [[maybe_unused]] std::span<T> dev_buf) {
  if(hw == ExecutionHW::CPU) return;
#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
  auto& memPool = RMMMemoryManager::getInstance().getDeviceMemoryPool();
  memPool.deallocate(dev_buf);
#endif
}

#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
template<typename T>
void assign_gpu(gpuStream_t& thandle, T*& dst, const SizeVec& ddims, const IntLabelVec& dlabels,
                T scale, const T* src, const SizeVec& sdims, const IntLabelVec& slabels,
                bool is_assign) {
  const size_t ndim = sdims.size();
  EXPECTS(ddims.size() == ndim && dlabels.size() == ndim && slabels.size() == ndim);
  EXPECTS(dst != nullptr && (ndim == 0 || src != nullptr));
  EXPECTS(dst != src); // out-of-place only; in-place permutes need a temp buffer

  const Size ssize = std::accumulate(sdims.begin(), sdims.end(), Size{1}, std::multiplies<Size>());
  if(ssize.value() == 0) return;
  EXPECTS(ndim <= static_cast<size_t>(gpu::permute_maxrank));

  // Fortran-order (reversed) spec for the column-major permute kernel; this
  // is exactly the row-major permute the CPU assign() computes.
  // Allocation-free (stack spec): no heap traffic in this hot path.
  gpu::PermuteSpec spec{};
  gpu::build_permute_spec(sdims, slabels, dlabels, spec);
  gpu::permute<T>(dst, src, static_cast<int>(ndim), spec.outDims, spec.perm, scale, !is_assign,
                  thandle);
}
#endif

template<typename T2, typename T3>
bool permute_inputs(ExecutionHW hw, gpuStream_t& thandle, T2* ainter_buf,
                    const SizeVec& ainter_dims, const IntLabelVec& ainter_labels, const T2* abuf,
                    size_t asize, const SizeVec& adims, const IntLabelVec& alabels, T3* binter_buf,
                    const SizeVec& binter_dims, const IntLabelVec& binter_labels, const T3* bbuf,
                    size_t bsize, const SizeVec& bdims, const IntLabelVec& blabels,
                    T2*& ainter_buf_dev, T3*& binter_buf_dev, GpuPermuteStaging& staging) {
  bool gpu_trans = false;

#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
  if(hw == ExecutionHW::GPU) {
    gpu_trans = true;

    std::span<T2> ainter_dev_in = allocate_device_buffer<T2>(hw, asize);
    std::span<T3> binter_dev_in = allocate_device_buffer<T3>(hw, bsize);

    copy_data_to_gpu(hw, thandle, abuf, asize, ainter_dev_in.data(), bbuf, bsize,
                     binter_dev_in.data());

    assign_gpu<T2>(thandle, ainter_buf_dev, ainter_dims, ainter_labels, T2{1}, ainter_dev_in.data(),
                   adims, alabels, true);
    assign_gpu<T3>(thandle, binter_buf_dev, binter_dims, binter_labels, T3{1}, binter_dev_in.data(),
                   bdims, blabels, true);

    // Staging is NOT freed here: it stays alive across GEMM/output-permute
    // and is returned to the pool just before block_multiply()'s single end
    // drain, saving one device-wide sync per call. (On the in-order queue all
    // of the above is ordered behind prior work by construction.)
    staging.a = std::as_writable_bytes(ainter_dev_in);
    staging.b = std::as_writable_bytes(binter_dev_in);

    return gpu_trans;
  }
#endif

  assign<T2>(ainter_buf, ainter_dims, ainter_labels, T2{1}, abuf, adims, alabels, true);
  assign<T3>(binter_buf, binter_dims, binter_labels, T3{1}, bbuf, bdims, blabels, true);
  return gpu_trans;
}

template<typename T1>
void permute_output(ExecutionHW hw, gpuStream_t& thandle, bool gpu_trans, T1* cinter_buf,
                    const SizeVec& cinter_dims, const IntLabelVec& cinter_labels, T1* cbuf,
                    const SizeVec& cdims, const IntLabelVec& clabels, T1*& cinter_buf_dev,
                    T1*& cinter_tmp_buf_dev, bool is_assign) {
#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
  if(hw == ExecutionHW::GPU) {
    // NOTE: always overwrite (is_assign=true) on the GPU path.
    // Accumulation across reduction iterations here is performed by GEMM
    // itself (beta=cscale=1 accumulates in cinter_tmp_buf_dev in inter
    // ordering), so the output permute must overwrite cinter_buf_dev with
    // the running total each iteration. Honoring is_assign=false here (D+=T)
    // double-counts: iter2 adds T1+S2 on top of D=T1, giving 2*S1+S2.
    // (CPU path differs: its per-call cinter_buf is freshly zeroed, so the
    // permute is the accumulator there and must honor is_assign.)
    assign_gpu<T1>(thandle, cinter_buf_dev, cdims, clabels, T1{1}, cinter_tmp_buf_dev, cinter_dims,
                   cinter_labels, true);
    return;
  }
#endif

  assign<T1>(cbuf, cdims, clabels, T1{1}, cinter_buf, cinter_dims, cinter_labels, is_assign);
}

// How block_multiply arranges A, B and C for the GEMMs: the batch, outer, inner and reduce labels,
// A and B permuted to (reduce, batch, outer, inner), C computed as (batch, a-outer, b-outer).
struct BlockLayout {
  IntLabelVec ainter_labels, binter_labels, cinter_labels;
  SizeVec     ainter_dims, binter_dims, cinter_dims;
  int         B = 1, M = 1, N = 1, K = 1, AR = 1, BR = 1;
};

inline BlockLayout block_layout(const SizeVec& adims, const IntLabelVec& alabels,
                                const SizeVec& bdims, const IntLabelVec& blabels,
                                const SizeVec& cdims, const IntLabelVec& clabels) {
  BlockLayout L;
  IntLabelVec asorted_labels{alabels}, bsorted_labels{blabels}, csorted_labels{clabels};
  std::sort(asorted_labels.begin(), asorted_labels.end());
  std::sort(bsorted_labels.begin(), bsorted_labels.end());
  std::sort(csorted_labels.begin(), csorted_labels.end());

  std::vector<IntLabel> inner_labels, aouter_labels, bouter_labels, batch_labels, areduce_labels,
    breduce_labels;
  std::vector<Size> inner_dims, aouter_dims, bouter_dims, batch_dims, areduce_dims, breduce_dims;

  int& B = L.B;
  int& M = L.M;
  int& N = L.N;
  int& K = L.K;
  int& AR = L.AR;
  int& BR = L.BR;
  for(size_t i = 0; i < cdims.size(); i++) {
    const auto& lbl     = clabels[i];
    bool        is_in_a = std::binary_search(asorted_labels.begin(), asorted_labels.end(), lbl);
    bool        is_in_b = std::binary_search(bsorted_labels.begin(), bsorted_labels.end(), lbl);
    if(is_in_a && is_in_b) {
      batch_labels.push_back(lbl);
      batch_dims.push_back(cdims[i]);
      B *= static_cast<int>(cdims[i].value());
    }
    else if(is_in_a) {
      aouter_labels.push_back(lbl);
      aouter_dims.push_back(cdims[i]);
      M *= static_cast<int>(cdims[i].value());
    }
    else if(is_in_b) {
      bouter_labels.push_back(lbl);
      bouter_dims.push_back(cdims[i]);
      N *= static_cast<int>(cdims[i].value());
    }
    else {
      // UNREACHABLE();
    }
  }

  for(size_t i = 0; i < adims.size(); i++) {
    const auto& lbl     = alabels[i];
    bool        is_in_b = std::binary_search(bsorted_labels.begin(), bsorted_labels.end(), lbl);
    bool        is_in_c = std::binary_search(csorted_labels.begin(), csorted_labels.end(), lbl);
    if(is_in_b && is_in_c) {
      // no-op -- already added in batch_labels
    }
    else if(is_in_b) {
      inner_labels.push_back(lbl);
      inner_dims.push_back(adims[i]);
      K *= static_cast<int>(adims[i].value());
    }
    else if(is_in_c) {
      // no-op -- already added to aouter
    }
    else {
      AR *= adims[i].value();
      areduce_dims.push_back(adims[i]);
      areduce_labels.push_back(lbl);
    }
  }

  for(size_t i = 0; i < bdims.size(); i++) {
    const auto& lbl     = blabels[i];
    bool        is_in_a = std::binary_search(asorted_labels.begin(), asorted_labels.end(), lbl);
    bool        is_in_c = std::binary_search(csorted_labels.begin(), csorted_labels.end(), lbl);
    if(is_in_a && is_in_c) {
      // no-op -- already added in batch_labels
    }
    else if(is_in_a) {
      // no-op -- already in inner_labels
    }
    else if(is_in_c) {
      // no-op -- already added to bouter
    }
    else {
      BR *= bdims[i].value();
      breduce_dims.push_back(bdims[i]);
      breduce_labels.push_back(lbl);
    }
  }

  L.ainter_labels = areduce_labels;
  L.ainter_labels.insert(L.ainter_labels.end(), batch_labels.begin(), batch_labels.end());
  L.ainter_labels.insert(L.ainter_labels.end(), aouter_labels.begin(), aouter_labels.end());
  L.ainter_labels.insert(L.ainter_labels.end(), inner_labels.begin(), inner_labels.end());

  L.binter_labels = breduce_labels;
  L.binter_labels.insert(L.binter_labels.end(), batch_labels.begin(), batch_labels.end());
  L.binter_labels.insert(L.binter_labels.end(), inner_labels.begin(), inner_labels.end());
  L.binter_labels.insert(L.binter_labels.end(), bouter_labels.begin(), bouter_labels.end());

  L.cinter_labels = batch_labels;
  L.cinter_labels.insert(L.cinter_labels.end(), aouter_labels.begin(), aouter_labels.end());
  L.cinter_labels.insert(L.cinter_labels.end(), bouter_labels.begin(), bouter_labels.end());

  L.ainter_dims = areduce_dims;
  L.ainter_dims.insert(L.ainter_dims.end(), batch_dims.begin(), batch_dims.end());
  L.ainter_dims.insert(L.ainter_dims.end(), aouter_dims.begin(), aouter_dims.end());
  L.ainter_dims.insert(L.ainter_dims.end(), inner_dims.begin(), inner_dims.end());

  L.binter_dims = breduce_dims;
  L.binter_dims.insert(L.binter_dims.end(), batch_dims.begin(), batch_dims.end());
  L.binter_dims.insert(L.binter_dims.end(), inner_dims.begin(), inner_dims.end());
  L.binter_dims.insert(L.binter_dims.end(), bouter_dims.begin(), bouter_dims.end());

  L.cinter_dims = batch_dims;
  L.cinter_dims.insert(L.cinter_dims.end(), aouter_dims.begin(), aouter_dims.end());
  L.cinter_dims.insert(L.cinter_dims.end(), bouter_dims.begin(), bouter_dims.end());

  return L;
}

#if defined(USE_IRIS) && defined(USE_CUDA)
// TAMM_IRIS_BLOCK=1: the GPU part of block_multiply below (permute_inputs, gemm_wrapper,
// permute_output) as one IRIS task (gpu_permute_iris.hpp). Returns false, having done nothing,
// when that path is off or doesn't apply.
template<typename T, typename T1>
bool iris_block_multiply(ExecutionHW hw, gpuStream_t& thandle, T alpha, T beta, const T1* abuf,
                         size_t asize, const SizeVec& adims, const IntLabelVec& alabels,
                         const IntLabelVec& ainter_labels, const T1* bbuf, size_t bsize,
                         const SizeVec& bdims, const IntLabelVec& blabels,
                         const IntLabelVec& binter_labels, const SizeVec& cinter_dims,
                         const IntLabelVec& cinter_labels, const IntLabelVec& clabels, int AR,
                         int BR, int B, int M, int N, int K, T1* ainter_buf_dev,
                         T1* binter_buf_dev, T1* cinter_buf_dev, T1* cinter_tmp_buf_dev,
                         GpuPermuteStaging& staging) {
  if constexpr(gpu::iris_permute::block_supported<T1>) {
    if(hw != ExecutionHW::GPU) return false;
    const int devno = gpu::iris_permute::block_device();
    if(devno < 0) return false;
    std::span<T1> a_in = allocate_device_buffer<T1>(hw, asize);
    std::span<T1> b_in = allocate_device_buffer<T1>(hw, bsize);

    gpu::iris_permute::BlockItem<T1> item{};
    item.abuf  = abuf;
    item.bbuf  = bbuf;
    item.asize = asize;
    item.bsize = bsize;
    item.pa    = gpu::iris_permute::make_permute_step(adims, alabels, ainter_labels);
    item.pb    = gpu::iris_permute::make_permute_step(bdims, blabels, binter_labels);
    item.AR    = AR;
    item.BR    = BR;
    item.K     = K;

    gpu::iris_permute::BlockGroup<T1> group{};
    group.c_tmp     = cinter_tmp_buf_dev; // cleared by the caller, accumulated across calls
    group.c_out     = cinter_buf_dev;
    group.pc        = gpu::iris_permute::make_permute_step(cinter_dims, cinter_labels, clabels);
    group.B         = B;
    group.M         = M;
    group.N         = N;
    group.alpha     = static_cast<T1>(alpha);
    group.beta      = static_cast<T1>(beta);
    group.nitems    = 1;
    group.permute_c = 1;

    gpu::iris_permute::BlockMultiplyArgs<T1> args{};
    args.items   = &item;
    args.nitems  = 1;
    args.groups  = &group;
    args.ngroups = 1;
    args.a_in    = a_in.data();
    args.b_in    = b_in.data();
    args.a_inter = ainter_buf_dev;
    args.b_inter = binter_buf_dev;
    gpu::iris_permute::block_multiply<T1>(devno, args, thandle);

    // Returned to the pool by block_multiply's end, as permute_inputs' staging.
    staging.a = std::as_writable_bytes(a_in);
    staging.b = std::as_writable_bytes(b_in);
    return true;
  }
  return false;
}

// TAMM_IRIS_BLOCK=1 for MultOp's block loops: block multiplies go to IRIS in batches, one IRIS
// task per batch instead of one per block multiply. A batch holds C blocks (groups), each with the
// block multiplies of its reduction loop (gpu_permute_iris.hpp, BlockGroup / BlockItem):
//   IrisBlockBatch<T1> batch;
//   if(batch.begin(hw)) {
//     for each C block: batch.open_c(cbuf, csize, done);
//                       for each (A, B): batch.add(thandle, ...);
//                       batch.close_c(thandle);
//     batch.flush(thandle);
//   }
// When a C block's last task is done, cbuf += C and then done() runs (e.g. the add to the C tensor
// and freeing cbuf). The batch owns each C block's device buffers, cleared by the task, and the
// host A, B buffers given to add() (from the host memory pool), returned once their task is done.
// It flushes itself at the TAMM_IRIS_BATCH (block multiplies) / TAMM_IRIS_BATCH_MB (host A, B and C
// bytes) limits; a C block cut by a flush keeps accumulating on the device in the next task.
template<typename T1>
class IrisBlockBatch {
public:
  IrisBlockBatch() = default;
  IrisBlockBatch(const IrisBlockBatch&)            = delete;
  IrisBlockBatch& operator=(const IrisBlockBatch&) = delete;
  ~IrisBlockBatch() { EXPECTS(items_.empty() && groups_.empty()); }

  // True when block multiplies go through the batch.
  bool begin(ExecutionHW hw) {
    if constexpr(gpu::iris_permute::block_supported<T1>) {
      if(hw != ExecutionHW::GPU) return false;
      devno_ = gpu::iris_permute::block_device();
      if(devno_ < 0) return false;
      limits_ = gpu::iris_permute::block_batch_limits();
      return true;
    }
    return false;
  }

  bool active() const { return devno_ >= 0; }

  void open_c(T1* cbuf, size_t csize, std::function<void()> done) {
    EXPECTS(active() && (groups_.empty() || groups_.back().closed));
    Group g;
    g.cbuf   = cbuf;
    g.csize  = csize;
    g.done   = std::move(done);
    g.c_tmp  = allocate_device_buffer<T1>(ExecutionHW::GPU, csize);
    g.c_out  = allocate_device_buffer<T1>(ExecutionHW::GPU, csize);
    g.c_host = RMMMemoryManager::getInstance().getHostMemoryPool().template allocate_span<T1>(csize);
    g.first  = items_.size();
    groups_.push_back(std::move(g));
    bytes_ += 3 * csize * sizeof(T1);
  }

  // Queues C += alpha * A * B into the open C block (beta: block_multiply's scale of the running
  // GEMM result).
  template<typename T>
  void add(gpuStream_t& thandle, T alpha, T beta, std::span<T1> abuf, const SizeVec& adims,
           const IntLabelVec& alabels, std::span<T1> bbuf, const SizeVec& bdims,
           const IntLabelVec& blabels, const SizeVec& cdims, const IntLabelVec& clabels) {
    EXPECTS(active() && !groups_.empty() && !groups_.back().closed);
    Group&            g = groups_.back();
    const BlockLayout L = block_layout(adims, alabels, bdims, blabels, cdims, clabels);
    gpu::iris_permute::count_block_multiply(static_cast<size_t>(L.AR) * L.BR * L.B);
    if(!g.shaped) {
      g.shaped = true;
      g.B      = L.B;
      g.M      = L.M;
      g.N      = L.N;
      g.alpha  = static_cast<T1>(alpha);
      g.beta   = static_cast<T1>(beta);
      g.pc     = gpu::iris_permute::make_permute_step(L.cinter_dims, L.cinter_labels, clabels);
    }
    // One C block: the same GEMM shape and scales for every item.
    EXPECTS(L.B == g.B && L.M == g.M && L.N == g.N && static_cast<T1>(alpha) == g.alpha &&
            static_cast<T1>(beta) == g.beta);

    gpu::iris_permute::BlockItem<T1> item{};
    item.abuf  = abuf.data();
    item.bbuf  = bbuf.data();
    item.asize = abuf.size();
    item.bsize = bbuf.size();
    item.pa    = gpu::iris_permute::make_permute_step(adims, alabels, L.ainter_labels);
    item.pb    = gpu::iris_permute::make_permute_step(bdims, blabels, L.binter_labels);
    item.AR    = L.AR;
    item.BR    = L.BR;
    item.K     = L.K;
    items_.push_back(item);
    inputs_.push_back(abuf);
    inputs_.push_back(bbuf);
    max_asize_ = std::max(max_asize_, abuf.size());
    max_bsize_ = std::max(max_bsize_, bbuf.size());
    bytes_ += abuf.size_bytes() + bbuf.size_bytes();
    if(over_limits()) flush(thandle);
  }

  void close_c(gpuStream_t& thandle) {
    EXPECTS(!groups_.empty() && !groups_.back().closed);
    groups_.back().closed = true;
    if(over_limits()) flush(thandle);
  }

  // Runs everything queued as one IRIS task, waits for it, and completes the closed C blocks.
  void flush(gpuStream_t& thandle) {
    if(groups_.empty()) return;
    std::vector<gpu::iris_permute::BlockGroup<T1>> segs;
    segs.reserve(groups_.size());
    for(Group& g: groups_) {
      const size_t                      end = items_.size();
      gpu::iris_permute::BlockGroup<T1> s{};
      s.c_tmp     = g.c_tmp.data();
      s.c_out     = g.c_out.data();
      s.c_host    = g.c_host.data();
      s.csize     = g.csize;
      s.pc        = g.pc;
      s.B         = g.B;
      s.M         = g.M;
      s.N         = g.N;
      s.alpha     = g.alpha;
      s.beta      = g.beta;
      s.first     = g.first;
      s.nitems    = (&g == &groups_.back() ? end : (&g + 1)->first) - g.first;
      s.clear     = !g.cleared;
      s.permute_c = g.closed;
      s.copy_out  = g.closed;
      segs.push_back(s);
    }
    std::span<T1> a_in    = allocate_device_buffer<T1>(ExecutionHW::GPU, max_asize_);
    std::span<T1> b_in    = allocate_device_buffer<T1>(ExecutionHW::GPU, max_bsize_);
    std::span<T1> a_inter = allocate_device_buffer<T1>(ExecutionHW::GPU, max_asize_);
    std::span<T1> b_inter = allocate_device_buffer<T1>(ExecutionHW::GPU, max_bsize_);

    gpu::iris_permute::BlockMultiplyArgs<T1> args{};
    args.items   = items_.data();
    args.nitems  = items_.size();
    args.groups  = segs.data();
    args.ngroups = segs.size();
    args.a_in    = a_in.data();
    args.b_in    = b_in.data();
    args.a_inter = a_inter.data();
    args.b_inter = b_inter.data();
    gpu::iris_permute::block_multiply<T1>(devno_, args, thandle); // returns when done

    free_device_buffer(ExecutionHW::GPU, a_in);
    free_device_buffer(ExecutionHW::GPU, b_in);
    free_device_buffer(ExecutionHW::GPU, a_inter);
    free_device_buffer(ExecutionHW::GPU, b_inter);
    auto& host_pool = RMMMemoryManager::getInstance().getHostMemoryPool();
    for(auto& buf: inputs_) host_pool.deallocate(buf);
    inputs_.clear();
    items_.clear();
    max_asize_ = max_bsize_ = bytes_ = 0;

    // Finish the closed C blocks; an open one (cut by a limit) continues in the next task.
    std::vector<Group> open;
    for(Group& g: groups_) {
      if(!g.closed) {
        g.cleared = true;
        g.first   = 0;
        bytes_ += 3 * g.csize * sizeof(T1);
        open.push_back(std::move(g));
        continue;
      }
      blas::axpy(g.csize, T1{1}, g.c_host.data(), 1, g.cbuf, 1);
      free_device_buffer(ExecutionHW::GPU, g.c_tmp);
      free_device_buffer(ExecutionHW::GPU, g.c_out);
      host_pool.deallocate(g.c_host);
      if(g.done) g.done();
    }
    groups_ = std::move(open);
  }

private:
  struct Group {
    T1*                            cbuf  = nullptr;
    size_t                         csize = 0;
    std::function<void()>          done;
    std::span<T1>                  c_tmp, c_out, c_host;
    gpu::iris_permute::PermuteStep pc{};
    int                            B = 1, M = 1, N = 1;
    T1                             alpha{}, beta{};
    size_t                         first   = 0; // its first item in items_
    bool                           shaped  = false;
    bool                           cleared = false; // a task has cleared its device buffers
    bool                           closed  = false;
  };

  bool over_limits() const {
    return (limits_.max_items > 0 && items_.size() >= limits_.max_items) ||
           bytes_ >= limits_.max_bytes;
  }

  int                                           devno_ = -1;
  gpu::iris_permute::BatchLimits                limits_{};
  std::vector<Group>                            groups_;
  std::vector<gpu::iris_permute::BlockItem<T1>> items_;
  std::vector<std::span<T1>>                    inputs_;
  size_t                                        max_asize_ = 0, max_bsize_ = 0, bytes_ = 0;
};
#endif

template<typename T, typename T1, typename T2, typename T3>
void block_multiply(
#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
  T2*& th_a, T3*& th_b,
#endif
  gpuStream_t& thandle, T alpha, const T2* abuf, const SizeVec& adims, const IntLabelVec& alabels,
  const T3* bbuf, const SizeVec& bdims, const IntLabelVec& blabels, T beta, T1* cbuf,
  const SizeVec& cdims, const IntLabelVec& clabels, ExecutionHW hw, bool is_assign,
  T1*& cinter_buf_dev, T1*& cinter_tmp_buf_dev) {

  const Size asize = std::accumulate(adims.begin(), adims.end(), Size{1}, std::multiplies<Size>());
  const Size bsize = std::accumulate(bdims.begin(), bdims.end(), Size{1}, std::multiplies<Size>());
  const Size csize = std::accumulate(cdims.begin(), cdims.end(), Size{1}, std::multiplies<Size>());

  EXPECTS(abuf != nullptr && bbuf != nullptr && cbuf != nullptr);

  const BlockLayout L = block_layout(adims, alabels, bdims, blabels, cdims, clabels);
  const IntLabelVec& ainter_labels = L.ainter_labels;
  const IntLabelVec& binter_labels = L.binter_labels;
  const IntLabelVec& cinter_labels = L.cinter_labels;
  const SizeVec&     ainter_dims   = L.ainter_dims;
  const SizeVec&     binter_dims   = L.binter_dims;
  const SizeVec&     cinter_dims   = L.cinter_dims;
  int                B = L.B, M = L.M, N = L.N, K = L.K, AR = L.AR, BR = L.BR;

  // int ainter_ld  = K;
  // int binter_ld  = N;
  // int cinter_ld  = N;
  // int cbatch_ld  = M * N;
  // int abatch_ld  = M * K;
  // int bbatch_ld  = K * N;
  // int areduce_ld = B * abatch_ld;
  // int breduce_ld = B * bbatch_ld;

#if defined(USE_IRIS) && defined(USE_CUDA)
  if(hw == ExecutionHW::GPU)
    gpu::iris_permute::count_block_multiply(static_cast<size_t>(AR) * BR * B);
#endif

  bool gpu_trans = false;
  // Input staging for the GPU path; returned to the pool under the
  // end-of-call drain (see permute_inputs).
  GpuPermuteStaging permute_staging{};

  std::span<T1> cinter_span = allocate_host_buffer<T1>(hw, static_cast<size_t>(csize.value()));
  T1*           cinter_buf  = cinter_span.data();
  if(hw == ExecutionHW::CPU) {
    // if(csize.value() != 1)
    std::memset(static_cast<void*>(cinter_span.data()), 0, cinter_span.size_bytes());
  }

  T2* ainter_buf_dev{nullptr};
  T3* binter_buf_dev{nullptr};
#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
  ainter_buf_dev = th_a;
  binter_buf_dev = th_b;
#endif

  // dgemm
  if constexpr(std::is_same_v<T1, T2> && std::is_same_v<T1, T3>) { // R=RxR, C=CxC
#if defined(USE_IRIS) && defined(USE_CUDA)
    gpu_trans = iris_block_multiply<T, T1>(
      hw, thandle, alpha, beta, abuf, asize.value(), adims, alabels, ainter_labels, bbuf,
      bsize.value(), bdims, blabels, binter_labels, cinter_dims, cinter_labels, clabels, AR, BR, B,
      M, N, K, ainter_buf_dev, binter_buf_dev, cinter_buf_dev, cinter_tmp_buf_dev,
      permute_staging);
    if(!gpu_trans)
#endif
    {
    std::span<T2> ainter_span = allocate_host_buffer<T2>(hw, asize.value());
    std::span<T3> binter_span = allocate_host_buffer<T3>(hw, bsize.value());
    T2*           ainter_buf  = ainter_span.data();
    T3*           binter_buf  = binter_span.data();

    gpu_trans = permute_inputs(hw, thandle, ainter_buf, ainter_dims, ainter_labels, abuf,
                               asize.value(), adims, alabels, binter_buf, binter_dims,
                               binter_labels, bbuf, bsize.value(), bdims, blabels, ainter_buf_dev,
                               binter_buf_dev, permute_staging);

    if(!gpu_trans)
      copy_data_to_gpu(hw, thandle, ainter_buf, asize.value(), ainter_buf_dev, binter_buf,
                       bsize.value(), binter_buf_dev);

    gemm_wrapper(hw, thandle, AR, BR, B, M, N, K, alpha, beta, ainter_buf, ainter_buf_dev,
                 binter_buf, binter_buf_dev, cinter_buf, cinter_tmp_buf_dev);

    permute_output(hw, thandle, gpu_trans, cinter_buf, cinter_dims, cinter_labels, cbuf, cdims,
                   clabels, cinter_buf_dev, cinter_tmp_buf_dev, is_assign);

    free_host_buffer(hw, ainter_span);
    free_host_buffer(hw, binter_span);
    }
  }
  else {
    T2* abufp = const_cast<T2*>(abuf);
    T3* bbufp = const_cast<T3*>(bbuf);
    // TODO: actually check if one of T2, T3 is real, T1 is complex
    if constexpr(std::is_same_v<T1, T2>) {
      std::span<T2> ainter_span = allocate_host_buffer<T2>(hw, asize.value());
      std::span<T1> binter_span = allocate_host_buffer<T1>(hw, bsize.value());
      T2*           ainter_buf  = ainter_span.data();
      T1*           binter_buf  = binter_span.data();

      // T2 (matrix A) is complex, T3 (B) is real, C=CxR
      if constexpr(internal::is_complex_v<T1>) {
        // copy B to complex buffer.
        // `*_owned` holds the pool allocation and is never reassigned, so it can always be
        // returned to the pool with the size it was allocated with. `bbuf_complex` is only a
        // view, which may be re-pointed at `binter_buf` on the CPU path.
        std::span<T1> bbuf_complex_span = allocate_host_buffer<T1>(ExecutionHW::CPU, bsize.value());
        std::copy(bbufp, bbufp + bsize.value(), bbuf_complex_span.data());
        T1* bbuf_complex = bbuf_complex_span.data();

        std::span<T1> bbuf_complex_dev_span = allocate_device_buffer<T1>(hw, bsize.value());
        T1*           bbuf_complex_dev      = bbuf_complex_dev_span.data();

        gpu_trans = permute_inputs(hw, thandle, ainter_buf, ainter_dims, ainter_labels, abuf,
                                   asize.value(), adims, alabels, binter_buf, binter_dims,
                                   binter_labels, bbuf_complex, bsize.value(), bdims, blabels,
                                   ainter_buf_dev, bbuf_complex_dev, permute_staging);

        if(!gpu_trans) {
          bbuf_complex = binter_buf;
          copy_data_to_gpu(hw, thandle, ainter_buf, asize.value(), ainter_buf_dev, bbuf_complex,
                           bsize.value(), bbuf_complex_dev);
        }

        gemm_wrapper(hw, thandle, AR, BR, B, M, N, K, alpha, beta, ainter_buf, ainter_buf_dev,
                     bbuf_complex, bbuf_complex_dev, cinter_buf, cinter_tmp_buf_dev);
        permute_output(hw, thandle, gpu_trans, cinter_buf, cinter_dims, cinter_labels, cbuf, cdims,
                       clabels, cinter_buf_dev, cinter_tmp_buf_dev, is_assign);

#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
        // gemm_wrapper() and permute_output() enqueue stream-async work on CUDA/HIP;
        // sync before returning this device block to the pool, which makes the address
        // immediately re-allocatable.
        if(hw == ExecutionHW::GPU) { gpuStreamSynchronize(thandle); }
#endif

        free_device_buffer(hw, bbuf_complex_dev_span);
        free_host_buffer(ExecutionHW::CPU, bbuf_complex_span);
      } // is_complex<T1>
      else {
        // T1,T2 (C,A) are real, T3 (B) is complex, R=RxC
        std::span<T1> bbuf_real_span = allocate_host_buffer<T1>(ExecutionHW::CPU, bsize.value());
        std::transform(bbufp, bbufp + bsize.value(), bbuf_real_span.data(),
                       [](const T3& val) { return val.real(); });
        T1* bbuf_real = bbuf_real_span.data();

        std::span<T1> bbuf_real_dev_span = allocate_device_buffer<T1>(hw, bsize.value());
        T1*           bbuf_real_dev      = bbuf_real_dev_span.data();

        gpu_trans = permute_inputs(hw, thandle, ainter_buf, ainter_dims, ainter_labels, abuf,
                                   asize.value(), adims, alabels, binter_buf, binter_dims,
                                   binter_labels, bbuf_real, bsize.value(), bdims, blabels,
                                   ainter_buf_dev, bbuf_real_dev, permute_staging);

        if(!gpu_trans) {
          bbuf_real = binter_buf;
          copy_data_to_gpu(hw, thandle, ainter_buf, asize.value(), ainter_buf_dev, bbuf_real,
                           bsize.value(), bbuf_real_dev);
        }

        gemm_wrapper(hw, thandle, AR, BR, B, M, N, K, alpha, beta, ainter_buf, ainter_buf_dev,
                     bbuf_real, bbuf_real_dev, cinter_buf, cinter_tmp_buf_dev);
        permute_output(hw, thandle, gpu_trans, cinter_buf, cinter_dims, cinter_labels, cbuf, cdims,
                       clabels, cinter_buf_dev, cinter_tmp_buf_dev, is_assign);

#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
        // gemm_wrapper() and permute_output() enqueue stream-async work on CUDA/HIP;
        // sync before returning this device block to the pool, which makes the address
        // immediately re-allocatable.
        if(hw == ExecutionHW::GPU) { gpuStreamSynchronize(thandle); }
#endif

        free_device_buffer(hw, bbuf_real_dev_span);
        free_host_buffer(ExecutionHW::CPU, bbuf_real_span);
      } // is_real<T1>

      free_host_buffer(hw, ainter_span);
      free_host_buffer(hw, binter_span);
    } // is_same_v<T1,T2>
    else if constexpr(std::is_same_v<T1, T3>) {
      std::span<T1> ainter_span = allocate_host_buffer<T1>(hw, asize.value());
      std::span<T3> binter_span = allocate_host_buffer<T3>(hw, bsize.value());
      T1*           ainter_buf  = ainter_span.data();
      T3*           binter_buf  = binter_span.data();

      // T3 (matrix B) is complex, T2 (A) is real, C=RxC
      if constexpr(internal::is_complex_v<T1>) {
        // `*_owned` holds the pool allocation and is never reassigned; `abuf_complex` is a view
        // that may be re-pointed at `ainter_buf` on the CPU path.
        std::span<T1> abuf_complex_span = allocate_host_buffer<T1>(ExecutionHW::CPU, asize.value());
        std::copy(abufp, abufp + asize.value(), abuf_complex_span.data());
        T1* abuf_complex = abuf_complex_span.data();

        std::span<T1> abuf_complex_dev_span = allocate_device_buffer<T1>(hw, asize.value());
        T1*           abuf_complex_dev      = abuf_complex_dev_span.data();

        gpu_trans = permute_inputs(hw, thandle, ainter_buf, ainter_dims, ainter_labels,
                                   abuf_complex, asize.value(), adims, alabels, binter_buf,
                                   binter_dims, binter_labels, bbuf, bsize.value(), bdims, blabels,
                                   abuf_complex_dev, binter_buf_dev, permute_staging);

        if(!gpu_trans) {
          abuf_complex = ainter_buf;
          copy_data_to_gpu(hw, thandle, abuf_complex, asize.value(), abuf_complex_dev, binter_buf,
                           bsize.value(), binter_buf_dev);
        }

        gemm_wrapper(hw, thandle, AR, BR, B, M, N, K, alpha, beta, abuf_complex, abuf_complex_dev,
                     binter_buf, binter_buf_dev, cinter_buf, cinter_tmp_buf_dev);

        permute_output(hw, thandle, gpu_trans, cinter_buf, cinter_dims, cinter_labels, cbuf, cdims,
                       clabels, cinter_buf_dev, cinter_tmp_buf_dev, is_assign);

#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
        // gemm_wrapper() and permute_output() enqueue stream-async work on CUDA/HIP;
        // sync before returning this device block to the pool, which makes the address
        // immediately re-allocatable.
        if(hw == ExecutionHW::GPU) { gpuStreamSynchronize(thandle); }
#endif

        free_device_buffer(hw, abuf_complex_dev_span);
        free_host_buffer(ExecutionHW::CPU, abuf_complex_span);
      }
      else {
        // T1,T3 (C,B) are real, T2 (A) is complex, //R=CxR
        std::span<T1> abuf_real_span = allocate_host_buffer<T1>(ExecutionHW::CPU, asize.value());
        std::transform(abufp, abufp + asize.value(), abuf_real_span.data(),
                       [](const T2& val) { return val.real(); });
        T1* abuf_real = abuf_real_span.data();

        std::span<T1> abuf_real_dev_span = allocate_device_buffer<T1>(hw, asize.value());
        T1*           abuf_real_dev      = abuf_real_dev_span.data();

        gpu_trans = permute_inputs(hw, thandle, ainter_buf, ainter_dims, ainter_labels, abuf_real,
                                   asize.value(), adims, alabels, binter_buf, binter_dims,
                                   binter_labels, bbuf, bsize.value(), bdims, blabels,
                                   abuf_real_dev, binter_buf_dev, permute_staging);

        if(!gpu_trans) {
          abuf_real = ainter_buf;
          copy_data_to_gpu(hw, thandle, abuf_real, asize.value(), abuf_real_dev, binter_buf,
                           bsize.value(), binter_buf_dev);
        }

        gemm_wrapper(hw, thandle, AR, BR, B, M, N, K, alpha, beta, abuf_real, abuf_real_dev,
                     binter_buf, binter_buf_dev, cinter_buf, cinter_tmp_buf_dev);
        permute_output(hw, thandle, gpu_trans, cinter_buf, cinter_dims, cinter_labels, cbuf, cdims,
                       clabels, cinter_buf_dev, cinter_tmp_buf_dev, is_assign);

#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
        // gemm_wrapper() and permute_output() enqueue stream-async work on CUDA/HIP;
        // sync before returning this device block to the pool, which makes the address
        // immediately re-allocatable.
        if(hw == ExecutionHW::GPU) { gpuStreamSynchronize(thandle); }
#endif

        free_device_buffer(hw, abuf_real_dev_span);
        free_host_buffer(ExecutionHW::CPU, abuf_real_span);
      }

      free_host_buffer(hw, ainter_span);
      free_host_buffer(hw, binter_span);
    } // is_same_v<T1,T3>

    else if constexpr(internal::is_complex_v<T1> && std::is_same_v<T2, T3>) { // C=RxR
      std::span<T2> ainter_span      = allocate_host_buffer<T2>(hw, asize.value());
      std::span<T2> binter_span      = allocate_host_buffer<T2>(hw, bsize.value());
      std::span<T2> cinter_real_span = allocate_host_buffer<T2>(hw, csize.value());
      T2*           ainter_buf       = ainter_span.data();
      T2*           binter_buf       = binter_span.data();
      T2*           cinter_buf_real  = cinter_real_span.data();
#if !defined(USE_CUDA) && !defined(USE_HIP) && !defined(USE_DPCPP)
      std::memset(static_cast<void*>(cinter_real_span.data()), 0, cinter_real_span.size_bytes());
#endif

      std::span<T2> cbuf_tmp_real_dev_span = allocate_device_buffer<T2>(hw, csize.value());
      T2*           cbuf_tmp_real_dev      = cbuf_tmp_real_dev_span.data();
#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
      gpuMemsetAsync(cbuf_tmp_real_dev, csize.value() * sizeof(T2), thandle);
#endif

      gpu_trans = permute_inputs(hw, thandle, ainter_buf, ainter_dims, ainter_labels, abuf,
                                 asize.value(), adims, alabels, binter_buf, binter_dims,
                                 binter_labels, bbuf, bsize.value(), bdims, blabels, ainter_buf_dev,
                                 binter_buf_dev, permute_staging);

      if(!gpu_trans) {
        copy_data_to_gpu(hw, thandle, ainter_buf, asize.value(), ainter_buf_dev, binter_buf,
                         bsize.value(), binter_buf_dev);
      }

      gemm_wrapper(hw, thandle, AR, BR, B, M, N, K, alpha.real(), beta.real(), ainter_buf,
                   ainter_buf_dev, binter_buf, binter_buf_dev, cinter_buf_real, cbuf_tmp_real_dev);

      if(hw == ExecutionHW::GPU) {
#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
        gpu::axpy(csize.value(), cbuf_tmp_real_dev, 1, reinterpret_cast<T2*&>(cinter_tmp_buf_dev),
                  2, thandle);
#endif
      }
      else { std::copy(cinter_buf_real, cinter_buf_real + csize.value(), cinter_buf); }

      permute_output(hw, thandle, gpu_trans, cinter_buf, cinter_dims, cinter_labels, cbuf, cdims,
                     clabels, cinter_buf_dev, reinterpret_cast<T1*&>(cinter_tmp_buf_dev),
                     is_assign);

#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
      // gpu::axpy and the permute in permute_output are stream-async on
      // CUDA/HIP; sync before returning this device block to the pool, which would
      // otherwise make it immediately re-allocatable while that work is still reading it.
      if(hw == ExecutionHW::GPU) { gpuStreamSynchronize(thandle); }
#endif

      free_device_buffer(hw, cbuf_tmp_real_dev_span);
      free_host_buffer(hw, ainter_span);
      free_host_buffer(hw, binter_span);
      free_host_buffer(hw, cinter_real_span);
    }

    else NOT_IMPLEMENTED();
  }

#if defined(USE_CUDA) || defined(USE_HIP) || defined(USE_DPCPP)
  th_a = ainter_buf_dev;
  th_b = binter_buf_dev;

  // Establish the postcondition that every device buffer passed in (th_a/th_b, the
  // cinter_*_dev buffers) and every device buffer allocated internally is free of
  // in-flight work by the time this function returns.
  //
  // On all backends the gemm/permute work above is enqueued on `thandle` and
  // returns immediately (CUDA/HIP: async BLAS; DPC++: in-order queue, no waits
  // inside gpu::gemm by design), whereas the memory pool's deallocate() is pure
  // host-side bookkeeping that makes a block instantly re-allocatable -- it does
  // not defer the reuse behind a stream event the way upstream RMM's
  // stream-ordered free lists do. Callers that free a device buffer right after
  // this call (e.g. the reduction loop in MultOp::execute_bufacc, and the
  // equivalent loops in exachem's cd_ccsd_{cs,os}_ann.cpp) would otherwise hand
  // the same address to the next iteration's allocation while the gemm is still
  // reading it. This device-wide drain per block op is the price of the
  // immediate-free pool; removing it requires moving the device pool to a
  // stream-ordered resource (see mr/stream_ordered_memory_resource.hpp).
  // The permute-input staging is returned here, covered by the same drain
  // (on the in-order queue the GEMM/output-permute above are ordered
  // behind the input permutes by construction), so each call now pays a
  // single device-wide sync instead of two.
  free_device_buffer(hw, permute_staging.a);
  free_device_buffer(hw, permute_staging.b);
  if(hw == ExecutionHW::GPU) { gpuStreamSynchronize(thandle); }
#endif

  if(is_assign && hw != ExecutionHW::GPU) // not using bufacc code path
    assign<T1>(cbuf, cdims, clabels, T{1}, cinter_buf, cinter_dims, cinter_labels, is_assign);

  free_host_buffer(hw, cinter_span);

} // block_multiply()

#if !(defined(USE_IRIS) && defined(USE_CUDA))
// Without IRIS the batch is never active (see the IRIS version above).
template<typename T1>
class IrisBlockBatch {
public:
  bool begin(ExecutionHW) { return false; }
  bool active() const { return false; }
  void open_c(T1*, size_t, std::function<void()>) {}
  template<typename T>
  void add(gpuStream_t&, T, T, std::span<T1>, const SizeVec&, const IntLabelVec&, std::span<T1>,
           const SizeVec&, const IntLabelVec&, const SizeVec&, const IntLabelVec&) {}
  void close_c(gpuStream_t&) {}
  void flush(gpuStream_t&) {}
};
#endif

} // namespace kernels

} // namespace tamm
