// TAMM's GPU permute as an IRIS task: configuration, IRIS start-up and task submission
// (see gpu_permute_iris.hpp). Compiled by the host compiler with USE_IRIS and IRIS's include path
// from TAMM_CXX_FLAGS (top-level CMakeLists.txt, -DUSE_IRIS=ON).

#if defined(USE_IRIS) && defined(USE_CUDA)

#include "tamm/kernels/gpu_permute_iris.hpp"

// The C API only: <iris/iris.h> also includes iris.hpp, which has a global `using namespace std;`.
#include <iris/iris_runtime.h>
#include <iris/iris_template.hpp>

#include <dlfcn.h>

#include <array>
#include <atomic>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "tamm/errors.hpp"

namespace tamm::kernels::gpu::iris_permute {
namespace {

enum class Submit { sync, async };

struct Config {
  bool             enabled   = false; // IRIS has a CUDA device for TAMM
  bool             permute   = false; // TAMM_IRIS_PERMUTE=1
  bool             block     = false; // TAMM_IRIS_BLOCK=1
  Submit           submit    = Submit::sync;
  size_t           min_elems = 0;
  BatchLimits      batch;     // TAMM_IRIS_BATCH, TAMM_IRIS_BATCH_MB
  std::vector<int> cuda_devs; // IRIS device number of each CUDA ordinal, in IRIS's order
};

bool env_is(const char* name, const char* value) {
  const char* v = std::getenv(name);
  return v != nullptr && std::strcmp(v, value) == 0;
}

Config make_config() {
  Config c;
  c.permute = env_is("TAMM_IRIS_PERMUTE", "1");
  c.block   = env_is("TAMM_IRIS_BLOCK", "1");
  if(!c.permute && !c.block) return c;
  if(const char* m = std::getenv("TAMM_IRIS_PERMUTE_MIN")) c.min_elems = std::strtoull(m, nullptr, 10);
  if(const char* n = std::getenv("TAMM_IRIS_BATCH")) c.batch.max_items = std::strtoull(n, nullptr, 10);
  if(const char* m = std::getenv("TAMM_IRIS_BATCH_MB"))
    c.batch.max_bytes = std::strtoull(m, nullptr, 10) << 20;
  c.submit = env_is("IRIS_ASYNC", "1") ? Submit::async : Submit::sync;
  if(env_is("TAMM_IRIS_PERMUTE_SUBMIT", "sync")) c.submit = Submit::sync;
  if(env_is("TAMM_IRIS_PERMUTE_SUBMIT", "async")) c.submit = Submit::async;
  if(c.submit == Submit::async && !stream_memops().ok()) {
    std::fprintf(stderr, "[TAMM] TAMM_IRIS_PERMUTE: CUDA stream memory operations unavailable; "
                         "submitting permutes synchronously\n");
    c.submit = Submit::sync;
  }

  // Start IRIS unless the application did already (iris_init then fails and the devices are
  // there). iris_init sets up its CUDA devices on this thread and leaves it on the last GPU with an
  // IRIS-private context: put TAMM's device, and so its primary context, back.
  static int    argc    = 1;
  static char   name[]  = "tamm";
  static char*  argv_[] = {name, nullptr};
  static char** argv    = argv_;
  int           tamm_device = -1;
  cudaGetDevice(&tamm_device);
  if(iris_init(&argc, &argv, 1) == IRIS_SUCCESS) std::atexit([] { iris_finalize(); });
  if(tamm_device >= 0) cudaSetDevice(tamm_device);

  int ndevs = 0;
  iris_device_count(&ndevs);
  for(int d = 0; d < ndevs; ++d) {
    int    backend = -1;
    size_t size    = 0;
    if(iris_device_info(d, iris_backend, &backend, &size) == IRIS_SUCCESS && backend == iris_cuda)
      c.cuda_devs.push_back(d);
  }
  if(c.cuda_devs.empty()) {
    std::fprintf(stderr, "[TAMM] TAMM_IRIS_PERMUTE/TAMM_IRIS_BLOCK set but IRIS has no CUDA device (IRIS_ARCHS must "
                         "include cuda); using the direct GPU permute\n");
    return c;
  }
  // Load the launcher library's kernels into TAMM's context now (tamm_permute_host2cuda_preload,
  // gpu_permute_iris.host2cuda.cu): with IRIS_CUDA_PRIMARY_CONTEXT=1, a lazy load at the first
  // launch deadlocks against TAMM's blocked stream. IRIS has the library open already.
  if(const char* lib = std::getenv("IRIS_KERNEL_HOST2CUDA")) {
    void* h = dlopen(lib, RTLD_NOW | RTLD_NOLOAD);
    if(h == nullptr) h = dlopen(lib, RTLD_NOW);
    using PreloadFn = int (*)();
    auto preload    = h ? reinterpret_cast<PreloadFn>(dlsym(h, "tamm_permute_host2cuda_preload")) : nullptr;
    if(preload == nullptr || preload() != 0)
      std::fprintf(stderr, "[TAMM] TAMM_IRIS_PERMUTE: could not preload the permute kernels of %s\n",
                   lib);
  }
  c.enabled = true;
  return c;
}

const Config& config() {
  static const Config c = make_config();
  return c;
}

template<typename T>
void split_scale(T scale, double& re, double& im) {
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
bool scale_is_one(T scale) {
  if constexpr(permute_is_complex_v<T>) return scale.real() == 1 && scale.imag() == 0;
  else return scale == T{1};
}

// "tamm::kernels::gpu::iris_permute::permute_host2cuda<double, unsigned int>", spelled from the
// C++ types.
template<typename T, typename Idx>
const std::string& kernel_name() {
  static const std::string n =
    ::iris::template_kernel_name<T, Idx>("tamm::kernels::gpu::iris_permute::permute_host2cuda");
  return n;
}

[[noreturn]] void task_failed(const std::string& kname, int devno) {
  tamm_terminate("[TAMM] IRIS permute task failed: " + kname + " on IRIS device " +
                 std::to_string(devno));
}

// IRIS releases a submitted task itself (tasks are auto-released by default): its worker deletes
// it at the end of Worker::Execute, possibly after the submitting thread returned from the wait.
// So a submitted task must not be passed to iris_task_release: Platform::TaskRelease reads (and
// can write) the task object without holding a reference, which races with that delete and
// corrupted the heap (AddressSanitizer: heap-use-after-free in Platform::TaskRelease).
template<typename T, typename Idx>
iris_task make_task(int devno, const PermuteArgs<T>* argp) {
  // The launcher takes one pointer to the host-side arguments; IRIS copies the pointer value.
  void*     params[1] = {&argp};
  int       info[1]   = {sizeof(argp)};
  size_t    gws[3]    = {argp->total, 1, 1};
  iris_task task;
  iris_task_create(&task);
  iris_task_kernel(task, kernel_name<T, Idx>().c_str(), 1, nullptr, gws, nullptr, 1, params, info);
  iris_task_set_device(task, devno);
  return task;
}

// ---- async mode -------------------------------------------------------------------------------

// The two counters of one TAMM stream (gpu_permute_iris.hpp), in pinned, portable host memory so
// that both TAMM's primary context and IRIS's context can use them.
struct Lane {
  uint64_t* ready = nullptr;
  uint64_t* done  = nullptr;
  uint64_t  seq   = 0;
};

// The argument structs of in-flight tasks. A slot is reused only after its task completed.
struct Slot {
  iris_task task{};
  bool      busy  = false;
  int       devno = -1;
  alignas(16) unsigned char args[sizeof(PermuteArgs<std::complex<double>>)];
};

struct AsyncState {
  std::mutex                             mtx;
  std::unordered_map<cudaStream_t, Lane> lanes;
  std::array<Slot, 1024>                 ring;
  size_t                                 next = 0;

  Lane& lane(cudaStream_t s) {
    Lane& l = lanes[s];
    if(l.ready == nullptr) {
      void* mem = nullptr;
      if(cudaHostAlloc(&mem, 2 * sizeof(uint64_t), cudaHostAllocPortable | cudaHostAllocMapped) !=
         cudaSuccess)
        tamm_terminate("[TAMM] TAMM_IRIS_PERMUTE: cudaHostAlloc of the stream counters failed");
      l.ready  = static_cast<uint64_t*>(mem);
      l.done   = l.ready + 1;
      *l.ready = 0;
      *l.done  = 0;
    }
    return l;
  }

  // Waits for the slot's previous task and releases it.
  void retire(Slot& slot) {
    if(!slot.busy) return;
    const int rc = iris_task_wait(slot.task); // auto-released by IRIS (see make_task)
    slot.busy = false;
    if(rc != IRIS_SUCCESS) task_failed("permute_host2cuda", slot.devno);
  }

  void drain() {
    std::lock_guard<std::mutex> lk(mtx);
    for(Slot& s: ring) retire(s);
  }
};

AsyncState& async_state() {
  // Never destroyed: tasks may still reference slots while static destructors run. Drained at
  // exit (registered after IRIS's atexit, so it runs before iris_finalize).
  static AsyncState* st = [] {
    auto* p = new AsyncState;
    std::atexit([] { async_state().drain(); });
    return p;
  }();
  return *st;
}

template<typename T, typename Idx>
void submit_async(int devno, const PermuteArgs<T>& args, cudaStream_t stream) {
  const StreamMemOps& ops = stream_memops();
  AsyncState&         st  = async_state();
  std::lock_guard<std::mutex> lk(st.mtx);
  Lane&          l = st.lane(stream);
  const uint64_t s = ++l.seq;
  // The work queued so far on TAMM's stream is done when ready reaches s.
  if(ops.write64(stream, reinterpret_cast<CUdeviceptr>(l.ready), s, CU_STREAM_WRITE_VALUE_DEFAULT) !=
     CUDA_SUCCESS)
    tamm_terminate("[TAMM] TAMM_IRIS_PERMUTE: cuStreamWriteValue64 on TAMM's stream failed");

  Slot& slot = st.ring[st.next];
  st.next    = (st.next + 1) % st.ring.size();
  st.retire(slot);
  auto* argp  = new(slot.args) PermuteArgs<T>(args);
  argp->ready = l.ready;
  argp->done  = l.done;
  argp->seq   = s;
  slot.task   = make_task<T, Idx>(devno, argp);
  slot.devno  = devno;
  if(iris_task_submit(slot.task, devno, nullptr, /*sync=*/0) != IRIS_SUCCESS) {
    iris_task_release(slot.task);
    task_failed(kernel_name<T, Idx>(), devno);
  }
  slot.busy = true;
  // TAMM's later work waits for the permute.
  if(ops.wait64(stream, reinterpret_cast<CUdeviceptr>(l.done), s, CU_STREAM_WAIT_VALUE_GEQ) !=
     CUDA_SUCCESS)
    tamm_terminate("[TAMM] TAMM_IRIS_PERMUTE: cuStreamWaitValue64 on TAMM's stream failed");
}

// ---- sync mode --------------------------------------------------------------------------------

template<typename T, typename Idx>
void submit_sync(int devno, PermuteArgs<T>& args, cudaStream_t stream) {
  // The inputs are written by work queued on TAMM's stream.
  cudaStreamSynchronize(stream);
  iris_task task = make_task<T, Idx>(devno, &args);
  const int rc   = iris_task_submit(task, devno, nullptr, /*sync=*/1); // auto-released by IRIS
  if(rc != IRIS_SUCCESS) task_failed(kernel_name<T, Idx>(), devno);
}

template<typename T, typename Idx>
void submit(const Config& c, int devno, PermuteArgs<T>& args, cudaStream_t stream) {
  if(c.submit == Submit::async) submit_async<T, Idx>(devno, args, stream);
  else submit_sync<T, Idx>(devno, args, stream);
}

// ---- statistics (TAMM_IRIS_STATS=1) -----------------------------------------------------------

struct Stats {
  bool                enabled = env_is("TAMM_IRIS_STATS", "1");
  std::atomic<size_t> block_multiplies{0}, iris_blocks{0}, iris_tasks{0}, gemms{0}, permutes{0},
    iris_permutes{0};
  Stats() {
    if(enabled) std::atexit([] {
        const Stats& s = stats();
        std::fprintf(stderr,
                     "[TAMM] IRIS stats: block_multiply %zu (IRIS %zu in %zu tasks), gemm %zu, "
                     "permute %zu (IRIS %zu)\n",
                     s.block_multiplies.load(), s.iris_blocks.load(), s.iris_tasks.load(),
                     s.gemms.load(),
                     s.permutes.load(),
                     s.iris_permutes.load());
      });
  }
  static Stats& stats() {
    static Stats* s = new Stats; // never destroyed: read by the atexit handler
    return *s;
  }
};

} // namespace

void count_block_multiply(size_t ngemm) {
  Stats& s = Stats::stats();
  if(!s.enabled) return;
  s.block_multiplies.fetch_add(1, std::memory_order_relaxed);
  s.gemms.fetch_add(ngemm, std::memory_order_relaxed);
}

namespace {

void count_permute(bool iris) {
  Stats& s = Stats::stats();
  if(!s.enabled) return;
  s.permutes.fetch_add(1, std::memory_order_relaxed);
  if(iris) s.iris_permutes.fetch_add(1, std::memory_order_relaxed);
}

template<typename T>
bool permute_iris(T* out, const T* in, int ndim, const size_t* outDims, const int* perm, T scale,
                  bool accumulate, gpuStream_t& handle) {
  const Config& c = config();
  if(!c.enabled || !c.permute || ndim <= 0 || outDims == nullptr || perm == nullptr) return false;
  PermuteArgs<T> args{};
  args.meta  = permute_build_meta(ndim, outDims, perm);
  args.total = permute_total(ndim, outDims);
  if(args.total == 0 || args.total < c.min_elems) return false;
  // Pure copies stay a device memcpy (as in gpu::permute).
  if(!accumulate && scale_is_one(scale) && permute_is_identity(args.meta)) return false;

  int ordinal = 0;
  cudaGetDevice(&ordinal);
  if(ordinal < 0 || ordinal >= static_cast<int>(c.cuda_devs.size())) return false;

  args.out        = out;
  args.in         = in;
  args.accumulate = accumulate ? 1 : 0;
  split_scale(scale, args.scale_re, args.scale_im);

  const int devno = c.cuda_devs[ordinal];
  if(permute_meta_fits32(args.meta, args.total)) submit<T, uint32_t>(c, devno, args, handle.first);
  else submit<T, uint64_t>(c, devno, args, handle.first);
  return true;
}

template<typename T>
const std::string& block_kernel_name() {
  static const std::string n =
    ::iris::template_kernel_name<T>("tamm::kernels::gpu::iris_permute::block_multiply_host2cuda");
  return n;
}

} // namespace

int block_device() {
  const Config& c = config();
  if(!c.enabled || !c.block) return -1;
  int ordinal = 0;
  cudaGetDevice(&ordinal);
  if(ordinal < 0 || ordinal >= static_cast<int>(c.cuda_devs.size())) return -1;
  return c.cuda_devs[ordinal];
}

template<typename T>
void block_multiply(int devno, const BlockMultiplyArgs<T>& args, gpuStream_t& handle) {
  // The caller's earlier work on TAMM's stream (e.g. clearing the C buffers) comes first.
  cudaStreamSynchronize(handle.first);
  int                  state = completion_pending;
  BlockMultiplyArgs<T> a     = args;
  a.state                    = &state;
  // The launcher reads `a` only before it signals `state`.
  const BlockMultiplyArgs<T>* argp      = &a;
  void*                       params[1] = {&argp};
  int                         info[1]   = {sizeof(argp)};
  size_t                      gws[3]    = {1, 1, 1};
  iris_task                   task;
  iris_task_create(&task);
  iris_task_kernel(task, block_kernel_name<T>().c_str(), 1, nullptr, gws, nullptr, 1, params, info);
  iris_task_set_device(task, devno);
  // Asynchronous, and the task isn't touched again (released by IRIS; see CompletionState).
  if(iris_task_submit(task, devno, nullptr, /*sync=*/0) != IRIS_SUCCESS)
    task_failed(block_kernel_name<T>(), devno);
  const int rc = completion_wait(&state, 60, [devno] {
    std::fprintf(stderr, "[TAMM] still waiting for an IRIS block multiply task on IRIS device %d\n",
                 devno);
  });
  if(rc != completion_done) task_failed(block_kernel_name<T>(), devno);
  Stats& s = Stats::stats();
  if(s.enabled) {
    s.iris_blocks.fetch_add(args.nitems, std::memory_order_relaxed);
    s.iris_tasks.fetch_add(1, std::memory_order_relaxed);
  }
}

BatchLimits block_batch_limits() { return config().batch; }

template void block_multiply(int, const BlockMultiplyArgs<double>&, gpuStream_t&);
template void block_multiply(int, const BlockMultiplyArgs<std::complex<double>>&, gpuStream_t&);

template<typename T>
bool permute(T* out, const T* in, int ndim, const size_t* outDims, const int* perm, T scale,
             bool accumulate, gpuStream_t& handle) {
  const bool done = permute_iris<T>(out, in, ndim, outDims, perm, scale, accumulate, handle);
  count_permute(done);
  return done;
}

template bool permute(double*, const double*, int, const size_t*, const int*, double, bool,
                      gpuStream_t&);
template bool permute(float*, const float*, int, const size_t*, const int*, float, bool,
                      gpuStream_t&);
template bool permute(std::complex<double>*, const std::complex<double>*, int, const size_t*,
                      const int*, std::complex<double>, bool, gpuStream_t&);
template bool permute(std::complex<float>*, const std::complex<float>*, int, const size_t*,
                      const int*, std::complex<float>, bool, gpuStream_t&);

} // namespace tamm::kernels::gpu::iris_permute

#endif // USE_IRIS && USE_CUDA
