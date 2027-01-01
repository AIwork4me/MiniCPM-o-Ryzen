"""Author perf/op-trace.patch against a worktree that already has the compat patch staged.

Usage: python apply_optrace_edits.py <src-worktree>
Every replacement must match exactly once, so the patch is tied to de250a94.
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]) / "ggml/src/ggml-cuda/ggml-cuda.cu"
s = src.read_bytes().decode("utf-8")

BLOCK = r'''
// ---- M01-PERF op trace: env-gated HIP event timing. Off unless GGML_CUDA_OP_TRACE=<csv path>.
// Rows: one per eager ggml node (op/name/ne), per graph replay, per host<->device copy and per
// synchronize. gpu_us comes from two hipEvents on the node's stream; cpu0/cpu1 bracket the launch.
#include <chrono>
#include <list>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#include <cstring>
#pragma comment(lib, "dbghelp.lib")
#pragma comment(lib, "psapi.lib")

namespace optrace {

void install_crash_filter();

struct config_t {
    bool        on        = false;
    bool        graph_log = false;
    std::string path;
    config_t() {
        const char * e = std::getenv("GGML_CUDA_OP_TRACE");
        on = e && *e;
        if (on) {
            path = e;
        }
        graph_log = std::getenv("GGML_CUDA_GRAPH_TRACE") != nullptr;
    }
};

inline config_t & cfg() {
    static config_t c = [] { install_crash_filter(); return config_t(); }();
    return c;
}

struct rec {
    uint64_t    seq    = 0;
    int64_t     cpu0   = 0;
    int64_t     cpu1   = 0;
    cudaEvent_t ev0    = nullptr;
    cudaEvent_t ev1    = nullptr;
    const char * op    = "";
    const char * name  = "";
    int64_t      a     = 0;  // op-specific: ne0 / bytes / node count
    int64_t      b     = 0;
    int64_t      c     = 0;
    float        gpu_ms = -1.f;
    bool         ended  = false;
};

struct sink_t {
    std::mutex      m;
    FILE *          f      = nullptr;
    uint64_t        seq    = 0;
    uint64_t        rows   = 0;
    double          cpu_ms = 0;
    double          gpu_ms = 0;
    std::list<rec>   pending;  // nodes are stable: spans stay owned by their thread until end()
};
inline sink_t & sink() {
    static sink_t s;
    return s;
}

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// vendors/hip.h aliases Record/Synchronize/Destroy/CreateWithFlags but not Query/ElapsedTime.
inline cudaError_t query(cudaEvent_t e) {
#ifdef GGML_USE_HIP
    return hipEventQuery(e);
#else
    return cudaEventQuery(e);
#endif
}

inline cudaError_t elapsed(float * ms, cudaEvent_t a, cudaEvent_t b) {
#ifdef GGML_USE_HIP
    return hipEventElapsedTime(ms, a, b);
#else
    return cudaEventElapsedTime(ms, a, b);
#endif
}

inline void open_locked() {
    auto & s = sink();
    if (!s.f) {
        s.f = std::fopen(cfg().path.c_str(), "wb");
        if (s.f) {
            std::fprintf(s.f, "seq,t0_ns,t1_ns,op,name,a,b,c,gpu_us\n");
        }
    }
}

inline void write_locked(rec & r) {
    auto & s = sink();
    open_locked();
    if (s.f) {
        std::fprintf(s.f, "%llu,%lld,%lld,%s,%s,%lld,%lld,%lld,%.1f\n",
                     (unsigned long long) r.seq, (long long) r.cpu0, (long long) r.cpu1, r.op, r.name,
                     (long long) r.a, (long long) r.b, (long long) r.c, r.gpu_ms * 1000.f);
        if (++s.rows % 4096 == 0) {
            std::fflush(s.f);
        }
    }
    s.cpu_ms += double(r.cpu1 - r.cpu0) / 1e6;
    if (r.gpu_ms >= 0.f) {
        s.gpu_ms += r.gpu_ms;
    }
}

inline void finish_locked(rec & r) {
    CUDA_CHECK(elapsed(&r.gpu_ms, r.ev0, r.ev1));
    CUDA_CHECK(cudaEventDestroy(r.ev0));
    CUDA_CHECK(cudaEventDestroy(r.ev1));
    write_locked(r);
}

inline void resolve_ready_locked() {  // only spans whose end event already fired; never waits
    auto & s = sink();
    while (!s.pending.empty() && s.pending.front().ended && query(s.pending.front().ev1) == cudaSuccess) {
        finish_locked(s.pending.front());
        s.pending.pop_front();
    }
}

inline void resolve_ended_locked() {  // too many open spans: drain the finished ones, keep the rest in place
    auto & s = sink();
    for (auto it = s.pending.begin(); it != s.pending.end();) {
        if (it->ended) {
            CUDA_CHECK(cudaEventSynchronize(it->ev1));
            finish_locked(*it);
            it = s.pending.erase(it);
        } else {
            ++it;
        }
    }
}

inline bool capturing(cudaStream_t stream) {
#ifdef GGML_USE_HIP
    hipStreamCaptureStatus status;
    return hipStreamGetCaptureInfo(stream, &status, nullptr) == hipSuccess && status != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus status;
    return cudaStreamGetCaptureInfo(stream, &status, nullptr) == cudaSuccess && status != cudaStreamCaptureStatusNone;
#endif
}

// Start a timed span on `stream`; nullptr when inactive or the stream is capturing.
inline rec * begin(bool active, cudaStream_t stream, const char * op, const char * name, int64_t a, int64_t b, int64_t c) {
    if (!active || !cfg().on || capturing(stream)) {
        return nullptr;
    }
    auto & s = sink();
    std::lock_guard<std::mutex> lk(s.m);
    if (s.pending.size() >= 4096) {
        resolve_ended_locked();
    }
    s.pending.push_back(rec());
    rec & r = s.pending.back();
    r.seq = s.seq++;
    r.op = op;
    r.name = name;
    r.a = a;
    r.b = b;
    r.c = c;
    CUDA_CHECK(cudaEventCreateWithFlags(&r.ev0, 0));  // 0 = default, timing enabled
    CUDA_CHECK(cudaEventCreateWithFlags(&r.ev1, 0));
    CUDA_CHECK(cudaEventRecord(r.ev0, stream));
    r.cpu0 = now_ns();
    return &r;
}

inline void end(rec * r, cudaStream_t stream) {
    if (!r) {
        return;
    }
    r->cpu1 = now_ns();
    CUDA_CHECK(cudaEventRecord(r->ev1, stream));
    auto & s = sink();
    std::lock_guard<std::mutex> lk(s.m);
    r->ended = true;
    resolve_ready_locked();
}

inline void flush() {
    if (!cfg().on) {
        return;
    }
    auto & s = sink();
    std::lock_guard<std::mutex> lk(s.m);
    resolve_ended_locked();
    if (s.f) {
        std::fflush(s.f);
    }
}

inline void close_and_report() {
    if (!cfg().on) {
        return;
    }
    flush();
    auto & s = sink();
    std::lock_guard<std::mutex> lk(s.m);
    if (s.f) {
        std::fclose(s.f);
        s.f = nullptr;
    }
    GGML_LOG_INFO("%s: op trace rows=%llu cpu_launch_ms=%.1f gpu_ms=%.1f -> %s\n", __func__,
                  (unsigned long long) s.rows, s.cpu_ms, s.gpu_ms, cfg().path.c_str());
}

@@CRASH_BLOCK@@
// Graph capture/replay evidence: logged per capture and per replay when GGML_CUDA_GRAPH_TRACE is set.
inline void graph_note(const char * what, const void * key, const void * instance, uint64_t n) {
    if (!cfg().graph_log) {
        return;
    }
    GGML_LOG_INFO("optrace: graph %s key=%p instance=%p n=%llu t_ns=%lld\n", what, key, instance,
                  (unsigned long long) n, (long long) now_ns());
}

} // namespace optrace
// ---- end M01-PERF op trace ----
'''

CRASH_BLOCK = (Path(__file__).with_name("optrace_crash.inc")).read_text(encoding="utf-8")  # verbatim
BLOCK = BLOCK.replace("@@CRASH_BLOCK@@", CRASH_BLOCK)
ANCHOR = 'static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");\n'
assert s.count(ANCHOR) == 1
s = s.replace(ANCHOR, BLOCK + "\n" + ANCHOR)

def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)

# eager node launch
rep('''                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
''', '''                optrace::rec * optrace_r = optrace::begin(!use_cuda_graph, cuda_ctx->stream(), ggml_op_name(node->op), node->name,
                                                          node->ne[0], node->ne[1], node->ne[2]);
                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                optrace::end(optrace_r, cuda_ctx->stream());
                if (!ok) {
''')
# graph capture end
rep('''            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            ++cuda_ctx->graph_captures;
''', '''            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            ++cuda_ctx->graph_captures;
            optrace::graph_note("capture", graph_key, graph->graph, cgraph->n_nodes);
''')
# graph replay
rep('''        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
        ++cuda_ctx->graph_replays;
''', '''        // Launch graph
        optrace::rec * optrace_g = optrace::begin(true, cuda_ctx->stream(), "GRAPH_REPLAY", "", cgraph->n_nodes,
                                                  (int64_t) (uintptr_t) graph_key, 0);
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
        ++cuda_ctx->graph_replays;
        optrace::end(optrace_g, cuda_ctx->stream());
        optrace::graph_note("replay", graph_key, graph->instance, graph->n_stable_launches);
''')
# call-level span
rep('''    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    return GGML_STATUS_SUCCESS;
''', '''    optrace::rec * optrace_call = optrace::begin(!cuda_graph_update_required, cuda_ctx->stream(), "CALL", "",
                                                 cgraph->n_nodes, use_cuda_graph, cuda_graph_update_required);
    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
    optrace::end(optrace_call, cuda_ctx->stream());

    return GGML_STATUS_SUCCESS;
''')
# sync copies
rep('''    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
''', '''    ggml_cuda_set_device(ctx->device);
    optrace::rec * optrace_c = optrace::begin(true, cudaStreamPerThread, "COPY_H2D", tensor->name, (int64_t) size, 0, 0);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    optrace::end(optrace_c, cudaStreamPerThread);
''')
rep('''    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
''', '''    ggml_cuda_set_device(ctx->device);
    optrace::rec * optrace_c = optrace::begin(true, cudaStreamPerThread, "COPY_D2H", tensor->name, (int64_t) size, 0, 0);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    optrace::end(optrace_c, cudaStreamPerThread);
''')
# async copies
rep('''    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(''', '''    optrace::rec * optrace_c = optrace::begin(true, cuda_ctx->stream(), "COPY_H2D_ASYNC", tensor->name, (int64_t) size, 0, 0);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
    optrace::end(optrace_c, cuda_ctx->stream());
}

static void ggml_backend_cuda_get_tensor_async(''')
rep('''    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
''', '''    optrace::rec * optrace_c = optrace::begin(true, cuda_ctx->stream(), "COPY_D2H_ASYNC", tensor->name, (int64_t) size, 0, 0);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
    optrace::end(optrace_c, cuda_ctx->stream());
''')
# free: final report
rep('''static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
''', '''static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    optrace::close_and_report();
    delete cuda_ctx;
''')
# synchronize
rep('''    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}
''', '''    optrace::rec * optrace_s = optrace::begin(true, cuda_ctx->stream(), "SYNC", "", 0, 0, 0);
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    optrace::end(optrace_s, cuda_ctx->stream());
    optrace::flush();

    GGML_UNUSED(backend);
}
''')
src.write_bytes(s.encode("utf-8"))
print("optrace edits applied")
