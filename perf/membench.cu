// Minimal HIP bandwidth probe for the 8060S (gfx1151) unified-memory setup.
// Measures device-to-device copy, a pure-read reduction kernel, and host<->device
// copies on the same stream the engine uses. No model involved.
//
//   hipcc -O2 -o membench.exe perf/membench.cu   (inside the vcvars64 shell)
//   membench.exe [MiB]
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::fprintf(stderr, "%s -> %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)

__global__ void read_kernel(const float4 * __restrict__ src, float * out, size_t n4) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    float acc = 0.f;
    for (size_t k = i; k < n4; k += stride) {
        float4 v = src[k];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5678f) out[0] = acc;  // never true; keeps the loads alive
}

__global__ void write_kernel(float4 * __restrict__ dst, size_t n4) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t k = i; k < n4; k += stride) dst[k] = make_float4(1.f, 2.f, 3.f, 4.f);
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // a crash must not swallow the lines printed so far
    const size_t mib = argc > 1 ? (size_t) std::atoi(argv[1]) : 1024;
    const size_t bytes = mib << 20;
    const size_t n4 = bytes / sizeof(float4);
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 0));
    std::printf("device=%s gcn=%s integrated=%d cu=%d\n", prop.name, prop.gcnArchName, prop.integrated, prop.multiProcessorCount);
    void * a = nullptr, * b = nullptr, * h = nullptr; float * out = nullptr;
    CK(hipMalloc(&a, bytes)); CK(hipMalloc(&b, bytes)); CK(hipHostMalloc(&h, bytes, hipHostMallocDefault)); CK(hipMalloc(&out, 4));
    CK(hipMemset(a, 1, bytes)); CK(hipMemset(b, 0, bytes));
    const int reps = 8;
    auto bench = [&](const char * name, auto fn) {
        fn();  // warm
        CK(hipDeviceSynchronize());
        const double t0 = now_ms();
        for (int r = 0; r < reps; ++r) fn();
        CK(hipDeviceSynchronize());
        const double ms = (now_ms() - t0) / reps;
        std::printf("%-22s %8.2f ms  %8.2f GB/s\n", name, ms, bytes / (ms * 1e6));
    };
    bench("memcpy D2D", [&] { CK(hipMemcpy(b, a, bytes, hipMemcpyDeviceToDevice)); });
    bench("kernel read", [&] { read_kernel<<<prop.multiProcessorCount * 8, 256>>>((const float4 *) a, out, n4); });
    bench("kernel write", [&] { write_kernel<<<prop.multiProcessorCount * 8, 256>>>((float4 *) b, n4); });
    bench("memcpy H2D (pinned)", [&] { CK(hipMemcpy(b, h, bytes, hipMemcpyHostToDevice)); });
    bench("memcpy D2H (pinned)", [&] { CK(hipMemcpy(h, a, bytes, hipMemcpyDeviceToHost)); });
    std::vector<char> page(bytes);  // pageable host memory: what the engine's CPU tensors use
    bench("memcpy H2D (pageable)", [&] { CK(hipMemcpy(b, page.data(), bytes, hipMemcpyHostToDevice)); });
    bench("memcpy D2H (pageable)", [&] { CK(hipMemcpy(page.data(), a, bytes, hipMemcpyDeviceToHost)); });
    // small transfers like the per-token logits / embedding copies
    for (size_t kb : {16, 256, 4096}) {
        const size_t n = kb << 10;
        auto small = [&](hipMemcpyKind k) {
            const double t0 = now_ms();
            for (int r = 0; r < 200; ++r) {
                if ((k == hipMemcpyHostToDevice ? hipMemcpy(b, h, n, k) : hipMemcpy(h, a, n, k)) != hipSuccess) return 0.0;
            }
            hipDeviceSynchronize();
            return (now_ms() - t0) / 200;
        };
        std::printf("small %-6zu KiB  H2D %7.3f ms  D2H %7.3f ms\n", kb, small(hipMemcpyHostToDevice), small(hipMemcpyDeviceToHost));
    }
    CK(hipFree(a)); CK(hipFree(b)); CK(hipHostFree(h)); CK(hipFree(out));
    return 0;
}
