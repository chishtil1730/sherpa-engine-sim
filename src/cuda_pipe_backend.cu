#include "cuda_pipe_backend.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>

namespace phys {
namespace {
__global__ void pipeSourcesKernel(int n, double dt, double gamma, double gasConstant,
                                  double hw, double Tw, const double* area,
                                  const double* packing, double* rho,
                                  double* momentum, double* energy) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;

    const double r = fmax(rho[k], 1.0e-3);
    const double u = momentum[k] / r;
    const double p = fmax((gamma - 1.0) * (energy[k] - 0.5 * momentum[k] * u), 500.0);

    if (hw > 0.0) {
        constexpr double pi = 3.14159265358979323846;
        const double diameter = sqrt(4.0 * area[k] / pi);
        const double temperature = p / (r * gasConstant);
        energy[k] += dt * hw * 4.0 / diameter * (Tw - temperature);
    }
    if (packing[k] > 0.0) momentum[k] /= 1.0 + packing[k] * dt;
}

bool ok(cudaError_t e) { return e == cudaSuccess; }
}

namespace {
// Persistent device buffers (grown on demand): no cudaMalloc/cudaFree per call.
//Getting device info and acting accordingly
struct Dev {
    double* p[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    std::size_t cap = 0;
    ~Dev() { for (double* q : p) if (q) cudaFree(q); }
    bool reserve(std::size_t n) {
        if (n <= cap) return true;
        for (double*& q : p) { if (q) cudaFree(q); q = nullptr; }
        cap = 0;
        for (double*& q : p) if (!ok(cudaMalloc(&q, n * sizeof(double)))) return false;
        cap = n; return true;
    }
};
}

bool cudaApplyPipeSources(int n, double dt, double gamma, double gasConstant,
                          double hw, double Tw, const double* area,
                          const double* packing, double* density,
                          double* momentum, double* energy) {
    if (n <= 0) return true;
    static thread_local Dev d;
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(double);
    if (!d.reserve(static_cast<std::size_t>(n))) return false;
    const double* src[5] = {area, packing, density, momentum, energy};
    for (int i = 0; i < 5; ++i)
        if (!ok(cudaMemcpy(d.p[i], src[i], bytes, cudaMemcpyHostToDevice))) return false;
    constexpr int threads = 128;
    pipeSourcesKernel<<<(n + threads - 1) / threads, threads>>>(
        n, dt, gamma, gasConstant, hw, Tw, d.p[0], d.p[1], d.p[2], d.p[3], d.p[4]);
    if (!ok(cudaGetLastError())) return false;
    return ok(cudaMemcpy(density, d.p[2], bytes, cudaMemcpyDeviceToHost)) &&
           ok(cudaMemcpy(momentum, d.p[3], bytes, cudaMemcpyDeviceToHost)) &&
           ok(cudaMemcpy(energy, d.p[4], bytes, cudaMemcpyDeviceToHost));
}
} // namespace phys