#pragma once

// Optional CUDA implementation of the exhaust-pipe source-term operator.
// The public interface deliberately uses plain host arrays so the physics
// headers remain independent of CUDA headers and nvcc.
namespace phys {
    bool cudaApplyPipeSources(int n, double dt, double gamma, double gasConstant,
                              double wallHeatTransfer, double wallTemperature,
                              const double* area, const double* packing,
                              double* density, double* momentum, double* energy);
}
