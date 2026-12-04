#pragma once
// Quasi-1D Euler pipe: MUSCL(minmod)+HLL, Heun RK2 driven by Exhaust. Wall friction, wall heat loss, packing damping.
#include <vector>
#include <utility>
#include "gas.hpp"
#ifdef SHERPA_HAS_CUDA
#include "cuda_pipe_backend.hpp"
#ifndef SHERPA_CUDA_MIN_CELLS
#define SHERPA_CUDA_MIN_CELLS 4096
#endif
#endif
namespace phys {
using Profile = std::vector<std::pair<double, double>>;   // (x [m], diameter [m])
class Pipe {
public:
    struct Cons { double r, m, e; };
    struct Prim { double r, u, p; };
    double g = 1.35, R = 288.0, friction = 0.03, hw = 0, Tw = 400, dx = 0, smax = 700.0;
    int N = 0; bool open = false;
    std::vector<double> Ac, Af, sigma;
    std::vector<Cons> U, U1, dU, dU1, F; std::vector<Prim> W;

    Pipe(const Profile& pf, double cell, double T0 = 500.0) {
        const double L = pf.back().first; N = (int)std::ceil(L / cell); dx = L / N;
        auto dia = [&](double x) {
            for (size_t i = 0; i + 1 < pf.size(); ++i) if (x <= pf[i + 1].first) {
                const double t = (x - pf[i].first) / (pf[i + 1].first - pf[i].first);
                return pf[i].second + t * (pf[i + 1].second - pf[i].second); }
            return pf.back().second; };
        auto area = [](double d) { return 0.25 * kPi * d * d; };
        Ac.resize(N); Af.resize(N + 1); sigma.assign(N, 0.0);
        for (int k = 0; k < N; ++k) Ac[k] = area(dia((k + 0.5) * dx));
        for (int j = 0; j <= N; ++j) Af[j] = area(dia(j * dx));
        U.assign(N + 4, fromPrim({kPamb / (R * T0), 0.0, kPamb}));
        U1 = U; dU.resize(N); dU1.resize(N); W.resize(N + 4); F.resize(N + 1);
    }
    double cp() const { return g * R / (g - 1.0); }
    double p0() const { return toPrim(U[2]).p; }
    double T0() const { const Prim w = toPrim(U[2]); return w.p / (w.r * R); }
    double hCell0() const { const Prim w = toPrim(U[2]); return cp() * w.p / (w.r * R) + 0.5 * w.u * w.u; }
    Prim toPrim(const Cons& c) const {
        const double r = std::max(c.r, 1e-3), u = c.m / r;
        return {r, u, std::max((g - 1.0) * (c.e - 0.5 * c.m * u), 500.0)};
    }
    Cons fromPrim(const Prim& w) const { return {w.r, w.r * w.u, w.p / (g - 1.0) + 0.5 * w.r * w.u * w.u}; }
    // Keep conservative states physically admissible after explicit RK stages.
    // The pressure floor is already used by toPrim(); enforce the matching
    // internal-energy floor here so invalid states cannot persist between stages.
    void enforceAdmissible(Cons& u) const {
        if (!std::isfinite(u.r) || u.r < 1e-3) u.r = 1e-3;
        if (!std::isfinite(u.m)) u.m = 0.0;
        const double kinetic = 0.5 * u.m * u.m / u.r;
        const double minInternal = 500.0 / (g - 1.0);
        if (!std::isfinite(u.e) || u.e < kinetic + minInternal)
            u.e = kinetic + minInternal;
    }
    Cons flux(const Prim& w) const {
        const double E = w.p / (g - 1.0) + 0.5 * w.r * w.u * w.u;
        return {w.r * w.u, w.r * w.u * w.u + w.p, w.u * (E + w.p)};
    }
    static double minmod(double a, double b) { return a * b <= 0 ? 0 : (std::fabs(a) < std::fabs(b) ? a : b); }
    Cons hll(const Prim& L, const Prim& Rr) const {
        const double cL = std::sqrt(g * L.p / L.r), cR = std::sqrt(g * Rr.p / Rr.r);
        const double sL = std::min(L.u - cL, Rr.u - cR), sR = std::max(L.u + cL, Rr.u + cR);
        const Cons fL = flux(L), fR = flux(Rr);
        if (sL >= 0) return fL;
        if (sR <= 0) return fR;
        const Cons uL = fromPrim(L), uR = fromPrim(Rr); const double d = 1.0 / (sR - sL);
        return {(sR * fL.r - sL * fR.r + sL * sR * (uR.r - uL.r)) * d, (sR * fL.m - sL * fR.m + sL * sR * (uR.m - uL.m)) * d,
                (sR * fL.e - sL * fR.e + sL * sR * (uR.e - uL.e)) * d};
    }
    // Characteristic open end: p = ambient; entropy from inside (outflow) or ambient (inflow); u from outgoing invariant.
    Prim openEnd(const Prim& wi) const {
        const double ci = std::sqrt(g * wi.p / wi.r);
        if (wi.u >= ci) return wi;
        Prim b; b.p = kPamb;
        b.r = wi.u >= 0 ? wi.r * std::pow(kPamb / wi.p, 1.0 / g) : kPamb / (R * kTamb);
        b.u = wi.u + 2.0 / (g - 1.0) * (ci - std::sqrt(g * kPamb / b.r));
        return b;
    }
    // Fill ghosts (right ghosts from neighbour pipe cells a,b, or open end if null), primitives, wave speed.
    void prep(std::vector<Cons>& Us, const Cons* a = nullptr, const Cons* b = nullptr) {
        Us[1] = Us[0] = Us[2]; open = !a;
        if (a) { Us[N + 2] = *a; Us[N + 3] = *b; } else Us[N + 2] = Us[N + 3] = Us[N + 1];
        double sm = 1.0;
        for (int i = 0; i < N + 4; ++i) { W[i] = toPrim(Us[i]); sm = std::max(sm, std::fabs(W[i].u) + std::sqrt(g * W[i].p / W[i].r)); }
        smax = sm;
    }
    void leftValve(double mdot, double Tup) {
        const Prim& w = W[2]; const double fr = mdot / Af[0]; double h0, rj;
        if (mdot >= 0) { h0 = cp() * Tup; rj = w.p / (R * Tup); }
        else { h0 = cp() * w.p / (w.r * R) + 0.5 * w.u * w.u; rj = w.r; }
        F[0] = {fr, w.p + fr * fr / rj, fr * h0};
    }
    void rhs(std::vector<Cons>& out) {   // F[0] (and F[N] unless open) are set by the caller
        for (int j = 1; j <= (open ? N : N - 1); ++j) {
            const int i = j + 1; Prim L, Rr;
            L.r = W[i].r + 0.5 * minmod(W[i].r - W[i - 1].r, W[i + 1].r - W[i].r);
            L.u = W[i].u + 0.5 * minmod(W[i].u - W[i - 1].u, W[i + 1].u - W[i].u);
            L.p = W[i].p + 0.5 * minmod(W[i].p - W[i - 1].p, W[i + 1].p - W[i].p);
            L.r = std::max(L.r, 1e-3); L.p = std::max(L.p, 500.0);
            if (j == N) { F[N] = hll(L, openEnd(L)); break; }
            Rr.r = W[i + 1].r - 0.5 * minmod(W[i + 1].r - W[i].r, W[i + 2].r - W[i + 1].r);
            Rr.u = W[i + 1].u - 0.5 * minmod(W[i + 1].u - W[i].u, W[i + 2].u - W[i + 1].u);
            Rr.p = W[i + 1].p - 0.5 * minmod(W[i + 1].p - W[i].p, W[i + 2].p - W[i + 1].p);
            Rr.r = std::max(Rr.r, 1e-3); Rr.p = std::max(Rr.p, 500.0);
            F[j] = hll(L, Rr);
        }
        for (int k = 0; k < N; ++k) {
            const double s = 1.0 / (dx * Ac[k]), D = std::sqrt(4.0 * Ac[k] / kPi); const Prim& w = W[k + 2];
            out[k] = {-(Af[k + 1] * F[k + 1].r - Af[k] * F[k].r) * s,
                      -(Af[k + 1] * F[k + 1].m - Af[k] * F[k].m) * s + w.p * (Af[k + 1] - Af[k]) * s - friction * 0.5 * w.r * w.u * std::fabs(w.u) / D,
                      -(Af[k + 1] * F[k + 1].e - Af[k] * F[k].e) * s};
        }
    }
    void predict(double dt) {
        for (int k = 0; k < N; ++k) {
            const Cons& u = U[k + 2]; const Cons& d = dU[k]; Cons& next = U1[k + 2];
            next = {u.r + dt * d.r, u.m + dt * d.m, u.e + dt * d.e};
            enforceAdmissible(next);
        }
    }
    void correct(double dt) {
        for (int k = 0; k < N; ++k) {
            const Cons& a = U1[k + 2]; const Cons& d = dU1[k]; Cons& u = U[k + 2];
            u = {0.5 * (u.r + a.r + dt * d.r),
                 0.5 * (u.m + a.m + dt * d.m),
                 0.5 * (u.e + a.e + dt * d.e)};
            enforceAdmissible(u);
        }
    }
    void sources(double dt) {   // wall heat transfer + acoustic packing damping (operator split)
#ifdef SHERPA_HAS_CUDA
        // Tiny grids are far faster on the CPU: a GPU round trip per call would stall the
        // audio/UI threads (the cause of the black screen). Offload only large pipes.
        if (N >= SHERPA_CUDA_MIN_CELLS) {
        // This optional path parallelises the independent per-cell source terms.
        // Keep the authoritative Pipe state on the host; on any CUDA runtime error,
        // transparently execute the original CPU implementation below.
        std::vector<double> rho(N), momentum(N), energy(N);
        for (int k = 0; k < N; ++k) {
            const Cons& c = U[k + 2];
            rho[k] = c.r; momentum[k] = c.m; energy[k] = c.e;
        }
        if (cudaApplyPipeSources(N, dt, g, R, hw, Tw, Ac.data(), sigma.data(),
                                 rho.data(), momentum.data(), energy.data())) {
            for (int k = 0; k < N; ++k) U[k + 2] = {rho[k], momentum[k], energy[k]};
            return;
        }
        }
#endif
        for (int k = 0; k < N; ++k) {
            Cons& c = U[k + 2];
            if (hw > 0) { const Prim w = toPrim(c); c.e += dt * hw * 4.0 / std::sqrt(4.0 * Ac[k] / kPi) * (Tw - w.p / (w.r * R)); }
            if (sigma[k] > 0) c.m /= 1.0 + sigma[k] * dt;
        }
    }
};
}  // namespace phys