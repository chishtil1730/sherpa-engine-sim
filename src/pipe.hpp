#pragma once
// Quasi-1D Euler pipe: MUSCL(minmod)+HLL, Heun RK2 driven by Exhaust. Wall friction, wall heat loss, packing damping.
#include <vector>
#include <utility>
#include "gas.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#endif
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
    std::vector<double> Ac, Af, sigma, invV, invD, fourOverD;   // invV=1/(dx*Ac), invD=1/D
    std::vector<double> sr, su, sp, wr_, wu_, wp_;                              // limited slopes (scratch)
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
        invV.resize(N); invD.resize(N); fourOverD.resize(N); wr_.assign(N + 4, 1.0); wu_.assign(N + 4, 0.0); wp_.assign(N + 4, kPamb); sr.assign(N + 4, 0.0); su.assign(N + 4, 0.0); sp.assign(N + 4, 0.0);
        for (int k = 0; k < N; ++k) { const double D = std::sqrt(4.0 * Ac[k] / kPi); invV[k] = 1.0 / (dx * Ac[k]); invD[k] = 1.0 / D; fourOverD[k] = 4.0 / D; }
        U1 = U; dU.resize(N); dU1.resize(N); W.resize(N + 4); F.resize(N + 1);
    }
    // Reset to quiescent ambient gas (used by the watchdog after a numerical blow-up).
    void reset(double T0 = 500.0) { std::fill(U.begin(), U.end(), fromPrim({kPamb / (R * T0), 0.0, kPamb})); U1 = U; std::fill(F.begin(), F.end(), Cons{0, 0, 0}); }
    bool healthy() const {
        for (int k = 0; k < N + 4; ++k) { const Cons& c = U[k]; if (!(c.r > 1e-3 && c.r < 50.0) || !std::isfinite(c.m) || !std::isfinite(c.e) || c.e > 5e7 || std::fabs(c.m) > 2e4) return false; }
        return smax < 4000.0;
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
    void enforceAdmissible(Cons& u) const {   // comparisons are written so NaN and inf both fall into the repair branch
        if (!(u.r >= 1e-3 && u.r < 1e6)) u.r = std::isfinite(u.r) && u.r >= 1e6 ? 1e6 : 1e-3;
        if (!(std::fabs(u.m) < 1e12)) u.m = 0.0;
        const double kinetic = 0.5 * u.m * u.m / u.r, floorE = kinetic + 500.0 / (g - 1.0);
        if (!(u.e >= floorE && u.e < 1e15)) u.e = floorE;
    }
    Cons flux(const Prim& w) const {
        const double E = w.p / (g - 1.0) + 0.5 * w.r * w.u * w.u;
        return {w.r * w.u, w.r * w.u * w.u + w.p, w.u * (E + w.p)};
    }
    static double minmod(double a, double b) { return a * b <= 0 ? 0 : (std::fabs(a) < std::fabs(b) ? a : b); }
    Cons hll(const Prim& L, const Prim& Rr) const {
        const double ig = 1.0 / (g - 1.0);
        const double iL = 1.0 / L.r, iR = 1.0 / Rr.r;
        const double cL = std::sqrt(g * L.p * iL), cR = std::sqrt(g * Rr.p * iR);
        const double sL = std::min(L.u - cL, Rr.u - cR), sR = std::max(L.u + cL, Rr.u + cR);
        const double EL = L.p * ig + 0.5 * L.r * L.u * L.u, ER = Rr.p * ig + 0.5 * Rr.r * Rr.u * Rr.u;
        const double mL = L.r * L.u, mR = Rr.r * Rr.u;
        const Cons fL{mL, mL * L.u + L.p, L.u * (EL + L.p)}, fR{mR, mR * Rr.u + Rr.p, Rr.u * (ER + Rr.p)};
        if (sL >= 0) return fL;
        if (sR <= 0) return fR;
        const double d = 1.0 / (sR - sL);
        return {(sR * fL.r - sL * fR.r + sL * sR * (Rr.r - L.r)) * d, (sR * fL.m - sL * fR.m + sL * sR * (mR - mL)) * d,
                (sR * fL.e - sL * fR.e + sL * sR * (ER - EL)) * d};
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
        double sm = 1.0; const double gm1 = g - 1.0;
        for (int i = 0; i < N + 4; ++i) {
            const Cons& c = Us[i]; const double r = c.r > 1e-3 ? c.r : 1e-3, ir = 1.0 / r, u = c.m * ir;
            const double pr = gm1 * (c.e - 0.5 * c.m * u), pp = pr > 500.0 ? pr : 500.0;
            W[i] = {r, u, pp}; wr_[i] = r; wu_[i] = u; wp_[i] = pp;
            const double s = std::fabs(u) + std::sqrt(g * pp * ir); sm = s > sm ? s : sm;
        }
        smax = sm;
    }
    void leftValve(double mdot, double Tup) {
        const Prim& w = W[2]; const double fr = mdot / Af[0]; double h0, rj;
        if (mdot >= 0) { h0 = cp() * Tup; rj = w.p / (R * Tup); }
        else { h0 = cp() * w.p / (w.r * R) + 0.5 * w.u * w.u; rj = w.r; }
        F[0] = {fr, w.p + fr * fr / rj, fr * h0};
    }
#if defined(__AVX2__)
    // Limited slope of 4 consecutive cells: minmod(x[k]-x[k-1], x[k+1]-x[k]).
    static void vslope(const double* x, double* out) {
        const __m256d c = _mm256_loadu_pd(x), a = _mm256_sub_pd(c, _mm256_loadu_pd(x - 1)), b = _mm256_sub_pd(_mm256_loadu_pd(x + 1), c);
        const __m256d absMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFll));
        const __m256d pos = _mm256_cmp_pd(_mm256_mul_pd(a, b), _mm256_setzero_pd(), _CMP_GT_OQ);
        const __m256d aLess = _mm256_cmp_pd(_mm256_and_pd(a, absMask), _mm256_and_pd(b, absMask), _CMP_LT_OQ);
        _mm256_storeu_pd(out, _mm256_and_pd(pos, _mm256_blendv_pd(b, a, aLess)));
    }
    // HLL fluxes for 4 interior faces j..j+3 (MUSCL states, branch-free).
    void vfaces(int j) {
        const __m256d half = _mm256_set1_pd(0.5), rmin = _mm256_set1_pd(1e-3), pmin = _mm256_set1_pd(500.0), one = _mm256_set1_pd(1.0);
        const __m256d vg = _mm256_set1_pd(g), vig = _mm256_set1_pd(1.0 / (g - 1.0));
        const int c = j + 1;
        const __m256d Lr = _mm256_max_pd(_mm256_add_pd(_mm256_loadu_pd(&wr_[c]), _mm256_mul_pd(half, _mm256_loadu_pd(&sr[c]))), rmin);
        const __m256d Lu = _mm256_add_pd(_mm256_loadu_pd(&wu_[c]), _mm256_mul_pd(half, _mm256_loadu_pd(&su[c])));
        const __m256d Lp = _mm256_max_pd(_mm256_add_pd(_mm256_loadu_pd(&wp_[c]), _mm256_mul_pd(half, _mm256_loadu_pd(&sp[c]))), pmin);
        const __m256d Rr = _mm256_max_pd(_mm256_sub_pd(_mm256_loadu_pd(&wr_[c + 1]), _mm256_mul_pd(half, _mm256_loadu_pd(&sr[c + 1]))), rmin);
        const __m256d Ru = _mm256_sub_pd(_mm256_loadu_pd(&wu_[c + 1]), _mm256_mul_pd(half, _mm256_loadu_pd(&su[c + 1])));
        const __m256d Rp = _mm256_max_pd(_mm256_sub_pd(_mm256_loadu_pd(&wp_[c + 1]), _mm256_mul_pd(half, _mm256_loadu_pd(&sp[c + 1]))), pmin);
        const __m256d cL = _mm256_sqrt_pd(_mm256_div_pd(_mm256_mul_pd(vg, Lp), Lr)), cR = _mm256_sqrt_pd(_mm256_div_pd(_mm256_mul_pd(vg, Rp), Rr));
        const __m256d sL = _mm256_min_pd(_mm256_sub_pd(Lu, cL), _mm256_sub_pd(Ru, cR)), sR = _mm256_max_pd(_mm256_add_pd(Lu, cL), _mm256_add_pd(Ru, cR));
        const __m256d EL = _mm256_add_pd(_mm256_mul_pd(Lp, vig), _mm256_mul_pd(_mm256_mul_pd(half, Lr), _mm256_mul_pd(Lu, Lu)));
        const __m256d ER = _mm256_add_pd(_mm256_mul_pd(Rp, vig), _mm256_mul_pd(_mm256_mul_pd(half, Rr), _mm256_mul_pd(Ru, Ru)));
        const __m256d mL = _mm256_mul_pd(Lr, Lu), mR = _mm256_mul_pd(Rr, Ru);
        const __m256d fL1 = _mm256_add_pd(_mm256_mul_pd(mL, Lu), Lp), fR1 = _mm256_add_pd(_mm256_mul_pd(mR, Ru), Rp);
        const __m256d fL2 = _mm256_mul_pd(Lu, _mm256_add_pd(EL, Lp)), fR2 = _mm256_mul_pd(Ru, _mm256_add_pd(ER, Rp));
        const __m256d d = _mm256_div_pd(one, _mm256_sub_pd(sR, sL)), ss = _mm256_mul_pd(sL, sR);
        __m256d h0 = _mm256_mul_pd(_mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(sR, mL), _mm256_mul_pd(sL, mR)), _mm256_mul_pd(ss, _mm256_sub_pd(Rr, Lr))), d);
        __m256d h1 = _mm256_mul_pd(_mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(sR, fL1), _mm256_mul_pd(sL, fR1)), _mm256_mul_pd(ss, _mm256_sub_pd(mR, mL))), d);
        __m256d h2 = _mm256_mul_pd(_mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(sR, fL2), _mm256_mul_pd(sL, fR2)), _mm256_mul_pd(ss, _mm256_sub_pd(ER, EL))), d);
        const __m256d zero = _mm256_setzero_pd(), mLs = _mm256_cmp_pd(sL, zero, _CMP_GE_OQ), mRs = _mm256_cmp_pd(sR, zero, _CMP_LE_OQ);
        h0 = _mm256_blendv_pd(_mm256_blendv_pd(h0, mR, mRs), mL, mLs);
        h1 = _mm256_blendv_pd(_mm256_blendv_pd(h1, fR1, mRs), fL1, mLs);
        h2 = _mm256_blendv_pd(_mm256_blendv_pd(h2, fR2, mRs), fL2, mLs);
        alignas(32) double o0[4], o1[4], o2[4];
        _mm256_store_pd(o0, h0); _mm256_store_pd(o1, h1); _mm256_store_pd(o2, h2);
        for (int k = 0; k < 4; ++k) F[j + k] = {o0[k], o1[k], o2[k]};
    }
#endif
    void rhs(std::vector<Cons>& out) {   // F[0] (and F[N] unless open) are set by the caller
        int i = 2, j = 1; const int jEnd = N - 1;   // interior faces 1..N-1 (open-end face N handled below)
#if defined(__AVX2__)
        for (; i + 3 <= N + 1; i += 4) {
            vslope(&wr_[i], &sr[i]); vslope(&wu_[i], &su[i]); vslope(&wp_[i], &sp[i]);
        }
#endif
        for (; i <= N + 1; ++i) {   // MUSCL limited slopes, once per cell
            sr[i] = minmod(W[i].r - W[i - 1].r, W[i + 1].r - W[i].r);
            su[i] = minmod(W[i].u - W[i - 1].u, W[i + 1].u - W[i].u);
            sp[i] = minmod(W[i].p - W[i - 1].p, W[i + 1].p - W[i].p);
        }
#if defined(__AVX2__)
        for (; j + 3 <= jEnd; j += 4) vfaces(j);
#endif
        for (; j <= jEnd; ++j) {
            const int c = j + 1; Prim L, Rr;
            L.r = std::max(W[c].r + 0.5 * sr[c], 1e-3); L.u = W[c].u + 0.5 * su[c]; L.p = std::max(W[c].p + 0.5 * sp[c], 500.0);
            Rr.r = std::max(W[c + 1].r - 0.5 * sr[c + 1], 1e-3); Rr.u = W[c + 1].u - 0.5 * su[c + 1]; Rr.p = std::max(W[c + 1].p - 0.5 * sp[c + 1], 500.0);
            F[j] = hll(L, Rr);
        }
        if (open) {   // characteristic open end
            const int c = N + 1; Prim L;
            L.r = std::max(W[c].r + 0.5 * sr[c], 1e-3); L.u = W[c].u + 0.5 * su[c]; L.p = std::max(W[c].p + 0.5 * sp[c], 500.0);
            F[N] = hll(L, openEnd(L));
        }
        for (int k = 0; k < N; ++k) {
            const double s = invV[k]; const Prim& w = W[k + 2];
            out[k] = {-(Af[k + 1] * F[k + 1].r - Af[k] * F[k].r) * s,
                      -(Af[k + 1] * F[k + 1].m - Af[k] * F[k].m) * s + w.p * (Af[k + 1] - Af[k]) * s - friction * 0.5 * w.r * w.u * std::fabs(w.u) * invD[k],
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
            if (hw > 0) { const Prim w = toPrim(c); c.e += dt * hw * fourOverD[k] * (Tw - w.p / (w.r * R)); }
            if (sigma[k] > 0) c.m /= 1.0 + sigma[k] * dt;
        }
    }
};
}  // namespace phys