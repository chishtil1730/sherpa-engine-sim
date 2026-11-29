#pragma once
// Quasi-1D compressible Euler pipe (variable area, wall friction).
// MUSCL (minmod) + HLL flux + Heun RK2. Left = valve boundary (mass flux imposed), right = open end.
#include <vector>
#include <utility>
#include "gas.hpp"
namespace phys {
class Pipe {
public:
    struct Cons { double r, m, e; };
    struct Prim { double r, u, p; };
    double g = 1.35, R = 288.0, friction = 0.03, dx = 0, mEnd = 0, smax = 700.0;
    int N = 0;

    // profile: (x [m], diameter [m]) breakpoints, linearly interpolated. cell: target cell size [m].
    Pipe(const std::vector<std::pair<double, double>>& profile, double cell, double T0 = 500.0) {
        const double L = profile.back().first;
        N = (int)std::ceil(L / cell); dx = L / N;
        auto dia = [&](double x) {
            for (size_t i = 0; i + 1 < profile.size(); ++i)
                if (x <= profile[i + 1].first) {
                    const double t = (x - profile[i].first) / (profile[i + 1].first - profile[i].first);
                    return profile[i].second + t * (profile[i + 1].second - profile[i].second);
                }
            return profile.back().second;
        };
        auto area = [](double d) { return 0.25 * kPi * d * d; };
        Ac.resize(N); Af.resize(N + 1);
        for (int k = 0; k < N; ++k) Ac[k] = area(dia((k + 0.5) * dx));
        for (int j = 0; j <= N; ++j) Af[j] = area(dia(j * dx));
        U.assign(N + 4, fromPrim({kPamb / (R * T0), 0.0, kPamb}));
        U1 = U; dU.resize(N); dU1.resize(N); W.resize(N + 4); F.resize(N + 1);
    }
    double p0() const { return toPrim(U[2]).p; }
    double T0() const { const Prim w = toPrim(U[2]); return w.p / (w.r * R); }
    double hCell0() const { const Prim w = toPrim(U[2]); return cp() * w.p / (w.r * R) + 0.5 * w.u * w.u; }
    double maxSpeed() const { return smax; }
    // UI helper: absolute pressure [bar] and diameter [mm] per cell
    void profile(std::vector<float>& pbar, std::vector<float>& dmm) const {
        pbar.resize(N); dmm.resize(N);
        for (int k = 0; k < N; ++k) {
            pbar[k] = (float)(toPrim(U[k + 2]).p * 1e-5);
            dmm[k] = (float)(std::sqrt(4.0 * Ac[k] / kPi) * 1e3);
        }
    }

    // mdot: kg/s from valve into pipe (signed), Tup: gas temperature of the valve side when mdot>0
    void step(double dt, double mdot, double Tup) {
        double m1, m2;
        rhs(U, dU, mdot, Tup, m1);
        U1 = U;
        for (int k = 0; k < N; ++k) add(U1[k + 2], U[k + 2], dU[k], dt);
        rhs(U1, dU1, mdot, Tup, m2);
        for (int k = 0; k < N; ++k) {
            Cons a = U1[k + 2]; add(a, a, dU1[k], dt);
            Cons& u = U[k + 2];
            u = {0.5 * (u.r + a.r), 0.5 * (u.m + a.m), 0.5 * (u.e + a.e)};
            if (u.r < 1e-3) u.r = 1e-3;
        }
        mEnd = 0.5 * (m1 + m2);
    }

private:
    std::vector<double> Ac, Af;
    std::vector<Cons> U, U1, dU, dU1, F;
    std::vector<Prim> W;

    double cp() const { return g * R / (g - 1.0); }
    static void add(Cons& o, const Cons& u, const Cons& d, double dt) {
        o = {u.r + dt * d.r, u.m + dt * d.m, u.e + dt * d.e};
    }
    Prim toPrim(const Cons& c) const {
        const double r = std::max(c.r, 1e-3), u = c.m / r;
        return {r, u, std::max((g - 1.0) * (c.e - 0.5 * c.m * u), 500.0)};
    }
    Cons fromPrim(const Prim& w) const { return {w.r, w.r * w.u, w.p / (g - 1.0) + 0.5 * w.r * w.u * w.u}; }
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
        const Cons uL = fromPrim(L), uR = fromPrim(Rr);
        const double d = 1.0 / (sR - sL);
        return {(sR * fL.r - sL * fR.r + sL * sR * (uR.r - uL.r)) * d,
                (sR * fL.m - sL * fR.m + sL * sR * (uR.m - uL.m)) * d,
                (sR * fL.e - sL * fR.e + sL * sR * (uR.e - uL.e)) * d};
    }
    void rhs(std::vector<Cons>& Us, std::vector<Cons>& out, double mdot, double Tup, double& mRight) {
        Us[1] = Us[0] = Us[2];
        {   // open end: pressure-release ghost (mirrored pressure -> p* = ambient)
            const Prim w = toPrim(Us[N + 1]);
            Prim gh; gh.p = std::max(2.0 * kPamb - w.p, 2000.0); gh.u = w.u;
            gh.r = w.u >= 0 ? w.r * std::pow(gh.p / w.p, 1.0 / g) : gh.p / (R * kTamb);
            Us[N + 2] = Us[N + 3] = fromPrim(gh);
        }
        double sm = 1.0;
        for (int i = 0; i < N + 4; ++i) {
            W[i] = toPrim(Us[i]);
            sm = std::max(sm, std::fabs(W[i].u) + std::sqrt(g * W[i].p / W[i].r));
        }
        smax = sm;
        {   // left face: valve flux
            const Prim& w = W[2];
            const double fr = mdot / Af[0];
            double h0, rj;
            if (mdot >= 0) { h0 = cp() * Tup; rj = w.p / (R * Tup); }
            else { h0 = cp() * w.p / (w.r * R) + 0.5 * w.u * w.u; rj = w.r; }
            F[0] = {fr, w.p + fr * fr / rj, fr * h0};
        }
        for (int j = 1; j <= N; ++j) {
            const int i = j + 1;
            Prim L, Rr;
            L.r = W[i].r + 0.5 * minmod(W[i].r - W[i - 1].r, W[i + 1].r - W[i].r);
            L.u = W[i].u + 0.5 * minmod(W[i].u - W[i - 1].u, W[i + 1].u - W[i].u);
            L.p = W[i].p + 0.5 * minmod(W[i].p - W[i - 1].p, W[i + 1].p - W[i].p);
            Rr.r = W[i + 1].r - 0.5 * minmod(W[i + 1].r - W[i].r, W[i + 2].r - W[i + 1].r);
            Rr.u = W[i + 1].u - 0.5 * minmod(W[i + 1].u - W[i].u, W[i + 2].u - W[i + 1].u);
            Rr.p = W[i + 1].p - 0.5 * minmod(W[i + 1].p - W[i].p, W[i + 2].p - W[i + 1].p);
            L.r = std::max(L.r, 1e-3); Rr.r = std::max(Rr.r, 1e-3);
            L.p = std::max(L.p, 500.0); Rr.p = std::max(Rr.p, 500.0);
            F[j] = hll(L, Rr);
        }
        mRight = F[N].r * Af[N];
        for (int k = 0; k < N; ++k) {
            const double s = 1.0 / (dx * Ac[k]);
            const Prim& w = W[k + 2];
            const double D = std::sqrt(4.0 * Ac[k] / kPi);
            out[k] = {-(Af[k + 1] * F[k + 1].r - Af[k] * F[k].r) * s,
                      -(Af[k + 1] * F[k + 1].m - Af[k] * F[k].m) * s + w.p * (Af[k + 1] - Af[k]) * s
                          - friction * 0.5 * w.r * w.u * std::fabs(w.u) / D,
                      -(Af[k + 1] * F[k + 1].e - Af[k] * F[k].e) * s};
        }
    }
};
}  // namespace phys