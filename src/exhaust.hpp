#pragma once
// Exhaust network: one primary pipe per cylinder -> collector (+cones, chamber, tail) -> open end.
#include <algorithm>
#include "pipe.hpp"
namespace phys {
class Exhaust {
public:
    std::vector<Pipe> pri;
    Pipe col;
    double mEnd = 0, uEnd = 0, tailDia;

    Exhaust(int nCyl, const Profile& primary, const Profile& collector, double cell, double tailD)
        : col(collector, cell), tailDia(tailD) {
        pri.reserve(nCyl);
        for (int i = 0; i < nCyl; ++i) pri.emplace_back(primary, cell);
        for (auto& p : pri) ptrs.push_back(&p);
        ptrs.push_back(&col);
    }
    Exhaust(const Exhaust&) = delete;
    Exhaust& operator=(const Exhaust&) = delete;
    bool healthy() const { for (const Pipe* p : ptrs) if (!p->healthy()) return false; return std::isfinite(mEnd) && std::isfinite(uEnd); }
    void reset() { for (Pipe* p : ptrs) p->reset(); mEnd = uEnd = 0; }
    double maxSpeed() const { double s = col.smax; for (const auto& p : pri) s = std::max(s, p.smax); return s; }
    double dxMin() const { double d = col.dx; for (const auto& p : pri) d = std::min(d, p.dx); return d; }
    void setLoss(double hw, double Tw, double friction, double packing) {
        double amin = 1e9; for (double a : col.Ac) amin = std::min(amin, a);
        for (int k = 0; k < col.N; ++k) col.sigma[k] = col.Ac[k] > 2.0 * amin ? packing : 0.0;
        for (Pipe* p : ptrs) { p->hw = hw; p->Tw = Tw; p->friction = friction; }
    }
    // mdot[i]: kg/s from cylinder i's valve into primary i; Tc[i]: cylinder gas temperature
    void step(double dt, const std::vector<double>& mdot, const std::vector<double>& Tc) {
        double mAcc = 0;
        for (int stage = 0; stage < 2; ++stage) {
            auto& Uc = stage ? col.U1 : col.U;
            col.prep(Uc);
            Pipe::Cons sum{0, 0, 0}; double Asum = 0;
            for (size_t i = 0; i < pri.size(); ++i) {
                Pipe& p = pri[i];
                p.prep(stage ? p.U1 : p.U, &Uc[2], &Uc[3]);
                p.leftValve(mdot[i], Tc[i]);
                const Pipe::Cons fj = p.hll(p.W[p.N + 1], col.W[2]);
                p.F[p.N] = fj;
                const double a = p.Af[p.N];
                sum.r += a * fj.r; sum.m += a * fj.m; sum.e += a * fj.e; Asum += a;
            }
            const double A0 = col.Af[0];
            col.F[0] = {sum.r / A0, (sum.m + col.W[2].p * (A0 - Asum)) / A0, sum.e / A0};
            mAcc += 0.5 * col.F[col.N].r * col.Af[col.N];
            for (Pipe* p : ptrs) p->rhs(stage ? p->dU1 : p->dU);
            for (Pipe* p : ptrs) stage ? p->correct(dt) : p->predict(dt);
        }
        for (Pipe* p : ptrs) p->sources(dt);
        (void)mAcc;   // boundary flux is grid-noisy: radiate from the smooth last-cell mass flow instead
        mEnd = 0; for (int k = 1; k <= 3; ++k) mEnd += col.U[col.N + 2 - k].m * col.Ac[col.N - k] / 3.0;   // last 3 cells
        uEnd = col.W[col.N + 1].u;
    }
private:
    std::vector<Pipe*> ptrs;
};
}  // namespace phys