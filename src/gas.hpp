#pragma once
// Gas properties + orifice flow. Simplified: T-dependent cv, 2-species mix (fresh air / burnt gas).
#include <algorithm>
#include <cmath>
namespace phys {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kPamb = 101325.0, kTamb = 300.0;
    constexpr double kRair = 287.0, kRburnt = 289.0;
    constexpr double kLHV = 44.0e6;   // J/kg gasoline
    constexpr double kAFRst = 14.7;   // stoichiometric air/fuel

    inline double cvAir(double T)   { return 718.0 + 0.15 * (std::max(T, 200.0) - 300.0); }
    inline double cvBurnt(double T) { return 780.0 + 0.30 * (std::max(T, 200.0) - 300.0); }

    // Mass flow (kg/s) from upstream (p0,T0) to downstream p1 through effective area A. Requires p0>=p1.
    inline double orifice(double A, double p0, double T0, double p1, double g, double R) {
        static thread_local double gMemo = 0.0, critMemo = 0.0;   // critical pressure ratio depends only on gamma
        if (g != gMemo) { gMemo = g; critMemo = std::pow(2.0 / (g + 1.0), g / (g - 1.0)); }
        const double pr = std::max(p1 / p0, critMemo);  // choked below critical ratio
        const double a = std::pow(pr, 1.0 / g);          // pr^(2/g) = a*a, pr^((g+1)/g) = pr*a
        const double psi = std::sqrt(2.0 * g / (g - 1.0) * (a * a - pr * a));
        const double reg = std::min(1.0, (1.0 - p1 / p0) / 0.05);   // linearise near dp=0: sqrt slope chatters the explicit coupling
        return A * p0 / std::sqrt(R * T0) * psi * reg;
    }
    // Signed flow a -> b (negative means b -> a).
    inline double signedFlow(double A, double pa, double Ta, double ga, double Ra,
                             double pb, double Tb, double gb, double Rb) {
        return pa >= pb ? orifice(A, pa, Ta, pb, ga, Ra) : -orifice(A, pb, Tb, pa, gb, Rb);
    }
}  // namespace phys