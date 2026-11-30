#pragma once
// 0-D single-zone cylinder: slider-crank geometry, valves, energy equation, wall heat loss.
#include "gas.hpp"
namespace phys {
struct CylinderParams {
    double bore = 0.075, stroke = 0.056, rod = 0.110, cr = 10.5;
    // Valve timing in crank deg of a 720 cycle, 0 = firing TDC.
    int nInt = 2, nEx = 2;   // valves per cylinder
    double intOpen = 345, intDur = 250, intLift = 0.0090, intDia = 0.030;
    double exOpen = 130, exDur = 250, exLift = 0.0085, exDia = 0.026;
    double cd = 0.7, hScale = 2.0, Twall = 450.0;
};

inline double valveArea(double ph, double open, double dur, double lmax, double dv, double cd, int n = 1) {
    const double s = std::fmod(ph - open + 1440.0, 720.0);
    if (s >= dur) return 0.0;
    const double l = lmax * std::pow(std::sin(kPi * s / dur), 2.0);
    return n * cd * std::min(kPi * dv * l, 0.25 * kPi * dv * dv);  // curtain vs throat limit
}

class Cylinder {
public:
    CylinderParams P;
    double Ap, Vc, m, mf = 0, mb = 0, T = kTamb, V, p = kPamb, pPeak = 0, sp = 2.0;   // sp: mean piston speed [m/s], set by engine

    explicit Cylinder(const CylinderParams& prm = {}) : P(prm) {
        Ap = 0.25 * kPi * P.bore * P.bore;
        Vc = Ap * P.stroke / (P.cr - 1.0);
        V = volume(0.0) + Ap * P.stroke * 0.5;
        m = kPamb * V / (kRair * T);
    }
    double volume(double thetaDeg) const {  // periodic in 360 deg
        const double th = thetaDeg * kPi / 180.0, a = 0.5 * P.stroke;
        const double x = a * std::cos(th) + std::sqrt(P.rod * P.rod - a * a * std::sin(th) * std::sin(th));
        return Vc + Ap * (P.rod + a - x);
    }
    double yb() const { return mb / m; }
    double R() const { return (1 - yb()) * kRair + yb() * kRburnt; }
    double cv() const { return (1 - yb()) * cvAir(T) + yb() * cvBurnt(T); }
    double gamma() const { return 1.0 + R() / cv(); }
    double airMass() const { return m - mf - mb; }

    void burn(double dmf) { mf -= dmf; mb += dmf * (1.0 + kAFRst); }  // fuel + consumed air -> products

    // mIn: signed intake flow into cylinder [kg/s] from reservoir (TIn, fuel fraction yfIn)
    // mOut: signed exhaust flow out of cylinder [kg/s]; hBack = specific enthalpy of back-flow
    // Qc: combustion heat released this step [J]
    void advance(double dt, double Vnew, double mIn, double TIn, double yfIn,
                 double mOut, double hBack, double Qc) {
        const double c_v = cv(), Rm = R(), cp = c_v + Rm;
        double dm = 0, dmf = 0, dmb = 0, dH = 0;
        auto out = [&](double o) { dm -= o; dmf -= o * mf / m; dmb -= o * mb / m; dH -= o * cp * T; };
        if (mIn >= 0) { dm += mIn; dmf += mIn * yfIn; dH += mIn * (cvAir(TIn) + kRair) * TIn; }
        else out(-mIn);
        if (mOut >= 0) out(mOut);
        else { dm -= mOut; dmb -= mOut; dH -= mOut * hBack; }
        const double Aw = 2 * Ap + kPi * P.bore * V / Ap;
        const double h = P.hScale * 3.26 * std::pow(P.bore, -0.2) * std::pow(p / 1e3, 0.8) * std::pow(T, -0.55) * std::pow(std::max(2.28 * sp, 1.0), 0.8);   // Woschni
        const double Qw = h * Aw * (T - P.Twall) * dt;
        const double dV = Vnew - V;
        // m cv dT = Q - p dV + sum(mdot h) - cv T dm
        T += (Qc - Qw - p * dV + dt * (dH - c_v * T * dm)) / (m * c_v);
        T = std::clamp(T, 200.0, 4500.0);
        m += dm * dt; mf = std::max(0.0, mf + dmf * dt); mb = std::max(0.0, mb + dmb * dt);
        V = Vnew;
        p = m * R() * T / V;
        pPeak = std::max(pPeak, p);
    }
};
}  // namespace phys