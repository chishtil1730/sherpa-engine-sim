#pragma once
// Multi-cylinder engine: 0-D cylinders + intake plenum + 1-D exhaust, free-running crank, ECU, and a physical sound chain
// (exhaust monopole + intake mouth + jet turbulence + block resonance + valve ticks), oversampled with a FIR decimator.
#include <atomic>
#include <cstdint>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include "cylinder.hpp"
#include "exhaust.hpp"
namespace phys {
struct Structure {
    std::vector<double> offsets{0, 270};          // firing offsets [deg of 720]
    CylinderParams cyl{0.080, 0.0686, 0.1155, 11.5};
    double thrDia = 0.045, plenumL = 3.0, inertia = 0.08, micDistance = 1.0;
    double priDia = 0.040, priL = 0.45, colDia = 0, colL = 0.2, coneL = 0.1, chamDia = 0, chamL = 0.3, tailDia = 0, tailL = 0.4;   // 0 = auto
    double runnerL = 0.10, runnerDia = 0, portCc = 300;   // intake runner (lumped inertance + port volume); runnerL<=0 = direct plenum feed. dia 0 = auto
    // Per-bike powertrain configuration. Ratios are listed from 1st gear upward.
    double vehicleMass = 200.0, riderMass = 75.0, tyreRadius = 0.31, primaryRatio = 1.85, finalRatio = 2.80;
    double drivetrainEfficiency = 0.92, wheelInertia = 1.2, rollingResistance = 0.015, aeroCdA = 0.65;
    bool firstGearNeutralPattern = false; // false: N-1-2...; true: 1-N-2...
    std::vector<double> gearRatios{2.60, 1.85, 1.45, 1.20, 1.04, 0.92};
    int os = 2; double cell = 0.02;
    double D_run() const { return runnerDia > 0 ? runnerDia : 0.58 * cyl.bore; }
    double D_col() const { return colDia > 0 ? colDia : priDia * std::sqrt((double)offsets.size()) * 0.8; }
    double D_cham() const { return chamDia > 0 ? chamDia : 2.5 * D_col(); }
    double D_tail() const { return tailDia > 0 ? tailDia : 0.9 * D_col(); }
};
struct Controls {
    double throttle = 0.7, sparkBTDC = 28, afr = 13.5, burnDur = 65, wiebeM = 2.0, combEff = 0.9;
    double holdRpm = 0, idleRpm = 1100; bool starter = false, autoRevving = false, ignitionOn = false;
    // Powertrain is opt-in so the original engine-only/dyno workflow is unchanged.
    bool powertrainEnabled = false, automaticTransmission = false;
    int gear = 0;                    // 0 = neutral, 1..N = forward gears
    double clutch = 1.0;             // 1 = disengaged, 0 = fully engaged
    double rpmLimit = 12500, rpmWarning = 12000, rpmRecovery = 12200;
    double stallRpm = 450, shiftUpRpm = 9500, shiftDownRpm = 3500;
    bool limiterActive = false, stalled = false, overRev = false;
    double packing = 150, friction = 0.03, hw = 80;
    double exhGain = 1, jetGain = 1, blockGain = 1, intakeGain = 1, tickGain = 1, popGain = 1, gain = 0.02;
};
// Deterministic automatic gearbox decision helper, shared by simulation and tests.
inline int automaticGearStep(int gear, int gearCount, double throttle, double rpm,
                             double idleRpm, double shiftUpRpm, double shiftDownRpm,
                             double dt, double& shiftTimer) {
    shiftTimer = std::max(0.0, shiftTimer - dt);
    if (gear <= 0) {
        if (throttle > 0.05 && gearCount > 0) { shiftTimer = 0.35; return 1; }
        return 0;
    }
    if (shiftTimer > 0.0) return gear;
    if (throttle > 0.05 && rpm >= shiftUpRpm && gear < gearCount) {
        shiftTimer = 0.35;
        return gear + 1;
    }
    if (rpm <= shiftDownRpm) {
        if (gear > 1) { shiftTimer = 0.35; return gear - 1; }
        if (gear == 1 && throttle <= 0.05 && rpm <= std::max(shiftDownRpm, idleRpm * 1.25)) {
            shiftTimer = 0.0;
            return 0;
        }
    }
    return gear;
}
struct Reso {   // 2nd-order resonator (impulse-response form)
    double a1 = 0, a2 = 0, y1 = 0, y2 = 0;
    void set(double f, double Q, double fs) { const double r = std::exp(-kPi * f / Q / fs); a1 = 2 * r * std::cos(2 * kPi * f / fs); a2 = -r * r; }
    double step(double x) { const double y = x + a1 * y1 + a2 * y2; y2 = y1; y1 = y; return y; }
};
class Engine {
public:
    Controls ctl; CylinderParams cp;   // cp declared before fs/fo (init order)
    double pPeakCyl = 0, mEndOut = 0; long pops = 0;
    Engine(double fs_, const Structure& s) : cp(s.cyl), S(s), fs(fs_), fo(fs_ * s.os),
        ex((int)s.offsets.size(), {{0, s.priDia}, {s.priL, s.priDia}}, colProf(s), s.cell, s.D_tail()), delayBuf(8192, 0.0) {
        n = (int)S.offsets.size();
        for (int i = 0; i < n; ++i) cyl.emplace_back(cp);
        st.assign(n, CS()); mdot.assign(n, 0.0); mRun.assign(n, 0.0); pPort.assign(n, kPamb); Tc.assign(n, 500.0);
        tV.assign(kF, 0); tP.assign(kF, 1); tTh.assign(kF, 0); tMic.assign(kA, 0);
        theta = 360.0; omega = 20.0; J = S.inertia; Vp = S.plenumL * 1e-3; micR = std::clamp(S.micDistance, 0.1, 20.0); delay = micR / 343.0 * fs;
        taps = 96 * S.os + 1;   // long Blackman FIR: stop-band starts below the output Nyquist, so no aliasing
         h.resize(taps); hist.assign(2 * taps, 0.0); double sum = 0; const double fc = 0.45 / S.os;
        for (int t = 0; t < taps; ++t) { const double x = t - 0.5 * (taps - 1), a = 2 * kPi * t / (taps - 1);
            h[t] = (x == 0 ? 2 * fc : std::sin(2 * kPi * fc * x) / (kPi * x)) * (0.42 - 0.5 * std::cos(a) + 0.08 * std::cos(2 * a)); sum += h[t]; }
        for (double& v : h) v /= sum;
        const double fl = std::min(0.5 * fo, 0.6 * 343.0 / (kPi * S.D_tail()));   // open-end radiation roll-off ~ c/(pi D)
        aR = 1.0 - std::exp(-2 * kPi * fl / fo); aJ = 0; rb[0].set(450, 3, fo); rb[1].set(1500, 5, fo); rt.set(2800, 6, fo);
    }
    // telemetry for a UI: cylinder 0 (fine rate) and mic (audio rate, Pa pre-gain), lock-free rings
    static constexpr unsigned kF = 32768, kA = 8192;
    std::vector<float> tV, tP, tTh, tMic; std::atomic<unsigned> tWr{0}, tWa{0};
    bool outputStageOn = true;   // DC blocker + smooth peak limiter (offline metrics tools switch it off)
    double micPk = 0, outPk = 0, pkLast = 0;
    void setMic(double r) { micR = std::clamp(r, 0.1, 20.0); delay = micR / 343.0 * fs; }
    double crankDeg() const { return std::fmod(theta - S.offsets[0] + 1440.0, 720.0); }
    double exhaustFlow() const { return mEndOut; }
    void exhProfile(std::vector<float>& x, std::vector<float>& pbar, std::vector<float>& dmm) const {   // primary 0, then collector
        x.clear(); pbar.clear(); dmm.clear(); double x0 = 0;
        for (const Pipe* p : {&ex.pri[0], &ex.col}) {
            for (int k = 0; k < p->N; ++k) { x.push_back((float)(x0 + (k + 0.5) * p->dx)); pbar.push_back((float)(p->toPrim(p->U[k + 2]).p * 1e-5)); dmm.push_back((float)(std::sqrt(4.0 * p->Ac[k] / kPi) * 1e3)); }
            x0 += p->N * p->dx;
        }
    }
    double rpm() const { return omega * 30.0 / kPi; }
    double displacement() const { double v = 0; for (const auto& c : cyl) v += c.Ap * c.P.stroke; return v; }
    // Engine output torque, averaged over a complete 720-degree four-stroke cycle.
    // The dyno brake command is exposed separately; it is a load, not engine torque.
    double brakeNm() const { return shaftTorque; }
    double vehicleSpeedKmh() const { return wheelOmega * S.tyreRadius * 3.6; }
    int currentGear() const { return ctl.gear; }
    bool isStalled() const { return ctl.stalled; }
    bool limiterIsActive() const { return ctl.limiterActive; }
    double powerKW() const { return shaftTorque * omega * 1e-3; }
    double dynoBrakeNm() const { return brake; }
    double pMan() const { return pman; }
    double exhaustT() const { return exT; }
    double plate() const { return 0.0008 + 0.9992 * std::pow(thr, 2.5); }
    const Cylinder& cylinder(int i) const { return cyl[i]; }
    const Exhaust& exhaust() const { return ex; }

    void render(float* out, int nOut) {
        for (auto& c : cyl) c.P = cp;
        if (!ex.healthy() || !std::isfinite(pman) || !std::isfinite(omega)) recover();
        ex.setLoss(ctl.hw, 400.0, ctl.friction, ctl.packing);
        for (int i = 0; i < nOut; ++i) {
            ecu(1.0 / fs);
            for (int k = 0; k < S.os; ++k) { const double f = fine(); hist[hw] = f; hist[hw + taps] = f; if (++hw == (size_t)taps) hw = 0; }
            double y = firDot(&hist[hw]);   // window oldest->newest is contiguous (doubled ring); h is symmetric
            if (!std::isfinite(y) || std::fabs(y) > 1e5) { recover(); y = 0.0; }
            { const unsigned a = tWa.load(std::memory_order_relaxed); tMic[a & (kA - 1)] = (float)y; tWa.store(a + 1, std::memory_order_release); }
            micPk = std::max(std::fabs(y), micPk * 0.9999); outPk = std::max(ctl.gain * std::fabs(y), outPk * 0.9999);
            delayBuf[wr] = y;
            double rp = (double)wr - delay; while (rp < 0) rp += (double)delayBuf.size();
            const size_t i0 = (size_t)rp, i1 = (i0 + 1) % delayBuf.size(); const double f = rp - (double)i0;
            out[i] = (float)outputStage(ctl.gain * ((1 - f) * delayBuf[i0] + f * delayBuf[i1]));
            wr = (wr + 1) % delayBuf.size();
        }
    }
private:
    double dcX = 0, dcY = 0, limG = 1.0;
    double firDot(const double* w) const {
        const double* hh = h.data(); int k = 0; double s = 0;
#if defined(__AVX2__)
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        for (; k + 8 <= taps; k += 8) {
            a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_loadu_pd(hh + k), _mm256_loadu_pd(w + k)));
            a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_loadu_pd(hh + k + 4), _mm256_loadu_pd(w + k + 4)));
        }
        alignas(32) double t[4]; _mm256_store_pd(t, _mm256_add_pd(a0, a1)); s = t[0] + t[1] + t[2] + t[3];
#endif
        for (; k < taps; ++k) s += hh[k] * w[k];
        return s;
    }
    // 20 Hz DC/sub-sonic blocker, then a fast-attack / slow-release peak limiter so loud transients are compressed
    // smoothly instead of being hard-clipped by the final tanh (the main source of harshness at high rpm).
    double outputStage(double v) {
        if (!outputStageOn) return v;
        const double d = v - dcX + 0.9974 * dcY; dcX = v; dcY = d; v = d;
        const double a = std::fabs(v), need = a > 0.9 ? 0.9 / a : 1.0;
        limG += need < limG ? 0.2 * (need - limG) : 2.5e-4 * (1.0 - limG);
        return v * limG;
    }
    // Numerical watchdog: after a blow-up (NaN/inf, runaway pressure) a recursive filter or pipe cell can stay
    // poisoned forever (silent / noisy output until a manual rebuild). Reset only the affected acoustic state.
    void recover() {
        ex.reset(); radLp = radL2 = radL3 = jetLp = uS = mPrev = mThrPrev = tickImp = exFuel = 0.0; rb[0].y1 = rb[0].y2 = rb[1].y1 = rb[1].y2 = rt.y1 = rt.y2 = 0.0;
        std::fill(hist.begin(), hist.end(), 0.0); dcX = dcY = 0.0; limG = 1.0; std::fill(delayBuf.begin(), delayBuf.end(), 0.0);
        if (!std::isfinite(pman)) pman = kPamb;
        if (!std::isfinite(omega) || omega < 0) omega = 0.0;
        for (auto& c : cyl) if (!std::isfinite(c.p) || !std::isfinite(c.T) || !std::isfinite(c.m) || c.m <= 0) c = Cylinder(cp);
        for (int i = 0; i < n; ++i) { mdot[i] = 0.0; Tc[i] = 500.0; if (!std::isfinite(mRun[i])) mRun[i] = 0.0; if (!std::isfinite(pPort[i])) pPort[i] = kPamb; }
    }
    struct CS {
        bool burning = false, mis = false, exO = false, inO = false;
        double ang = 0, mfTot = 0, xPrev = 0, mul = 1;
        ValveState intakeValve, exhaustValve;
    };
    Structure S; double fs, fo; std::vector<Cylinder> cyl; Exhaust ex; std::vector<CS> st; std::vector<double> mdot, Tc, mRun, pPort;
    int n = 0, taps = 0; size_t hw = 0, wr = 0;
    double theta = 360, omega = 0, J = 0.08, Vp = 3e-3, pman = kPamb, thr = 0, idleInt = 0, brake = 0, brakeI = 0, exT = 500, exFuel = 0;
    double pkRun = 0, prevPh0 = 0, micR = 1, delay = 0, mPrev = 0, mThrPrev = 0, radLp = 0, radL2 = 0, radL3 = 0, aR = 1, aJ = 0, jetLp = 0, uS = 0, tickImp = 0;
    double idleRpmPrev = 0, idleRate = 0; bool idleRateValid = false;
    double wheelOmega = 0.0, shiftTimer = 0.0;
    // Cycle-integrated indicated work and modeled friction work for dyno output.
    double cycleGasWork = 0.0, cycleFrictionWork = 0.0, shaftTorque = 0.0;
    std::int64_t lastTorqueCycle = 0;
    bool torqueCyclePrimed = false;
    std::vector<double> h, hist, delayBuf; Reso rb[2], rt; uint32_t rng = 2463534242u;
    double urand() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng * (1.0 / 4294967296.0); }
    double nrand() { return (urand() + urand() + urand() + urand() - 2.0) * 1.732; }
    static Profile colProf(const Structure& s) {
        const double x1 = s.colL, x2 = x1 + s.coneL, x3 = x2 + s.chamL, x4 = x3 + s.coneL, x5 = x4 + s.tailL;
        return {{0, s.D_col()}, {x1, s.D_col()}, {x2, s.D_cham()}, {x3, s.D_cham()}, {x4, s.D_tail()}, {x5, s.D_tail()}};
    }
    double wiebe(double rel, double dur) const {
        if (rel <= 0) return 0;
        if (rel >= dur) return 1;
        return 1.0 - std::exp(-6.908 * std::pow(rel / dur, ctl.wiebeM + 1.0));
    }
    void ecu(double dt) {   // idle governor + optional legacy auto-revving + dyno
        const double r = rpm(), err = ctl.idleRpm - r;
        if (!ctl.ignitionOn) {
            // Ignition-off means a true stopped engine: no idle catch-up throttle.
            // The starter is controlled separately by the GUI.
            thr = 0.0;
            idleInt = 0.0;
            idleRpmPrev = r; idleRate = 0.0; idleRateValid = true;
            exFuel = 0.0;
        } else
        if (ctl.starter && !ctl.autoRevving) {
            // Avoid commanding a large idle catch-up throttle while the starter is
            // accelerating the crank; this prevents the characteristic startup flare.
            thr = std::max(ctl.throttle, 0.025);
            idleRpmPrev = r; idleRate = 0.0; idleRateValid = true;
        } else if (ctl.autoRevving) {
            // Preserve the original deliberately lively/hunting idle behaviour as an option.
            idleRpmPrev = r; idleRate = 0.0; idleRateValid = true;
            idleInt = std::clamp(idleInt + err * 4e-8, 0.0, 0.25);
            thr = std::max(ctl.throttle,
                           std::clamp(idleInt + (r < ctl.idleRpm ? 1e-4 * err : 0.0), 0.0, 1.0));
        } else {
            // Time-based PI idle governor. The integrator is in throttle units and
            // anti-windup prevents it accumulating while the output is saturated.
            constexpr double kpIdle = 5.0e-5;
            constexpr double kiIdle = 4.0e-5;
            constexpr double kdIdle = 5.0e-5;
            const double rawRate = idleRateValid ? (r - idleRpmPrev) / std::max(dt, 1e-9) : 0.0;
            const double alpha = dt / (0.003 + dt);
            idleRate += alpha * (rawRate - idleRate);
            idleRpmPrev = r; idleRateValid = true;
            const double idleRequest = std::clamp(idleInt + kpIdle * err - kdIdle * idleRate, 0.0, 0.15);
            const bool canIntegrate = (idleRequest > 0.0 && idleRequest < 0.15) ||
                                      (idleRequest <= 0.0 && err > 0.0) ||
                                      (idleRequest >= 0.15 && err < 0.0);
            if (canIntegrate && ctl.throttle < idleRequest + 1e-6)
                idleInt = std::clamp(idleInt + kiIdle * err * dt, 0.0, 0.15);
            const double corrected = std::clamp(idleInt + kpIdle * err - kdIdle * idleRate, 0.0, 0.15);
            const double targetThrottle = std::max(ctl.throttle, corrected);
            const double slew = (targetThrottle > thr ? 5.0 : 3.0) * dt;
            thr += std::clamp(targetThrottle - thr, -slew, slew);
        }
        if (ctl.holdRpm > 0) { const double e = r - ctl.holdRpm; brakeI = std::clamp(brakeI + e * dt, 0.0, 600.0); brake = std::clamp(0.1 * e + brakeI, 0.0, 600.0); }
        else brake = brakeI = 0;
    }
    double fine() {
        const double dt = 1.0 / fo, dth = omega * dt * 57.29577951;
        const double adv = ctl.sparkBTDC * (0.55 + 0.45 * std::clamp((pman - 30e3) / 50e3, 0.0, 1.0));
        const double sp = std::fmod(720.0 - adv + 1440.0, 720.0);
        const bool overrun = ctl.ignitionOn && thr < 0.05 && rpm() > 1800 && ctl.popGain > 0;
        theta += dth; double ph0 = 0, Wg = 0, mInSum = 0, dpdt = 0; const double Vd = displacement();
        for (int i = 0; i < n; ++i) {
            Cylinder& c = cyl[i]; CS& s = st[i]; const CylinderParams& P = c.P;
            const double thi = theta - S.offsets[i], ph = std::fmod(thi + 1440.0, 720.0);
            if (!ctl.ignitionOn) s.burning = false;
            if (ctl.ignitionOn && !ctl.stalled && !s.burning && std::floor((thi - sp) / 720.0) > std::floor((thi - dth - sp) / 720.0)) {
                s.mfTot = std::min(c.mf, c.airMass() / kAFRst);
                s.mis = overrun && urand() < 0.2 * ctl.popGain;
                if (s.mis) ++pops;
                s.burning = s.mfTot > 1e-9 && !s.mis; s.ang = 0; s.xPrev = 0;
                s.mul = std::clamp(1.0 + (0.04 + 0.5 * c.yb()) * nrand(), 0.6, 1.8);   // burn-rate variation grows with residual gas
            }
            const double Vold = c.V, Vnew = c.volume(std::fmod(ph, 360.0));
            double Ain, Aex;
            if (P.springValveMode) {
                const double crankRate = omega * 180.0 / kPi;
                const CamKinematics camIn = camKinematics(ph, P.intOpen, P.intDur, P.intLift, crankRate);
                const CamKinematics camEx = camKinematics(ph, P.exOpen, P.exDur, P.exLift, crankRate);
                const double liftIn = advanceSpringValve(s.intakeValve, camIn, dt, P.valveMass,
                    P.valveSpringRate, P.valvePreload, P.valveDamping, P.valveSeatRestitution);
                const double liftEx = advanceSpringValve(s.exhaustValve, camEx, dt, P.valveMass,
                    P.valveSpringRate, P.valvePreload, P.valveDamping, P.valveSeatRestitution);
                Ain = valveAreaFromLift(liftIn, P.intDia, P.cd, P.nInt);
                Aex = valveAreaFromLift(liftEx, P.exDia, P.cd, P.nEx);
            } else {
                Ain = valveArea(ph, P.intOpen, P.intDur, P.intLift, P.intDia, P.cd, P.nInt);
                Aex = valveArea(ph, P.exOpen, P.exDur, P.exLift, P.exDia, P.cd, P.nEx);
            }
            const bool ein = Ain > 0, eex = Aex > 0;
            if (s.inO && !ein) tickImp += 0.4 * omega / 600.0;
            if (s.exO && !eex) tickImp += 0.4 * omega / 600.0;   // seating impacts
            if (!s.exO && eex && s.mis) exFuel = std::min(exFuel + c.mf, 2e-4);
            s.inO = ein; s.exO = eex;
            Pipe& pp = ex.pri[i];
            const double gc = c.gamma(), Rc = c.R(), lim = 0.3 * c.m / dt;
            double mIn = 0, mOut = 0;
            const double pFeed = S.runnerL > 0 ? pPort[i] : pman;
            if (ein) mIn = std::clamp(signedFlow(Ain, pFeed, kTamb, 1.4, kRair, c.p, c.T, gc, Rc), -lim, lim);
            if (eex) mOut = std::clamp(signedFlow(Aex, c.p, c.T, gc, Rc, pp.p0(), pp.T0(), pp.g, pp.R), -lim, lim);
            double Qc = 0;
            if (s.burning) {
                s.ang += dth; const double x = wiebe(s.ang, ctl.burnDur * s.mul), dmf = s.mfTot * (x - s.xPrev);
                s.xPrev = x; c.burn(dmf); Qc = dmf * kLHV * ctl.combEff; if (s.ang >= ctl.burnDur * s.mul) s.burning = false;
            }
            c.sp = 2.0 * P.stroke * rpm() / 60.0;
            const double p0 = c.p;
            // The stock Woschni correlation over-predicts wall heat rejection
            // for this model's high-speed, small-bore cylinders. Taper the
            // empirical heat-transfer multiplier only above 7,000 rpm; this
            // leaves low/mid-speed engines and their calibration unchanged.
            const double highRpm = std::clamp((rpm() - 7000.0) / 5000.0, 0.0, 1.0);
            c.P.hScale = cp.hScale * (1.0 - 0.80 * highRpm);
            c.advance(dt, Vnew, mIn, kTamb, 1.0 / (1.0 + ctl.afr), mOut, pp.hCell0(), Qc);
            if (S.runnerL > 0) {   // runner: dm/dt = A/L (p_plenum - p_port) - loss ; port: dp/dt = RT/Vport (m_run - m_in)
                const double Ar = 0.25 * kPi * S.D_run() * S.D_run(), Vpt = std::max(S.portCc * 1e-6, 1e-6);
                const double rho0 = kPamb / (kRair * kTamb), dpLoss = 0.15 * mRun[i] * std::fabs(mRun[i]) / (rho0 * Ar * Ar);   // K~0.3 dynamic-head loss (bellmouth runner)
                mRun[i] += dt * Ar / S.runnerL * (pman - pPort[i] - dpLoss);
                pPort[i] = std::clamp(pPort[i] + kRair * kTamb / Vpt * (mRun[i] - mIn) * dt, 5e3, 3e5);
                mInSum += mRun[i] - mIn;   // plenum sees runner flow (mInSum accumulates mIn below, so net = mRun)
            }
            mdot[i] = mOut; Tc[i] = c.T; mInSum += mIn; dpdt += (c.p - p0) / dt;
            // Trapezoidal p-V work reduces the first-order bias in indicated work,
            // especially around the fast pressure rise during combustion.
            Wg += (0.5 * (p0 + c.p) - kPamb) * (Vnew - Vold);
            pPeakCyl = std::max(pPeakCyl, c.p);
            if (i == 0) { ph0 = ph; if (ph < prevPh0) { pkLast = pkRun; pkRun = 0; } prevPh0 = ph; pkRun = std::max(pkRun, c.p); }
        }
        { const unsigned w = tWr.load(std::memory_order_relaxed), k = w & (kF - 1); tV[k] = (float)(cyl[0].V * 1e6); tP[k] = (float)(cyl[0].p * 1e-5); tTh[k] = (float)ph0; tWr.store(w + 1, std::memory_order_release); }
        // intake: ambient -> throttle -> plenum -> valves
        const double Athr = 0.7 * 0.25 * kPi * S.thrDia * S.thrDia * plate();
        const double mThr = signedFlow(Athr, kPamb, kTamb, 1.4, kRair, pman, kTamb, 1.4, kRair);
        pman = std::clamp(pman + kRair * kTamb / Vp * (mThr - mInSum) * dt, 5e3, 3e5);
        // crank dynamics
        const double rp = rpm(), spd = 2.0 * cp.stroke * rp / 60.0, fmep = 0.5e5 + 0.85e5 * spd / 13.72,  // mean-piston-speed friction; modestly calibrated high-speed slope
               Tf = omega > 0 ? fmep * Vd / (4 * kPi) : 0;
        const double Ts = ctl.starter ? (ctl.autoRevving ? 40.0 : 8.0) : 0.0, Tg = omega > 2 ? Wg / (omega * dt) : 0.0;

        // Physical rev limiter: independent of the optional dyno hold controller.
        const double limit = std::max(1000.0, ctl.rpmLimit);
        if (rpm() >= limit) ctl.limiterActive = true;
        else if (rpm() <= std::min(ctl.rpmRecovery, limit - 50.0)) ctl.limiterActive = false;
        if (ctl.limiterActive) { for (auto& cs : st) cs.burning = false; }

        // Sequential gearbox + wet-clutch approximation. A compliant clutch transfers
        // torque in either direction, so closed-throttle wheel drive produces engine braking.
        double clutchTorque = 0.0, wheelDriveTorque = 0.0;
        const int gearCount = (int)S.gearRatios.size();
        ctl.gear = std::clamp(ctl.gear, 0, gearCount);
        // Automatic mode selects first from neutral when the rider requests drive,
        // then evaluates shift points independently of clutch/space-key state.
        if (ctl.powertrainEnabled && ctl.automaticTransmission && gearCount > 0) {
            ctl.gear = automaticGearStep(ctl.gear, gearCount, ctl.throttle, rpm(), ctl.idleRpm,
                                         ctl.shiftUpRpm, ctl.shiftDownRpm, dt, shiftTimer);
            if (ctl.gear == 0) ctl.clutch = 1.0;
        }
        if (ctl.powertrainEnabled && ctl.gear > 0 && gearCount > 0) {
            const double totalRatio = S.primaryRatio * S.gearRatios[(size_t)ctl.gear - 1] * S.finalRatio;
            const double slip = wheelOmega * totalRatio - omega;
            double clutchCapacity = 180.0 * (1.0 - std::clamp(ctl.clutch, 0.0, 1.0));
            if (ctl.automaticTransmission) {
                // Torque-converter-like launch coordination: progressively raise
                // clutch capacity as engine speed rises above idle, preventing a
                // standing-start stall while retaining finite clutch slip.
                clutchCapacity = std::clamp(20.0 + 0.16 * (rpm() - ctl.idleRpm), 20.0, 180.0);
            }
            clutchTorque = std::clamp(slip * 1.8, -clutchCapacity, clutchCapacity);
            wheelDriveTorque = -clutchTorque * totalRatio * S.drivetrainEfficiency;
            // Automatic clutch coordination; shift decisions are handled above.
            if (ctl.automaticTransmission) ctl.clutch = 0.0;
        } else if (ctl.powertrainEnabled) {
            ctl.clutch = 1.0; // neutral has no torque path
        }
        if (ctl.powertrainEnabled) {
            const double v = wheelOmega * S.tyreRadius;
            const double aero = 0.5 * 1.225 * S.aeroCdA * v * std::fabs(v);
            const double rolling = (S.vehicleMass + S.riderMass) * 9.80665 * S.rollingResistance * (v == 0 ? 0.0 : (v > 0 ? 1.0 : -1.0));
            const double wheelLoad = (aero + rolling) * S.tyreRadius;
            const double totalMass = std::max(20.0, S.vehicleMass + S.riderMass);
            const double wheelJ = std::max(0.1, S.wheelInertia + totalMass * S.tyreRadius * S.tyreRadius);
            wheelOmega = std::max(0.0, wheelOmega + dt * (wheelDriveTorque - wheelLoad) / wheelJ);
        }
        // A loaded, coupled engine can naturally fall below its sustainable speed and stall.
        if (ctl.powertrainEnabled && ctl.ignitionOn && ctl.gear > 0 && ctl.clutch < 0.15 &&
            rpm() < ctl.stallRpm && !ctl.starter) ctl.stalled = true;
        if (ctl.starter && rpm() > std::max(650.0, ctl.stallRpm + 100.0)) ctl.stalled = false;
        if (ctl.powertrainEnabled && ctl.gear > 0 && ctl.clutch < 0.1 && rpm() > limit * 1.08) { ctl.overRev = true; ctl.stalled = true; }

        // A dyno's measured engine torque is cycle work divided by crank angle.
        // Do not report the brake controller's commanded load as engine output.
        cycleGasWork += Wg;
        cycleFrictionWork += Tf * dth * kPi / 180.0;
        const std::int64_t torqueCycle = static_cast<std::int64_t>(std::floor(theta / 720.0));
        if (torqueCycle != lastTorqueCycle) {
            if (torqueCyclePrimed)
                shaftTorque = (cycleGasWork - cycleFrictionWork) / (4.0 * kPi);
            else
                torqueCyclePrimed = true; // discard the initial partial cycle
            cycleGasWork = 0.0;
            cycleFrictionWork = 0.0;
            lastTorqueCycle = torqueCycle;
        }

        const double combustionTorque = ctl.limiterActive || ctl.stalled ? 0.0 : Tg;
        omega = std::max(0.0, omega + dt * (combustionTorque - Tf - brake + Ts + clutchTorque) / J);
        exT += 2e-4 * (ex.pri[0].T0() - exT);
        // exhaust (sub-stepped to the CFL limit)
        const int ns = std::clamp((int)std::ceil(dt * ex.maxSpeed() / (0.8 * ex.dxMin())), 1, 4);   // capped: a runaway wave speed must not stall the audio thread
        double mA = 0; for (int s2 = 0; s2 < ns; ++s2) { ex.step(dt / ns, mdot, Tc); mA += ex.mEnd; }
        mA /= ns; mEndOut = mA;
        double pops_p = 0;
        if (exFuel > 1e-9 && ex.pri[0].T0() > 700) {   // unburnt fuel igniting in the hot exhaust: energy injected near the collector inlet
            const double dm = exFuel * std::min(1.0, 400.0 * dt); exFuel -= dm; const double E = dm * kLHV * 0.3;
            for (int k = 0; k < 3; ++k) ex.col.U[2 + k].e += E / 3.0 / (ex.col.Ac[k] * ex.col.dx);
        } (void)pops_p;
        // sound sources at the mic (distance micR)
        const double inv = 1.0 / (2.0 * kPi * micR);
        const double dm = (mA - mPrev) * fo * inv; mPrev = mA;
        radLp += aR * (dm - radLp); radL2 += aR * (radLp - radL2); radL3 += aR * (radL2 - radL3);   // radiation / HF roll-off (3 poles)
        const double u = std::fabs(ex.uEnd); uS += 2e-3 * (u - uS);
        const double fj = std::clamp(0.25 * uS / ex.tailDia, 100.0, 8000.0); aJ = 1.0 - std::exp(-2 * kPi * fj / fo);
        jetLp += aJ * ((2 * urand() - 1) - jetLp);
        const double jet = 0.17 * 1.2 * uS * uS * (uS / 343.0) * (uS / 343.0) * (ex.tailDia / micR) * jetLp;
        const double blk = 6e-13 * (rb[0].step(dpdt) + rb[1].step(dpdt));
        const double ti = tickImp; tickImp = 0;
        const double tck = 0.5 * rt.step(ti);
        const double inp = 0.8 * (mThr - mThrPrev) * fo * inv; mThrPrev = mThr;
        return ctl.exhGain * radL3 + ctl.jetGain * jet + ctl.blockGain * blk + ctl.intakeGain * inp + ctl.tickGain * tck;
    }
};
}  // namespace phys