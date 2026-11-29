#pragma once
// Couples cylinder + exhaust pipe + virtual microphone. render() produces audio samples.
// Also records telemetry (cylinder p/V/theta, mic pressure) in lock-free rings for a UI to read.
#include <atomic>
#include <mutex>
#include <vector>
#include "cylinder.hpp"
#include "pipe.hpp"
namespace phys {
struct Controls {
    double rpm = 3500, throttle = 0.7, sparkBTDC = 25, afr = 13.5;
    double burnDur = 50, wiebeM = 2.0, combEff = 0.95;
};
using Profile = std::vector<std::pair<double, double>>;

class Engine {
public:
    static constexpr int kRing = 16384;
    Controls ctl;
    Cylinder cyl;
    Pipe pipe;
    double gain = 0.05;   // Pa -> full scale
    double lpfHz = 8000;  // gentle output low-pass (removes grid-scale numerical edges)
    // telemetry (written by render(), read by UI; benign races on floats)
    std::vector<float> tV, tP, tTh, tMic;   // cc, bar, crank deg (0..720), Pa at mic (pre-gain)
    std::atomic<unsigned> tWr{0};
    double mdotEx = 0;                      // last exhaust-valve mass flow [kg/s]
    std::mutex geomMtx;                     // held while pipe/cylinder are being rebuilt

    Engine(double sampleRate, double micDist = 1.0, double cell = 0.01)
        : pipe({{0.0, 0.040}, {0.45, 0.040}, {0.55, 0.090}, {0.85, 0.090}, {0.95, 0.040}, {1.40, 0.040}}, cell),
          fs(sampleRate), delayBuf(8192, 0.0) {
        tV.assign(kRing, 0); tP.assign(kRing, 1); tTh.assign(kRing, 0); tMic.assign(kRing, 0);
        setMic(micDist);
    }
    void setMic(double r) { micR = std::clamp(r, 0.1, 20.0); delay = micR / 343.0 * fs; }
    double sampleRate() const { return fs; }
    double crank() const { return std::fmod(theta, 720.0); }
    double burnFrac() const { return xPrev; }
    bool isBurning() const { return burning; }

    // Structural change (bore/stroke/CR/pipe geometry): rebuilds and resets the simulation.
    void rebuild(const CylinderParams& cp, const Profile& prof, double cell) {
        std::lock_guard<std::mutex> lk(geomMtx);
        cyl = Cylinder(cp);
        pipe = Pipe(prof, cell);
        theta = 360.0; mPrev = 0; lp = 0; burning = false; xPrev = 0; mdotEx = 0;
        std::fill(delayBuf.begin(), delayBuf.end(), 0.0);
    }

    void render(float* out, int n) {
        for (int i = 0; i < n; ++i) {
            const double dta = 1.0 / fs;
            const int ns = std::max(1, (int)std::ceil(dta * pipe.maxSpeed() / (0.8 * pipe.dx)));
            const double dt = dta / ns;
            double mAcc = 0;
            for (int s = 0; s < ns; ++s) { step(dt); mAcc += pipe.mEnd; }
            const double mAvg = mAcc / ns;                     // box-filter = cheap anti-alias
            const double dmdt = (mAvg - mPrev) * fs; mPrev = mAvg;
            const double pMic = dmdt / (2.0 * kPi * micR);     // monopole, half-space (ground)
            delayBuf[wr] = pMic;                               // fractional delay line (r/c)
            double rp = (double)wr - delay; while (rp < 0) rp += (double)delayBuf.size();
            const size_t i0 = (size_t)rp, i1 = (i0 + 1) % delayBuf.size(); const double f = rp - (double)i0;
            const double y = (1 - f) * delayBuf[i0] + f * delayBuf[i1];
            const double a = 1.0 - std::exp(-2.0 * kPi * lpfHz / fs);
            lp += a * (y - lp);
            out[i] = (float)(gain * lp);
            wr = (wr + 1) % delayBuf.size();
            const unsigned w = tWr.load(std::memory_order_relaxed);
            const unsigned k = w % kRing;
            tV[k] = (float)(cyl.V * 1e6); tP[k] = (float)(cyl.p * 1e-5);
            tTh[k] = (float)crank(); tMic[k] = (float)lp;
            tWr.store(w + 1, std::memory_order_release);
        }
    }

private:
    double lp = 0, fs, micR = 1, delay = 0, theta = 360.0, mPrev = 0;
    std::vector<double> delayBuf; size_t wr = 0;
    bool burning = false; double burnAngle = 0, mfBurnTot = 0, xPrev = 0;

    double wiebe(double rel) const {
        if (rel <= 0) return 0;
        if (rel >= ctl.burnDur) return 1;
        return 1.0 - std::exp(-6.908 * std::pow(rel / ctl.burnDur, ctl.wiebeM + 1.0));
    }
    void step(double dt) {
        const CylinderParams& P = cyl.P;
        const double dth = ctl.rpm * 6.0 * dt, th0 = theta;
        theta += dth;
        const double ph = std::fmod(theta, 720.0), sp = 720.0 - ctl.sparkBTDC;
        if (!burning && std::floor((theta - sp) / 720.0) > std::floor((th0 - sp) / 720.0)) {
            mfBurnTot = std::min(cyl.mf, cyl.airMass() / kAFRst);
            burning = mfBurnTot > 1e-9; burnAngle = 0; xPrev = 0;
        }
        const double Vnew = cyl.volume(std::fmod(theta, 360.0));
        const double Ain = valveArea(ph, P.intOpen, P.intDur, P.intLift, P.intDia, P.cd);
        const double Aex = valveArea(ph, P.exOpen, P.exDur, P.exLift, P.exDia, P.cd);
        const double gc = cyl.gamma(), Rc = cyl.R(), lim = 0.3 * cyl.m / dt;
        double mIn = 0, mOut = 0;
        if (Ain > 0) {
            const double pInt = kPamb * (0.3 + 0.7 * ctl.throttle);
            mIn = signedFlow(Ain, pInt, kTamb, 1.4, kRair, cyl.p, cyl.T, gc, Rc);
        }
        if (Aex > 0)
            mOut = signedFlow(Aex, cyl.p, cyl.T, gc, Rc, pipe.p0(), pipe.T0(), pipe.g, pipe.R);
        mIn = std::clamp(mIn, -lim, lim); mOut = std::clamp(mOut, -lim, lim);
        mdotEx = mOut;
        double Qc = 0;
        if (burning) {
            burnAngle += dth;
            const double x = wiebe(burnAngle), dmf = mfBurnTot * (x - xPrev);
            xPrev = x; cyl.burn(dmf); Qc = dmf * kLHV * ctl.combEff;
            if (burnAngle >= ctl.burnDur) burning = false;
        }
        const double Tc = cyl.T, hBack = pipe.hCell0();
        cyl.advance(dt, Vnew, mIn, kTamb, 1.0 / (1.0 + ctl.afr), mOut, hBack, Qc);
        pipe.step(dt, mOut, Tc);
    }
};
}  // namespace phys