// Offline renderer + metrics: physrender [--hold rpm] [--thr x] [--secs s] [--out f.wav] [--q 0|1|2] [--lay twin270|single|twin360|v90|inline4|triple]
#include <chrono>
#include <complex>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include "engine.hpp"
#include "wav.hpp"
using phys::kPi;
int main(int argc, char** argv) {
    double hold = 4000, thr = 0.5, secs = 3; std::string out = "engine.wav", lay = "twin270"; int q = 1; double g[6] = {1, 1, 1, 1, 1, 1};
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i]; const char* v = argv[i + 1];
        if (k == "--hold") hold = atof(v); else if (k == "--thr") thr = atof(v); else if (k == "--secs") secs = atof(v);
        else if (k == "--out") out = v; else if (k == "--q") q = atoi(v); else if (k == "--lay") lay = v;
        else if (k == "--exh") g[0] = atof(v); else if (k == "--jet") g[1] = atof(v); else if (k == "--blk") g[2] = atof(v); else if (k == "--int") g[3] = atof(v); else if (k == "--tick") g[4] = atof(v); else if (k == "--pop") g[5] = atof(v);
    }
    phys::Structure S;
    if (lay == "single") S.offsets = {0}; else if (lay == "twin360") S.offsets = {0, 360}; else if (lay == "v90") S.offsets = {0, 270};
    else if (lay == "inline4") { S.offsets = {0, 180, 360, 540}; S.cyl.bore = 0.067; S.cyl.stroke = 0.0454; S.cyl.rod = 0.1; S.cyl.cr = 12.2; S.thrDia = 0.06; }
    else if (lay == "triple") S.offsets = {0, 240, 480};
    S.os = q == 2 ? 4 : 2; S.cell = q == 0 ? 0.025 : q == 1 ? 0.02 : 0.01;
    const int fs = 48000;
    phys::Engine e(fs, S); e.outputStageOn = false;   // offline metrics use the raw mic signal
    e.ctl.exhGain = g[0]; e.ctl.jetGain = g[1]; e.ctl.blockGain = g[2]; e.ctl.intakeGain = g[3]; e.ctl.tickGain = g[4]; e.ctl.popGain = g[5];
    e.ctl.starter = true; e.ctl.throttle = 0.3;
    std::vector<float> b(480);
    auto run = [&](double t, bool keep, std::vector<float>* dst) {
        for (int i = 0; i < (int)(t * 100); ++i) { e.render(b.data(), 480); if (keep) dst->insert(dst->end(), b.begin(), b.end()); if (e.rpm() > 700) e.ctl.starter = false; }
    };
    run(2.5, false, nullptr);
    e.ctl.starter = false; e.ctl.throttle = thr; e.ctl.holdRpm = hold;
    run(hold > 0 ? 2.0 : 4.0, false, nullptr);
    std::vector<float> audio; e.pPeakCyl = 0;
    const auto t0 = std::chrono::steady_clock::now();
    run(secs, true, &audio);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double G = e.ctl.gain; std::vector<double> x(audio.size()); double mean = 0, var = 0, pk = 0;
    for (size_t i = 0; i < x.size(); ++i) { x[i] = audio[i] / G; mean += x[i]; }
    mean /= x.size(); for (double& v : x) { v -= mean; var += v * v; pk = std::max(pk, std::fabs(v)); } var /= x.size();
    // spectrum
    const int Nf = 1 << 16; std::vector<double> P(Nf / 2, 0.0);
    for (size_t s0 = 0; s0 + Nf <= x.size(); s0 += Nf / 2) {
        std::vector<std::complex<double>> a(Nf);
        for (int i = 0; i < Nf; ++i) a[i] = x[s0 + i] * (0.5 - 0.5 * std::cos(2 * kPi * i / (Nf - 1)));
        for (size_t i = 1, j = 0; i < (size_t)Nf; ++i) { size_t bit = Nf >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) std::swap(a[i], a[j]); }
        for (size_t len = 2; len <= (size_t)Nf; len <<= 1) { auto wl = std::polar(1.0, -2 * kPi / len);
            for (size_t i = 0; i < (size_t)Nf; i += len) { std::complex<double> w(1); for (size_t k = 0; k < len / 2; ++k, w *= wl) { auto u = a[i + k], v = a[i + k + len / 2] * w; a[i + k] = u + v; a[i + k + len / 2] = u - v; } } }
        for (int k = 0; k < Nf / 2; ++k) P[k] += std::norm(a[k]);
    }
    double tot = 0, cen = 0; auto band = [&](double lo, double hi) { double s = 0; for (int k = 0; k < Nf / 2; ++k) { double f = (double)k * fs / Nf; if (f >= lo && f < hi) s += P[k]; } return 10 * std::log10(s / tot + 1e-12); };
    for (int k = 1; k < Nf / 2; ++k) { tot += P[k]; cen += P[k] * (double)k * fs / Nf; }
    cen /= tot;
    const double per = fs * 120.0 / e.rpm(); const int nper = (int)(x.size() / per); std::vector<double> rm;
    for (int i = 0; i < nper; ++i) { double s = 0; for (int k = (int)(i * per); k < (int)((i + 1) * per); ++k) s += x[k] * x[k]; rm.push_back(std::sqrt(s / per)); }
    double m = 0, v2 = 0; for (double r : rm) m += r; m /= rm.size(); for (double r : rm) v2 += (r - m) * (r - m); v2 /= rm.size();
    std::printf("rpm %.0f thr %.2f | Vd %.0f cc | torque %.1f Nm power %.1f kW | MAP %.0f kPa | cyl pk %.1f bar | exhT %.0f K\n",
                e.rpm(), thr, e.displacement() * 1e6, e.brakeNm(), e.powerKW(), e.pMan() / 1e3, e.pPeakCyl / 1e5, e.exhaustT());
    std::printf("mic rms %.2f Pa (%.0f dB SPL) peak %.1f Pa crest %.1f | centroid %.0f Hz | dB<200 %.1f 200-1k %.1f 1-4k %.1f 4-10k %.1f >10k %.1f | cycle var %.3f | %.2fx realtime\n",
                std::sqrt(var), 20 * std::log10(std::sqrt(var) / 2e-5), pk, pk / std::sqrt(var), cen, band(0, 200), band(200, 1000), band(1000, 4000), band(4000, 10000), band(10000, 24000),
                std::sqrt(v2) / m, secs / wall);
    float peak = 1e-9f; for (float s : audio) peak = std::max(peak, std::fabs(s)); for (float& s : audio) s *= 0.8f / peak;
    writeWav(out.c_str(), audio, fs);
}