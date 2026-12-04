// PhysAudio live GUI: tweak every engine parameter and hear the result in real time.
// Engine renders on a worker thread -> ring buffer -> miniaudio callback. Structural edits rebuild the engine on slider release.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include <fstream>
#include <iomanip>
#include <filesystem>
#include <cctype>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <GLFW/glfw3.h>
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
#include "engine.hpp"
using namespace phys;

static constexpr int FS = 48000, kRing = 16384, kChunk = 128, kTarget = 2048;
static std::vector<float> ring(kRing); static std::atomic<unsigned> rw{0}, rr{0}, underruns{0};
static std::unique_ptr<Engine> eng; static std::mutex mtx; static std::atomic<bool> running{true}; static std::atomic<float> cpuLoad{0};

static void worker() {
    std::vector<float> b(kChunk);
    while (running) {
        const unsigned w = rw.load(std::memory_order_relaxed);
        if (w - rr.load(std::memory_order_acquire) >= (unsigned)kTarget) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        { std::lock_guard<std::mutex> lk(mtx); eng->render(b.data(), kChunk); }
        for (int i = 0; i < kChunk; ++i) ring[(w + i) & (kRing - 1)] = std::isfinite(b[i]) ? b[i] : 0.0f;
        rw.store(w + kChunk, std::memory_order_release);
        const float load = (float)(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / ((double)kChunk / FS));
        cpuLoad.store(cpuLoad.load() * 0.95f + 0.05f * load);
    }
}
static void audioCb(ma_device*, void* out, const void*, ma_uint32 n) {
    float* o = (float*)out; unsigned r = rr.load(std::memory_order_relaxed); const unsigned w = rw.load(std::memory_order_acquire);
    for (ma_uint32 i = 0; i < n; ++i) { if (r != w) o[i] = std::tanh(ring[r++ & (kRing - 1)]); else { o[i] = 0; underruns++; } }
    rr.store(r, std::memory_order_release);
}
static void fft(std::vector<std::complex<double>>& a) {
    const size_t N = a.size();
    for (size_t i = 1, j = 0; i < N; ++i) { size_t bit = N >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) std::swap(a[i], a[j]); }
    for (size_t len = 2; len <= N; len <<= 1) { auto wl = std::polar(1.0, -2 * kPi / len);
        for (size_t i = 0; i < N; i += len) { std::complex<double> w(1); for (size_t k = 0; k < len / 2; ++k, w *= wl) { auto u = a[i + k], v = a[i + k + len / 2] * w; a[i + k] = u + v; a[i + k + len / 2] = u - v; } } }
}
struct VLine { float x; ImU32 col; };
// Simple line plot (x,y arrays) with auto/explicit range, labels and optional vertical markers.
static void plot(const char* title, const float* x, const float* y, int n, ImVec2 sz, float xmin, float xmax, float ymin, float ymax,
                 ImU32 col, const std::vector<VLine>& vl = {}, const char* xl = "", const char* yl = "") {
    ImGui::TextUnformatted(title);
    if (n < 2) { ImGui::Dummy(sz); return; }
    if (ymax <= ymin) { ymin = 1e30f; ymax = -1e30f; for (int i = 0; i < n; ++i) { ymin = std::min(ymin, y[i]); ymax = std::max(ymax, y[i]); } const float m = 0.05f * (ymax - ymin + 1e-6f); ymin -= m; ymax += m; }
    if (xmax <= xmin) { xmin = x[0]; xmax = x[n - 1]; }
    const ImVec2 p0 = ImGui::GetCursorScreenPos(), p1(p0.x + sz.x, p0.y + sz.y); ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(18, 18, 24, 255)); dl->PushClipRect(p0, p1, true);
    auto X = [&](float v) { return p0.x + (v - xmin) / (xmax - xmin) * sz.x; }; auto Y = [&](float v) { return p1.y - (v - ymin) / (ymax - ymin) * sz.y; };
    for (const auto& l : vl) dl->AddLine({X(l.x), p0.y}, {X(l.x), p1.y}, l.col);
    if (ymin < 0 && ymax > 0) dl->AddLine({p0.x, Y(0)}, {p1.x, Y(0)}, IM_COL32(70, 70, 80, 255));
    // Reuse plot vertices across frames; plot() is called six times per frame.
    static std::vector<ImVec2> pts;
    pts.resize((size_t)n);
    for (int i = 0; i < n; ++i) pts[(size_t)i] = {X(x[i]), Y(y[i])};
    dl->AddPolyline(pts.data(), n, col, 0, 1.5f); dl->PopClipRect();
    char s[64]; std::snprintf(s, sizeof s, "%.4g %s", ymax, yl); dl->AddText({p0.x + 3, p0.y + 1}, IM_COL32(200, 200, 200, 255), s);
    std::snprintf(s, sizeof s, "%.4g", ymin); dl->AddText({p0.x + 3, p1.y - 14}, IM_COL32(200, 200, 200, 255), s);
    std::snprintf(s, sizeof s, "%.4g %s", xmax, xl); dl->AddText({p1.x - 70, p1.y - 14}, IM_COL32(200, 200, 200, 255), s);
    ImGui::Dummy(sz);
}

// Proper dual-axis dynamometer chart. Uses only the engine's existing torque/power samples.
static void dynoPlot(const std::vector<float>& rpm, const std::vector<float>& torque,
                     const std::vector<float>& power, const std::vector<unsigned char>& valid,
                     ImVec2 sz, int powerUnit) {
    // Stored engine output remains kW. Conversion is presentation-only.
    const float powerScale = (powerUnit == 0) ? 1.0f : 1.34102209f;
    const char* powerUnitLabel = (powerUnit == 0) ? "kW" : (powerUnit == 1 ? "hp" : "bhp");
    ImGui::TextUnformatted("ENGINE DYNO | TORQUE & POWER vs ENGINE SPEED");
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 end(origin.x + sz.x, origin.y + sz.y);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(origin, end, IM_COL32(238, 238, 238, 255));

    // Reserve room for readable tick labels and the bottom RPM axis.
    const float left = 58.0f, right = 62.0f, top = 34.0f, bottom = 43.0f;
    const ImVec2 plot0(origin.x + left, origin.y + top);
    const ImVec2 plot1(end.x - right, end.y - bottom);
    const float pw = std::max(1.0f, plot1.x - plot0.x);
    const float ph = std::max(1.0f, plot1.y - plot0.y);
    dl->AddRectFilled(plot0, plot1, IM_COL32(246, 246, 246, 255));

    constexpr float rpmMax = 14000.0f;
    float maxT = 1.0f, maxP = 1.0f;
    int peakTi = -1, peakPi = -1;
    for (size_t i = 0; i < valid.size(); ++i) if (valid[i] && rpm[i] >= 0.0f && rpm[i] <= rpmMax) {
        if (torque[i] > maxT) { maxT = torque[i]; peakTi = (int)i; }
        const float displayedPower = power[i] * powerScale;
        if (displayedPower > maxP) { maxP = displayedPower; peakPi = (int)i; }
    }
    // Round the top of each independent axis to a clean, readable tick interval.
    auto niceTop = [](float v) {
        const float raw = std::max(1.0f, v * 1.12f);
        const float mag = std::pow(10.0f, std::floor(std::log10(raw)));
        const float q = raw / mag;
        const float step = q <= 2.0f ? 2.0f : (q <= 5.0f ? 5.0f : 10.0f);
        return step * mag;
    };
    maxT = niceTop(maxT); maxP = niceTop(maxP);
    auto X = [&](float v) { return plot0.x + std::clamp(v / rpmMax, 0.0f, 1.0f) * pw; };
    auto YT = [&](float v) { return plot1.y - std::clamp(v / maxT, 0.0f, 1.0f) * ph; };
    auto YP = [&](float v) { return plot1.y - std::clamp(v / maxP, 0.0f, 1.0f) * ph; };

    const ImU32 grid = IM_COL32(190, 190, 190, 255), axis = IM_COL32(45, 45, 45, 255);
    const ImU32 text = IM_COL32(35, 35, 35, 255);
    // Horizontal grid and both Y-axis scales.
    for (int k = 0; k <= 5; ++k) {
        const float f = k / 5.0f, y = plot1.y - f * ph;
        dl->AddLine({plot0.x, y}, {plot1.x, y}, grid, 1.0f);
        char tbuf[32], pbuf[32];
        std::snprintf(tbuf, sizeof tbuf, "%.0f", maxT * f);
        std::snprintf(pbuf, sizeof pbuf, "%.1f", maxP * f);
        const ImVec2 ts = ImGui::CalcTextSize(tbuf), ps = ImGui::CalcTextSize(pbuf);
        dl->AddText({plot0.x - ts.x - 7.0f, y - ts.y * 0.5f}, IM_COL32(65, 115, 165, 255), tbuf);
        dl->AddText({plot1.x + 7.0f, y - ps.y * 0.5f}, IM_COL32(190, 125, 35, 255), pbuf);
    }
    for (int k = 0; k <= 7; ++k) {
        const float r = rpmMax * k / 7.0f, x = X(r);
        dl->AddLine({x, plot0.y}, {x, plot1.y}, grid, 1.0f);
        char buf[32]; std::snprintf(buf, sizeof buf, "%.0f", r);
        const ImVec2 ts = ImGui::CalcTextSize(buf);
        dl->AddText({x - ts.x * 0.5f, plot1.y + 6.0f}, text, buf);
    }
    dl->AddLine(plot0, {plot0.x, plot1.y}, axis, 1.5f);
    dl->AddLine({plot1.x, plot0.y}, plot1, axis, 1.5f);
    dl->AddLine({plot0.x, plot1.y}, plot1, axis, 1.5f);

    // Samples are stored in fixed 50-RPM bins, so their array order is already
    // RPM order. Draw directly from the bins: no per-frame vector allocation or sort.
    dl->PushClipRect(plot0, plot1, true);
    const ImU32 torqueCol = IM_COL32(85, 85, 85, 255);
    const ImU32 powerCol = IM_COL32(245, 166, 45, 255);
    auto smoothedTorque = [&](int i) {
        float sum = torque[i]; int count = 1;
        if (i > 0 && valid[i - 1] && rpm[i] - rpm[i - 1] <= 150.0f) { sum += torque[i - 1]; ++count; }
        if (i + 1 < (int)valid.size() && valid[i + 1] && rpm[i + 1] - rpm[i] <= 150.0f) { sum += torque[i + 1]; ++count; }
        return sum / count;
    };
    auto smoothedPower = [&](int i) {
        float sum = power[i]; int count = 1;
        if (i > 0 && valid[i - 1] && rpm[i] - rpm[i - 1] <= 150.0f) { sum += power[i - 1]; ++count; }
        if (i + 1 < (int)valid.size() && valid[i + 1] && rpm[i + 1] - rpm[i] <= 150.0f) { sum += power[i + 1]; ++count; }
        return (sum / count) * powerScale;
    };
    for (int i = 1; i < (int)valid.size(); ++i) {
        if (!valid[i - 1] || !valid[i] || rpm[i] - rpm[i - 1] > 250.0f) continue;
        dl->AddLine({X(rpm[i - 1]), YT(smoothedTorque(i - 1))},
                     {X(rpm[i]), YT(smoothedTorque(i))}, torqueCol, 2.5f);
        dl->AddLine({X(rpm[i - 1]), YP(smoothedPower(i - 1))},
                     {X(rpm[i]), YP(smoothedPower(i))}, powerCol, 2.5f);
    }
    // Mark measured peak points, using the actual stored values.
    if (peakTi >= 0) {
        const ImVec2 q(X(rpm[peakTi]), YT(torque[peakTi]));
        dl->AddCircleFilled(q, 4.0f, torqueCol);
    }
    if (peakPi >= 0) {
        const ImVec2 q(X(rpm[peakPi]), YP(power[peakPi] * powerScale));
        dl->AddCircleFilled(q, 4.0f, powerCol);
    }
    dl->PopClipRect();

    // Axis titles, legend and peak readouts.
    dl->AddText({origin.x + 4.0f, plot0.y + 2.0f}, IM_COL32(65, 115, 165, 255), "TORQUE (Nm)");
    char ptitle[32]; std::snprintf(ptitle, sizeof ptitle, "POWER (%s)", powerUnitLabel);
    const ImVec2 pts = ImGui::CalcTextSize(ptitle);
    dl->AddText({end.x - pts.x - 5.0f, plot0.y + 2.0f}, IM_COL32(190, 125, 35, 255), ptitle);
    const char* xtitle = "ENGINE SPEED (RPM)";
    const ImVec2 xts = ImGui::CalcTextSize(xtitle);
    dl->AddText({plot0.x + (pw - xts.x) * 0.5f, end.y - 16.0f}, text, xtitle);

    const float legendY = origin.y + 3.0f;
    dl->AddLine({plot1.x - 220.0f, legendY + 6.0f}, {plot1.x - 198.0f, legendY + 6.0f}, torqueCol, 3.0f);
    dl->AddText({plot1.x - 193.0f, legendY}, text, "Torque");
    dl->AddLine({plot1.x - 125.0f, legendY + 6.0f}, {plot1.x - 103.0f, legendY + 6.0f}, powerCol, 3.0f);
    dl->AddText({plot1.x - 98.0f, legendY}, text, "Power");

    char peak[128];
    if (peakTi >= 0) {
        std::snprintf(peak, sizeof peak, "PEAK TORQUE  %.1f Nm @ %.0f RPM", torque[peakTi], rpm[peakTi]);
        dl->AddText({plot0.x + 8.0f, origin.y + 18.0f}, torqueCol, peak);
    }
    if (peakPi >= 0) {
        std::snprintf(peak, sizeof peak, "PEAK POWER  %.1f %s @ %.0f RPM", power[peakPi] * powerScale, powerUnitLabel, rpm[peakPi]);
        const ImVec2 ts = ImGui::CalcTextSize(peak);
        dl->AddText({plot1.x - ts.x - 8.0f, origin.y + 18.0f}, powerCol, peak);
    }
    ImGui::Dummy(sz);
}

static bool savePresetFile(const std::string& path, const phys::Structure& S, const phys::Controls& C,
                           bool autoDisplacement, double targetDisplacementCc) {
    const std::string tmp = path + ".tmp";   // write to temp, then rename: a failed save never corrupts an existing preset
    std::ofstream f(tmp);
    if (!f) return false;
    f << std::setprecision(17);
    auto put = [&](const auto& v) { f << v << '\n'; };
    put(5); put(S.offsets.size()); for (double v : S.offsets) put(v);
    const auto& p = S.cyl;
    put(p.bore); put(p.stroke); put(p.rod); put(p.cr); put(p.nInt); put(p.nEx);
    put(p.intOpen); put(p.intDur); put(p.intLift); put(p.intDia);
    put(p.exOpen); put(p.exDur); put(p.exLift); put(p.exDia);
    put(p.cd); put(p.hScale); put(p.Twall); put((int)p.springValveMode);
    put(p.valveMass); put(p.valveSpringRate); put(p.valvePreload); put(p.valveDamping); put(p.valveSeatRestitution);
    put(S.thrDia); put(S.plenumL); put(S.inertia); put(S.micDistance); put(S.priDia); put(S.priL);
    put(S.colDia); put(S.colL); put(S.coneL); put(S.chamDia); put(S.chamL); put(S.tailDia); put(S.tailL);
    put(S.os); put(S.cell);
    put(C.throttle); put(C.sparkBTDC); put(C.afr); put(C.burnDur); put(C.wiebeM); put(C.combEff);
    put(C.holdRpm); put(C.idleRpm); put(C.packing); put(C.friction); put(C.hw);
    put(C.exhGain); put(C.jetGain); put(C.blockGain); put(C.intakeGain); put(C.tickGain); put(C.popGain); put(C.gain);
    put((int)C.autoRevving); put((int)autoDisplacement); put(targetDisplacementCc);
    put(S.runnerL); put(S.runnerDia); put(S.portCc);
    put(S.vehicleMass); put(S.riderMass); put(S.tyreRadius); put(S.primaryRatio); put(S.finalRatio);
    put(S.drivetrainEfficiency); put(S.wheelInertia); put(S.rollingResistance); put(S.aeroCdA);
    put(S.gearRatios.size()); for (double v : S.gearRatios) put(v); put(S.firstGearNeutralPattern);
    put(C.powertrainEnabled); put(C.automaticTransmission); put(C.gear); put(C.clutch);
    put(C.rpmLimit); put(C.rpmWarning); put(C.rpmRecovery); put(C.stallRpm); put(C.shiftUpRpm); put(C.shiftDownRpm);
    f.close();
    std::error_code ec;
    if (f.fail()) { std::filesystem::remove(tmp, ec); return false; }
    std::filesystem::rename(tmp, path, ec);
    if (ec) { std::filesystem::remove(tmp, ec); return false; }
    return true;
}

static bool loadPresetFile(const std::string& path, phys::Structure& S, phys::Controls& C,
                           bool& autoDisplacement, double& targetDisplacementCc) {
    std::ifstream f(path);
    if (!f) return false;
    auto get = [&](auto& v) { return static_cast<bool>(f >> v); };
    int version = 0; size_t count = 0;
    if (!get(version) || (version < 1 || version > 5) || !get(count) || count < 1 || count > 8) return false;
    phys::Structure ns; phys::Controls nc;
    ns.offsets.resize(count); for (double& v : ns.offsets) if (!get(v)) return false;
    auto& p = ns.cyl; int spring = 0, autoRev = 0;
    if (!get(p.bore) || !get(p.stroke) || !get(p.rod) || !get(p.cr) ||
        !get(p.nInt) || !get(p.nEx) || !get(p.intOpen) || !get(p.intDur) ||
        !get(p.intLift) || !get(p.intDia) || !get(p.exOpen) || !get(p.exDur) ||
        !get(p.exLift) || !get(p.exDia) || !get(p.cd) || !get(p.hScale) ||
        !get(p.Twall) || !get(spring) || !get(p.valveMass) || !get(p.valveSpringRate) ||
        !get(p.valvePreload) || !get(p.valveDamping) || !get(p.valveSeatRestitution)) return false;
    p.springValveMode = spring != 0;
    if (!get(ns.thrDia) || !get(ns.plenumL) || !get(ns.inertia) || !get(ns.micDistance) || !get(ns.priDia) ||
        !get(ns.priL) || !get(ns.colDia) || !get(ns.colL) || !get(ns.coneL) ||
        !get(ns.chamDia) || !get(ns.chamL) || !get(ns.tailDia) || !get(ns.tailL) ||
        !get(ns.os) || !get(ns.cell)) return false;
    if (!get(nc.throttle) || !get(nc.sparkBTDC) || !get(nc.afr) || !get(nc.burnDur) ||
        !get(nc.wiebeM) || !get(nc.combEff) || !get(nc.holdRpm) || !get(nc.idleRpm) ||
        !get(nc.packing) || !get(nc.friction) || !get(nc.hw) || !get(nc.exhGain) ||
        !get(nc.jetGain) || !get(nc.blockGain) || !get(nc.intakeGain) ||
        !get(nc.tickGain) || !get(nc.popGain) || !get(nc.gain) || !get(autoRev)) return false;
    int autoDisp = 0;
    double targetCc = 0.0;
    if (version >= 2 && (!get(autoDisp) || !get(targetCc))) return false;
    if (version >= 3 && (!get(ns.runnerL) || !get(ns.runnerDia) || !get(ns.portCc))) return false;
    if (version >= 4) {
        size_t gears = 0;
        if (!get(ns.vehicleMass) || (version >= 5 && !get(ns.riderMass)) || !get(ns.tyreRadius) || !get(ns.primaryRatio) || !get(ns.finalRatio) ||
            !get(ns.drivetrainEfficiency) || !get(ns.wheelInertia) || !get(ns.rollingResistance) || !get(ns.aeroCdA) ||
            !get(gears) || gears < 1 || gears > 12) return false;
        ns.gearRatios.resize(gears); for (double& v : ns.gearRatios) if (!get(v) || v <= 0.05 || v > 8.0) return false;
        if (version >= 5 && !get(ns.firstGearNeutralPattern)) return false;
        if (!get(nc.powertrainEnabled) || !get(nc.automaticTransmission) || !get(nc.gear) || !get(nc.clutch) ||
            !get(nc.rpmLimit) || !get(nc.rpmWarning) || !get(nc.rpmRecovery) || !get(nc.stallRpm) ||
            !get(nc.shiftUpRpm) || !get(nc.shiftDownRpm)) return false;
        nc.gear = std::clamp(nc.gear, 0, (int)gears); nc.clutch = std::clamp(nc.clutch, 0.0, 1.0);
    }
    if (ns.runnerL > 1.0 || ns.runnerDia < 0 || ns.portCc < 1.0 || ns.vehicleMass < 20 || ns.vehicleMass > 2000 || ns.riderMass < 0 || ns.riderMass > 500 ||
        ns.tyreRadius < 0.1 || ns.tyreRadius > 1.0 || ns.primaryRatio <= 0 || ns.finalRatio <= 0 ||
        ns.drivetrainEfficiency <= 0 || ns.drivetrainEfficiency > 1.0) return false;
    nc.autoRevving = autoRev != 0; nc.starter = false;
    if (ns.os < 1 || ns.os > 4 || ns.cell < 0.005 || ns.cell > 0.1 ||
        p.bore <= 0 || p.stroke <= 0 || p.rod <= 0 || p.cr <= 1 ||
        p.valveMass <= 0 || p.valveSpringRate <= 0 || ns.micDistance < 0.1 || ns.micDistance > 20.0) return false;
    if (version == 1) {
        targetCc = (double)ns.offsets.size() * (0.25 * 3.14159265358979323846 * p.bore * p.bore * p.stroke) * 1e6;
        autoDisp = false;
    } else {
        if (!std::isfinite(targetCc) || targetCc < 10.0 || targetCc > 10000.0) return false;
        autoDisp = autoDisp != 0;
    }
    S = std::move(ns); C = nc; autoDisplacement = autoDisp; targetDisplacementCc = targetCc;
    return true;
}

static std::string sanitizePresetName(const char* name) {
    std::string safe;
    for (const unsigned char ch : std::string(name)) {
        if (std::isalnum(ch) || ch == '_' || ch == '-') safe.push_back((char)ch);
    }
    if (safe.empty()) safe = "engine";
    return safe;
}
static std::string presetPath(const char* name) {
    std::error_code ec; std::filesystem::create_directories("presets", ec);
    return (std::filesystem::path("presets") / (sanitizePresetName(name) + ".phys")).string();
}
// Sorted list of preset names (without extension) found in presets/.
static std::vector<std::string> listPresets() {
    std::vector<std::string> out; std::error_code ec;
    for (std::filesystem::directory_iterator it("presets", ec), end; !ec && it != end; it.increment(ec))
        if (it->is_regular_file(ec) && it->path().extension() == ".phys") out.push_back(it->path().stem().string());
    std::sort(out.begin(), out.end());
    return out;
}

int main() {
    Structure S; bool dirty = false, autoStart = false, ignitionOn = false, pendingLoad = false;
    bool autoDisplacement = false;
    double targetDisplacementCc = (double)S.offsets.size() * (0.25 * 3.14159265358979323846 * S.cyl.bore * S.cyl.bore * S.cyl.stroke) * 1e6;
    bool pendingSave = false, pendingDelete = false;
    bool manualStarterWasHeld = false;
    int preset = 1; char presetName[96] = "sherpa_452";
    std::vector<std::string> presetList; int selPreset = -1; double lastScan = -100;
    std::string presetMsg; bool presetMsgOk = true; double presetMsgT = -100;
    auto setMsg = [&](bool ok, const std::string& m) { presetMsg = m; presetMsgOk = ok; presetMsgT = ImGui::GetTime(); };
    auto refreshPresets = [&]() {
        presetList = listPresets();
        const std::string cur = sanitizePresetName(presetName);
        const auto it = std::find(presetList.begin(), presetList.end(), cur);
        selPreset = it == presetList.end() ? -1 : (int)(it - presetList.begin());
    };
    refreshPresets();
    auto rebuild = [&]() { ignitionOn = false; autoStart = false; auto n = std::make_unique<Engine>(FS, S); { std::lock_guard<std::mutex> lk(mtx); if (eng) n->ctl = eng->ctl; n->ctl.starter = false; n->ctl.ignitionOn = false; n->ctl.throttle = 0.0; eng.swap(n); } };
    rebuild();
    { std::lock_guard<std::mutex> lk(mtx); eng->ctl.starter = false; eng->ctl.ignitionOn = false; eng->ctl.throttle = 0.0; }
    ma_device dev; ma_device_config dc = ma_device_config_init(ma_device_type_playback);
    dc.playback.format = ma_format_f32; dc.playback.channels = 1; dc.sampleRate = FS; dc.dataCallback = audioCb; dc.periodSizeInFrames = 480;
    if (ma_device_init(nullptr, &dc, &dev) != MA_SUCCESS || ma_device_start(&dev) != MA_SUCCESS) { std::fprintf(stderr, "audio init failed\n"); return 1; }
    std::thread th(worker);
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3); glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* win = glfwCreateWindow(1500, 900, "PhysAudio - physics-based engine sound", nullptr, nullptr); if (!win) return 1;
    glfwMakeContextCurrent(win); glfwSwapInterval(1);
    IMGUI_CHECKVERSION(); ImGui::CreateContext(); ImGui::StyleColorsDark(); ImGui_ImplGlfw_InitForOpenGL(win, true); ImGui_ImplOpenGL3_Init("#version 330");

    // Numeric controls: direct entry, fine +/- nudges, and the original slider.
    // Values are entered in the same display units shown by the slider (e.g. mm).
    auto SD = [&](const char* l, double* v, double lo, double hi, const char* f = "%.3f", bool structural = false, double scale = 1.0) {
        ImGui::PushID(l);
        const double displayLo = lo * scale, displayHi = hi * scale;
        int decimals = 3;
        if (const char* dot = std::strchr(f, '.')) decimals = std::clamp(std::atoi(dot + 1), 0, 6);
        const double step = std::pow(10.0, -decimals);
        double shown = *v * scale;
        bool changed = false;
        ImGui::TextUnformatted(l);
        ImGui::SetNextItemWidth(112.0f);
        const bool inputChanged = ImGui::InputDouble("##value", &shown, step, step * 10.0, f);
        const bool inputCommitted = ImGui::IsItemDeactivatedAfterEdit();
        if (inputChanged) {
            *v = std::clamp(shown, displayLo, displayHi) / scale;
            changed = true;
        }
        ImGui::SameLine();
        bool buttonChanged = false;
        if (ImGui::SmallButton("-")) { *v = std::max(lo, *v - step / scale); changed = true; buttonChanged = true; }
        ImGui::SameLine();
        if (ImGui::SmallButton("+")) { *v = std::min(hi, *v + step / scale); changed = true; buttonChanged = true; }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1.0f);
        float slider = (float)(*v * scale);
        const bool sliderChanged = ImGui::SliderFloat("##slider", &slider, (float)displayLo, (float)displayHi, f);
        const bool sliderCommitted = ImGui::IsItemDeactivatedAfterEdit();
        if (sliderChanged) {
            *v = (double)slider / scale;
            changed = true;
        }
        if (structural && (buttonChanged || inputCommitted || sliderCommitted)) dirty = true;
        ImGui::PopID();
        return changed;
    };
    auto SI = [&](const char* l, int* v, int lo, int hi, bool structural = false) {
        ImGui::PushID(l);
        bool changed = false;
        ImGui::TextUnformatted(l);
        ImGui::SetNextItemWidth(112.0f);
        const bool inputChanged = ImGui::InputInt("##value", v, 1, 10);
        const bool inputCommitted = ImGui::IsItemDeactivatedAfterEdit();
        if (inputChanged) { *v = std::clamp(*v, lo, hi); changed = true; }
        ImGui::SameLine();
        bool buttonChanged = false;
        if (ImGui::SmallButton("-")) { *v = std::max(lo, *v - 1); changed = true; buttonChanged = true; }
        ImGui::SameLine();
        if (ImGui::SmallButton("+")) { *v = std::min(hi, *v + 1); changed = true; buttonChanged = true; }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1.0f);
        const bool sliderChanged = ImGui::SliderInt("##slider", v, lo, hi);
        const bool sliderCommitted = ImGui::IsItemDeactivatedAfterEdit();
        if (sliderChanged) changed = true;
        if (structural && (buttonChanged || inputCommitted || sliderCommitted)) dirty = true;
        ImGui::PopID();
        return changed;
    };
    std::vector<float> px, pp, pd, bx(720), by(720), sx, sy, mx, my, pvx, pvy;
    // One live sample per 50-RPM bin; bins are refreshed as the engine sweeps through them.
    std::vector<float> dynoRpm(281, 0.0f), dynoTorque(281, 0.0f), dynoPower(281, 0.0f);
    std::vector<unsigned char> dynoValid(281, 0);
    double lastDynoSample = -1.0;
    // GUI-only dyno sweep state. The engine's existing hold-RPM brake controller
    // is used as the dynamometer load; no engine equations or output calculations change.
    bool dynoRunActive = false;
    double dynoSweepStartTime = 0.0;
    double dynoSweepStartRpm = 1000.0;
    double dynoSweepEndRpm = 14000.0;
    double dynoSweepDuration = 60.0;
    double dynoOriginalHoldRpm = 0.0;
    int dynoPowerUnit = 0; // 0=kW, 1=hp, 2=bhp; display-only conversion
    std::vector<std::complex<double>> fa(4096);
    // Keep the GUI throttle/clutch settings separate from momentary keyboard overrides.
    // This lets Space/Shift act as hold-to-control inputs without changing the saved GUI values.
    double guiThrottleValue = 0.7;
    double guiClutchValue = 1.0;
    bool previousSpaceHeld = false;
    bool previousShiftHeld = false;

    while (!glfwWindowShouldClose(win)) {
        glfwPollEvents(); ImGui_ImplOpenGL3_NewFrame(); ImGui_ImplGlfw_NewFrame(); ImGui::NewFrame();
        Engine& e = *eng;
        // Edit a GUI-owned controls copy. The worker sees one coherent snapshot
        // applied under mtx near the end of the frame, never partially edited fields.
        Controls c;
        { std::lock_guard<std::mutex> lk(mtx); c = e.ctl; }
        // When a key is not being held, follow external changes (preset loads, etc.).
        if (!previousSpaceHeld) guiThrottleValue = c.throttle;
        if (!previousShiftHeld) guiClutchValue = c.clutch;
        CylinderParams& cy = S.cyl;
        ImGui::SetNextWindowPos({0, 0}); ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("main", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
        ImGui::BeginChild("controls", {430, 0}, ImGuiChildFlags_Borders);
        if (ImGui::CollapsingHeader("Driver", ImGuiTreeNodeFlags_DefaultOpen)) {
            SD("Throttle", &guiThrottleValue, 0, 1);
            ImGui::TextDisabled("Keyboard: hold SPACE = throttle | hold SHIFT = clutch | UP/DOWN = gear");
            if (!dynoRunActive) SD("Hold RPM (dyno, 0=free)", &c.holdRpm, 0, 14000, "%.0f");
            else ImGui::TextDisabled("Hold RPM: dyno sweep control");
            SD("Idle RPM", &c.idleRpm, 500, 3000, "%.0f");
            ImGui::Separator(); ImGui::TextUnformatted("Powertrain");
            ImGui::Checkbox("Enable transmission / vehicle dynamics", &c.powertrainEnabled);
            if (c.powertrainEnabled) {
                const char* transModes[] = {"Manual", "Automatic"}; int transMode = c.automaticTransmission ? 1 : 0;
                if (ImGui::Combo("Transmission mode", &transMode, transModes, 2)) {
                    const bool switchingToAutomatic = (transMode == 1 && !c.automaticTransmission);
                    c.automaticTransmission = transMode == 1;
                    if (switchingToAutomatic) {
                        // Automatic mode always takes control from neutral; it will
                        // select first gear only when throttle is requested.
                        c.gear = 0;
                        c.clutch = 1.0;
                    }
                }
                const int gearCountUI = (int)S.gearRatios.size();
                auto positionOfGear = [&](int gear) { return S.firstGearNeutralPattern ? (gear == 0 ? 1 : gear == 1 ? 0 : gear) : gear; };
                auto gearAtPosition = [&](int pos) { return S.firstGearNeutralPattern ? (pos == 0 ? 1 : pos == 1 ? 0 : pos) : pos; };
                auto shiftManual = [&](int direction) {
                    if (c.automaticTransmission || c.clutch < 0.80) return;
                    const int oldGear = c.gear;
                    int pos = positionOfGear(std::clamp(c.gear, 0, gearCountUI));
                    pos = std::clamp(pos + direction, 0, gearCountUI);
                    c.gear = gearAtPosition(pos);
                    if (oldGear == 0 && c.gear != 0) guiClutchValue = 0.0;
                    else if (c.gear == 0) guiClutchValue = 1.0;
                    c.clutch = (c.gear == 0) ? 1.0 : guiClutchValue;
                };
                ImGui::Text("Gear: %s", c.gear == 0 ? "N" : std::to_string(c.gear).c_str());
                ImGui::SameLine(); ImGui::TextDisabled("(pull clutch to shift)");
                if (ImGui::Button("N")) {
                    if (!c.automaticTransmission && c.clutch >= 0.80) {
                        c.gear = 0; guiClutchValue = 1.0; c.clutch = 1.0;
                    }
                }
                ImGui::SameLine(); if (ImGui::Button("- Gear")) shiftManual(-1);
                ImGui::SameLine(); if (ImGui::Button("+ Gear")) shiftManual(1);
                if (!c.automaticTransmission) SD("Clutch lever (1=pulled / disengaged)", &guiClutchValue, 0, 1, "%.2f");
                SD("Physical RPM limit", &c.rpmLimit, 3000, 20000, "%.0f");
                SD("RPM warning", &c.rpmWarning, 2000, 20000, "%.0f");
                SD("RPM recovery", &c.rpmRecovery, 2000, 20000, "%.0f");
                SD("Stall threshold RPM", &c.stallRpm, 200, 1500, "%.0f");
                SD("Auto shift up RPM", &c.shiftUpRpm, 2000, 20000, "%.0f");
                SD("Auto shift down RPM", &c.shiftDownRpm, 800, 12000, "%.0f");
            }
            ImGui::Checkbox("Auto revving (legacy hunting idle)", &c.autoRevving);
            // The hold-to-start control behaves like a real starter: pressing it
            // enables ignition and cranks; releasing it stops cranking. If the
            // engine has not caught yet, ignition is switched back off on release.
            ImGui::Button("Starter (hold)");
            const bool held = ImGui::IsItemActive();
            double currentRpm; { std::lock_guard<std::mutex> lk(mtx); currentRpm = e.rpm(); }
            const bool engineRunning = currentRpm > 700.0;

            if (held) {
                ignitionOn = true;
                autoStart = false; // manual starter takes priority over auto-start
            } else if (manualStarterWasHeld && !engineRunning && !autoStart) {
                ignitionOn = false;
            }
            manualStarterWasHeld = held;
            ImGui::SameLine();

            // The main button reflects whether the crankshaft has actually
            // reached running speed, not merely whether ignition is enabled.
            if (engineRunning) {
                if (ImGui::Button("STOP ENGINE")) {
                    ignitionOn = false;
                    autoStart = false;
                    c.starter = false;
                    c.throttle = 0.0;
                }
            } else {
                if (ImGui::Button("START ENGINE")) {
                    ignitionOn = true;
                    autoStart = true;
                }
            }
            ImGui::SameLine(); if (ImGui::Button("Rebuild / reset")) dirty = true;

            if (autoStart && engineRunning) autoStart = false;
            c.ignitionOn = ignitionOn;
            c.starter = ignitionOn && !engineRunning && (held || autoStart);
            ImGui::TextDisabled("Engine: %s", c.stalled ? "STALLED - disengage clutch and restart" : (engineRunning ? "RUNNING" : (c.starter ? "STARTING" : "OFF")));
            double lg = std::log10(c.gain); SD("Volume (log10)", &lg, -3.5, -0.5, "%.2f"); c.gain = std::pow(10.0, lg);
            const double oldMicDistance = S.micDistance;
            SD("Mic distance [m]", &S.micDistance, 0.1, 10, "%.2f");
            if (S.micDistance != oldMicDistance) { std::lock_guard<std::mutex> lk(mtx); e.setMic(S.micDistance); }
        }
        if (ImGui::CollapsingHeader("Layout / geometry (rebuilds on release)", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* names[] = {"Single", "Twin 270", "Twin 360", "V-twin 90", "Triple 240", "Inline-4", "Custom"};
            if (ImGui::Combo("Firing layout", &preset, names, 7)) {
                const std::vector<std::vector<double>> o = {{0}, {0, 270}, {0, 360}, {0, 270}, {0, 240, 480}, {0, 180, 360, 540}};
                if (preset < 6) S.offsets = o[preset]; dirty = true; }
            int n = (int)S.offsets.size(); int n0 = n; SI("Cylinders", &n, 1, 8, true);
            if (n != n0) { S.offsets.resize(n); for (int i = 0; i < n; ++i) S.offsets[i] = 720.0 * i / n; preset = 6; }
            for (int i = 0; i < n; ++i) { char l[32]; std::snprintf(l, sizeof l, "Offset cyl %d [deg]", i + 1); SD(l, &S.offsets[i], 0, 719, "%.0f", true); }

            if (ImGui::Checkbox("Automatic displacement matching", &autoDisplacement)) {
                if (autoDisplacement)
                    targetDisplacementCc = (double)S.offsets.size() * (0.25 * 3.14159265358979323846 * cy.bore * cy.bore * cy.stroke) * 1e6;
            }
            if (autoDisplacement) {
                const bool targetChanged = SD("Target total displacement [cc]", &targetDisplacementCc, 10, 10000, "%.1f", true);
                const bool boreChanged = SD("Bore [mm]", &cy.bore, 0.03, 0.120, "%.1f", true, 1e3);
                if (targetChanged || boreChanged || n != n0) {
                    const double requiredStroke = (targetDisplacementCc * 1e-6) /
                        ((double)S.offsets.size() * 0.25 * 3.14159265358979323846 * cy.bore * cy.bore);
                    if (requiredStroke >= 0.03 && requiredStroke <= 0.120) cy.stroke = requiredStroke;
                }
                const double actualCc = (double)S.offsets.size() * (0.25 * 3.14159265358979323846 * cy.bore * cy.bore * cy.stroke) * 1e6;
                ImGui::Text("Stroke [mm]: %.2f (automatic)", cy.stroke * 1e3);
                ImGui::Text("Actual total displacement: %.1f cc", actualCc);
                const double requiredStroke = (targetDisplacementCc * 1e-6) /
                    ((double)S.offsets.size() * 0.25 * 3.14159265358979323846 * cy.bore * cy.bore);
                if (requiredStroke < 0.03 || requiredStroke > 0.120)
                    ImGui::TextColored(ImVec4(1, 0.35f, 0.25f, 1), "Target cannot be reached with current bore/stroke limits (30-120 mm).");
            } else {
                SD("Bore [mm]", &cy.bore, 0.03, 0.120, "%.1f", true, 1e3);
                SD("Stroke [mm]", &cy.stroke, 0.03, 0.120, "%.1f", true, 1e3);
            }
            SD("Rod [mm]", &cy.rod, 0.06, 0.20, "%.1f", true, 1e3);
            SD("Compression ratio", &cy.cr, 6, 16, "%.1f", true); SD("Flywheel inertia [kg m2]", &S.inertia, 0.01, 0.5, "%.3f", true);
            if (ImGui::TreeNode("Vehicle & gearing configuration")) {
                ImGui::TextDisabled("All mass values are kg. Ratios are reduction ratios (input speed / output speed).");
                SD("Bike mass [kg]", &S.vehicleMass, 50, 1200, "%.1f", true);
                SD("Rider + luggage mass [kg]", &S.riderMass, 0, 500, "%.1f", true);
                ImGui::Text("Combined running mass: %.1f kg", S.vehicleMass + S.riderMass);
                SD("Rear tyre rolling radius [m]", &S.tyreRadius, 0.18, 0.45, "%.3f", true);
                SD("Primary reduction ratio", &S.primaryRatio, 1.0, 4.5, "%.3f", true);
                SD("Final drive ratio (rear/front sprocket)", &S.finalRatio, 1.0, 6.0, "%.3f", true);
                SD("Drivetrain efficiency", &S.drivetrainEfficiency, 0.70, 1.0, "%.3f", true);
                SD("Combined wheel inertia [kg m2]", &S.wheelInertia, 0.1, 8.0, "%.2f", true);
                SD("Rolling resistance coefficient", &S.rollingResistance, 0.001, 0.05, "%.4f", true);
                SD("Aerodynamic CdA [m2]", &S.aeroCdA, 0.2, 1.5, "%.3f", true);
                int pattern = S.firstGearNeutralPattern ? 1 : 0;
                const char* patterns[] = {"N-1-2-3-4-5-6 (neutral below 1st)", "1-N-2-3-4-5-6 (neutral between 1st/2nd)"};
                if (ImGui::Combo("Shift pattern", &pattern, patterns, 2)) {
                    S.firstGearNeutralPattern = pattern == 1;
                    c.gear = 0;
                }
                int gearCount = (int)S.gearRatios.size();
                if (SI("Number of forward gears", &gearCount, 1, 12, true)) {
                    S.gearRatios.resize((size_t)gearCount, S.gearRatios.empty() ? 1.0 : S.gearRatios.back());
                    c.gear = std::clamp(c.gear, 0, gearCount);
                }
                if (ImGui::Button("+ Add gear")) { if (S.gearRatios.size() < 12) S.gearRatios.push_back(S.gearRatios.empty() ? 1.0 : S.gearRatios.back() * 0.90); }
                ImGui::SameLine(); if (ImGui::Button("- Remove top gear")) { if (S.gearRatios.size() > 1) { S.gearRatios.pop_back(); c.gear = std::min(c.gear, (int)S.gearRatios.size()); } }
                for (int gi = 0; gi < (int)S.gearRatios.size(); ++gi) { char gl[48]; std::snprintf(gl, sizeof gl, "Gear %d ratio", gi + 1); SD(gl, &S.gearRatios[(size_t)gi], 0.2, 8.0, "%.3f", true); }
                ImGui::TreePop();
            }
            double dispNow; { std::lock_guard<std::mutex> lk(mtx); dispNow = e.displacement(); }
            ImGui::Text("Displacement %.1f cc", dispNow * 1e6);
            SD("Plenum [L]", &S.plenumL, 0.2, 20, "%.1f", true); SD("Throttle body dia [mm]", &S.thrDia, 0.02, 0.09, "%.0f", true, 1e3);
            SD("Intake runner length [mm] (0=off)", &S.runnerL, 0.0, 0.6, "%.0f", true, 1e3); SD("Runner dia [mm] (0=auto)", &S.runnerDia, 0.0, 0.08, "%.0f", true, 1e3); SD("Port volume [cc]", &S.portCc, 20, 1500, "%.0f", true);
        }
        if (ImGui::CollapsingHeader("Exhaust (0 = auto)")) {
            SD("Primary dia [mm]", &S.priDia, 0.02, 0.07, "%.0f", true, 1e3); SD("Primary length [mm]", &S.priL, 0.1, 1.2, "%.0f", true, 1e3);
            SD("Collector dia [mm]", &S.colDia, 0, 0.1, "%.0f", true, 1e3); SD("Collector length [mm]", &S.colL, 0.05, 0.8, "%.0f", true, 1e3);
            SD("Cone length [mm]", &S.coneL, 0.03, 0.4, "%.0f", true, 1e3); SD("Chamber dia [mm]", &S.chamDia, 0, 0.2, "%.0f", true, 1e3);
            SD("Chamber length [mm]", &S.chamL, 0.05, 0.9, "%.0f", true, 1e3); SD("Tail dia [mm]", &S.tailDia, 0, 0.1, "%.0f", true, 1e3);
            SD("Tail length [mm]", &S.tailL, 0.05, 1.2, "%.0f", true, 1e3);
            SD("Packing damping [1/s]", &c.packing, 0, 600, "%.0f"); SD("Pipe friction", &c.friction, 0, 0.15); SD("Wall heat loss [W/m2K]", &c.hw, 0, 300, "%.0f");
        }
        if (ImGui::CollapsingHeader("Valves & heat loss")) {
            const char* valveModes[] = {"Kinematic (ideal cam)", "Spring-return (mass / spring)"};
            int valveMode = cy.springValveMode ? 1 : 0;
            if (ImGui::Combo("Valve actuation", &valveMode, valveModes, 2)) cy.springValveMode = valveMode == 1;
            if (cy.springValveMode) {
                SD("Valve mass [kg]", &cy.valveMass, 0.01, 0.12, "%.3f");
                SD("Spring rate [N/m]", &cy.valveSpringRate, 5000, 60000, "%.0f");
                SD("Spring preload [N]", &cy.valvePreload, 10, 250, "%.0f");
                SD("Spring damping [Ns/m]", &cy.valveDamping, 1, 150, "%.1f");
                SD("Seat restitution", &cy.valveSeatRestitution, 0, 0.5, "%.2f");
            }
            SI("Intake valves", &cy.nInt, 1, 3); SI("Exhaust valves", &cy.nEx, 1, 3);
            SD("Intake open [deg]", &cy.intOpen, 300, 400, "%.0f"); SD("Intake duration", &cy.intDur, 180, 320, "%.0f"); SD("Intake lift [mm]", &cy.intLift, 0.004, 0.016, "%.1f", false, 1e3); SD("Intake valve dia [mm]", &cy.intDia, 0.015, 0.05, "%.1f", false, 1e3);
            SD("Exhaust open [deg]", &cy.exOpen, 90, 170, "%.0f"); SD("Exhaust duration", &cy.exDur, 180, 320, "%.0f"); SD("Exhaust lift [mm]", &cy.exLift, 0.004, 0.016, "%.1f", false, 1e3); SD("Exhaust valve dia [mm]", &cy.exDia, 0.015, 0.05, "%.1f", false, 1e3);
            SD("Discharge coeff", &cy.cd, 0.4, 0.9, "%.2f"); SD("Heat loss scale", &cy.hScale, 0.2, 6, "%.2f");
        }
        if (ImGui::CollapsingHeader("Combustion")) {
            SD("Spark advance [deg BTDC]", &c.sparkBTDC, 0, 50, "%.0f"); SD("AFR", &c.afr, 10, 18, "%.1f"); SD("Burn duration [deg]", &c.burnDur, 20, 120, "%.0f");
            SD("Wiebe shape", &c.wiebeM, 0.5, 4, "%.1f"); SD("Combustion efficiency", &c.combEff, 0.5, 1, "%.2f");
        }
        if (ImGui::CollapsingHeader("Sound sources")) {
            SD("Exhaust", &c.exhGain, 0, 3, "%.2f"); SD("Jet turbulence", &c.jetGain, 0, 10, "%.2f"); SD("Block / combustion", &c.blockGain, 0, 10, "%.2f");
            SD("Intake", &c.intakeGain, 0, 10, "%.2f"); SD("Valve ticks", &c.tickGain, 0, 10, "%.2f"); SD("Pops (overrun)", &c.popGain, 0, 5, "%.2f");
        }
        if (ImGui::CollapsingHeader("Quality (rebuilds)")) { int os = S.os; SI("Oversampling", &os, 1, 4, true); S.os = os; SD("Grid cell [mm]", &S.cell, 0.008, 0.04, "%.0f", true, 1e3); }
        if (ImGui::CollapsingHeader("Custom presets", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::GetTime() - lastScan > 2.0) { lastScan = ImGui::GetTime(); refreshPresets(); }   // pick up files added/removed externally
            ImGui::InputText("Preset name", presetName, sizeof(presetName));
            const std::string cur = sanitizePresetName(presetName);
            const bool exists = std::find(presetList.begin(), presetList.end(), cur) != presetList.end();
            ImGui::BeginChild("presetList", {0, 110}, ImGuiChildFlags_Borders);
            if (presetList.empty()) ImGui::TextDisabled("No saved presets yet");
            for (int i = 0; i < (int)presetList.size(); ++i) {
                if (ImGui::Selectable(presetList[i].c_str(), selPreset == i, ImGuiSelectableFlags_AllowDoubleClick)) {
                    selPreset = i; std::snprintf(presetName, sizeof presetName, "%s", presetList[i].c_str());
                    if (ImGui::IsMouseDoubleClicked(0)) pendingLoad = true;
                }
            }
            ImGui::EndChild();
            if (ImGui::Button("Save current settings")) { if (exists) ImGui::OpenPopup("Overwrite preset?"); else pendingSave = true; }
            ImGui::SameLine();
            ImGui::BeginDisabled(!exists);
            if (ImGui::Button("Load preset")) pendingLoad = true;
            ImGui::SameLine();
            if (ImGui::Button("Delete")) ImGui::OpenPopup("Delete preset?");
            ImGui::EndDisabled();
            ImGui::SameLine();
            if (ImGui::Button("Refresh")) refreshPresets();
            if (ImGui::BeginPopupModal("Overwrite preset?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
                ImGui::Text("'%s' already exists. Overwrite it?", cur.c_str());
                if (ImGui::Button("Overwrite")) { pendingSave = true; ImGui::CloseCurrentPopup(); }
                ImGui::SameLine(); if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
                ImGui::EndPopup();
            }
            if (ImGui::BeginPopupModal("Delete preset?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
                ImGui::Text("Permanently delete '%s'?", cur.c_str());
                if (ImGui::Button("Delete")) { pendingDelete = true; ImGui::CloseCurrentPopup(); }
                ImGui::SameLine(); if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
                ImGui::EndPopup();
            }
            if (pendingSave) {
                pendingSave = false;
                if (savePresetFile(presetPath(presetName), S, c, autoDisplacement, targetDisplacementCc)) { setMsg(true, "Saved " + cur); refreshPresets(); }
                else setMsg(false, "Could not save " + cur);
            }
            if (pendingDelete) {
                pendingDelete = false; std::error_code ec;
                if (std::filesystem::remove(presetPath(presetName), ec) && !ec) { setMsg(true, "Deleted " + cur); refreshPresets(); }
                else setMsg(false, "Could not delete " + cur);
            }
            if (ImGui::GetTime() - presetMsgT < 6.0) ImGui::TextColored(presetMsgOk ? ImVec4(0.4f, 1, 0.4f, 1) : ImVec4(1, 0.3f, 0.3f, 1), "%s", presetMsg.c_str());
            else ImGui::TextDisabled("presets/<name>.phys | double-click a preset to load");
        }

        // Keyboard driving controls. They supplement (do not replace) the GUI controls:
        // hold Shift = clutch disengaged, Up/Down = shift, hold Space = full throttle.
        // Keep driving keys active while the simulator window is focused, including
        // while a GUI slider is under the mouse. Text-entry widgets still retain
        // keyboard ownership so typing into them is not interpreted as driving.
        const bool keyboardFocus = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
                                   !ImGui::GetIO().WantTextInput;
        const bool shiftHeld = keyboardFocus && (ImGui::IsKeyDown(ImGuiKey_LeftShift) || ImGui::IsKeyDown(ImGuiKey_RightShift));
        const bool spaceHeld = keyboardFocus && ImGui::IsKeyDown(ImGuiKey_Space);
        c.throttle = spaceHeld ? 1.0 : guiThrottleValue;
        if (c.powertrainEnabled && !c.automaticTransmission) {
            c.clutch = (c.gear == 0) ? 1.0 : (shiftHeld ? 1.0 : guiClutchValue);
            const int gearCountUI = (int)S.gearRatios.size();
            auto positionOfGear = [&](int gear) { return S.firstGearNeutralPattern ? (gear == 0 ? 1 : gear == 1 ? 0 : gear) : gear; };
            auto gearAtPosition = [&](int pos) { return S.firstGearNeutralPattern ? (pos == 0 ? 1 : pos == 1 ? 0 : pos) : pos; };
            auto shiftManual = [&](int direction) {
                // Sequential gearbox can be shifted clutchlessly; the engine/wheel
                // speed mismatch is handled by the existing drivetrain slip model.
                const int oldGear = c.gear;
                int pos = positionOfGear(std::clamp(c.gear, 0, gearCountUI));
                pos = std::clamp(pos + direction, 0, gearCountUI);
                c.gear = gearAtPosition(pos);
                // Neutral automatically holds the clutch disengaged. Selecting a
                // forward gear returns clutch control to the GUI/Shift key instead
                // of carrying the neutral value (1.0) into the selected gear.
                if (oldGear == 0 && c.gear != 0) guiClutchValue = 0.0;
                else if (c.gear == 0) guiClutchValue = 1.0;
            };
            if (keyboardFocus) {
                if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, false)) shiftManual(1);
                if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, false)) shiftManual(-1);
            }
        } else {
            c.clutch = guiClutchValue;
        }
        previousSpaceHeld = spaceHeld;
        previousShiftHeld = shiftHeld;

        ImGui::EndChild(); ImGui::SameLine();
        // live parameter copy (valves/heat) into the running engine
        {
            std::lock_guard<std::mutex> lk(mtx);
            e.ctl = c;
            CylinderParams& d = e.cp;
            d.nInt = cy.nInt; d.nEx = cy.nEx; d.intOpen = cy.intOpen; d.intDur = cy.intDur; d.intLift = cy.intLift; d.intDia = cy.intDia;
            d.exOpen = cy.exOpen; d.exDur = cy.exDur; d.exLift = cy.exLift; d.exDia = cy.exDia; d.cd = cy.cd; d.hScale = cy.hScale;
            d.springValveMode = cy.springValveMode; d.valveMass = cy.valveMass; d.valveSpringRate = cy.valveSpringRate;
            d.valvePreload = cy.valvePreload; d.valveDamping = cy.valveDamping; d.valveSeatRestitution = cy.valveSeatRestitution;
        }
        ImGui::BeginChild("monitor", {0, 0}, ImGuiChildFlags_Borders);
        const double dynoNow = ImGui::GetTime();

        // Sweep the existing hold-RPM target from idle toward the GUI's 14,000-RPM
        // operating range. The user's throttle setting is left untouched.
        if (dynoRunActive) {
            const double elapsed = dynoNow - dynoSweepStartTime;
            const double progress = std::clamp(elapsed / dynoSweepDuration, 0.0, 1.0);
            const double target = dynoSweepStartRpm + (dynoSweepEndRpm - dynoSweepStartRpm) * progress;
            std::lock_guard<std::mutex> sweepLock(mtx);
            if (e.rpm() <= 700.0 || progress >= 1.0) {
                c.holdRpm = dynoOriginalHoldRpm;
                dynoRunActive = false;
            } else {
                c.holdRpm = target;
            }
        }

        const char* powerUnits[] = { "kW", "HP", "BHP" };
        ImGui::SetNextItemWidth(92.0f);
        ImGui::Combo("Power unit", &dynoPowerUnit, powerUnits, 3);
        ImGui::SameLine();
        if (!dynoRunActive) {
            if (ImGui::Button("Start dyno sweep")) {
                std::lock_guard<std::mutex> startLock(mtx);
                if (e.rpm() > 700.0) {
                    std::fill(dynoValid.begin(), dynoValid.end(), 0);
                    dynoOriginalHoldRpm = c.holdRpm;
                    dynoSweepStartRpm = std::max(1000.0, c.idleRpm + 200.0);
                    dynoSweepStartTime = dynoNow;
                    dynoRunActive = true;
                    c.holdRpm = dynoSweepStartRpm;
                    lastDynoSample = dynoNow;
                }
            }
        } else {
            if (ImGui::Button("Stop dyno sweep")) {
                std::lock_guard<std::mutex> stopLock(mtx);
                c.holdRpm = dynoOriginalHoldRpm;
                dynoRunActive = false;
            }
            ImGui::SameLine();
            const double progress = std::clamp((dynoNow - dynoSweepStartTime) / dynoSweepDuration, 0.0, 1.0);
            ImGui::Text("Sweep: %.0f -> %.0f RPM  |  %.0f%%", dynoSweepStartRpm, dynoSweepEndRpm, progress * 100.0);
        }
        ImGui::SameLine();
        if (ImGui::Button("Clear dyno curve")) { std::fill(dynoValid.begin(), dynoValid.end(), 0); }
        ImGui::SameLine();
        ImGui::TextDisabled("Set throttle before the run; dyno sweep keeps it unchanged.");
        // The sweep buttons and ramp edit the GUI copy; publish its hold target.
        { std::lock_guard<std::mutex> lk(mtx); e.ctl.holdRpm = c.holdRpm; }

        // Read only the engine's existing brake-torque and power outputs. Samples are
        // indexed by measured RPM, not by the requested hold target.
        if (dynoNow - lastDynoSample >= 0.08) {
            std::lock_guard<std::mutex> sampleLock(mtx);
            const double sampleRpm = e.rpm();
            if (sampleRpm > 700.0 && dynoRunActive) {
                const int bin = std::clamp((int)std::lround(sampleRpm / 50.0), 0, 280);
                dynoRpm[bin] = (float)sampleRpm;
                dynoTorque[bin] = (float)e.brakeNm();
                dynoPower[bin] = (float)e.powerKW();
                dynoValid[bin] = 1;
            }
            lastDynoSample = dynoNow;
        }
        const ImVec2 dynoAvail = ImGui::GetContentRegionAvail();
        dynoPlot(dynoRpm, dynoTorque, dynoPower, dynoValid, ImVec2(std::max(240.0f, dynoAvail.x - 8.0f), 300.0f), dynoPowerUnit);
        Cylinder cl;
        double rpmNow, crankNow, peakNow, torqueNow, powerNow, mapNow, exhTempNow, exhFlowNow, mic, outputPeak, vehicleSpeedNow;
        long popCount;
        {
            std::lock_guard<std::mutex> lk(mtx);
            cl = e.cylinder(0);
            rpmNow = e.rpm(); crankNow = e.crankDeg(); peakNow = e.pkLast; vehicleSpeedNow = e.vehicleSpeedKmh();
            torqueNow = e.brakeNm(); powerNow = e.powerKW(); mapNow = e.pMan();
            exhTempNow = e.exhaustT(); exhFlowNow = e.exhaustFlow();
            mic = e.micPk; outputPeak = e.outPk; popCount = e.pops;
        }
        ImGui::Text("Vehicle %.1f km/h | Gear %s | clutch %.2f | %s%s", vehicleSpeedNow, c.gear == 0 ? "N" : std::to_string(c.gear).c_str(), c.clutch, c.limiterActive ? "LIMITER " : "", c.overRev ? "MECHANICAL OVER-REV" : (c.stalled ? "STALLED" : ""));
        if (rpmNow >= std::min(c.rpmWarning, c.rpmLimit)) ImGui::TextColored(ImVec4(1, 0.55f, 0.15f, 1), "RPM WARNING: approaching physical limit %.0f RPM", c.rpmLimit);
        ImGui::Text("RPM %.0f | crank %.0f deg | cyl p %.1f bar | T %.0f K | peak p (last cycle) %.1f bar | torque %.1f Nm | power %.1f kW | MAP %.0f kPa | exh T %.0f K",
                    rpmNow, crankNow, cl.p / 1e5, cl.T, peakNow / 1e5, torqueNow, powerNow, mapNow / 1e3, exhTempNow);
        ImGui::Text("Charge %.1f mg (fuel %.2f mg, burnt %.2f mg) | exhaust flow %.1f g/s | firing %.1f Hz | pops %ld",
                    cl.m * 1e6, cl.mf * 1e6, cl.mb * 1e6, exhFlowNow * 1e3, rpmNow / 60.0 * (double)S.offsets.size() / 2.0, popCount);
        ImGui::Text("Mic peak %.0f Pa (%.0f dB SPL) | output peak %.2f%s", mic, 20 * std::log10(mic / 2e-5 + 1e-9), outputPeak, outputPeak > 1 ? " (LIMITING - lower volume)" : "");
        const float load = cpuLoad.load(); ImGui::TextColored(load > 0.85f ? ImVec4(1, 0.3f, 0.3f, 1) : ImVec4(0.4f, 1, 0.4f, 1), "Audio CPU load %.0f%% | underruns %u%s",
                    load * 100, underruns.load(), load > 0.85f ? "  (raise grid cell / lower oversampling)" : "");
        // gather telemetry
        const int NF = 16384, NM = 2064;
        pvx.clear(); pvy.clear();
        mx.resize(NM); my.resize(NM);
        {
            // Copy telemetry while the worker is paused at its chunk boundary.
            // This prevents ring-buffer wraparound from racing the GUI reader.
            std::lock_guard<std::mutex> lk(mtx);
            const unsigned w = e.tWr.load(std::memory_order_acquire);
            const unsigned wa = e.tWa.load(std::memory_order_acquire);
            std::fill(by.begin(), by.end(), 0.f);
            for (int i = 0; i < NF; ++i) {
                const unsigned k = (w - NF + (unsigned)i) & (Engine::kF - 1);
                by[std::min(719, (int)e.tTh[k])] = e.tP[k];
                if (i % 4 == 0) { pvx.push_back(e.tV[k]); pvy.push_back(e.tP[k]); }
            }
            for (int i = 0; i < NM; ++i) {
                mx[i] = (float)(i * 1000.0 / FS);
                my[i] = e.tMic[(wa - (unsigned)NM + (unsigned)i) & (Engine::kA - 1)];
            }
            for (int i = 0; i < 4096; ++i)
                fa[i] = (double)e.tMic[(wa - 4096u + (unsigned)i) & (Engine::kA - 1)] *
                        (0.5 - 0.5 * std::cos(2 * kPi * i / 4095));
            e.exhProfile(px, pp, pd);
        }
        for (int i = 0; i < 720; ++i) bx[i] = (float)i;
        fft(fa); const int NS = (int)(4000.0 / FS * 4096); sx.resize(NS); sy.resize(NS);
        for (int i = 1; i < NS; ++i) { sx[i] = (float)(i * (double)FS / 4096); sy[i] = (float)(20 * std::log10(std::abs(fa[i]) * 4.0 / 4096 + 1e-9)); } sx[0] = 0; sy[0] = sy[1];
        const ImVec2 av = ImGui::GetContentRegionAvail(); const ImVec2 sz((av.x - 12) / 2, std::max(90.f, (av.y - 3 * 22) / 3));
        auto wrap = [](double v) { return (float)std::fmod(v + 1440.0, 720.0); };
        const std::vector<VLine> vl = {{(float)(720.0 - c.sparkBTDC), IM_COL32(255, 60, 60, 255)}, {wrap(cy.exOpen), IM_COL32(255, 150, 40, 255)}, {wrap(cy.exOpen + cy.exDur), IM_COL32(255, 150, 40, 255)},
                                       {wrap(cy.intOpen), IM_COL32(70, 130, 255, 255)}, {wrap(cy.intOpen + cy.intDur), IM_COL32(70, 130, 255, 255)}};
        ImGui::BeginGroup(); plot("Cylinder pressure [bar] vs crank angle [deg] (red=spark, orange=exhaust, blue=intake)", bx.data(), by.data(), 720, sz, 0, 720, 0, 0, IM_COL32(80, 220, 120, 255), vl, "deg", "bar"); ImGui::EndGroup(); ImGui::SameLine();
        ImGui::BeginGroup(); plot("P-V diagram: pressure [bar] vs volume [cc]", pvx.data(), pvy.data(), (int)pvx.size(), sz, 0, 0, 0, 0, IM_COL32(240, 200, 60, 255), {}, "cc", "bar"); ImGui::EndGroup();
        ImGui::BeginGroup(); plot("Exhaust pressure [bar abs] along pipe (valve left, open end right)", px.data(), pp.data(), (int)px.size(), sz, 0, 0, 0, 0, IM_COL32(90, 150, 255, 255), {}, "m", "bar"); ImGui::EndGroup(); ImGui::SameLine();
        ImGui::BeginGroup(); plot("Mic pressure [Pa], last 43 ms", mx.data(), my.data(), NM, sz, 0, 0, 0, 0, IM_COL32(80, 220, 120, 255), {}, "ms", "Pa"); ImGui::EndGroup();
        ImGui::BeginGroup(); plot("Pipe diameter [mm]", px.data(), pd.data(), (int)px.size(), sz, 0, 0, 0, 0, IM_COL32(220, 220, 220, 255), {}, "m", "mm"); ImGui::EndGroup(); ImGui::SameLine();
        ImGui::BeginGroup(); plot("Spectrum [dB re 1 Pa peak] 0-4 kHz (pipe resonances = peaks)", sx.data(), sy.data(), NS, sz, 0, 0, -60, 0, IM_COL32(240, 100, 200, 255), {}, "Hz", "dB"); ImGui::EndGroup();
        ImGui::EndChild(); ImGui::End(); ImGui::Render();
        int dw, dh; glfwGetFramebufferSize(win, &dw, &dh); glViewport(0, 0, dw, dh); glClearColor(0.06f, 0.06f, 0.07f, 1); glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData()); glfwSwapBuffers(win);
        if (pendingLoad) {
            if (dynoRunActive) { std::lock_guard<std::mutex> lk(mtx); c.holdRpm = dynoOriginalHoldRpm; dynoRunActive = false; }
            pendingLoad = false;
            Structure loadedS; Controls loadedC;
            const std::string path = presetPath(presetName);
            if (loadPresetFile(path, loadedS, loadedC, autoDisplacement, targetDisplacementCc)) {
                S = std::move(loadedS);
                auto n = std::make_unique<Engine>(FS, S);
                n->ctl = loadedC; n->ctl.ignitionOn = false; n->ctl.starter = false;
                { std::lock_guard<std::mutex> lk(mtx); eng.swap(n); }
                autoStart = false; ignitionOn = false; manualStarterWasHeld = false; loadedC.starter = false; loadedC.ignitionOn = false; dirty = false;
                preset = 6; std::fill(dynoValid.begin(), dynoValid.end(), 0);
                setMsg(true, "Loaded " + sanitizePresetName(presetName)); refreshPresets();
            } else setMsg(false, "Could not load " + sanitizePresetName(presetName) + " (missing or invalid file)");
        } else if (dirty) {
            if (dynoRunActive) { std::lock_guard<std::mutex> lk(mtx); c.holdRpm = dynoOriginalHoldRpm; dynoRunActive = false; }
            dirty = false; rebuild(); std::fill(dynoValid.begin(), dynoValid.end(), 0);
        }
    }
    running = false; th.join(); ma_device_uninit(&dev);
    ImGui_ImplOpenGL3_Shutdown(); ImGui_ImplGlfw_Shutdown(); ImGui::DestroyContext(); glfwDestroyWindow(win); glfwTerminate();
}