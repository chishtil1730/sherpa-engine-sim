// PhysAudio live panel: real-time physics engine audio + Dear ImGui control/monitor window.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <mutex>
#include <vector>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <GLFW/glfw3.h>

#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"

#include "engine.hpp"

// ----------------------------------------------------------------------------------------------
// Parameters edited by the UI thread, consumed by the audio thread.
struct Params {
    // engine controls (live, smoothed)
    float rpm = 3500, throttle = 0.7f, spark = 25, afr = 13.5f;
    // combustion (live)
    float burnDur = 50, wiebeM = 2.0f, combEff = 0.95f;
    // valves (live)  angles in deg of 720-deg cycle (0 = firing TDC), lift/dia in mm
    float intOpen = 345, intDur = 235, intLift = 9.5f, intDia = 32;
    float exOpen = 140, exDur = 235, exLift = 8.5f, exDia = 27, cd = 0.7f;
    // thermal / flow losses (live)
    float hWall = 250, Twall = 450, friction = 0.03f;
    // output (live)
    float volumeDb = -6, lpf = 8000, mic = 1.0f; bool mute = false;
    // structure (needs Apply): mm for bore/stroke/rod/diameters, m for lengths
    float bore = 75, stroke = 56, rod = 110, cr = 10.5f;
    float headerLen = 0.45f, headerDia = 40, taperLen = 0.10f, chamberLen = 0.30f, chamberDia = 90,
          tailLen = 0.45f, tailDia = 40, cell = 0.02f;
    int applyCount = 0;
};

struct App {
    static constexpr double kFs = 48000.0;
    phys::Engine eng{kFs, 1.0, 0.02};
    std::mutex mtx;
    Params shared;              // UI -> audio
    std::atomic<float> cpu{0};  // audio-thread load (0..1+)
    std::atomic<float> clip{0}; // limiter activity
    // audio-thread private
    Params local, sm;
    int applied = 0; float lastMic = -1;

    void rebuild(const Params& p) {
        phys::CylinderParams cp = eng.cyl.P;
        cp.bore = p.bore * 1e-3; cp.stroke = p.stroke * 1e-3; cp.cr = p.cr;
        cp.rod = std::max<double>(p.rod * 1e-3, 0.5 * cp.stroke * 1.2);   // keep geometry valid
        const double hl = p.headerLen, tl = std::max(p.taperLen, 0.02f), cl = p.chamberLen;
        phys::Profile prof = {{0, p.headerDia * 1e-3}, {hl, p.headerDia * 1e-3},
                              {hl + tl, p.chamberDia * 1e-3}, {hl + tl + cl, p.chamberDia * 1e-3},
                              {hl + 2 * tl + cl, p.tailDia * 1e-3}, {hl + 2 * tl + cl + p.tailLen, p.tailDia * 1e-3}};
        eng.rebuild(cp, prof, std::max(p.cell, 0.005f));
    }
    void sync(double blockSec) {
        { std::unique_lock<std::mutex> lk(mtx, std::try_to_lock); if (lk.owns_lock()) local = shared; }
        const Params& p = local;
        if (p.applyCount != applied) { applied = p.applyCount; rebuild(p); }
        const float a = 1.0f - (float)std::exp(-blockSec / 0.08);   // smooth the abrupt sliders
        sm.rpm += a * (p.rpm - sm.rpm); sm.throttle += a * (p.throttle - sm.throttle);
        sm.spark += a * (p.spark - sm.spark); sm.afr += a * (p.afr - sm.afr);
        phys::Controls& c = eng.ctl;
        c.rpm = sm.rpm; c.throttle = sm.throttle; c.sparkBTDC = sm.spark; c.afr = sm.afr;
        c.burnDur = p.burnDur; c.wiebeM = p.wiebeM; c.combEff = p.combEff;
        phys::CylinderParams& cp = eng.cyl.P;
        cp.intOpen = p.intOpen; cp.intDur = p.intDur; cp.intLift = p.intLift * 1e-3; cp.intDia = p.intDia * 1e-3;
        cp.exOpen = p.exOpen;   cp.exDur = p.exDur;   cp.exLift = p.exLift * 1e-3;   cp.exDia = p.exDia * 1e-3;
        cp.cd = p.cd; cp.hWall = p.hWall; cp.Twall = p.Twall;
        eng.pipe.friction = p.friction;
        eng.gain = (1.0 / 300.0) * std::pow(10.0, p.volumeDb / 20.0);
        eng.lpfHz = p.lpf;
        if (p.mic != lastMic) { lastMic = p.mic; eng.setMic(p.mic); }
    }
};

static void audioCb(ma_device* dev, void* out, const void*, ma_uint32 frames) {
    App& a = *(App*)dev->pUserData;
    const auto t0 = std::chrono::steady_clock::now();
    float* o = (float*)out;
    a.sync(frames / App::kFs);
    a.eng.render(o, (int)frames);
    float over = 0;
    for (ma_uint32 i = 0; i < frames; ++i) {           // output soft limiter (protects ears/speakers)
        over = std::max(over, std::fabs(o[i]));
        o[i] = a.local.mute ? 0.f : std::tanh(o[i]);
    }
    a.clip.store(over);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    a.cpu.store((float)(dt / (frames / App::kFs)));
}

// ----------------------------------------------------------------------------------------------
// Tiny XY plot (ImGui has no built-in one). Returns top-left screen pos so callers can add markers.
static ImVec2 plotXY(const char* id, const char* title, const float* xs, const float* ys, int n, ImVec2 size,
                     float x0, float x1, float y0, float y1, bool breakOnDecrease = false,
                     ImU32 col = IM_COL32(90, 210, 130, 255)) {
    ImGui::PushID(id);
    const ImVec2 p0 = ImGui::GetCursorScreenPos(), p1 = {p0.x + size.x, p0.y + size.y};
    ImGui::InvisibleButton("##plot", size);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(18, 18, 22, 255));
    for (int g = 1; g < 4; ++g) {
        const float gx = p0.x + size.x * g / 4, gy = p0.y + size.y * g / 4;
        dl->AddLine({gx, p0.y}, {gx, p1.y}, IM_COL32(50, 50, 58, 255));
        dl->AddLine({p0.x, gy}, {p1.x, gy}, IM_COL32(50, 50, 58, 255));
    }
    if (y1 <= y0) y1 = y0 + 1e-6f;
    if (x1 <= x0) x1 = x0 + 1e-6f;
    dl->PushClipRect(p0, p1, true);
    ImVec2 prev{};
    for (int i = 0; i < n; ++i) {
        const float x = xs ? xs[i] : (float)i / (float)std::max(1, n - 1) * (x1 - x0) + x0;
        const ImVec2 c{p0.x + (x - x0) / (x1 - x0) * size.x, p1.y - (ys[i] - y0) / (y1 - y0) * size.y};
        if (i > 0 && !(breakOnDecrease && xs && xs[i] < xs[i - 1])) dl->AddLine(prev, c, col, 1.5f);
        prev = c;
    }
    dl->PopClipRect();
    char b[64];
    dl->AddText({p0.x + 4, p0.y + 2}, IM_COL32(220, 220, 230, 255), title);
    std::snprintf(b, sizeof b, "%.3g", y1); dl->AddText({p0.x + 4, p0.y + 16}, IM_COL32(150, 150, 160, 255), b);
    std::snprintf(b, sizeof b, "%.3g", y0); dl->AddText({p0.x + 4, p1.y - 16}, IM_COL32(150, 150, 160, 255), b);
    std::snprintf(b, sizeof b, "%.4g", x0); dl->AddText({p0.x + 40, p1.y - 16}, IM_COL32(150, 150, 160, 255), b);
    std::snprintf(b, sizeof b, "%.4g", x1); dl->AddText({p1.x - 50, p1.y - 16}, IM_COL32(150, 150, 160, 255), b);
    ImGui::PopID();
    return p0;
}

static void fft(std::vector<std::complex<float>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const float ang = -2.0f * (float)phys::kPi / (float)len;
        const std::complex<float> wl(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<float> w(1);
            for (size_t k = 0; k < len / 2; ++k, w *= wl) {
                const auto u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v; a[i + k + len / 2] = u - v;
            }
        }
    }
}

static bool S(const char* l, float* v, float lo, float hi, const char* f = "%.2f") {
    return ImGui::SliderFloat(l, v, lo, hi, f);
}

// ----------------------------------------------------------------------------------------------
int main() {
    App app;
    app.shared = app.local = app.sm = Params();
    Params ui;

    ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format = ma_format_f32; cfg.playback.channels = 1;
    cfg.sampleRate = (ma_uint32)App::kFs; cfg.dataCallback = audioCb; cfg.pUserData = &app;
    cfg.periodSizeInFrames = 512;
    ma_device device;
    if (ma_device_init(nullptr, &cfg, &device) != MA_SUCCESS) { std::fprintf(stderr, "audio init failed\n"); return 1; }
    ma_device_start(&device);

    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* win = glfwCreateWindow(1500, 900, "PhysAudio - physics-based engine sound", nullptr, nullptr);
    if (!win) return 1;
    glfwMakeContextCurrent(win); glfwSwapInterval(1);
    IMGUI_CHECKVERSION(); ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(win, true); ImGui_ImplOpenGL3_Init("#version 330");

    std::vector<float> xs, yp, yv, ym, pPipe, dPipe, pipeX, spec, specF;
    constexpr int kFftN = 4096;

    while (!glfwWindowShouldClose(win)) {
        glfwPollEvents();
        ImGui_ImplOpenGL3_NewFrame(); ImGui_ImplGlfw_NewFrame(); ImGui::NewFrame();
        ImGuiIO& io = ImGui::GetIO();
        ImGui::SetNextWindowPos({0, 0}); ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("main", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);

        // ============================ LEFT: CONTROLS ============================
        ImGui::BeginChild("controls", {420, 0}, ImGuiChildFlags_Borders);
        if (ImGui::CollapsingHeader("Output", ImGuiTreeNodeFlags_DefaultOpen)) {
            S("Volume (dB)", &ui.volumeDb, -40, 20, "%.1f");
            ImGui::Checkbox("Mute", &ui.mute);
            S("Output low-pass (Hz)", &ui.lpf, 500, 20000, "%.0f");
            S("Mic distance (m)", &ui.mic, 0.1f, 20, "%.2f");
        }
        if (ImGui::CollapsingHeader("Engine controls", ImGuiTreeNodeFlags_DefaultOpen)) {
            S("RPM", &ui.rpm, 600, 12000, "%.0f");
            S("Throttle", &ui.throttle, 0, 1);
            S("Spark advance (deg BTDC)", &ui.spark, -15, 60, "%.1f");
            S("Air/fuel ratio", &ui.afr, 8, 22, "%.1f");
        }
        if (ImGui::CollapsingHeader("Combustion (Wiebe)", ImGuiTreeNodeFlags_DefaultOpen)) {
            S("Burn duration (deg)", &ui.burnDur, 10, 90, "%.0f");
            S("Wiebe shape m", &ui.wiebeM, 0.5f, 5);
            S("Combustion efficiency", &ui.combEff, 0.3f, 1);
        }
        if (ImGui::CollapsingHeader("Valves")) {
            ImGui::TextDisabled("Angles: 0 = firing TDC, cycle = 720 deg");
            S("Intake open (deg)", &ui.intOpen, 0, 720, "%.0f"); S("Intake duration", &ui.intDur, 100, 360, "%.0f");
            S("Intake max lift (mm)", &ui.intLift, 2, 16, "%.1f"); S("Intake valve dia (mm)", &ui.intDia, 15, 50, "%.1f");
            S("Exhaust open (deg)", &ui.exOpen, 0, 720, "%.0f"); S("Exhaust duration", &ui.exDur, 100, 360, "%.0f");
            S("Exhaust max lift (mm)", &ui.exLift, 2, 16, "%.1f"); S("Exhaust valve dia (mm)", &ui.exDia, 15, 50, "%.1f");
            S("Discharge coeff Cd", &ui.cd, 0.3f, 0.95f);
        }
        if (ImGui::CollapsingHeader("Thermal / losses")) {
            S("Wall heat transfer (W/m2K)", &ui.hWall, 0, 1000, "%.0f");
            S("Wall temperature (K)", &ui.Twall, 300, 700, "%.0f");
            S("Pipe friction factor", &ui.friction, 0, 0.1f, "%.3f");
        }
        if (ImGui::CollapsingHeader("Structure (press Apply)", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::TextDisabled("These reset the simulation when applied");
            S("Bore (mm)", &ui.bore, 40, 120, "%.1f"); S("Stroke (mm)", &ui.stroke, 30, 100, "%.1f");
            S("Con-rod (mm)", &ui.rod, 60, 200, "%.1f"); S("Compression ratio", &ui.cr, 6, 16, "%.1f");
            ImGui::SeparatorText("Exhaust: header > cone > chamber > cone > tail");
            S("Header length (m)", &ui.headerLen, 0.05f, 2); S("Header dia (mm)", &ui.headerDia, 15, 100, "%.0f");
            S("Cone length (m)", &ui.taperLen, 0.02f, 0.5f);
            S("Chamber length (m)", &ui.chamberLen, 0.05f, 1.5f); S("Chamber dia (mm)", &ui.chamberDia, 20, 250, "%.0f");
            S("Tail length (m)", &ui.tailLen, 0.05f, 2); S("Tail dia (mm)", &ui.tailDia, 15, 100, "%.0f");
            S("Pipe cell size (m)", &ui.cell, 0.005f, 0.05f, "%.3f");
            ImGui::TextDisabled("Smaller cells = more accurate, more CPU");
            if (ImGui::Button("Apply geometry / reset sim")) ++ui.applyCount;
            ImGui::SameLine();
            if (ImGui::Button("Defaults")) { const int c = ui.applyCount + 1; ui = Params(); ui.applyCount = c; }
        }
        ImGui::EndChild();
        ImGui::SameLine();

        // ============================ RIGHT: MONITORS ============================
        {   std::lock_guard<std::mutex> lk(app.mtx); app.shared = ui; }
        phys::Engine& e = app.eng;
        const unsigned w = e.tWr.load(std::memory_order_acquire);
        const int cyc = (int)std::clamp(App::kFs * 120.0 / std::max(ui.rpm, 300.f) * 1.02, 64.0, (double)phys::Engine::kRing - 8);
        const int N = (int)std::min<unsigned>((unsigned)cyc, w);
        xs.resize(N); yp.resize(N); yv.resize(N); ym.resize(N);
        float pMax = 1, vMin = 1e9f, vMax = 0, micPk = 1e-3f, pAtLast = 0;
        for (int i = 0; i < N; ++i) {
            const unsigned k = (w - N + i) % phys::Engine::kRing;
            xs[i] = e.tTh[k]; yp[i] = e.tP[k]; yv[i] = e.tV[k]; ym[i] = e.tMic[k];
            pMax = std::max(pMax, yp[i]); vMin = std::min(vMin, yv[i]); vMax = std::max(vMax, yv[i]);
            micPk = std::max(micPk, std::fabs(ym[i]));
        }
        if (N) pAtLast = yp[N - 1];

        ImGui::BeginChild("monitor", {0, 0}, ImGuiChildFlags_Borders);
        const float cpu = app.cpu.load();
        ImGui::Text("Crank %.0f deg | cyl p %.1f bar | T %.0f K | burned x %.2f%s | peak p (last cycle) %.1f bar",
                    e.crank(), pAtLast, e.cyl.T, e.burnFrac(), e.isBurning() ? " (burning)" : "", pMax);
        ImGui::Text("Charge %.1f mg (fuel %.2f mg, burnt %.1f mg) | exhaust flow %.1f g/s | exhaust pipe p %.2f bar | firing %.1f Hz",
                    e.cyl.m * 1e6, e.cyl.mf * 1e6, e.cyl.mb * 1e6, e.mdotEx * 1e3, e.pipe.p0() * 1e-5, ui.rpm / 120.0);
        ImGui::Text("Mic peak %.0f Pa (%.0f dB SPL) | output peak %.2f%s",
                    micPk, 20.0 * std::log10(micPk / 2e-5), app.clip.load(), app.clip.load() > 1.0f ? " (LIMITING - lower volume)" : "");
        ImGui::TextColored(cpu > 0.85f ? ImVec4(1, 0.3f, 0.3f, 1) : ImVec4(0.5f, 1, 0.5f, 1),
                           "Audio CPU load %.0f%%%s", cpu * 100, cpu > 0.85f ? "  - increase pipe cell size!" : "");
        ImGui::Separator();

        const float W = ImGui::GetContentRegionAvail().x, half = (W - 8) / 2, H = 215;
        // P vs crank angle with valve / spark markers
        {
            ImGui::BeginGroup();
            const float ymax = std::max(5.f, pMax * 1.1f);
            const ImVec2 p0 = plotXY("ptheta", "Cylinder pressure [bar] vs crank angle [deg]", xs.data(), yp.data(), N,
                                     {half, H}, 0, 720, 0, ymax, true);
            ImDrawList* dl = ImGui::GetWindowDrawList();
            auto mark = [&](float deg, ImU32 c) {
                deg = std::fmod(deg + 1440.f, 720.f);
                const float x = p0.x + deg / 720.f * half; dl->AddLine({x, p0.y}, {x, p0.y + H}, c, 1.f);
            };
            mark(720 - ui.spark, IM_COL32(255, 70, 70, 200));
            mark(ui.exOpen, IM_COL32(255, 160, 40, 200)); mark(ui.exOpen + ui.exDur, IM_COL32(255, 160, 40, 200));
            mark(ui.intOpen, IM_COL32(80, 160, 255, 200)); mark(ui.intOpen + ui.intDur, IM_COL32(80, 160, 255, 200));
            ImGui::TextDisabled("red = spark, orange = exhaust valve, blue = intake valve");
            ImGui::EndGroup();
        }
        ImGui::SameLine();
        plotXY("pv", "P-V diagram: pressure [bar] vs volume [cc]", yv.data(), yp.data(), N, {half, H},
               vMin * 0.98f, vMax * 1.02f, 0, std::max(5.f, pMax * 1.1f), false, IM_COL32(240, 200, 90, 255));

        // Pipe pressure profile + geometry
        {
            std::lock_guard<std::mutex> lk(e.geomMtx);
            e.pipe.profile(pPipe, dPipe);
        }
        const int pn = (int)pPipe.size();
        pipeX.resize(pn); float pmx = 1.3f, dmx = 1;
        for (int k = 0; k < pn; ++k) { pipeX[k] = (float)((k + 0.5) * e.pipe.dx); pmx = std::max(pmx, pPipe[k]); dmx = std::max(dmx, dPipe[k]); }
        const float L = (float)(pn * e.pipe.dx);
        ImGui::BeginGroup();
        plotXY("pipep", "Exhaust pressure [bar abs] along pipe (valve left, open end right)", pipeX.data(), pPipe.data(), pn,
               {half, H * 0.62f}, 0, L, 0.6f, pmx * 1.05f, false, IM_COL32(120, 170, 255, 255));
        plotXY("pipeg", "Pipe diameter [mm]", pipeX.data(), dPipe.data(), pn, {half, H * 0.34f}, 0, L, 0, dmx * 1.1f, false,
               IM_COL32(200, 200, 200, 255));
        ImGui::EndGroup();
        ImGui::SameLine();

        // Waveform + spectrum
        ImGui::BeginGroup();
        const int sc = std::min<int>(2048, (int)w);
        std::vector<float> scope(sc);
        for (int i = 0; i < sc; ++i) scope[i] = e.tMic[(w - sc + i) % phys::Engine::kRing];
        float sp = 1; for (float v : scope) sp = std::max(sp, std::fabs(v));
        plotXY("scope", "Mic pressure [Pa], last 43 ms", nullptr, scope.data(), sc, {half, H * 0.48f}, 0, (float)sc, -sp * 1.1f, sp * 1.1f);
        if (w >= (unsigned)kFftN) {
            std::vector<std::complex<float>> buf(kFftN);
            for (int i = 0; i < kFftN; ++i) {
                const float hann = 0.5f - 0.5f * std::cos(2.f * (float)phys::kPi * i / (kFftN - 1));
                buf[i] = e.tMic[(w - kFftN + i) % phys::Engine::kRing] * hann;
            }
            fft(buf);
            const int bins = (int)(4000.0 / App::kFs * kFftN);
            spec.resize(bins); specF.resize(bins); float mx = -200;
            for (int k = 0; k < bins; ++k) {
                spec[k] = 20.f * std::log10(std::max(1e-6f, 4.f * std::abs(buf[k]) / kFftN));
                specF[k] = (float)(k * App::kFs / kFftN); mx = std::max(mx, spec[k]);
            }
            plotXY("spec", "Spectrum [dB re 1 Pa] 0-4 kHz (pipe resonances show as peaks)", specF.data(), spec.data(), bins,
                   {half, H * 0.48f}, 0, 4000, mx - 70, mx + 3, false, IM_COL32(255, 120, 200, 255));
        }
        ImGui::EndGroup();
        ImGui::EndChild();

        ImGui::End();
        ImGui::Render();
        int dw, dh; glfwGetFramebufferSize(win, &dw, &dh);
        glViewport(0, 0, dw, dh); glClearColor(0.07f, 0.07f, 0.09f, 1); glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(win);
    }
    ma_device_uninit(&device);
    ImGui_ImplOpenGL3_Shutdown(); ImGui_ImplGlfw_Shutdown(); ImGui::DestroyContext();
    glfwDestroyWindow(win); glfwTerminate();
}