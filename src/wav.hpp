#pragma once
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
inline bool writeWav(const char* path, const std::vector<float>& s, int fs) {
    FILE* f = std::fopen(path, "wb"); if (!f) return false;
    const uint32_t dataBytes = (uint32_t)(s.size() * 2), riff = 36 + dataBytes, fmtLen = 16, rate = fs, byteRate = fs * 2;
    const uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
    std::fwrite(&fmtLen, 4, 1, f); std::fwrite(&pcm, 2, 1, f); std::fwrite(&ch, 2, 1, f);
    std::fwrite(&rate, 4, 1, f); std::fwrite(&byteRate, 4, 1, f); std::fwrite(&align, 2, 1, f);
    std::fwrite(&bits, 2, 1, f); std::fwrite("data", 1, 4, f); std::fwrite(&dataBytes, 4, 1, f);
    for (float v : s) { int16_t q = (int16_t)(std::clamp(v, -1.f, 1.f) * 32767.f); std::fwrite(&q, 2, 1, f); }
    std::fclose(f); return true;
}
