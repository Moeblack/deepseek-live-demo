#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace strata::program {

inline bool is_injection(const std::string& s) {
    return s == "INJECT_WAIT" || s == "INJECT" || s == "INJECTI" ||
           s.rfind("INJECT ", 0) == 0 || s.rfind("INJECTI ", 0) == 0;
}

// One additional input, consumed by ordinary one-row verifier windows. No sampling keys:
// the ongoing GEN owns the sampler, output budget and stop conditions.
struct ServeInjection {
    std::vector<int32_t> ids;
    size_t cursor = 0;
    std::vector<float> rows;   // [active flag, embedding ...] per image cell
    std::vector<size_t> offsets;
    std::vector<int32_t> positions;   // M-RoPE suffix beginning after the pending token

    const float* current_row() const {
        if (!cursor || offsets.empty() || offsets[cursor - 1] == size_t(-1)) return nullptr;
        return rows.data() + offsets[cursor - 1];
    }

    // INJECT id,id,... or INJECTI <SVE1 file> id,id,... (already expanded, like GENI).
    const char* parse(const std::string& s, int64_t budget, int64_t vocab, int32_t pad,
                      int64_t width, int64_t start, const std::vector<int32_t>& table, bool vision) {
        const bool image = s.rfind("INJECTI ", 0) == 0;
        size_t at = image ? 8 : 7;
        std::string path;
        if (image) {
            if (!vision) return "images_disabled";
            const size_t gap = s.find(' ', at);
            if (gap == std::string::npos || gap == at) return "syntax";
            path = s.substr(at, gap - at);
            if (path.find('\0') != std::string::npos) return "syntax";
            at = gap + 1;
        }
        if (at >= s.size()) return "syntax";
        const char* p = s.data() + at;
        const char* end = s.data() + s.size();
        for (;;) {
            int32_t id = -1;
            const auto r = std::from_chars(p, end, id);
            if (r.ec != std::errc() || id < 0 || id >= vocab) return "bad_id";
            if (!image && id == pad) return "image_required";
            if ((int64_t) ids.size() >= budget) return "context";
            ids.push_back(id);
            if (r.ptr == end) break;
            if (*r.ptr != ',') return "syntax";
            p = r.ptr + 1;
        }
        if (!image) return nullptr;
        if (ids.back() == pad || std::find(ids.begin(), ids.end(), pad) == ids.end()) return "image_pads";
        const int64_t cells = (int64_t) table.size() / 3;
        if (start < 0 || start + (int64_t) ids.size() > cells) return "context";
        std::unique_ptr<std::FILE, decltype(&std::fclose)> f(std::fopen(path.c_str(), "rb"), &std::fclose);
        if (!f) return "image_open";
        offsets.assign(ids.size(), size_t(-1));
        int32_t pos = table[(size_t) start * 3];
        positions.reserve((size_t) (cells - start) * 3);
        for (size_t i = 0; i < (size_t) (cells - start);) {
            if (i >= ids.size() || ids[i] != pad) {
                positions.insert(positions.end(), {pos, pos, pos});
                ++pos;
                ++i;
                continue;
            }
            int32_t h[5];
            if (std::fread(h, sizeof(int32_t), 5, f.get()) != 5 || h[0] != 0x31455653 || h[2] < 1 || h[3] < 1 ||
                (int64_t) h[2] * h[3] != h[1] || h[4] != width || (size_t) h[1] > ids.size() - i) return "image_header";
            for (int32_t j = 0; j < h[1]; ++j, ++i) {
                if (ids[i] != pad) return "image_pads";
                positions.insert(positions.end(), {pos, pos + j / h[2], pos + j % h[2]});
                offsets[i] = rows.size();
                rows.resize(rows.size() + 1 + (size_t) width);
                float* row = rows.data() + offsets[i];
                row[0] = 1.0f;
                if (std::fread(row + 1, sizeof(float), (size_t) width, f.get()) != (size_t) width) return "image_short";
                for (int64_t k = 1; k <= width; ++k) if (!std::isfinite(row[k])) return "image_nonfinite";
            }
            pos += std::max(h[2], h[3]);
        }
        return std::fgetc(f.get()) == EOF && !std::ferror(f.get()) ? nullptr : "image_extra";
    }
};

}  // namespace strata::program
