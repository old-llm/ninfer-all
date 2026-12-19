// The AVX2 MXFP4 rows (cpu_rows_avx2.cpp) against the scalar reference rows (cpu_experts.cpp)
// for every column count, both activations, multi-expert shapes and scale exponents: bit for bit,
// the same products the GPU's narrow_kernel gives. Host-only: runs without a CUDA device.
#include "models/mistral5/cpu_rows.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer::models::mistral5;

constexpr int kRowQuantum = 16, kColumns = 4, kPadding = 8;

struct Inputs {
    std::vector<std::uint8_t> weights;
    std::vector<float> x;
    std::vector<float> scalar, avx2;
    int rows = 0, k = 0, columns = 0;
};

void compare(const Inputs& in, const CpuRowsCall& call, const std::string& what) {
    for (int c = 0; c < in.columns; ++c) {
        for (int r = call.begin; r < call.end; ++r) {
            const float a = in.scalar[std::size_t(c) * (in.rows + kPadding) + r];
            const float b = in.avx2[std::size_t(c) * (in.rows + kPadding) + r];
            std::uint32_t ab, bb;
            std::memcpy(&ab, &a, 4);
            std::memcpy(&bb, &b, 4);
            if (ab != bb) {
                throw std::runtime_error(what + ", columns " + std::to_string(in.columns) +
                                         ", k " + std::to_string(in.k) + ", row " +
                                         std::to_string(r) + ", column " + std::to_string(c) +
                                         ": scalar " + std::to_string(ab) + " vs avx2 " +
                                         std::to_string(bb));
            }
        }
    }
}

void run_case(int k, int columns, bool activate, int begin, int end, std::uint32_t seed,
              int scale_mode, const std::string& what) {
    std::mt19937 rng(seed);
    Inputs in;
    in.k       = k;
    in.rows    = 64;
    in.columns = columns;
    const std::int64_t row_bytes = std::int64_t(k / 32) * kMxfp4Block;
    in.weights.resize(std::size_t(in.rows) * std::size_t(row_bytes));
    for (int r = 0; r < in.rows; ++r) {
        for (int b = 0; b < k / 32; ++b) {
            std::uint8_t* block = in.weights.data() + std::size_t(r) * std::size_t(row_bytes) +
                                  std::size_t(b) * kMxfp4Block;
            const std::uint8_t exponent =
                scale_mode == 0   ? 0
                : scale_mode == 1 ? 1
                : scale_mode == 2 ? static_cast<std::uint8_t>(119 + rng() % 3)
                : scale_mode == 3 ? static_cast<std::uint8_t>(rng() % 132)
                : scale_mode == 4 ? static_cast<std::uint8_t>((r + b) % 255)
                                  : static_cast<std::uint8_t>(scale_mode - 5); // every block one exponent
            block[0] = exponent;
            for (int j = 1; j < kMxfp4Block; ++j) {
                block[j] = scale_mode == 4 ? static_cast<std::uint8_t>((j * 17 + r * 3) % 256)
                                           : static_cast<std::uint8_t>(rng());
            }
            if ((scale_mode == 4 || scale_mode >= 5) && r % 5 == 0) {
                std::memset(block + 1, 0, 16); // every code zero, both signs
            }
        }
    }
    in.x.resize(std::size_t(columns) * k);
    for (auto& v : in.x) {
        // Small BF16-representable values, as the latent and the middles hold.
        v = scale_mode == 4 ? (float((int(rng() % 17) - 8)) / 8.F)
                            : float(int(rng() % 2001) - 1000) / 1000.F;
    }
    const std::size_t stride = std::size_t(in.rows + kPadding);
    in.scalar.assign(std::size_t(columns) * stride, 0.F);
    in.avx2.assign(std::size_t(columns) * stride, 0.F);
    CpuRowsCall call{};
    call.weights  = in.weights.data();
    call.k        = k;
    call.begin    = begin;
    call.end      = end;
    call.columns  = columns;
    call.activate = activate;
    for (int c = 0; c < columns; ++c) { call.x[c] = in.x.data() + std::size_t(c) * k; }
    for (int c = 0; c < columns; ++c) {
        call.out[c] = in.scalar.data() + std::size_t(c) * stride;
    }
    cpu_rows_scalar(call);
    for (int c = 0; c < columns; ++c) { call.out[c] = in.avx2.data() + std::size_t(c) * stride; }
    cpu_rows_avx2(call);
    compare(in, call, what);
}

} // namespace

int main() {
#if defined(__x86_64__) || defined(_M_X64)
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        std::cout << "AVX2/FMA not available; skipped\n";
        return 77;
    }
#else
    std::cout << "not x86; skipped\n";
    return 77;
#endif
    try {
        int cases = 0;
        for (const int k : {32, 64, 160, 768, 4096}) {
            for (int columns = 1; columns <= kColumns; ++columns) {
                for (const bool activate : {false, true}) {
                    for (const int scale_mode : {0, 1, 2, 3, 4}) {
                        const int phase = cases % 3;
                        const int begin = phase == 0 ? 0 : kRowQuantum;
                        const int end   = phase == 2 ? 48 : 64;
                        run_case(k, columns, activate, begin, end, 31U + std::uint32_t(cases),
                                 scale_mode, "rows");
                        ++cases;
                    }
                }
            }
        }
        // Every scale exponent below E8M0's NaN (0xff), including the 2^-127 scale byte 0.
        for (int e = 0; e < 255; ++e) {
            run_case(64, 2, true, 0, 16, 99U + std::uint32_t(e), 4, "scale " + std::to_string(e));
        }
        // Every block of a row with one exponent, columns 1 and 3 (the binary16 fast path for
        // 104..140 and the signed-integer fallback for every other exponent), both activations.
        int exponent_cases = 0;
        for (int e = 0; e < 255; ++e) {
            for (const int columns : {1, 3}) {
                for (const bool activate : {false, true}) {
                    run_case(64, columns, activate, 0, 16, 500U + std::uint32_t(e), 5 + e,
                             "exponent " + std::to_string(e));
                    ++exponent_cases;
                }
            }
        }
        std::cout << "Mistral 5 CPU AVX2 rows bit-exact: " << cases << " shape cases, 255 scales and "
                  << exponent_cases << " one-exponent rows\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
