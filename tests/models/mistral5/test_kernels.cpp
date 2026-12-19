// FP64 references over the actual BF16 inputs, at the Nano release's head and expert sizes.
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/kernels.h"
#include "core/cpu_spin_pool.h"
#include "core/device_buffer.h"
#include "cuda_availability.h"
#include "ops/coded_bf16.h"
#include "ops/common/device_tier.h"
#include "../../ops/kv_cache_e8_root_host.h"
#include "../../ops/kv_cache_lloyd4_oracle.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace k = kernels;
using k::B;

std::mt19937 rng(31);

template <class T>
struct Array {
    std::vector<T> host;
    DeviceBuffer device;

    explicit Array(std::size_t n) : host(n), device(sizeof(T) * n) {}

    T* p() { return static_cast<T*>(device.p); }

    T& operator[](int i) { return host.at(i); }

    void upload() { device.copy_from_host(host.data(), device.bytes); }

    void load() { device.copy_to_host(host.data(), device.bytes); }

    void random(float scale = 1.f) {
        for (auto& x : host) { x = T(std::uniform_real_distribution<float>(-scale, scale)(rng)); }
        upload();
    }
};

double rounded(double x) { return float(B(float(x))); }

double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

void expect(bool ok, const std::string& msg) {
    if (!ok) { throw std::runtime_error(msg); }
}

void close(double actual, double expected, double abs, const char* item, double rel = 0) {
    if (!(std::abs(actual - expected) <= abs + rel * std::abs(expected))) {
        throw std::runtime_error(std::string(item) + " got " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected));
    }
}

void wide() {
    Array<B> read(3), write(3), keep(3), norm(hidden), x(hidden), y(hidden), out(hidden);
    Array<float> streams(3 * hidden);
    read.random();
    write.random();
    keep.random();
    norm.random();
    x.random();
    y.random();
    streams.random();
    Connection c{read.p(), write.p(), keep.p(), norm.p()};
    k::write(streams.p(), c, x.p(), y.p(), 1, nullptr);
    k::read(streams.p(), read.p(), norm.p(), out.p(), 1, nullptr);
    out.load();
    std::vector<double> sum(hidden);
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < hidden; ++i) {
            double update = double(x[i]) + double(y[i]);
            double v      = streams[s * hidden + i] * (1 - .1 * sigmoid(-float(keep[s]))) +
                       2 * sigmoid(write[s]) * update;
            sum[i] += sigmoid(read[s]) * v;
        }
    }
    double rms =
        std::sqrt(std::inner_product(sum.begin(), sum.end(), sum.begin(), 0.) / hidden + 1e-5);
    for (int i = 0; i < hidden; ++i) {
        close(out[i], sum[i] / rms * float(norm[i]), 1e-5, "wide", .004);
    }
}

void recurrent(const std::vector<int>& chunks) {
    constexpr int Q = heads * key, K = 3 * Q, V = 3 * heads * value;
    const int n      = std::accumulate(chunks.begin(), chunks.end(), 0);
    const int widest = *std::max_element(chunks.begin(), chunks.end());
    DeviceBuffer workspace(k::span_workspace_bytes(widest));
    constexpr std::size_t kStride = k::state_values * sizeof(float) + k::history * sizeof(B);
    Array<std::byte> kept(1);
    Array<B> q(n * Q), keys(n * K), v(n * V), b(n * heads * 3), decay(n * heads),
        gate(n * heads * value), out(n * heads * value), a(heads), dt(heads), norm(heads * value),
        hist(k::history), qc(4 * Q), kc(4 * K), vc(4 * V);
    Array<float> s(k::state_values);
    q.random();
    keys.random();
    v.random();
    b.random();
    decay.random();
    gate.random();
    a.random();
    dt.random();
    norm.random();
    hist.random();
    qc.random();
    kc.random();
    vc.random();
    s.random(.01f);
    Layer l{};
    l.q_conv  = qc.p();
    l.k_conv  = kc.p();
    l.v_conv  = vc.p();
    l.dt      = dt.p();
    l.a_log   = a.p();
    l.o_norm  = norm.p();
    int start = 0;
    for (int m : chunks) {
        k::Delta d{q.p() + start * Q,
                   keys.p() + start * K,
                   v.p() + start * V,
                   b.p() + start * heads * 3,
                   decay.p() + start * heads,
                   gate.p() + start * heads * value,
                   out.p() + start * heads * value};
        // The last narrow chunk also keeps the state after each of its tokens but the last.
        const bool keeps = m > 1 && m < k::span_tokens && start + m == n;
        if (keeps) { kept = Array<std::byte>(std::size_t(m - 1) * kStride); }
        k::delta(l, d, hist.p(), s.p(), workspace.p, m,
                 keeps ? k::Trail{kept.p(), kStride} : k::Trail{}, nullptr);
        start += m;
    }
    out.load();
    kept.load();
    const int kept_from = n - int(kept.host.size() / kStride) - 1; // token of the first kept state
    auto conv           = [&](Array<B>& x, Array<B>& w, int dim, int offset, int t, int c) {
        double z = 0;
        for (int j = 0; j < 4; ++j) {
            int at = t - 3 + j;
            z += double(w[4 * c + j]) *
                 double(at < 0 ? hist[offset + (at + 3) * dim + c] : x[at * dim + c]);
        }
        return rounded(z * sigmoid(z));
    };
    auto unit = [](double* x) {
        double l2 = std::sqrt(std::inner_product(x, x + key, x, 0.) + 1e-6);
        for (int i = 0; i < key; ++i) { x[i] /= l2; }
    };
    std::vector<double> state(s.host.begin(), s.host.end());
    for (int t = 0; t < n; ++t) {
        for (int h = 0; h < heads; ++h) {
            int th        = t * heads + h;
            double f      = std::exp(-std::exp(double(a[h])) *
                                     std::log1p(std::exp(double(decay[th]) + double(dt[h]))));
            double* block = state.data() + h * key * value;
            for (int j = 0; j < key * value; ++j) { block[j] *= f; }
            for (int r = 0; r < 3; ++r) {
                double kvec[key];
                int sub = h * 3 + r;
                for (int i = 0; i < key; ++i) {
                    kvec[i] = conv(keys, kc, K, 3 * Q, t, sub * key + i);
                }
                unit(kvec);
                for (int j = 0; j < value; ++j) {
                    double* row  = block + j * key;
                    double error = conv(v, vc, V, 3 * (Q + K), t, sub * value + j) -
                                   std::inner_product(row, row + key, kvec, 0.);
                    double update = error * sigmoid(b[3 * th + r]);
                    for (int i = 0; i < key; ++i) { row[i] += update * kvec[i]; }
                }
            }
            double qvec[key], z[value];
            for (int i = 0; i < key; ++i) { qvec[i] = conv(q, qc, Q, 0, t, h * key + i); }
            unit(qvec);
            for (int j = 0; j < value; ++j) {
                double dot = std::inner_product(qvec, qvec + key, block + j * key, 0.);
                double g   = gate[th * value + j];
                z[j]       = rounded(dot / std::sqrt(double(key))) * g * sigmoid(g);
            }
            double rms = std::sqrt(std::inner_product(z, z + value, z, 0.) / value + 1e-5);
            for (int j = 0; j < value; ++j) {
                close(out[th * value + j], z[j] / rms * float(norm[h * value + j]), .002,
                      "GDP gate", .005);
            }
        }
        if (kept.host.size() < kStride || t < kept_from || t + 1 == n) { continue; }
        const auto* at    = kept.host.data() + (t - kept_from) * kStride;
        const auto* after = reinterpret_cast<const float*>(at);
        for (int i = 0; i < k::state_values; ++i) { close(after[i], state[i], 2e-5, "GDP trail"); }
        const auto* rows = reinterpret_cast<const B*>(after + k::state_values);
        for (auto [x, dim] : {std::pair{&q, Q}, {&keys, K}, {&v, V}}) {
            const int offset = x == &q ? 0 : x == &keys ? 3 * Q : 3 * (Q + K);
            for (int i = 0; i < 3 * dim; ++i) {
                const int row = t - 2 + i / dim;
                expect(rows[offset + i] == (row < 0 ? hist[offset + (row + 3) * dim + i % dim]
                                                    : (*x)[row * dim + i % dim]),
                       "GDP trail history");
            }
        }
    }
    s.load();
    for (int i = 0; i < k::state_values; ++i) { close(s[i], state[i], 2e-5, "GDP state"); }
}

// A matrix's 12-bit form on the device. A few small values of each block lie below its base's range.
struct Coded {
    std::vector<std::uint16_t> words;
    std::unique_ptr<DeviceBuffer> device;

    explicit Coded(Array<B>& m) : words(m.host.size()) {
        for (std::size_t i = 0; i < m.host.size(); i += 256) {
            for (int j = 0, count = int(rng() % 5); j < count; ++j) {
                m.host[i + rng() % 256] = B(j % 3 ? (j % 2 ? 1e-9f : -3e-12f) : 0.f);
            }
        }
        m.upload();
        std::memcpy(words.data(), m.host.data(), words.size() * 2);
        const auto bytes = ninfer::test::encode_coded_bf16(words, 256);
        device           = std::make_unique<DeviceBuffer>(bytes.size());
        device->copy_from_host(bytes.data(), bytes.size());
    }
};

// The RMS of the errors over the RMS of the reference.
struct RowError {
    double num = 0, den = 0;
    void add(double got, double want) {
        num += (got - want) * (got - want);
        den += want * want;
    }
    [[nodiscard]] double rel() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
};

// A matrix's INT8 form on the device: symmetric codes in [-127, 127] with one FP16 scale per
// 128 columns, in the row_split_k128_v1 payload (QType::Q8_G128_FP16), encoded from its BF16
// words by the canonical absmax rule (tools/convert/quantization/groupwise.py).
struct Q8 {
    std::vector<unsigned char> bytes;
    std::vector<float> weights; // the exact represented values, float(code) * scale
    std::unique_ptr<DeviceBuffer> device;
    int rows = 0, cols = 0;

    Q8(Array<B>& m, int r, int c) : rows(r), cols(c) {
        if (cols % 128) { throw std::runtime_error("Q8 test columns are not groups of 128"); }
        weights.resize(std::size_t(rows) * cols);
        const int groups = cols / 128;
        const std::size_t code_bytes = std::size_t(rows) * cols;
        const std::size_t scale_offset = (code_bytes + 255) / 256 * 256;
        bytes.assign(scale_offset + std::size_t(rows) * groups * 2, 0);
        for (int row = 0; row < rows; ++row) {
            for (int g = 0; g < groups; ++g) {
                float amax = 0.f;
                for (int i = 0; i < 128; ++i) {
                    amax = std::max(amax, std::abs(float(m[row * cols + g * 128 + i])));
                }
                __half h = __float2half_rn(amax / 127.f);
                if (amax > 0 && __half2float(h) == 0) {
                    const std::uint16_t bits = 1; // binary16's smallest positive subnormal
                    std::memcpy(&h, &bits, 2);
                }
                const float scale = __half2float(h);
                if (amax > 0 && !(scale > 0 && std::isfinite(scale))) {
                    throw std::runtime_error("Q8 test scale is not finite and positive");
                }
                std::uint16_t hbits;
                std::memcpy(&hbits, &h, 2);
                bytes[scale_offset + (std::size_t(row) * groups + g) * 2] = hbits & 0xff;
                bytes[scale_offset + (std::size_t(row) * groups + g) * 2 + 1] = hbits >> 8;
                const float inv = scale > 0 ? 1.f / scale : 0.f;
                for (int i = 0; i < 128; ++i) {
                    const int at = row * cols + g * 128 + i;
                    int q = amax > 0 ? int(std::nearbyint(float(m[at]) * inv)) : 0;
                    q = std::max(-127, std::min(127, q));
                    bytes[std::size_t(at)] =
                        static_cast<unsigned char>(static_cast<std::int8_t>(q));
                    weights[at] = float(q) * scale;
                }
            }
        }
        if (!rows) { return; }
        device = std::make_unique<DeviceBuffer>(bytes.size());
        device->copy_from_host(bytes.data(), bytes.size());
    }
};

Matrix q8_matrix(const Q8& q) {
    return Matrix{q.device->p, false, true, std::int64_t(q.rows) * q.cols};
}

B q8_word(float value) { return __float2bfloat16_rn(value); }

// The BF16 dequantization of INT8 rows, whole and in two row bands, equals float(code) * scale.
void decoded_q8(int rows, int cols) {
    Array<B> m(std::size_t(rows) * cols), out(std::size_t(rows) * cols);
    m.random(.2f);
    // One all-zero group: its scale is +0 and its codes zero.
    for (int i = 0; i < 128 && rows > 1; ++i) { m.host[cols + 128 + i] = B(0.f); }
    m.upload();
    const Q8 q(m, rows, cols);
    const Matrix matrix = q8_matrix(q);
    const int first = rows / 3;
    for (const int values : {32, 16, 8}) {
        k::set_q8_decode_values(values);
        k::decode(matrix, 0, first, cols, out.p(), nullptr);
        k::decode(matrix, first, rows - first, cols, out.p() + std::size_t(first) * cols,
                  nullptr);
        out.load();
        for (std::size_t i = 0; i < q.weights.size(); ++i) {
            const B want = q8_word(q.weights[i]);
            expect(std::memcmp(&out.host[i], &want, sizeof(B)) == 0,
                   "decoded INT8 rows differ from float(code) * scale in BF16");
        }
    }
    k::set_q8_decode_values(-1);
}

// A few tokens' projections over INT8 and plain BF16 matrices in one launch, as the executor's
// linear() lists them (rows of several heights, one FP32 output).
void projections_q8(int n, int cols) {
    const int rows[] = {40, 4, 512, 33};
    Array<B> x(std::size_t(n) * cols);
    x.random();
    std::vector<std::unique_ptr<Array<B>>> weights, outs;
    std::vector<std::unique_ptr<Q8>> q8s;
    Array<float> wide(std::size_t(n) * rows[2]);
    std::vector<k::Projection> list;
    std::vector<const std::vector<float>*> dequant;
    for (int r : rows) {
        weights.push_back(std::make_unique<Array<B>>(std::size_t(r) * cols));
        outs.push_back(std::make_unique<Array<B>>(std::size_t(n) * r));
        weights.back()->random(.1f);
        const bool fp32 = list.size() == 2;
        Matrix matrix{weights.back()->p()};
        if (list.size() % 2 == 0) {
            q8s.push_back(std::make_unique<Q8>(*weights.back(), r, cols));
            matrix = q8_matrix(*q8s.back());
            dequant.push_back(&q8s.back()->weights);
        } else {
            dequant.push_back(nullptr);
        }
        list.push_back({matrix, fp32 ? static_cast<void*>(wide.p()) : outs.back()->p(), r, fp32});
    }
    k::project(list.data(), int(list.size()), x.p(), cols, n, nullptr);
    wide.load();
    for (std::size_t i = 0; i < list.size(); ++i) {
        outs[i]->load();
        const auto* dq = dequant[i];
        for (int t = 0; t < n; ++t) {
            for (int r = 0; r < rows[i]; ++r) {
                double z = 0;
                for (int c = 0; c < cols; ++c) {
                    const double w = dq ? double((*dq)[r * cols + c])
                                        : double((*weights[i])[r * cols + c]);
                    z += w * double(x[t * cols + c]);
                }
                const int at = t * rows[i] + r;
                close(list[i].fp32 ? double(wide[at]) : double((*outs[i])[at]), z, 1e-5,
                      "INT8 projection", list[i].fp32 ? 1e-5 : .005);
            }
        }
    }
}

// Every projection variant on INT8 matrices (mixed with a plain BF16 part): the same codes,
// scales, rows-per-warp and load path give bit-identical outputs at every token count and width.
void projection_q8_variants(int n, int cols) {
    const int rows[] = {40, 4, 512, 33};
    const int count  = int(sizeof(rows) / sizeof(rows[0]));
    Array<B> x(std::size_t(n) * cols);
    x.random();
    std::vector<std::unique_ptr<Array<B>>> weights;
    std::vector<std::unique_ptr<Q8>> q8s;
    std::vector<DeviceBuffer> outs;
    for (int i = 0; i < count; ++i) {
        weights.push_back(std::make_unique<Array<B>>(std::size_t(rows[i]) * cols));
        weights.back()->random(.1f);
        q8s.push_back(std::make_unique<Q8>(*weights.back(), rows[i], cols));
        const bool fp32 = i == 2;
        outs.emplace_back(std::size_t(n) * rows[i] * (fp32 ? sizeof(float) : sizeof(B)));
    }
    const auto run = [&](int variant) {
        k::set_project_variant(variant);
        std::vector<k::Projection> list;
        for (int i = 0; i < count; ++i) {
            // Part 3 stays plain BF16, exercising a mixed INT8/BF16 launch.
            const Matrix matrix = i == 3 ? Matrix{weights[3]->p(), false, false, 0}
                                         : q8_matrix(*q8s[std::size_t(i)]);
            list.push_back({matrix, outs[std::size_t(i)].p, rows[i], i == 2});
        }
        k::project(list.data(), count, x.p(), cols, n, nullptr);
        std::vector<std::vector<std::uint8_t>> out;
        for (DeviceBuffer& o : outs) {
            std::vector<std::uint8_t> bytes(o.bytes);
            o.copy_to_host(bytes.data(), bytes.size());
            out.push_back(std::move(bytes));
        }
        return out;
    };
    const auto reference = run(0);
    for (int v = 1; v < k::project_variants; ++v) {
        const auto got = run(v);
        for (int i = 0; i < count; ++i) {
            expect(got[std::size_t(i)] == reference[std::size_t(i)],
                   "INT8 projection variant " + std::to_string(v) + " output differs at part " +
                       std::to_string(i) + ", n " + std::to_string(n) + ", cols " +
                       std::to_string(cols));
        }
    }
    k::set_project_variant(-1);
}

// INT8 quantization noise and projection error against the BF16 reference weights.
void q8_quality(int rows, int cols) {
    Array<B> w(std::size_t(rows) * cols), x(2 * cols), out(2 * rows);
    w.random(.1f);
    x.random();
    const Q8 q(w, rows, cols);
    RowError dequant;
    for (std::size_t i = 0; i < w.host.size(); ++i) {
        dequant.add(q.weights[i], double(float(w.host[i])));
    }
    expect(dequant.rel() < 0.01, "INT8 dequantization relative RMS exceeded 1%");
    const Matrix matrix = q8_matrix(q);
    const k::Projection one{matrix, out.p(), rows, false};
    k::project(&one, 1, x.p(), cols, 2, nullptr);
    out.load();
    RowError product;
    for (int t = 0; t < 2; ++t) {
        for (int r = 0; r < rows; ++r) {
            double want = 0;
            for (int c = 0; c < cols; ++c) {
                want += double(float(w[r * cols + c])) * double(float(x[t * cols + c]));
            }
            product.add(double(float(out[t * rows + r])), rounded(want));
        }
    }
    expect(product.rel() < 0.02, "INT8 projection relative RMS exceeded 2% of the BF16 reference");
}

// The wide path: INT8 rows decoded to BF16 tiles, then the existing cuBLAS product.
void q8_wide(int rows, int cols, int n) {
    Array<B> w(std::size_t(rows) * cols), decoded(std::size_t(rows) * cols),
        x(std::size_t(n) * cols), y(std::size_t(n) * rows);
    w.random(.1f);
    x.random();
    const Q8 q(w, rows, cols);
    const Matrix matrix = q8_matrix(q);
    k::decode(matrix, 0, rows, cols, decoded.p(), nullptr);
    decoded.load();
    for (std::size_t i = 0; i < q.weights.size(); ++i) {
        const B want = q8_word(q.weights[i]);
        expect(std::memcmp(&decoded.host[i], &want, sizeof(B)) == 0,
               "INT8 wide decode differs from float(code) * scale in BF16");
    }
    DeviceBuffer space(k::product_space * sizeof(float));
    cublasHandle_t blas = nullptr;
    expect(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "no cuBLAS handle");
    k::linear_fp32(decoded.p(), x.p(), y.p(), rows, rows, cols, n, false,
                   static_cast<float*>(space.p), blas, nullptr);
    cublasDestroy(blas);
    y.load();
    for (int t = 0; t < n; ++t) {
        for (int r = 0; r < rows; ++r) {
            double sum = 0, size = 0;
            for (int i = 0; i < cols; ++i) {
                const double v = double(float(decoded[r * cols + i])) * double(float(x[t * cols + i]));
                sum += v;
                size += std::abs(v);
            }
            close(double(y[t * rows + r]), rounded(sum), 1e-6 * size, "INT8 wide product", .008);
        }
    }
}

// Rows of a coded matrix as the words a wide call's products read.
void decoded(int rows, int cols) {
    Array<B> m(std::size_t(rows) * cols), out(std::size_t(rows) * cols);
    m.random(.1f);
    const Coded coded(m);
    const int first = rows / 3;
    k::decode({coded.device->p, true}, 0, first, cols, out.p(), nullptr);
    k::decode({coded.device->p, true}, first, rows - first, cols,
              out.p() + std::size_t(first) * cols, nullptr);
    out.load();
    expect(std::memcmp(out.host.data(), m.host.data(), m.device.bytes) == 0,
           "decoded 12-bit rows differ from the BF16 words");
}


float fp8_power(const float* x);
unsigned char e4m3(double z);

// The compact coded index row (128 E4M3 codes and the exponent byte) of a BF16-form cache row's
// 128 index keys, which store rounded to E4M3: the scale is the widest stored value's, as
// stream_import_kernel's encode_index_row computes it.
void encode_bf16_index(const unsigned char* row, int index_offset, unsigned char* codes,
                       unsigned char* scale) {
    float values[128];
    for (int i = 0; i < 128; ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, row + index_offset + 2 * i, 2);
        const std::uint32_t f = std::uint32_t(bits) << 16;
        std::memcpy(&values[i], &f, 4);
    }
    const float s = fp8_power(values);
    std::uint32_t sbits;
    std::memcpy(&sbits, &s, 4);
    *scale = static_cast<unsigned char>(sbits >> 23);
    for (int i = 0; i < 128; ++i) {
        codes[i] = e4m3(s != 0.f ? double(values[i]) / double(s) : double(values[i]));
    }
}

// A streamed layer (kernels.h Attention stream_*) against the same rows kept whole on the device:
// the index array holds every position's index keys, the ring (tagged by the position each slot
// holds) or the wide call's staging copy holds the rows, and a narrow call gathers its selected
// non-resident rows. The selection and the attention output must be bit-identical to the
// all-device call, and store must write the same row bytes.
void streamed_attention(KvForm form, bool round_kv, int base, int n, bool staged, bool ring_live,
                        int pass_rows = 0) {
    const RowLayout layout = row_layout(form);
    const int end = base + n, row = layout.bytes, stored_row = layout.index;
    const int index_row = 128;
    const int ring_slots = 64;
    const int rows = pass_rows > 0 ? pass_rows : (n < 16 ? n : 32);
    const int stride = k::index_stride(end);
    Array<int> pos(1), top_ref(n * index_top), top_stream(n * index_top);
    Array<unsigned> scores(std::size_t(rows) * stride), scores_stream(std::size_t(rows) * stride);
    Array<float> parts(std::size_t(n) * k::attention_parts),
        parts_stream(std::size_t(n) * k::attention_parts);
    Array<unsigned char> cache(std::size_t(end) * row);
    Array<B> q(n * 4096), iq(n * 512), iw(n * 4), y_ref(n * 4096), y_stream(n * 4096),
        keys(std::size_t(end) * 256), v(std::size_t(end) * 256), ik(std::size_t(end) * 128);
    q.random(.25f);
    iq.random();
    iw.random();
    keys.random();
    v.random();
    ik.random();
    keys.upload();
    v.upload();
    ik.upload();
    pos[0] = base;
    pos.upload();
    // Fill the rows before the call: draft_cache stores rows 0..end-2 from the same projections,
    // and the call's own store rewrites base..end-1.
    Array<int> first(1);
    first[0] = 1;
    first.upload();
    k::Attention early{};
    early.k      = keys.p();
    early.v      = v.p();
    early.idx_k  = ik.p();
    early.form   = form;
    early.round_kv = round_kv;
    k::draft_cache(early, cache.p(), first.p(), end - 1, nullptr);
    k::Attention a_ref{q.p(),
                       keys.p() + std::size_t(base) * 256,
                       v.p() + std::size_t(base) * 256,
                       iq.p(),
                       ik.p() + std::size_t(base) * 128,
                       iw.p(),
                       y_ref.p(),
                       scores.p(),
                       top_ref.p()};
    a_ref.form     = form;
    a_ref.round_kv = round_kv;
    k::attend(a_ref, cache.p(), pos.p(), end, rows, parts.p(), n, nullptr);
    cache.load();
    top_ref.load();
    y_ref.load();
    const std::vector<unsigned char> snapshot = cache.host;
    const std::vector<int> top_ref_host       = top_ref.host;
    const std::vector<B> y_ref_host           = y_ref.host;

    // The streamed layer's host copy, compact index keys of every position, and ring/stage.
    Array<unsigned char> host_cache(std::size_t(end) * row),
        index_codes(std::size_t(end) * index_row), index_scales(end),
        ring(std::size_t(ring_slots) * stored_row),
        gather(staged ? 1 : std::size_t(n) * index_top * stored_row);
    Array<int> ring_tag(ring_slots);
    host_cache.host = snapshot;
    host_cache.upload();
    ring_tag.host.assign(ring_slots, -1);
    if (ring_live && !staged) {
        for (int p = std::max(0, base - ring_slots); p < base; ++p) {
            const int slot = p % ring_slots;
            std::memcpy(&ring.host[std::size_t(slot) * stored_row],
                        &snapshot[std::size_t(p) * row], stored_row);
            ring_tag.host[slot] = p;
        }
    }
    ring.upload();
    ring_tag.upload();
    for (int p = 0; p < end; ++p) {
        const unsigned char* r = &snapshot[std::size_t(p) * row];
        if (form == KvForm::Bf16) {
            encode_bf16_index(r, layout.index, &index_codes.host[std::size_t(p) * index_row],
                              &index_scales.host[p]);
        } else {
            std::memcpy(&index_codes.host[std::size_t(p) * index_row], r + layout.index,
                        index_row);
            index_scales.host[p] = r[layout.index_scale];
        }
    }
    index_codes.upload();
    index_scales.upload();
    Array<unsigned char> stage(staged ? std::size_t(end) * row : 1);
    if (staged) {
        stage.host = snapshot;
        stage.upload();
    }
    k::Attention a_s{q.p(),
                     keys.p() + std::size_t(base) * 256,
                     v.p() + std::size_t(base) * 256,
                     iq.p(),
                     ik.p() + std::size_t(base) * 128,
                     iw.p(),
                     y_stream.p(),
                     scores_stream.p(),
                     top_stream.p()};
    a_s.form           = form;
    a_s.round_kv       = round_kv;
    a_s.index_codes    = index_codes.p();
    a_s.index_scales   = index_scales.p();
    a_s.stream_ring    = ring.p();
    a_s.stream_ring_tag = ring_tag.p();
    a_s.stream_ring_slots = ring_slots;
    a_s.stream_gather  = gather.p();
    if (staged) {
        a_s.stream_stage  = stage.p();
        a_s.stream_staged = true;
    }
    k::attend(a_s, host_cache.p(), pos.p(), end, rows, parts_stream.p(), n, nullptr);
    host_cache.load();
    top_stream.load();
    y_stream.load();
    expect(top_stream.host == top_ref_host, "streamed DSA top differs");
    expect(std::memcmp(y_stream.host.data(), y_ref_host.data(),
                       y_ref_host.size() * sizeof(B)) == 0,
           "streamed attention output differs");
    expect(host_cache.host == snapshot, "streamed store changed the host rows");
}

// Every index-scoring kernel path (the eight-warp small kernel, the four-warp small kernel, the
// eight-warp sixteen-token kernel and the legacy four-warp kernel selected by the toggles) must
// produce bit-identical scores, 32-key maxima, top-2048 selections and attention outputs for the
// same encoded rows, at decode, verification and prompt group widths.
void index_kernel_variants() {
    // Every index-scoring kernel shape (small8/small4/8-warp/32/48/80-token, legacy and the
    // production four-warp reference) in each cache mode: coded all-device cache (Exact), BF16
    // all-device cache (the MTP form, with and without rounded keys/values), and the streamed
    // compact coded index array for both forms. Arms must produce bit-identical score rows
    // (every key's score; the 80-token kernel writes 16-key `most` maxima where the others write
    // 32-key ones), top-2048 selections and attention outputs to the production four-warp kernel
    // in the same mode. The streamed 80-token kernel with n=160 runs two m=80 passes (the second
    // with reversed key-tile order).
    struct Config {
        KvForm form;
        bool round_kv, streamed;
        const char* name;
    };
    const Config configs[] = {{KvForm::Exact, true, false, "exact-cache"},
                              {KvForm::Exact, true, true, "exact-streamed"},
                              {KvForm::Bf16, false, false, "bf16-cache"},
                              {KvForm::Bf16, false, true, "bf16-streamed"},
                              {KvForm::Bf16, true, false, "bf16-rounded-cache"},
                              {KvForm::Bf16, true, true, "bf16-rounded-streamed"}};
    const int base = index_top + 500;
    for (const Config& cfg : configs) {
        const RowLayout layout = row_layout(cfg.form);
        const int row          = layout.bytes;
        for (int n : {1, 2, 3, 4, 5, 8, 9, 17, 24, 34, 48, 64, 80, 160}) {
            const int end = base + n;
            const int rows = n < 16 ? n : n >= 80 ? 80 : 64;
            const int stride = k::index_stride(end);
            Array<int> first(1), pos(1);
            first[0] = 1;
            pos[0]   = base;
            first.upload();
            pos.upload();
            Array<unsigned char> cache(std::size_t(end) * row);
            Array<unsigned char> index_codes(cfg.streamed ? std::size_t(end) * 128 : 1);
            Array<unsigned char> index_scales(cfg.streamed ? end : 1);
            Array<B> q(n * 4096), iq(n * 512), iw(n * 4), keys(std::size_t(end) * 256),
                v(std::size_t(end) * 256), ik(std::size_t(end) * 128);
            q.random(.25f);
            iq.random();
            iw.random();
            keys.random();
            v.random();
            ik.random();
            keys.upload();
            v.upload();
            ik.upload();
            k::Attention early{};
            early.k        = keys.p();
            early.v        = v.p();
            early.idx_k    = ik.p();
            early.form     = cfg.form;
            early.round_kv = cfg.round_kv;
            if (cfg.streamed) {
                early.index_codes  = index_codes.p();
                early.index_scales = index_scales.p();
            }
            k::draft_cache(early, cache.p(), first.p(), end - 1, nullptr);
            struct Out {
                std::vector<unsigned> scores;
                std::vector<int> top;
                std::vector<B> y;
            };
            const auto run = [&](const char* small, const char* warps, bool streamed,
                                 const char* most) {
                if (small != nullptr) { setenv("NINFER_MISTRAL5_INDEX_SMALL", small, 1); }
                else { unsetenv("NINFER_MISTRAL5_INDEX_SMALL"); }
                if (warps != nullptr) { setenv("NINFER_MISTRAL5_INDEX_WARPS", warps, 1); }
                else { unsetenv("NINFER_MISTRAL5_INDEX_WARPS"); }
                if (most != nullptr) { setenv("NINFER_MISTRAL5_INDEX_MOST", most, 1); }
                else { unsetenv("NINFER_MISTRAL5_INDEX_MOST"); }
                Array<unsigned> scores(std::size_t(rows) * stride);
                Array<float> parts(std::size_t(n) * k::attention_parts);
                Array<int> top(n * index_top);
                Array<B> y(n * 4096);
                std::fill(scores.host.begin(), scores.host.end(), 0xA5A5A5A5u);
                scores.upload();
                k::Attention a{q.p(),
                               keys.p() + std::size_t(base) * 256,
                               v.p() + std::size_t(base) * 256,
                               iq.p(),
                               ik.p() + std::size_t(base) * 128,
                               iw.p(),
                               y.p(),
                               scores.p(),
                               top.p()};
                a.form     = cfg.form;
                a.round_kv = cfg.round_kv;
                if (streamed) {
                    a.index_codes  = index_codes.p();
                    a.index_scales = index_scales.p();
                }
                k::attend(a, cache.p(), pos.p(), end, rows, parts.p(), n, nullptr);
                scores.load();
                top.load();
                y.load();
                return Out{std::move(scores.host), std::move(top.host), std::move(y.host)};
            };
            const Out ref =
                run("0", "4", cfg.streamed, nullptr); // production four-warp kernel, same cache mode
            const std::pair<const char*, const char*> arms[] = {{nullptr, nullptr},
                                                                 {nullptr, "48"},
                                                                 {nullptr, "32"},
                                                                 {nullptr, "8"},
                                                                 {"4", nullptr},
                                                                 {"0", nullptr},
                                                                 {nullptr, "4"}};
            const int key_count = k::index_keys(end);
            const auto scores_equal = [&](const std::vector<unsigned>& x,
                                          const std::vector<unsigned>& y) {
                for (int r = 0; r < rows; ++r) {
                    if (std::memcmp(&x[std::size_t(r) * stride], &y[std::size_t(r) * stride],
                                    std::size_t(key_count) * sizeof(unsigned)) != 0) {
                        return false;
                    }
                }
                return true;
            };
            // The `most` maxima a kernel writes must be the exact largest score of their key group
            // (`wide16`: every 16 keys in four slots per 64-key tile; else every 32 in two slots).
            // In the final pass's single token block all its rows have the same end (base + n), and
            // every key score in [0, key_count) is written (padded keys in the last tile included).
            const auto check_most = [&](const Out& o, bool wide16, const char* what) {
                const int tiles = key_count / 64;
                const int first = ((n - 1) / rows) * rows, active = n - first;
                for (int r = 0; r < active; ++r) {
                    const unsigned* row = o.scores.data() + std::size_t(r) * stride;
                    if (wide16) {
                        for (int g = 0; g < tiles * 4; ++g) {
                            unsigned want = 0;
                            for (int i = 0; i < 16; ++i) { want = std::max(want, row[16 * g + i]); }
                            expect(row[key_count + g] == want,
                                   std::string("16-key most differs for ") + what + " " + cfg.name +
                                       " at n " + std::to_string(n));
                        }
                    } else {
                        for (int g = 0; g < tiles * 2; ++g) {
                            unsigned want = 0;
                            for (int i = 0; i < 32; ++i) { want = std::max(want, row[32 * g + i]); }
                            expect(row[key_count + g] == want,
                                   std::string("32-key most differs for ") + what + " " + cfg.name +
                                       " at n " + std::to_string(n));
                        }
                    }
                }
            };
            const bool default16 = n <= 4 || n == 34 || n == 48 || n == 64 || n == 80 || n == 160;
            for (const auto& [small, warps] : arms) {
                const Out got = run(small, warps, cfg.streamed, nullptr);
                // The 80/48-token and small8 kernels write 16-key `most` maxima, the other arms
                // 32-key ones, in the same widened row; the scores and selected tops must match.
                expect(scores_equal(got.scores, ref.scores) && got.top == ref.top &&
                           std::memcmp(got.y.data(), ref.y.data(), ref.y.size() * sizeof(B)) == 0,
                       std::string("index kernel path differs for ") + cfg.name + " at n " +
                           std::to_string(n));
                if (small == nullptr && warps == nullptr) {
                    check_most(got, default16, "default");
                }
            }
            const Out old_most = run(nullptr, nullptr, cfg.streamed, "32");
            expect(scores_equal(old_most.scores, ref.scores) && old_most.top == ref.top &&
                       std::memcmp(old_most.y.data(), ref.y.data(), old_most.y.size() * sizeof(B)) ==
                           0,
                   std::string("80-token kernel 32-key maxima path differs for ") + cfg.name +
                       " at n " + std::to_string(n));
            check_most(old_most, false, "MOST=32");
            unsetenv("NINFER_MISTRAL5_INDEX_MOST");
            unsetenv("NINFER_MISTRAL5_INDEX_SMALL");
            unsetenv("NINFER_MISTRAL5_INDEX_WARPS");
        }
    }
}

// A few tokens' projections: matrices of several heights in one launch, every second one in 12 bits.
void projections(int n, int cols, bool codes) {
    const int rows[] = {40, 4, 512, 33};
    Array<B> x(std::size_t(n) * cols);
    x.random();
    std::vector<std::unique_ptr<Array<B>>> weights, outs;
    std::vector<Coded> coded;
    Array<float> wide(std::size_t(n) * rows[2]);
    std::vector<k::Projection> list;
    for (int r : rows) {
        weights.push_back(std::make_unique<Array<B>>(std::size_t(r) * cols));
        outs.push_back(std::make_unique<Array<B>>(std::size_t(n) * r));
        weights.back()->random(.1f);
        const bool fp32 = list.size() == 2;
        Matrix matrix{weights.back()->p()};
        if (codes && list.size() % 2 == 0) {
            coded.emplace_back(*weights.back());
            matrix = {coded.back().device->p, true};
        }
        list.push_back({matrix, fp32 ? static_cast<void*>(wide.p()) : outs.back()->p(), r, fp32});
    }
    k::project(list.data(), int(list.size()), x.p(), cols, n, nullptr);
    wide.load();
    for (std::size_t i = 0; i < list.size(); ++i) {
        outs[i]->load();
        for (int t = 0; t < n; ++t) {
            for (int r = 0; r < rows[i]; ++r) {
                double z = 0;
                for (int c = 0; c < cols; ++c) {
                    z += double((*weights[i])[r * cols + c]) * double(x[t * cols + c]);
                }
                const int at = t * rows[i] + r;
                close(list[i].fp32 ? double(wide[at]) : double((*outs[i])[at]), z, 1e-5,
                      "projection", list[i].fp32 ? 1e-5 : .005);
            }
        }
    }
}

// Every projection variant decodes 12-bit columns and multiplies exactly as the plain BF16 words
// do: the same matrices, coded on the device or held as their BF16 words, give bit-identical
// outputs at every token count and column width, FP32 and BF16 outputs alike.
void projection_variants(int n, int cols) {
    const int rows[] = {40, 4, 512, 33};
    const int count  = int(sizeof(rows) / sizeof(rows[0]));
    Array<B> x(std::size_t(n) * cols);
    x.random();
    std::vector<std::unique_ptr<Array<B>>> weights;
    std::vector<Coded> coded;
    std::vector<DeviceBuffer> outs;
    for (int i = 0; i < count; ++i) {
        weights.push_back(std::make_unique<Array<B>>(std::size_t(rows[i]) * cols));
        weights.back()->random(.1f);
        coded.emplace_back(*weights.back());
        const bool fp32 = i == 2;
        outs.emplace_back(std::size_t(n) * rows[i] * (fp32 ? sizeof(float) : sizeof(B)));
    }
    const auto run = [&](int variant, bool mixed_coded) {
        k::set_project_variant(variant);
        std::vector<k::Projection> list;
        for (int i = 0; i < count; ++i) {
            const bool use_coded = mixed_coded && i != 3;
            const Matrix m{use_coded ? coded[std::size_t(i)].device->p : weights[std::size_t(i)]->p(),
                           use_coded};
            list.push_back({m, outs[std::size_t(i)].p, rows[i], i == 2});
        }
        k::project(list.data(), count, x.p(), cols, n, nullptr);
        std::vector<std::vector<std::uint8_t>> out;
        for (DeviceBuffer& o : outs) {
            std::vector<std::uint8_t> bytes(o.bytes);
            o.copy_to_host(bytes.data(), bytes.size());
            out.push_back(std::move(bytes));
        }
        return out;
    };
    const auto reference = run(0, false);
    for (int v = 0; v < k::project_variants; ++v) {
        for (bool mixed : {false, true}) {
            const auto got = run(v, mixed);
            for (int i = 0; i < count; ++i) {
                expect(got[std::size_t(i)] == reference[std::size_t(i)],
                       "projection variant " + std::to_string(v) +
                           (mixed ? " coded" : " plain") + " output differs at part " +
                           std::to_string(i) + ", n " + std::to_string(n) + ", cols " +
                           std::to_string(cols));
            }
        }
    }
    k::set_project_variant(-1);
}

void routing() {
    Array<float> logits(2 * experts), bias(experts), w(2 * selected);
    Array<int> ids(2 * selected);
    for (int i = 0; i < experts; ++i) {
        logits[i] = float(i % 23 - 11) / 8;
        bias[i]   = i % 51 == 0 ? 1.f : 0.f;
    }
    logits.upload();
    bias.upload();
    k::route(logits.p(), bias.p(), ids.p(), w.p(), 2, nullptr);
    ids.load();
    w.load();
    for (int t = 0; t < 2; ++t) {
        std::vector<int> order(experts);
        std::iota(order.begin(), order.end(), 0);
        auto p = [&](int i) { return sigmoid(logits[t * experts + i]); };
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return p(a) + bias[a] > p(b) + bias[b]; });
        double sum = 0;
        for (int j = 0; j < selected; ++j) { sum += p(order[j]); }
        for (int j = 0; j < selected; ++j) {
            expect(ids[t * selected + j] == order[j], "router index");
            close(w[t * selected + j], 3.16 * p(order[j]) / sum, 2e-6, "router weight");
        }
    }
}

// One token runs the pair-at-a-time products, many tokens the ones grouped by expert.
// The CPU's products of every pair, of every backend this machine has, are the GPU's bit for bit.
void cpu_rows(Array<unsigned char>& up, Array<unsigned char>& down, Array<int>& ids, Array<B>& x,
              const Array<B>& rows) {
    constexpr int bytes = latent * width / 32 * 17;
    std::vector<int> used(ids.host);
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    std::vector<std::vector<const std::byte*>> blobs;
    for (int e : used) {
        blobs.push_back({reinterpret_cast<const std::byte*>(&up.host[std::size_t(e) * bytes]),
                         reinterpret_cast<const std::byte*>(&down.host[std::size_t(e) * bytes])});
    }
    using Backend = ops::GgufCpuBackend;
    for (auto backend : {Backend::Scalar, Backend::Avx2, Backend::Avx512Vnni}) {
        if (!ops::gguf_cpu_backend_available(backend)) { continue; }
        for (unsigned threads : {1U, 5U}) {
            CpuSpinPool pool(threads, false);
            CpuExperts cpu(backend);
            std::vector<B> out(rows.host.size());
            const auto done = cpu.compute({0, used, blobs, ids.host,
                                           reinterpret_cast<const std::byte*>(x.host.data()),
                                           reinterpret_cast<std::byte*>(out.data()), &pool});
            expect(done.bytes == out.size() * sizeof(B), "CPU expert product bytes");
            expect(std::memcmp(out.data(), rows.host.data(), done.bytes) == 0,
                   std::string("CPU expert rows differ from the GPU's, ") +
                       ops::gguf_cpu_backend_name(backend));
        }
    }
}

// The wide product without BF16 tensor cores, past a tile of the weights or of the inputs: in
// FP32, or on FP16 tensor cores (`half`) with inputs beyond FP16's range.
void wide_products(int rows, int cols, int n, bool fp32, bool half = false) {
    Array<B> w(std::size_t(rows) * cols), x(std::size_t(n) * cols), y(std::size_t(n) * rows);
    Array<float> z(std::size_t(n) * rows);
    w.random();
    x.random();
    if (half) {
        for (int i = 0; i < 6; ++i) {
            x.host[rng() % x.host.size()] = B((i % 2 ? -1.f : 1.f) * float(1 << 18));
        }
        x.host[std::size_t(n - 1) * cols] = B(float(1 << 20));
        x.upload();
    }
    DeviceBuffer space(k::product_space * sizeof(float));
    cublasHandle_t blas = nullptr;
    expect(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "no cuBLAS handle");
    // Two bands of rows, as the products of a matrix decoded a band at a time.
    const int band = rows / 3;
    for (int first : {0, band}) {
        const int count = first ? rows - band : band;
        void* out = fp32 ? static_cast<void*>(z.p() + first) : static_cast<void*>(y.p() + first);
        if (half) {
            k::linear_fp16(w.p() + std::size_t(first) * cols, x.p(), out, rows, count, cols, n,
                           fp32, space.p, nullptr);
        } else {
            k::linear_fp32(w.p() + std::size_t(first) * cols, x.p(), out, rows, count, cols, n,
                           fp32, static_cast<float*>(space.p), blas, nullptr);
        }
    }
    y.load();
    z.load();
    cublasDestroy(blas);
    const auto check = [&](int t, int r) {
        double sum = 0, size = 0;
        for (int i = 0; i < cols; ++i) {
            const double v = double(float(w[r * cols + i])) * double(float(x[t * cols + i]));
            sum += v;
            size += std::abs(v);
        }
        const int at = t * rows + r;
        // FP16 keeps values below its normal range to 2^-25.
        const double tiny = half ? 6e-8 * cols : 0;
        close(fp32 ? z[at] : float(y[at]), fp32 ? sum : rounded(sum), 1e-6 * size + tiny,
              half ? "FP16 wide product" : "wide product", fp32 ? 0 : .008);
    };
    for (int i = 0; i < 400; ++i) { check(int(rng() % n), int(rng() % rows)); }
    for (int t : {0, n - 1}) {
        for (int r : {0, rows - 1}) { check(t, r); }
    }
}

// The routed experts of n tokens over the first `used` experts, from one bank or (`tabled`) through
// a table of expert pointers, as host and disk placements reach them (on Volta, the GGUF matrix
// kernel's FP16 products).
void products(int n, int used, bool tabled = false, int tile = 0,
              std::vector<B>* captured = nullptr) {
    constexpr int bytes = latent * width / 32 * 17;
    const int pairs     = n * selected;
    // A tail past the last expert, as the banks keep: the GGUF decoder reads up to three bytes past
    // a row's last block.
    Array<unsigned char> up(std::size_t(used) * bytes + 64), down(std::size_t(used) * bytes + 64);
    Array<int> ids(pairs);
    Array<float> w(pairs);
    Array<B> x(n * latent), norm(latent), mid(pairs * width), y(pairs * latent), out(n * latent);
    for (auto* u : {&up, &down}) {
        for (std::size_t i = 0; i < u->host.size(); ++i) {
            u->host[i] = static_cast<unsigned char>(i % 17 ? rng() % 256 : 119 + rng() % 3);
        }
        u->upload();
    }
    for (int t = 0; t < n; ++t) { // the first experts take more pairs than the last
        for (int j = 0, e = 0; j < selected; ++j, ++e) {
            const int spare = used - selected - (e - j);
            if (spare > 0 && rng() % 4 == 0) { ++e; }
            ids[t * selected + j] = e;
        }
    }
    x.random();
    norm.random();
    ids.upload();
    w.random();
    Layer layer{};
    layer.w1          = up.p();
    layer.w2          = down.p();
    layer.latent_norm = norm.p();
    DeviceBuffer workspace(k::expert_workspace_bytes(n));
    Array<const void*> table(4 * experts);
    if (tabled) {
        for (int e = 0; e < used; ++e) {
            table[e]               = up.p() + std::size_t(e) * bytes;
            table[3 * experts + e] = down.p() + std::size_t(e) * bytes;
        }
        table.upload();
    }
    k::moe(layer, tabled ? table.p() : nullptr, ids.p(), w.p(), x.p(), mid.p(), y.p(), out.p(),
           workspace.p, n, nullptr, tile);
    mid.load();
    y.load();
    out.load();
    if (captured != nullptr) { *captured = out.host; }
    const double mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    auto dot = [&](Array<unsigned char>& a, int expert, int row, int cols, const B* input) {
        double z = 0;
        for (int i = 0; i < cols; ++i) {
            auto* p  = a.host.data() + std::size_t(expert) * bytes + 17 * ((row * cols + i) / 32);
            int code = (p[1 + i % 16] >> (i % 32 >= 16 ? 4 : 0)) & 15;
            z += std::ldexp(mag[code % 8], int(p[0]) - 127) * (code >= 8 ? -1 : 1) *
                 double(input[i]);
        }
        return z;
    };
    if (n * selected < k::grouped_pairs) { cpu_rows(up, down, ids, x, y); }
    // Many pairs: a few rows of each, the down products from the stored up products.
    const int stride = n == 1 ? 1 : 61;
    for (int p = 0; p < pairs; ++p) {
        for (int i = p % stride; i < width; i += stride) {
            double z =
                16 *
                std::tanh(std::max(0., dot(up, ids[p], i, latent, &x[p / selected * latent])) / 16);
            close(mid[p * width + i], rounded(z * z), 2e-6, "expert up", .008);
        }
        for (int i = p % stride; i < latent; i += stride) {
            close(y[p * latent + i], rounded(dot(down, ids[p], i, width, &mid[p * width])), 1e-4,
                  "expert down", .008);
        }
    }
    for (int t = 0; t < n; ++t) {
        std::vector<double> sum(latent);
        for (int j = 0; j < selected; ++j) {
            for (int i = 0; i < latent; ++i) {
                sum[i] += double(y[(t * selected + j) * latent + i]) * w[t * selected + j];
            }
        }
        double rms =
            std::sqrt(std::inner_product(sum.begin(), sum.end(), sum.begin(), 0.) / latent + 1e-5);
        for (int i = 0; i < latent; ++i) {
            close(out[t * latent + i], sum[i] / rms * float(norm[i]), .002, "latent RMS", .01);
        }
    }
}

// Every narrow variant gives the four-thread kernel's products bit for bit, with and without the
// expert-pointer table: the CPU's rows (cpu_rows.h) are that kernel's bit for bit.
void narrow_variants() {
    constexpr int bytes = latent * width / 32 * 17;
    const int pairs     = selected;
    Array<unsigned char> up(std::size_t(pairs) * bytes + 64), down(std::size_t(pairs) * bytes + 64);
    for (auto* u : {&up, &down}) {
        for (std::size_t i = 0; i < u->host.size(); ++i) {
            u->host[i] = static_cast<unsigned char>(i % 17 ? rng() % 256 : 119 + rng() % 3);
        }
        u->upload();
    }
    Array<int> ids(pairs);
    for (int i = 0; i < pairs; ++i) { ids[i] = i; }
    ids.upload();
    Array<B> x(latent), mid(pairs * width), y(pairs * latent);
    x.random();
    Layer layer{};
    layer.w1 = up.p();
    layer.w2 = down.p();
    Array<const void*> table(4 * experts);
    for (int e = 0; e < pairs; ++e) {
        table[e]               = up.p() + std::size_t(e) * bytes;
        table[3 * experts + e] = down.p() + std::size_t(e) * bytes;
    }
    table.upload();
    const auto capture = [](Array<B>& a) {
        a.load();
        const auto* p = reinterpret_cast<const std::uint8_t*>(a.host.data());
        return std::vector<std::uint8_t>(p, p + a.host.size() * sizeof(B));
    };
    std::vector<std::uint8_t> ref_mid, ref_y;
    for (int v = 0; v < k::narrow_variants; ++v) {
        for (bool tabled : {false, true}) {
            k::set_narrow_variant(v);
            k::narrow_experts(layer, tabled ? table.p() : nullptr, ids.p(), x.p(), mid.p(), y.p(),
                              1, nullptr);
            const auto got_mid = capture(mid);
            const auto got_y   = capture(y);
            if (v == 0 && !tabled) {
                ref_mid = got_mid;
                ref_y   = got_y;
            } else if (got_mid != ref_mid || got_y != ref_y) {
                throw std::runtime_error("narrow variant " + std::to_string(v) +
                                         (tabled ? " (table)" : "") +
                                         " products differ from the base kernel");
            }
        }
    }
    const int tokens = 2, all_pairs = tokens * selected;
    Array<int> repeated(all_pairs);
    const int pattern[] = {0, 0, 1, 0, 2, 2, 3, 1, 0, 2};
    for (int i = 0; i < all_pairs; ++i) { repeated.host[i] = pattern[i % selected]; }
    repeated.upload();
    Array<B> many_x(tokens * latent), many_mid(all_pairs * width), many_y(all_pairs * latent);
    many_x.random();
    for (bool tabled : {false, true}) {
        k::set_narrow_variant(0);
        k::set_narrow_group(0);
        k::narrow_experts(layer, tabled ? table.p() : nullptr, repeated.p(), many_x.p(),
                          many_mid.p(), many_y.p(), tokens, nullptr);
        const auto want_mid = capture(many_mid);
        const auto want_y   = capture(many_y);
        k::set_narrow_variant(4);
        k::set_narrow_group(1);
        k::narrow_experts(layer, tabled ? table.p() : nullptr, repeated.p(), many_x.p(),
                          many_mid.p(), many_y.p(), tokens, nullptr);
        if (capture(many_mid) != want_mid || capture(many_y) != want_y) {
            throw std::runtime_error("narrow grouped pair products differ from the base kernel" +
                                     std::string(tabled ? " (table)" : ""));
        }
    }
    k::set_narrow_group(-1);
    k::set_narrow_variant(-1);
}

// The power of two at or above a 128's largest magnitude over 448, in FP32; 0 for zeros.
float fp8_power(const float* x) {
    float most = 0;
    for (int i = 0; i < 128; ++i) { most = std::max(most, std::abs(x[i])); }
    const float q = most / 448.f;
    std::uint32_t bits;
    std::memcpy(&bits, &q, 4);
    bits = (bits + 0x7fffffU) & 0x7f800000U;
    float s;
    std::memcpy(&s, &bits, 4);
    return s;
}

// Each 128 rounded to E4M3 times its power of two, as BF16 values.
void round_fp8(float* x, int count) {
    for (int j = 0; j < count; j += 128) {
        const double s = fp8_power(x + j);
        for (int i = 0; i < 128; ++i) {
            if (!s) {
                x[j + i] = 0.f;
                continue;
            }
            const double z    = std::min(448., std::abs(double(x[j + i])) / s);
            int e;
            std::frexp(z, &e); // z in [2^(e - 1), 2^e)
            const double step = std::exp2(std::max(-9, e - 4));
            x[j + i] = float(B(float(std::copysign(std::nearbyint(z / step) * step * s, x[j + i]))));
        }
    }
}

// The E4M3 code of z, which E4M3 represents exactly.
unsigned char e4m3(double z) {
    const unsigned char sign = std::signbit(z) ? 0x80 : 0;
    z                        = std::abs(z);
    if (z < 0x1p-6) { return sign | static_cast<unsigned char>(z * 512); }
    const int e = int(std::floor(std::log2(z)));
    return sign | static_cast<unsigned char>((e + 7) << 3 | int((z / std::exp2(e) - 1) * 8));
}

// A target layer's cache row (kernels.h fp8_row) of 640 values rounded (x) from `raw`, whose 128s
// set the powers of two.
void fp8_row(const float* raw, const float* x, unsigned char* row) {
    std::fill_n(row, k::fp8_row, 0);
    for (int part = 0; part < 5; ++part) {
        const float s = fp8_power(raw + 128 * part);
        std::uint32_t bits;
        std::memcpy(&bits, &s, 4);
        row[640 + part] = static_cast<unsigned char>(bits >> 23);
        for (int i = 0; s && i < 128; ++i) { row[128 * part + i] = e4m3(x[128 * part + i] / s); }
    }
}

// The DSA selection of each token's 2048 positions and the MQA over them in FP64, from the values
// the cache holds (`cached`, cache_width a position) and the rounded index queries.
void check_attention(const std::vector<float>& cached, const std::vector<float>& query,
                     const std::vector<double>& q, Array<B>& iw, Array<int>& top, Array<B>& y,
                     int base, int n, double abs, double rel) {
    constexpr int C = k::cache_width;
    for (int t = 0; t < n; ++t) {
        int p = base + t;
        std::vector<int> order(p + 1);
        std::iota(order.begin(), order.end(), 0);
        if (p >= index_top) {
            std::vector<double> score(p + 1);
            for (int i = 0; i <= p; ++i) {
                for (int h = 0; h < 4; ++h) {
                    double dot = 0;
                    for (int j = 0; j < 128; ++j) {
                        dot += double(query[(t * 4 + h) * 128 + j]) *
                               double(cached[std::size_t(i) * C + 512 + j]);
                    }
                    score[i] += std::max(0., dot) * float(iw[t * 4 + h]);
                }
            }
            std::stable_sort(order.begin(), order.end(),
                             [&](int i, int j) { return score[i] > score[j]; });
            // Scores that FP32 cannot tell apart may trade places at the bound.
            const double bound = score[order[index_top - 1]];
            std::vector<int> actual(&top[t * index_top], &top[t * index_top] + index_top);
            expect(std::adjacent_find(actual.begin(), actual.end(), std::greater_equal<>()) ==
                           actual.end() &&
                       actual.front() >= 0 && actual.back() <= p,
                   "DSA order at row " + std::to_string(t));
            order.resize(index_top);
            std::sort(order.begin(), order.end());
            std::vector<int> differ;
            std::set_symmetric_difference(order.begin(), order.end(), actual.begin(), actual.end(),
                                          std::back_inserter(differ));
            for (int i : differ) {
                close(score[i], bound, 2e-5, ("DSA top 2048 at row " + std::to_string(t)).c_str());
            }
            expect(t != 1 || differ.empty(), "DSA ties keep the earliest positions");
            order = actual;
        }
        for (int h = 0; h < 16; ++h) {
            double z[256] = {}, sum = 0;
            for (int i : order) {
                double dot = 0;
                for (int j = 0; j < 256; ++j) {
                    dot += double(q[(16 * t + h) * 256 + j]) *
                           double(cached[std::size_t(i) * C + j]);
                }
                double weight = std::exp(dot / 16);
                sum += weight;
                for (int j = 0; j < 256; ++j) {
                    z[j] += weight * double(cached[std::size_t(i) * C + 256 + j]);
                }
            }
            for (int j = 0; j < 256; ++j) {
                close(y[(16 * t + h) * 256 + j], z[j] / sum, abs, "MQA", rel);
            }
        }
    }
}

// `fp8`: a target layer's E4M3 rows, else BF16 rows: a target layer's under --kv-dtype bf16
// (`round_kv`), whose keys and values are rounded to E4M3, or the MTP layer's, whose are not.
void attention(int base, int n, bool fp8, bool round_kv) {
    constexpr int C = k::cache_width;
    const int end = base + n, rows = n < 16 ? n : 32, row = fp8 ? k::fp8_row : k::bf16_row;
    Array<int> pos(1), top(n * index_top);
    Array<unsigned> scores(std::size_t(rows) * k::index_stride(end));
    Array<float> parts(std::size_t(n) * k::attention_parts);
    Array<unsigned char> cache(std::size_t(end) * row);
    Array<B> q(n * 4096), keys(n * 256), v(n * 256), iq(n * 512), ik(n * 128), iw(n * 4),
        y(n * 4096);
    pos[0] = base;
    pos.upload();
    q.random(.25f);
    keys.random();
    v.random();
    iq.random();
    ik.random();
    iw.random();
    // A zero 128, magnitudes below E4M3's normal range, and one that rounds to zero.
    for (int i = 128; i < 256; ++i) { keys[i] = B(0.f); }
    v[3] = B(3e-5f), v[4] = B(-1e-5f), v[5] = B(-1e-7f);
    keys.upload();
    v.upload();
    for (int i = 0; n > 1 && i < 4; ++i) { iw[4 + i] = B(0.f); }
    iw.upload();
    // The values each position holds: earlier positions random, rounded as their layer stores them.
    std::vector<float> cached(std::size_t(end) * C);
    for (int p = 0; p < base; ++p) {
        float* x = &cached[std::size_t(p) * C];
        for (int i = 0; i < C; ++i) {
            x[i] = float(B(std::uniform_real_distribution<float>(-1.f, 1.f)(rng)));
        }
        if (p % 97 == 5) { std::fill_n(x + 512, 128, 0.f); }
        const std::vector<float> raw(x, x + C);
        round_fp8(round_kv ? x : x + 512, round_kv ? C : 128);
        if (fp8) {
            fp8_row(raw.data(), x, &cache[std::size_t(p) * row]);
        } else {
            for (int i = 0; i < C; ++i) {
                const B b(x[i]);
                std::memcpy(&cache[std::size_t(p) * row + 2 * i], &b, 2);
            }
        }
    }
    cache.upload();
    k::Attention a{q.p(), keys.p(), v.p(), iq.p(), ik.p(), iw.p(), y.p(), scores.p(), top.p()};
    a.form     = fp8 ? KvForm::Exact : KvForm::Bf16;
    a.round_kv = round_kv;
    k::attend(a, cache.p(), pos.p(), end, rows, parts.p(), n, nullptr);
    top.load();
    y.load();
    cache.load();
    std::vector<float> query(iq.host.begin(), iq.host.end());
    round_fp8(query.data(), int(query.size()));
    for (int t = 0; t < n; ++t) {
        float* x = &cached[std::size_t(base + t) * C];
        for (int i = 0; i < 256; ++i) { x[i] = float(keys[t * 256 + i]); }
        for (int i = 0; i < 256; ++i) { x[256 + i] = float(v[t * 256 + i]); }
        for (int i = 0; i < 128; ++i) { x[512 + i] = float(ik[t * 128 + i]); }
        const std::vector<float> raw(x, x + C);
        round_fp8(round_kv ? x : x + 512, round_kv ? C : 128);
        std::vector<unsigned char> expected(row);
        if (fp8) {
            fp8_row(raw.data(), x, expected.data());
        } else {
            for (int i = 0; i < C; ++i) {
                const B b(x[i]);
                std::memcpy(&expected[2 * i], &b, 2);
            }
        }
        expect(std::equal(expected.begin(), expected.end(),
                          &cache[std::size_t(base + t) * row]),
               std::string(fp8 ? "E4M3" : round_kv ? "rounded BF16" : "BF16") + " cache row of token " +
                   std::to_string(t));
    }
    check_attention(cached, query, std::vector<double>(q.host.begin(), q.host.end()), iw, top, y,
                    base, n, 2e-6, .004);
}

double half_at(const unsigned char* scales, int group) {
    std::uint16_t bits;
    std::memcpy(&bits, scales + 2 * group, 2);
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

// An E4M3 code's value.
double e4m3_value(unsigned char code) {
    const int e = (code >> 3) & 15, m = code & 7;
    const double magnitude =
        e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return code & 0x80 ? -magnitude : magnitude;
}

// Value d of 256 values of coding c (kv_rows.h) from their codes and scales, decoded as each
// coding specifies.
double coded_value(Coding c, const unsigned char* codes, const unsigned char* scales, int d) {
    const int nibble = d % 2 ? codes[d / 2] >> 4 : codes[d / 2] & 15;
    switch (c) {
    case Coding::Exact: return e4m3_value(codes[d]) * std::ldexp(1.0, int(scales[d / 128]) - 127);
    case Coding::Int8G64: return double(std::int8_t(codes[d])) * half_at(scales, d / 64);
    case Coding::Int4G32: return double((nibble ^ 8) - 8) * half_at(scales, d / 32);
    case Coding::Int4E8: return double((nibble ^ 8) - 8) * half_at(scales, d / 64);
    case Coding::Lloyd4:
        return double(test::lloyd4_code(std::uint8_t(nibble))) * half_at(scales, d / 64);
    case Coding::Nvfp4G16: {
        static constexpr double e2m1[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        return (nibble & 8 ? -1 : 1) * e2m1[nibble & 7] * e4m3_value(scales[d / 16]);
    }
    case Coding::RootE8: {
        const test::e8_root::Code code{codes[2 * (d / 8)], codes[2 * (d / 8) + 1]};
        return double(test::e8_root::decode(code)[d % 8]) * half_at(scales, d / 64);
    }
    }
    return 0;
}

// x = H x / 16 for each 128: the keys of an rk row, which stores H k / 8.
void unrotate(std::vector<double>& x) {
    for (int b = 0; b < int(x.size()); b += 128) {
        for (int span = 1; span < 128; span *= 2) {
            for (int i = b; i < b + 128; i += 2 * span) {
                for (int j = i; j < i + span; ++j) {
                    const double u = x[j], w = x[j + span];
                    x[j] = u + w, x[j + span] = u - w;
                }
            }
        }
        for (int i = b; i < b + 128; ++i) { x[i] /= 16; }
    }
}

// A target layer's coded rows (kv_rows.h): the earlier positions' rows stored by draft_cache, the
// call's by attend. Decoded on the host, each row's keys and values stay within the coding's
// bounds of the E4M3-rounded originals, its index keys are their exact E4M3 codes, and the
// attention over the decoded values matches the FP64 oracle.
void coded_attention(KvForm form, const char* name, int base, int n, double key_bound,
                     double value_bound) {
    constexpr int C        = k::cache_width;
    const RowLayout layout = row_layout(form);
    const int end = base + n, rows = n < 16 ? n : 32;
    Array<int> pos(1), first(1), top(n * index_top);
    Array<unsigned> scores(std::size_t(rows) * k::index_stride(end));
    Array<float> parts(std::size_t(n) * k::attention_parts);
    Array<unsigned char> cache(std::size_t(end) * layout.bytes);
    Array<B> q(n * 4096), iq(n * 512), iw(n * 4), y(n * 4096), keys(std::size_t(end) * 256),
        v(std::size_t(end) * 256), ik(std::size_t(end) * 128);
    q.random(.25f);
    iq.random();
    iw.random();
    keys.random();
    v.random();
    ik.random();
    // A zero 128, magnitudes below E4M3's normal range, a zero index 128.
    for (int i = 128; n > 1 && i < 256; ++i) { keys[(base + 1) * 256 + i] = B(0.f); }
    v[3] = B(3e-5f), v[4] = B(-1e-5f), v[5] = B(-1e-7f);
    for (int i = 0; i < 128; ++i) { ik[5 * 128 + i] = B(0.f); }
    keys.upload();
    v.upload();
    ik.upload();
    first[0] = 1;
    first.upload();
    k::Attention early{};
    early.k = keys.p(), early.v = v.p(), early.idx_k = ik.p(), early.form = form;
    k::draft_cache(early, cache.p(), first.p(), base, nullptr);
    pos[0] = base;
    pos.upload();
    k::Attention a{q.p(),
                   keys.p() + std::size_t(base) * 256,
                   v.p() + std::size_t(base) * 256,
                   iq.p(),
                   ik.p() + std::size_t(base) * 128,
                   iw.p(),
                   y.p(),
                   scores.p(),
                   top.p()};
    a.form = form;
    k::attend(a, cache.p(), pos.p(), end, rows, parts.p(), n, nullptr);
    top.load();
    y.load();
    cache.load();
    // The tensor-core kernel rounds the values it decodes, turned keys and turned query to BF16.
    const auto tier  = ninfer::ops::current_device_tier();
    const bool tiles =
        tier == ninfer::ops::DeviceTier::Ampere || tier == ninfer::ops::DeviceTier::Blackwell;
    const auto read  = [&](std::vector<double>& x) {
        if (tiles) {
            for (double& z : x) { z = double(float(B(float(z)))); }
        }
    };
    std::vector<float> cached(std::size_t(end) * C);
    RowError ek, ev;
    for (int p = 0; p < end; ++p) {
        std::vector<float> x(C);
        for (int i = 0; i < 256; ++i) { x[i] = float(keys[p * 256 + i]); }
        for (int i = 0; i < 256; ++i) { x[256 + i] = float(v[p * 256 + i]); }
        for (int i = 0; i < 128; ++i) { x[512 + i] = float(ik[p * 128 + i]); }
        const float s = fp8_power(&x[512]); // of the values before rounding, as the release's rule
        round_fp8(x.data(), C);
        unsigned char* row = &cache[std::size_t(p) * layout.bytes];
        std::vector<double> kd(256), vd(256);
        for (int d = 0; d < 256; ++d) {
            kd[d] = coded_value(key_coding(form), row, row + layout.key_scales, d);
            vd[d] = coded_value(value_coding(form), row + layout.values,
                                row + layout.value_scales, d);
        }
        std::vector<double> kr = kd, vr = vd; // as the attention reads them
        read(kr);
        read(vr);
        if (rotated(form)) { unrotate(kd), unrotate(kr); }
        float* to = &cached[std::size_t(p) * C];
        for (int d = 0; d < 256; ++d) {
            ek.add(kd[d], x[d]);
            ev.add(vd[d], x[256 + d]);
            to[d] = float(kr[d]), to[256 + d] = float(vr[d]);
        }
        std::uint32_t bits;
        std::memcpy(&bits, &s, 4);
        std::string why;
        if (row[layout.index_scale] != static_cast<unsigned char>(bits >> 23)) {
            why = "exponent " + std::to_string(row[layout.index_scale]) + " against " +
                  std::to_string(bits >> 23);
        }
        for (int i = 0; i < 128; ++i) {
            const unsigned char want = s ? e4m3(x[512 + i] / s) : 0;
            if (why.empty() && row[layout.index + i] != want) {
                why = "code " + std::to_string(i) + " " + std::to_string(row[layout.index + i]) +
                      " against " + std::to_string(want) + " for " +
                      std::to_string(float(ik[p * 128 + i]));
            }
            to[512 + i] = x[512 + i];
        }
        for (int i = layout.index_scale + 1; i < layout.bytes; ++i) {
            if (why.empty() && row[i]) { why = "pad byte " + std::to_string(i); }
        }
        expect(why.empty(), std::string(name) + " index keys of position " + std::to_string(p) +
                                ": " + why);
    }
    std::cout << name << " rows: keys " << ek.rel() << ", values " << ev.rel() << " RMS error\n";
    expect(ek.rel() < key_bound && ev.rel() < value_bound,
           std::string(name) + " rows: keys " + std::to_string(ek.rel()) + ", values " +
               std::to_string(ev.rel()));
    std::vector<float> query(iq.host.begin(), iq.host.end());
    round_fp8(query.data(), int(query.size()));
    // Each 128 of the query turns by H / 16 (unrotate) for the rk rows, which store H k / 8: it
    // attends as H / 8 of that, the query itself unless the kernel rounded it.
    std::vector<double> turned(q.host.begin(), q.host.end());
    if (rotated(form) && tiles) {
        unrotate(turned);
        read(turned);
        unrotate(turned);
        for (double& z : turned) { z *= 2; }
    }
    check_attention(cached, query, turned, iw, top, y, base, n, 1e-4, .01);
}

void draft() {
    // At a chunk boundary the first pair uses the preceding target's final row.
    constexpr int n = 3;
    Array<B> table(n * hidden), h(n * hidden), prior(hidden), we(hidden), wh(hidden),
        paired(2 * n * hidden), sum(n * hidden), out(n * hidden);
    Array<int> ids(n);
    table.random();
    h.random();
    prior.random();
    we.random();
    wh.random();
    ids.host = {2, 0, 1};
    ids.upload();
    k::draft_input(ids.p(), table.p(), prior.p(), h.p(), we.p(), wh.p(), paired.p(), n, nullptr);
    k::residual_norm(h.p(), table.p(), table.p(), wh.p(), sum.p(), out.p(), n, nullptr);
    out.load();
    sum.load();
    paired.load();
    for (int t = 0; t < n; ++t) {
        for (int part = 0; part < 3; ++part) {
            double sq = 0;
            std::vector<double> x(hidden);
            for (int i = 0; i < hidden; ++i) {
                int j = t * hidden + i;
                x[i]  = part == 0   ? double(table[ids[t] * hidden + i])
                        : part == 1 ? double(t ? h[j - hidden] : prior[i])
                                    : double(h[j]) + 2 * double(table[j]);
                sq += x[i] * x[i];
                if (part == 2) { close(sum[j], rounded(x[i]), 0, "MTP residual"); }
            }
            double inv = 1 / std::sqrt(sq / hidden + 1e-5);
            for (int i = 0; i < hidden; ++i) {
                double actual = part == 2 ? double(out[t * hidden + i])
                                          : double(paired[(2 * t + part) * hidden + i]);
                close(actual, x[i] * inv * float(part == 0 ? we[i] : wh[i]), 1e-6, "MTP pair",
                      .004);
            }
        }
    }
}

void pixtral() {
    constexpr int w = 6, n = 4 * w, h = 2048;
    Array<B> x(n * h), update(n * h), norm(h), normalized(n * h), merged(n * h);
    Array<B> q(n * h), kvec(n * h), gate(n * h), up(n * h);
    x.random();
    update.random();
    norm.random();
    q.random();
    kvec.random();
    gate.random();
    up.random();
    k::vision_norm(x.p(), update.p(), norm.p(), normalized.p(), n, nullptr);
    k::vision_merge(normalized.p(), merged.p(), n, w, nullptr);
    k::vision_rope(q.p(), kvec.p(), n, w, nullptr);
    k::vision_activation(gate.p(), up.p(), n * h, nullptr);
    k::vision_activation(up.p(), nullptr, n * h, nullptr);
    auto q0 = q.host, k0 = kvec.host, gate0 = gate.host, up0 = up.host;
    q.load();
    kvec.load();
    merged.load();
    gate.load();
    up.load();
    for (int t = 0; t < n; ++t) {
        double sq = 0;
        for (int c = 0; c < h; ++c) {
            int j    = t * h + c;
            double z = rounded(double(x[j]) + double(update[j]));
            sq += z * z;
        }
        for (int c = 0; c < h; ++c) {
            int j     = t * h + c;
            double z  = rounded(double(x[j]) + double(update[j]));
            int cell  = (t / w / 2) * (w / 2) + (t % w) / 2;
            int pixel = (t / w % 2) * 2 + t % 2;
            close(merged[(cell * h + c) * 4 + pixel], z * float(norm[c]) / std::sqrt(sq / h + 1e-5),
                  1e-6, "patch merge", .004);
            double f = gate0[j], g = up0[j];
            close(gate[j], f * sigmoid(f) * g, 1e-6, "SwiGLU", .004);
            close(up[j],
                  .5 * g *
                      (1 + std::tanh(std::sqrt(2 / std::acos(-1.)) * (g + .044715 * g * g * g))),
                  1e-6, "GELU", .004);
            if (c % 2) { continue; }
            int pair     = (c % 128) / 2;
            int freq     = (pair % 32) * 2 + int(pair >= 32);
            double angle = double(pair < 32 ? t / w : t % w) / std::pow(10000., freq / 64.);
            auto rotate  = [&](auto& original, auto& actual) {
                double a = original[j], b = original[j + 1];
                close(actual[j], a * std::cos(angle) - b * std::sin(angle), 1e-6, "vision cosine",
                       .004);
                close(actual[j + 1], b * std::cos(angle) + a * std::sin(angle), 1e-6, "vision sine",
                       .004);
            };
            rotate(q0, q);
            rotate(k0, kvec);
        }
    }
}

// The 64-pair grouped tile and the 128-pair tile give the same bytes for every pair, however
// unevenly an expert's pairs fall across tiles or fill the last one.
void grouped_tiles() {
    for (int n : {17, 64, 190}) {
        const auto seed = rng;
        std::vector<B> auto_tile, tile64, tile128;
        rng = seed;
        products(n, 14, false, 0, &auto_tile);
        rng = seed;
        products(n, 14, false, 64, &tile64);
        rng = seed;
        products(n, 14, false, 128, &tile128);
        expect(auto_tile.size() == tile64.size() && auto_tile.size() == tile128.size(),
               "grouped tile output size");
        expect(std::memcmp(auto_tile.data(), tile64.data(), auto_tile.size() * sizeof(B)) == 0 &&
                   std::memcmp(auto_tile.data(), tile128.data(), auto_tile.size() * sizeof(B)) == 0,
               "grouped 64-pair tile differs from 128-pair tile");
    }
}
// The index score buffer holds every pass's rows at any context up to 1M, and large contexts use
// the 264 MiB target rather than 128 rows of the widest stride (which would be twice that).
void index_memory_bounds() {
    using namespace ninfer::models::mistral5::kernels;
    constexpr int kLargest = 1048576;
    for (int n : {1, 3, 2048, 4096, 8192}) {
        const std::size_t bytes = index_scores_bytes(kLargest, n);
        expect(bytes > 0, "index score buffer size");
        expect(bytes <= (std::size_t(264) << 20) || n < 64,
               "index score buffer exceeds its target");
        for (int limit : {2048, 4096, 65536, 262144, 524288, 785000, kLargest}) {
            const int rows = index_rows(limit, n);
            expect(rows >= 1 && rows <= n, "index score rows");
            const std::size_t used =
                std::size_t(rows) * std::size_t(index_stride(limit)) * sizeof(unsigned);
            expect(used <= bytes, "index score pass exceeds the buffer");
        }
    }
}

} // namespace

std::string fp8_rows_mismatch(); // test_fp8_rows.cu

int main() {
    int devices = 0;
    auto err    = cudaGetDeviceCount(&devices);
    if (ninfer::test::cuda_unavailable(err) || (err == cudaSuccess && !devices)) { return 77; }
    try {
        wide();
        recurrent({3, 2});
        recurrent({130, 5, 97});
        for (int n : {1, 2, 3, 7}) {
            for (bool codes : {false, true}) { projections(n, n == 3 ? 768 : 3072, codes); }
        }
        for (int n : {1, 2, 4, 8}) {
            for (int cols : {768, 3072}) {
                if (n == 8 && cols != 768) { continue; }
                projection_variants(n, cols);
            }
        }
        for (int n : {1, 2, 4, 8}) {
            for (int cols : {768, 3072}) {
                if (n == 8 && cols != 768) { continue; }
                projection_q8_variants(n, cols);
            }
        }
        decoded(1001, 3072);
        decoded(64, 12288);
        decoded_q8(40, 3072);
        decoded_q8(64, 12288);
        for (int n : {1, 2, 3, 7}) {
            projections_q8(n, n == 3 ? 768 : 3072);
        }
        q8_quality(256, 1536);
        q8_wide(200, 1536, 16);
        wide_products(1400, 3072, 9, true);
        wide_products(3001, 3072, 70, false);
        wide_products(350, 12288, 700, false);
        wide_products(1152, 588, 130, false);
        if (k::fp16_products()) {
            wide_products(1400, 3072, 9, true, true);
            wide_products(3001, 3072, 70, false, true);
            wide_products(350, 12288, 700, false, true);
            wide_products(1152, 588, 130, false, true);
            wide_products(5500, 3072, 2048, false, true);
            wide_products(700, 12288, 1500, true, true);
        }
        routing();
        products(1, selected);
        narrow_variants();
        products(6, 14);
        products(190, 14);
        products(190, 14, true);
        products(2048, 40, true);
        grouped_tiles();
        index_memory_bounds();
        if (const std::string why = fp8_rows_mismatch(); !why.empty()) {
            throw std::runtime_error(why);
        }
        const std::pair<bool, bool> rows[] = {{true, true}, {false, true}, {false, false}};
        for (const auto [fp8, round_kv] : rows) {
            attention(100, 2, fp8, round_kv); // pieces past the positions stay empty
            attention(index_top + 500, 1, fp8, round_kv);
            attention(index_top + 500, 4, fp8, round_kv);
            attention(index_top + 500, 8, fp8, round_kv);
            attention(index_top + 500, 9, fp8, round_kv);
            attention(30000, 3, fp8, round_kv);
            attention(index_top - 1, 5, fp8, round_kv);
            attention(index_top - 20, 41, fp8, round_kv);
            attention(6000, 17, fp8, round_kv);
            attention(21003, 34, fp8, round_kv);
        }
        for (const auto& [form, name, key_bound, value_bound] :
             {std::tuple{KvForm::K8v4, "k8v4", 1e-9, .12},
              std::tuple{KvForm::Nvfp4, "nvfp4", .12, .12},
              std::tuple{KvForm::Rk8v4, "rk8v4", 8e-3, .12},
              std::tuple{KvForm::Rk4v4, "rk4v4", .13, .12},
              std::tuple{KvForm::Rk4v4E8, "rk4v4-e8", .2, .12},
              std::tuple{KvForm::Rk2v4E8, "rk2v4-e8", .57, .12}}) {
            coded_attention(form, name, 100, 2, key_bound, value_bound);
            coded_attention(form, name, index_top + 500, 1, key_bound, value_bound);
            coded_attention(form, name, index_top - 1, 5, key_bound, value_bound);
            coded_attention(form, name, 6000, 17, key_bound, value_bound);
        }
        index_kernel_variants();
        for (const auto& [form, round_kv] : {std::pair{KvForm::Exact, true},
                                              std::pair{KvForm::Bf16, true},
                                              std::pair{KvForm::Bf16, false}}) {
            streamed_attention(form, round_kv, 20, 2, false, true);
            streamed_attention(form, round_kv, 100, 2, false, false);
            streamed_attention(form, round_kv, index_top + 500, 3, false, true);
            streamed_attention(form, round_kv, index_top + 500, 4, false, true);
            streamed_attention(form, round_kv, 30000, 1, false, true);
            streamed_attention(form, round_kv, index_top - 20, 41, true, false);
            // 80-row passes (n=160: forward then reverse 80-token blocks) against all-device.
            streamed_attention(form, round_kv, index_top + 500, 160, false, true, 80);
        }
        // The production four-warp kernel stays reachable for one-build A/B through its two
        // toggles; check it against the same oracle at the paths they select.
        setenv("NINFER_MISTRAL5_INDEX_SMALL", "4", 1);
        attention(index_top + 500, 4, true, true);
        attention(30000, 3, true, true);
        unsetenv("NINFER_MISTRAL5_INDEX_SMALL");
        setenv("NINFER_MISTRAL5_INDEX_SMALL", "0", 1);
        attention(index_top + 500, 4, true, true);
        unsetenv("NINFER_MISTRAL5_INDEX_SMALL");
        setenv("NINFER_MISTRAL5_INDEX_WARPS", "4", 1);
        attention(index_top + 500, 8, true, true);
        attention(6000, 17, true, true);
        unsetenv("NINFER_MISTRAL5_INDEX_WARPS");
        setenv("NINFER_MISTRAL5_INDEX_SAMPLE", "strided", 1);
        attention(30000, 1, true, true);
        unsetenv("NINFER_MISTRAL5_INDEX_SAMPLE");
        setenv("NINFER_MISTRAL5_INDEX_SELECT_WARPS", "8", 1);
        attention(30000, 1, true, true);
        unsetenv("NINFER_MISTRAL5_INDEX_SELECT_WARPS");
        draft();
        pixtral();
        std::cout << "Mistral 5 wide residual, GDP, MoE, DSA, MTP and Pixtral passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
