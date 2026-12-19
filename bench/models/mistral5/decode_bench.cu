// Mistral 5 Nano's one-token decode path: project_kernel (12-bit coded, INT8 q8_g128_fp16 and
// BF16 dense matrices) and narrow_kernel (MXFP4 routed experts) at the release's shapes, effective
// GB/s per variant. No artifact is read: valid stored blocks are filled on the device from index
// hashes, so every timed launch streams the production byte count from HBM with L2 flushed before
// each sample.
#include "models/mistral5/kernels.h"

#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "ops/hyper_connection/coded_bf16.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using ninfer::DeviceBuffer;
using ninfer::models::mistral5::experts;
using ninfer::models::mistral5::hidden;
using ninfer::models::mistral5::latent;
using ninfer::models::mistral5::selected;
using ninfer::models::mistral5::vocab;
using ninfer::models::mistral5::width;
using ninfer::models::mistral5::kernels::B;

constexpr int kCodedBlock = 256;
constexpr int kCodedBytes = int(ninfer::ops::detail::kCodedBytes<kCodedBlock>);
constexpr int kExpertBlock = 17;
constexpr int kExpertTile = 32;
constexpr int kQ8Group = 128;

struct Options {
    int device   = 0;
    int warmup   = 3;
    int reps     = 15;
    std::string only = "all";
};

void print_usage(const char* name) {
    std::printf("usage: %s [--device N] [--warmup N] [--reps N] [--only all|stream|project|narrow]\n",
                name);
}

Options parse_options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        const auto value = [&](const char* flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };
        if (a == "--device") {
            o.device = std::stoi(value("--device"));
        } else if (a == "--warmup") {
            o.warmup = std::stoi(value("--warmup"));
        } else if (a == "--reps") {
            o.reps = std::stoi(value("--reps"));
        } else if (a == "--only") {
            o.only = value("--only");
        } else if (a == "-h" || a == "--help") {
            print_usage(argc > 0 ? argv[0] : "ninfer_mistral5_decode_bench");
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(a));
        }
    }
    if (o.device < 0 || o.warmup < 0 || o.reps <= 0) {
        throw std::invalid_argument("--device/--warmup must be nonnegative and --reps positive");
    }
    if (o.only != "all" && o.only != "stream" && o.only != "project" && o.only != "narrow") {
        throw std::invalid_argument("--only must be all, stream, project or narrow");
    }
    return o;
}

__device__ __forceinline__ std::uint32_t mix32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Valid 12-bit blocks: low bytes and codes from hashes; a base from 100 to 107, and one block in
// sixteen carries one to three exceptions whose upper bits stay below the exponent ceiling.
__global__ void fill_coded_blocks(unsigned char* p, std::size_t blocks, std::uint32_t seed) {
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; b < blocks;
         b += stride) {
        unsigned char* blk = p + b * kCodedBytes;
        const std::uint32_t h = mix32(std::uint32_t(b) ^ seed);
        for (int off = 0; off < 384; off += 16) {
            uint4 v;
            v.x = mix32(h + std::uint32_t(off) * 3u);
            v.y = mix32(v.x + 0x9e3779b9u);
            v.z = mix32(v.y + 0x9e3779b9u);
            v.w = mix32(v.z + 0x9e3779b9u);
            *reinterpret_cast<uint4*>(blk + off) = v;
        }
        const std::uint32_t t = mix32(h ^ 0x51ed270bu);
        const unsigned base  = 100u + (t & 7u);
        const unsigned count = ((t >> 3) & 15u) == 0u ? 1u + ((t >> 7) & 3u) : 0u;
        blk[384]             = static_cast<unsigned char>(base);
        blk[385]             = static_cast<unsigned char>(count);
        unsigned char* tail  = blk + 386;
        for (int i = 0; i < 14; ++i) { tail[i] = 0; }
        for (unsigned k = 0; k < count; ++k) {
            const std::uint32_t r = mix32(t + k * 0x85ebca6bu);
            const unsigned record = (r & 255u) | (((r >> 8) & 63u) << 9);
            tail[2 * k]           = static_cast<unsigned char>(record & 0xffu);
            tail[2 * k + 1]       = static_cast<unsigned char>(record >> 8);
        }
    }
}

// Valid INT8 q8_g128_fp16 payload: hashed signed codes and one FP16 scale of 2^-8 (0x1c00) per
// 128 columns. The scale plane follows the code plane aligned to 256 bytes
// (row_split_k128_v1, core/qtype.h).
__global__ void fill_q8(unsigned char* p, int rows, int cols, std::uint32_t seed) {
    const std::size_t codes = std::size_t(rows) * cols;
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < codes / 4;
         i += stride) {
        const std::uint32_t h = mix32(std::uint32_t(i) ^ seed);
        *reinterpret_cast<std::uint32_t*>(p + 4 * i) = h;
    }
    const std::size_t scale_offset = (codes + 255) / 256 * 256;
    auto* scales = reinterpret_cast<std::uint16_t*>(p + scale_offset);
    const std::size_t groups = std::size_t(rows) * (cols / kQ8Group);
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < groups;
         i += stride) {
        scales[i] = 0x1c00u;
    }
}

// BF16 values with exponent `exponent` and a hashed sign and mantissa.
__global__ void fill_bf16(std::uint16_t* p, std::size_t count, std::uint32_t seed,
                          unsigned exponent) {
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        const std::uint32_t bits = mix32(std::uint32_t(i) ^ seed);
        p[i] = static_cast<std::uint16_t>(((bits & 1u) << 15) | ((exponent & 0xffu) << 7) |
                                          ((bits >> 1) & 0x7fu));
    }
}

// Valid MXFP4 blocks of 17 bytes: an E8M0 scale from 119 to 122 and sixteen hashed code bytes.
__global__ void fill_expert_blocks(unsigned char* p, std::size_t blocks, std::uint32_t seed) {
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; b < blocks;
         b += stride) {
        unsigned char* blk   = p + b * kExpertBlock;
        const std::uint32_t h = mix32(std::uint32_t(b) ^ seed);
        blk[0]               = static_cast<unsigned char>(119u + (h & 3u));
        for (int i = 1; i < kExpertBlock; ++i) {
            blk[i] = static_cast<unsigned char>(mix32(h + std::uint32_t(i) * 0x9e3779b9u) & 0xffu);
        }
    }
}

__global__ void read_eviction(const uint4* p, std::size_t vectors, uint4* sink) {
    uint4 value{};
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vectors;
         i += stride) {
        const uint4 v = p[i];
        value.x ^= v.x;
        value.y ^= v.y;
        value.z ^= v.z;
        value.w ^= v.w;
    }
    if (value.x == 0x9e3779b9u && value.y == 0x7f4a7c15u && value.z == 0x85ebca6bu &&
        value.w == 0xc2b2ae35u) {
        sink[blockIdx.x] = value;
    }
}

__global__ void stream_read(const uint4* p, std::size_t vectors, uint4* sink) {
    uint4 value{};
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vectors;
         i += stride) {
        const uint4 v = p[i];
        value.x ^= v.x;
        value.y ^= v.y;
        value.z ^= v.z;
        value.w ^= v.w;
    }
    if (value.x == 0x9e3779b9u && value.y == 0x7f4a7c15u && value.z == 0x85ebca6bu &&
        value.w == 0xc2b2ae35u) {
        sink[blockIdx.x] = value;
    }
}

struct Timing {
    double median_us = 0.0;
    double min_us    = 0.0;
    double p95_us    = 0.0;
    double gbs       = 0.0;
};

template <class Launch>
Timing time_cold(Launch&& launch, const DeviceBuffer& eviction, uint4* sink, int warmup,
                 int reps, double bytes) {
    const std::size_t vectors = eviction.bytes / sizeof(uint4);
    for (int i = 0; i < warmup; ++i) {
        read_eviction<<<1024, 256>>>(static_cast<const uint4*>(eviction.p), vectors, sink);
        launch(nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start = nullptr, stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(reps));
    for (int i = 0; i < reps; ++i) {
        read_eviction<<<1024, 256>>>(static_cast<const uint4*>(eviction.p), vectors, sink);
        CUDA_CHECK(cudaEventRecord(start, nullptr));
        launch(nullptr);
        CUDA_CHECK(cudaEventRecord(stop, nullptr));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        samples.push_back(double(ms) * 1000.0);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::sort(samples.begin(), samples.end());
    Timing out;
    out.median_us = samples[samples.size() / 2];
    out.min_us    = samples.front();
    out.p95_us    = samples[samples.size() * 19 / 20];
    const double seconds = out.median_us * 1e-6;
    out.gbs = seconds > 0.0 ? bytes / seconds / 1e9 : 0.0;
    return out;
}

struct PartSpec {
    std::string label;
    int rows   = 0;
    int cols   = 0;
    bool coded = false;
    bool fp32  = false;
    bool q8    = false;
};

struct ProjectBench {
    std::string name;
    int cols = 0;
    int total_rows = 0;
    int coded_parts = 0;
    int q8_parts    = 0;
    double bytes = 0.0;
    std::vector<DeviceBuffer> weights, outs;
    DeviceBuffer x;
    std::vector<ninfer::models::mistral5::kernels::Projection> parts;
};

ProjectBench build_project(const std::string& name, int cols, const std::vector<PartSpec>& specs,
                           std::uint32_t& seed) {
    ProjectBench b;
    b.name       = name;
    b.cols       = cols;
    b.weights.reserve(specs.size());
    b.outs.reserve(specs.size());
    b.parts.reserve(specs.size());
    for (const PartSpec& s : specs) {
        const std::size_t code_bytes = std::size_t(s.rows) * s.cols;
        const std::size_t wbytes =
            s.q8      ? (code_bytes + 255) / 256 * 256 +
                            std::size_t(s.rows) * (s.cols / kQ8Group) * 2
            : s.coded ? std::size_t(s.rows) * (s.cols / kCodedBlock) * kCodedBytes
                      : code_bytes * sizeof(B);
        b.weights.emplace_back(wbytes);
        DeviceBuffer& w = b.weights.back();
        if (s.q8) {
            const int grid = std::min(4096, std::max(1, int((code_bytes / 4 + 255) / 256)));
            fill_q8<<<grid, 256>>>(static_cast<unsigned char*>(w.p), s.rows, s.cols, seed++);
        } else if (s.coded) {
            const int grid = std::min(4096, std::max(1, int((wbytes / kCodedBytes + 255) / 256)));
            fill_coded_blocks<<<grid, 256>>>(static_cast<unsigned char*>(w.p),
                                             wbytes / kCodedBytes, seed++);
        } else {
            const int grid = std::min(4096, std::max(1, int((code_bytes + 255) / 256)));
            fill_bf16<<<grid, 256>>>(static_cast<std::uint16_t*>(w.p), code_bytes, seed++, 123);
        }
        const std::size_t out_bytes = std::size_t(s.rows) * (s.fp32 ? sizeof(float) : sizeof(B));
        b.outs.emplace_back(out_bytes);
        ninfer::models::mistral5::Matrix matrix;
        matrix.data   = w.p;
        matrix.coded  = s.coded && !s.q8;
        matrix.q8     = s.q8;
        matrix.values = std::int64_t(code_bytes);
        b.parts.push_back({matrix, b.outs.back().p, s.rows, s.fp32});
        b.total_rows += s.rows;
        b.coded_parts += s.coded && !s.q8 ? 1 : 0;
        b.q8_parts += s.q8 ? 1 : 0;
        b.bytes += double(wbytes);
    }
    b.x = DeviceBuffer(std::size_t(cols) * sizeof(B));
    fill_bf16<<<1, 256>>>(static_cast<std::uint16_t*>(b.x.p), cols, seed++, 120);
    CUDA_CHECK(cudaDeviceSynchronize());
    return b;
}

void run_project(ProjectBench& b, int variant) {
    ninfer::models::mistral5::kernels::set_project_variant(variant);
    ninfer::models::mistral5::kernels::project(
        b.parts.data(), int(b.parts.size()), reinterpret_cast<const B*>(b.x.p), b.cols, 1,
        nullptr);
    CUDA_CHECK(cudaGetLastError());
}

std::vector<std::vector<std::uint8_t>> capture_project(ProjectBench& b) {
    std::vector<std::vector<std::uint8_t>> out;
    out.reserve(b.outs.size());
    for (DeviceBuffer& o : b.outs) {
        std::vector<std::uint8_t> v(o.bytes);
        o.copy_to_host(v.data(), o.bytes);
        out.push_back(std::move(v));
    }
    return out;
}

bool same_project(const std::vector<std::vector<std::uint8_t>>& a,
                  const std::vector<std::vector<std::uint8_t>>& b) {
    if (a.size() != b.size()) { return false; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size() || std::memcmp(a[i].data(), b[i].data(), a[i].size()) != 0) {
            return false;
        }
    }
    return true;
}

struct NarrowBench {
    DeviceBuffer up, down, table, ids, x, mid, products;
    ninfer::models::mistral5::Layer layer{};
    double bytes = 0.0;
};

NarrowBench build_narrow(std::uint32_t& seed) {
    NarrowBench b;
    const int pairs            = selected;
    const std::size_t up_bytes = std::size_t(width) * (latent / kExpertTile) * kExpertBlock;
    const std::size_t dn_bytes = std::size_t(latent) * (width / kExpertTile) * kExpertBlock;
    // The 17-byte loads at a row's last block may touch up to three bytes past it, as the banks'
    // zero tail pads (tests, expert slot tails).
    b.up                       = DeviceBuffer(up_bytes * pairs + 64);
    b.down                     = DeviceBuffer(dn_bytes * pairs + 64);
    fill_expert_blocks<<<4096, 256>>>(static_cast<unsigned char*>(b.up.p),
                                      up_bytes * pairs / kExpertBlock, seed++);
    fill_expert_blocks<<<4096, 256>>>(static_cast<unsigned char*>(b.down.p),
                                      dn_bytes * pairs / kExpertBlock, seed++);
    std::vector<const void*> table(4 * std::size_t(experts), nullptr);
    for (int e = 0; e < pairs; ++e) {
        table[std::size_t(e)] = static_cast<const unsigned char*>(b.up.p) + std::size_t(e) * up_bytes;
        table[std::size_t(3 * experts + e)] =
            static_cast<const unsigned char*>(b.down.p) + std::size_t(e) * dn_bytes;
    }
    b.table = DeviceBuffer(table.size() * sizeof(const void*));
    b.table.copy_from_host(table.data(), b.table.bytes);
    std::vector<int> ids(pairs);
    for (int i = 0; i < pairs; ++i) { ids[std::size_t(i)] = i; }
    b.ids = DeviceBuffer(ids.size() * sizeof(int));
    b.ids.copy_from_host(ids.data(), b.ids.bytes);
    b.x = DeviceBuffer(std::size_t(latent) * sizeof(B));
    fill_bf16<<<1, 256>>>(static_cast<std::uint16_t*>(b.x.p), latent, seed++, 120);
    b.mid      = DeviceBuffer(std::size_t(pairs) * width * sizeof(B));
    b.products = DeviceBuffer(std::size_t(pairs) * latent * sizeof(B));
    b.layer.w1 = b.up.p;
    b.layer.w2 = b.down.p;
    b.bytes    = double(pairs) * double(up_bytes + dn_bytes);
    CUDA_CHECK(cudaDeviceSynchronize());
    return b;
}

void run_narrow(NarrowBench& b, int variant) {
    ninfer::models::mistral5::kernels::set_narrow_variant(variant);
    ninfer::models::mistral5::kernels::narrow_experts(
        b.layer, static_cast<const void* const*>(b.table.p),
        static_cast<const int*>(b.ids.p), reinterpret_cast<const B*>(b.x.p),
        reinterpret_cast<B*>(b.mid.p), reinterpret_cast<B*>(b.products.p), 1, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>> capture_narrow(NarrowBench& b) {
    std::vector<std::uint8_t> mid(b.mid.bytes), products(b.products.bytes);
    b.mid.copy_to_host(mid.data(), mid.size());
    b.products.copy_to_host(products.data(), products.size());
    return {std::move(mid), std::move(products)};
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        int count             = 0;
        cudaError_t err       = cudaGetDeviceCount(&count);
        if (err != cudaSuccess || count <= 0) {
            std::fprintf(stderr, "ninfer_mistral5_decode_bench: no CUDA device (%s)\n",
                         cudaGetErrorString(err));
            return 77;
        }
        CUDA_CHECK(cudaSetDevice(options.device));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, options.device));
        std::printf("device=%s sm=%d%d l2=%.1f MiB warmup=%d reps=%d\n", prop.name, prop.major,
                    prop.minor, double(prop.l2CacheSize) / (1024.0 * 1024.0), options.warmup,
                    options.reps);

        // 256 MiB read eviction leaves L2 clean before every sample; sink absorbs the reads.
        const DeviceBuffer eviction(std::size_t(256) << 20);
        DeviceBuffer sink(std::size_t(4096) * sizeof(uint4));
        auto* sink_ptr = static_cast<uint4*>(sink.p);

        const std::vector<std::string> project_names = {"base", "ldg", "rows2", "rows1", "rows1_x"};
        const std::vector<std::string> narrow_names  = {"base", "ldg", "ahead16", "split8",
                                                        "split8down", "split8_ahead16"};
        ninfer::models::mistral5::kernels::set_project_variant(-1);
        ninfer::models::mistral5::kernels::set_narrow_variant(-1);
        const int project_default = ninfer::models::mistral5::kernels::project_variant();
        const int narrow_default  = ninfer::models::mistral5::kernels::narrow_variant();

        std::uint32_t seed = 0x12345678u;
        std::vector<ProjectBench> projects;
        projects.push_back(build_project(
            "head", hidden, {{"head", vocab, hidden, true, false}}, seed));
        projects.push_back(build_project(
            "m_mixer", hidden,
            {{"q", 3072, hidden, true, false},
             {"k", 9216, hidden, true, false},
             {"v", 4608, hidden, true, false},
             {"beta", 72, hidden, true, false},
             {"decay", 24, hidden, true, false},
             {"gate", 1536, hidden, true, false}},
            seed));
        projects.push_back(
            build_project("m_out", 1536, {{"out", hidden, 1536, true, false}}, seed));
        projects.push_back(build_project(
            "attn_mixer", hidden,
            {{"q", 4096, hidden, true, false},
             {"k", 256, hidden, true, false},
             {"v", 256, hidden, true, false},
             {"idx_k", 128, hidden, true, false},
             {"idx_w", 4, hidden, true, false}},
            seed));
        projects.push_back(
            build_project("idx_q", hidden, {{"idx_q", 512, hidden, true, false}}, seed));
        projects.push_back(
            build_project("attn_out", 4096, {{"out", hidden, 4096, true, false}}, seed));
        projects.push_back(
            build_project("shared_up", hidden, {{"up", width, hidden, true, false}}, seed));
        projects.push_back(build_project("shared_down", width,
                                         {{"down", hidden, width, true, false}}, seed));
        projects.push_back(build_project("shared_down_bf16", width,
                                         {{"down", hidden, width, false, false}}, seed));
        projects.push_back(
            build_project("mtp_linear", 2 * hidden, {{"linear", hidden, 2 * hidden, true, false}},
                          seed));
        const auto q8 = [](std::string label, int rows) {
            return PartSpec{std::move(label), rows, hidden, false, false, true};
        };
        projects.push_back(build_project("head_q8", hidden, {q8("head", vocab)}, seed));
        projects.push_back(build_project(
            "m_mixer_q8", hidden,
            {q8("q", 3072), q8("k", 9216), q8("v", 4608), q8("beta", 72), q8("decay", 24),
             q8("gate", 1536)},
            seed));
        projects.push_back(build_project(
            "m_out_q8", 1536,
            {PartSpec{"out", hidden, 1536, false, false, true}}, seed));
        projects.push_back(build_project(
            "attn_mixer_q8", hidden,
            {q8("q", 4096), q8("k", 256), q8("v", 256), q8("idx_k", 128), q8("idx_w", 4)}, seed));
        projects.push_back(build_project(
            "idx_q_q8", hidden, {PartSpec{"idx_q", 512, hidden, false, false, true}}, seed));
        projects.push_back(build_project(
            "attn_out_q8", 4096,
            {PartSpec{"out", hidden, 4096, false, false, true}}, seed));
        projects.push_back(build_project(
            "shared_up_q8", hidden, {PartSpec{"up", width, hidden, false, false, true}}, seed));
        projects.push_back(build_project(
            "shared_down_q8", width,
            {PartSpec{"down", hidden, width, false, false, true}}, seed));
        projects.push_back(build_project(
            "mtp_linear_q8", 2 * hidden,
            {PartSpec{"linear", hidden, 2 * hidden, false, false, true}}, seed));
        NarrowBench narrow = build_narrow(seed);

        if (options.only == "all" || options.only == "stream") {
            const std::size_t vectors = projects.front().weights.front().bytes / sizeof(uint4);
            const int blocks = int(std::min<std::size_t>((vectors + 255) / 256, 4096));
            const auto t = time_cold(
                [&](cudaStream_t) {
                    stream_read<<<blocks, 256>>>(static_cast<const uint4*>(
                                                     projects.front().weights.front().p),
                                                 vectors, sink_ptr);
                    CUDA_CHECK(cudaGetLastError());
                },
                eviction, sink_ptr, options.warmup, options.reps,
                double(vectors) * sizeof(uint4));
            std::printf("stream_read  bytes=%.0f median_us=%.2f min_us=%.2f p95_us=%.2f gbs=%.1f\n",
                        double(vectors) * sizeof(uint4), t.median_us, t.min_us, t.p95_us, t.gbs);
        }

        if (options.only == "all" || options.only == "project") {
            for (ProjectBench& b : projects) {
                run_project(b, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                const auto ref = capture_project(b);
                const int variants = int(project_names.size());
                for (int v = 0; v < variants; ++v) {
                    run_project(b, v);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    const bool exact = same_project(ref, capture_project(b));
                    const auto t     = time_cold(
                        [&](cudaStream_t) { run_project(b, v); }, eviction, sink_ptr,
                        options.warmup, options.reps, b.bytes);
                    std::printf(
                        "project %-17s parts=%d rows=%d cols=%d coded=%d q8=%d bytes=%.0f v=%d "
                        "%-5s |- %8.2f us %7.1f GB/s exact=%d\n",
                        b.name.c_str(), int(b.parts.size()), b.total_rows, b.cols,
                        b.coded_parts == int(b.parts.size()) ? 1 : 0,
                        b.q8_parts == int(b.parts.size()) ? 1 : 0, b.bytes, v,
                        project_names[std::size_t(v)].c_str(), t.median_us, t.gbs, exact ? 1 : 0);
                }
            }
        }

        if (options.only == "all" || options.only == "narrow") {
            run_narrow(narrow, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto ref = capture_narrow(narrow);
            for (int v = 0; v < int(narrow_names.size()); ++v) {
                run_narrow(narrow, v);
                CUDA_CHECK(cudaDeviceSynchronize());
                const auto got   = capture_narrow(narrow);
                const bool exact = got.first == ref.first && got.second == ref.second;
                const auto t     = time_cold(
                    [&](cudaStream_t) { run_narrow(narrow, v); }, eviction, sink_ptr,
                    options.warmup, options.reps, narrow.bytes);
                std::printf(
                    "narrow  pairs=%d bytes=%.0f v=%d %-15s |- %8.2f us %7.1f GB/s exact=%d\n",
                    selected, narrow.bytes, v, narrow_names[std::size_t(v)].c_str(), t.median_us,
                    t.gbs, exact ? 1 : 0);
            }
        }
        std::printf("defaults (env or built-in): project_variant=%d (%s) narrow_variant=%d (%s)\n", project_default,
                    project_names[std::size_t(project_default)].c_str(), narrow_default,
                    narrow_names[std::size_t(narrow_default)].c_str());
        ninfer::models::mistral5::kernels::set_project_variant(-1);
        ninfer::models::mistral5::kernels::set_narrow_variant(-1);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ninfer_mistral5_decode_bench: %s\n", e.what());
        return 1;
    }
}
