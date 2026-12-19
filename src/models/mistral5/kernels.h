#pragma once

#include "models/mistral5/kv_rows.h"
#include "models/mistral5/weights.h"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::mistral5::kernels {

using B                           = __nv_bfloat16;
inline constexpr int history      = 3 * (3072 + 9216 + 4608);
inline constexpr int state_values = heads * key * value;
inline constexpr int cache_width  = 256 + 256 + 128;
// The bytes a position takes in a layer's cache (kv_rows.h). A target layer rounds its keys, values
// and index keys to E4M3 over one power of two a 128; its exact rows store them so: the codes of
// the keys (bytes 0-255), the values (256-511) and the index keys (512-639), then each 128's power
// of two as the exponent byte of an FP32 (640-644; 0 when the 128 are zero), padded to 16 bytes.
// The MTP layer, whose keys and values are not rounded, keeps cache_width BF16 values.
inline constexpr int fp8_row = row_layout(KvForm::Exact).bytes, bf16_row = cache_width * 2;
// Calls of this many pairs or more group them by expert, of this many tokens or more run the
// recurrent mixer in spans.
inline constexpr int grouped_pairs = 160, span_tokens = 96;

void vision_norm(B* x, const B* update, Weight norm, B* out, int n, cudaStream_t stream);
void vision_rope(B* q, B* k, int n, int grid_width, cudaStream_t stream);
void vision_activation(B* gate, const B* up, int count, cudaStream_t stream);
void vision_merge(const B* x, B* out, int n, int grid_width, cudaStream_t stream);
void vision_attention_simt(const B* q, const B* k, const B* v, B* out, int n, cudaStream_t stream);
void overlay(float* streams, const B* vectors, int n, cudaStream_t stream);
void save_embeddings(const float* streams, B* out, int n, cudaStream_t stream);
void embed(const int* tokens, Weight embedding, float* streams, int n, cudaStream_t stream);
void read(const float* streams, Weight logit, Weight norm, B* x, int n, cudaStream_t stream);
void write(float* streams, const Connection& connection, const B* update, const B* extra, int n,
           cudaStream_t stream);
// The BF16 product of a wide call where cuBLAS multiplies no BF16 matrices (below sm_80): tiles of
// the weights and the inputs, widened in `space` (product_space values), in FP32 SGEMMs. Token t's
// rows start at value t * stride of `y`.
inline constexpr int product_weights = 4 << 20, product_input = 8 << 20, product_output = 4 << 20,
                     product_space = product_weights + product_input + product_output;
void linear_fp32(Weight weights, const B* x, void* y, int stride, int rows, int cols, int n,
                 bool fp32, float* space, cublasHandle_t blas, cudaStream_t stream);
// Whether wide calls on the current device take linear_fp16(): Volta and Turing, whose tensor cores
// multiply FP16 and not BF16.
bool fp16_products();
// linear_fp32() on FP16 tensor cores (ops/linear/sm70/sm70_gemm.h): the inputs and a slab of
// weight rows converted to FP16 in `space` (product_space floats), multiplied by cuBLAS with FP32
// sums. Values below FP16's normal range keep its absolute precision (2^-25); inputs beyond its
// range add back in FP32 what saturation took. Columns are even.
void linear_fp16(Weight weights, const B* x, void* y, int stride, int rows, int cols, int n,
                 bool fp32, void* space, cudaStream_t stream);
void activate(B* x, int count, cudaStream_t stream);
void route(const float* logits, Weight bias, int* ids, float* weights, int n, cudaStream_t stream);
// The routed experts of n tokens: up and down products, a row a pair, and their weighted sum.
// `workspace` (expert_workspace_bytes) serves the calls that group the pairs (experts.cu).
void moe(const Layer& layer, const void* const* table, const int* ids, const float* weights,
         const B* input, B* intermediate, B* products, B* result, void* workspace, int n,
         cudaStream_t stream, int tile_pairs = 0);
std::size_t expert_workspace_bytes(int n);
// The products of a call of fewer than grouped_pairs pairs, but for those whose ID is -1.
void narrow_experts(const Layer& layer, const void* const* table, const int* ids, const B* input,
                    B* intermediate, B* products, int n, cudaStream_t stream);
// The CPU's product rows of the pairs that neither `cached` nor `missing` names, where *cpu says
// that there are any (ExpertDelivery::Call).
void take_rows(const void* rows, B* products, const int* cached, const int* missing, const int* cpu,
               int n, cudaStream_t stream);
// The weighted and normalized latent sum of each token's products.
void combine(const Layer& layer, const B* products, const float* weights, B* result, int n,
             cudaStream_t stream);
void grouped_experts(const Layer& layer, const void* const* table, const int* ids, const B* input,
                     B* intermediate, B* products, void* workspace, int n, cudaStream_t stream,
                     int tile_pairs = 0);

struct Delta {
    B *q, *k, *v, *beta, *decay, *gate, *out;
};

// Where a verification call of n tokens keeps the recurrent state after each token but its last:
// token t's at p + t * stride, laid out as the state and then the convolutions' rows.
struct Trail {
    std::byte* p       = nullptr;
    std::size_t stride = 0;
};

// `workspace` (span_workspace_bytes) serves the calls that run in spans (recurrence.cu).
void delta(const Layer& layer, Delta d, B* conv, float* state, void* workspace, int n, Trail trail,
           cudaStream_t stream);
std::size_t span_workspace_bytes(int n);
void delta_spans(const Layer& layer, Delta d, B* conv, float* state, void* workspace, int n,
                 cudaStream_t stream);

void norm(const B* x, Weight weight, Weight bias, B* out, int dim, int n, cudaStream_t stream);

struct Attention {
    B *q, *k, *v, *idx_q, *idx_k, *idx_weight, *out;
    unsigned* scores;
    int* top;
    KvForm form   = KvForm::Exact; // the cache's rows
    bool round_kv = true; // the layer rounds its keys and values to E4M3 (all but the MTP layer)
    // Streamed KV (--kv-resident). The layer's index keys of every position stay in a compact
    // device array (`index_codes`: 128 E4M3 codes a position, and `index_scales`: one exponent
    // byte, for every layer: store rounds index keys to E4M3 even in the BF16-form MTP layer, so
    // its index rows fit the coded form without loss), while the rows live in pinned host memory
    // (`cache`). The resident ring holds the latest `stream_ring_slots` rows of the
    // layer, `stream_ring_tag` the position each slot holds (-1 empty), and a narrow call gathers
    // its selected non-resident rows into `stream_gather` ([tokens][index_top]).
    unsigned char* index_codes  = nullptr;
    unsigned char* index_scales = nullptr;
    unsigned char* stream_ring  = nullptr;
    int* stream_ring_tag        = nullptr;
    unsigned char* stream_gather = nullptr;
    unsigned char* stream_stage  = nullptr; // a wide call's whole history on the device
    int stream_ring_slots        = 0;
    bool stream_staged           = false;
    // Ring and gather rows hold only the key/value prefix (row_layout(F).index bytes); false
    // keeps whole rows (NINFER_MISTRAL5_KV_COMPACT=0 for a one-build A/B).
    bool stream_compact          = true;
    // The top-k selection's initial bound sample is strided over the score row (the old path,
    // NINFER_MISTRAL5_INDEX_SAMPLE=strided for one-build A/B) instead of aligned 32-key windows.
    bool strided_sample          = false;
    // The 80-token prompt index kernel walks its key tiles in decreasing order on alternate
    // score passes so the previous pass's tail stays in L2 (NINFER_MISTRAL5_INDEX_REVERSE=0 for
    // one-build A/B).
    bool reverse_tiles           = false;
    // The top-k selection kernel uses the production 256-thread block
    // (NINFER_MISTRAL5_INDEX_SELECT_WARPS=8 for one-build A/B) instead of the 512-thread block.
    bool select_256              = false;
    // The 80-token prompt kernel and the default eight-warp small decode kernel leave 16-key
    // `most` maxima for selection (NINFER_MISTRAL5_INDEX_MOST=32 for one-build A/B); false leaves
    // the 32-key maxima.
    bool most16                  = true;
    // Standard deviations above the expected sample rank used for selection's initial bound; 2
    // (NINFER_MISTRAL5_INDEX_MARGIN=old|3.5 restores the previous 3.5 for one-build A/B).
    float sample_margin          = 2.0f;
};

// The MTP cache for token t uses its embedding and the hidden row of t-1.
void draft_input(const int* ids, Weight embedding, const B* prior, const B* current, Weight norm_e,
                 Weight norm_h, B* paired, int n, cudaStream_t stream);
void draft_cache(Attention a, void* cache, const int* position, int n, cudaStream_t stream);
void residual_norm(const B* residual, const B* a, const B* b, Weight norm, B* sum, B* out, int n,
                   cudaStream_t stream);

// The graph reads a dynamic base. An eager call knows how many positions it can reach.
// `a.scores` holds `rows` token rows of index_stride(limit) at a time, and `parts` the partial
// results of a call of a few tokens (attention_parts).
void attend(Attention a, void* cache, const int* position, int limit, int rows, float* parts, int n,
            cudaStream_t stream);
// Rebuilds a streamed layer's resident ring and index array from its host rows [0, positions),
// as loading a context image needs.
void stream_rebuild(Attention a, const void* host, int positions, int ring_slots,
                    cudaStream_t stream);

// The score row of a context -- its keys' scores and the largest of every 16 (the 80-token prompt
// kernel and the default eight-warp small decode kernel; the other scoring kernels write the first
// half of these slots as every 32) -- and the rows a workspace for calls of n tokens holds
// (attention.cu).
inline constexpr int index_keys(int context) { return (context + 63) / 64 * 64; }
inline constexpr int index_stride(int context) { return index_keys(context) / 16 * 17; }

// Rows of index scores one pass computes for `context` positions and `n` tokens: as many as fit the
// score buffer target (32 is the minimum; at 1M positions 48 rows fit the 264 MiB target, and the
// minimum keeps the exact product within it if a context ever grows past 1M).
int index_rows(int context, int n);
// The pre-1M change's fixed minimum of 128 rows: the bisect control for NINFER_MISTRAL5_INDEX_ROWS=legacy.
int index_rows_legacy(int context, int n);
// Device bytes `scores` needs for calls of at most `n` tokens at `context` positions: at least the
// target when n is large enough, capped by n rows of the widest stride.
std::size_t index_scores_bytes(int context, int n);
void select_positions(Attention a, const void* cache, const int* position, int limit, int rows, int n,
                      cudaStream_t stream);
// The attention on tensor cores; false on a card without those instructions. A call of a few tokens
// divides each token's positions, `parts` holding attention_parts values a token.
inline constexpr int attention_pieces = 16, attention_parts = attention_pieces * 16 * (256 + 2);
bool attend_tiles(Attention a, const void* cache, const int* position, float* parts, int n,
                  cudaStream_t stream);
// The cards without attend_tiles divide the positions of calls of up to piece_tokens tokens into
// attention_pieces; merge_pieces makes the pieces' softmaxes one.
inline constexpr int piece_tokens = 4;
void merge_pieces(Attention a, const float* parts, int n, int pieces, cudaStream_t stream);

// BF16 matrices [rows][cols] over the same BF16 input rows [n][cols], for a call of a few tokens
// (projection.cu); out[n][rows], BF16 or FP32.
struct Projection {
    Matrix weights{};
    void* out = nullptr;
    int rows  = 0;
    bool fp32 = false;
};

inline constexpr int projection_parts = 6, projection_tokens = 8;
void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream);

// Decode kernel variants (projection.cu, experts.cu) for bit-exactness tests and A/B measurement.
// project: 0 base (four rows a warp), 1 read-only loads (__ldg), 2 two rows a warp with __ldg,
// 3 one row a warp with __ldg, 4 one row a warp with __ldg and the input vector loaded in add()
// instead of double-buffered (56/58 registers for n=1/3-4 vs 125/185, 32 warps/SM vs 16/8).
// narrow_experts: 0 base, 1 __ldg loads, 2 16-block read-ahead
// where the K blocks divide by 16, 3 eight threads a row (same sum tree through shuffles),
// 4 eight threads a row for the down product only, 5 as 3 with 16-block read-ahead where K
// divides. A negative variant selects the default: the environment value NINFER_MISTRAL5_PROJECT
// or NINFER_MISTRAL5_NARROW when one is set, else the tuned defaults (project 4, narrow 4).
inline constexpr int project_variants = 5, narrow_variants = 6;
void set_project_variant(int variant);
int project_variant();
void set_narrow_variant(int variant);
int narrow_variant();
// Narrow pair grouping (NINFER_MISTRAL5_NARROW_GROUP=1, default off; applies to default variant 4):
// 0 off, 1 on, -1 restore env/default. Each expert's pairs reuse its weights two at a time.
void set_narrow_group(int enabled);
int narrow_group();
// INT8 wide-decode values a thread: 32 (default), 16, or 8 (legacy); -1 restores env/default.
void set_q8_decode_values(int values);

// The bytes of `rows` rows of a matrix, and the BF16 words of rows [first, first + rows) of a coded
// or INT8 one, for the products of a wide call.
inline constexpr std::int64_t matrix_bytes(const Matrix& m, std::int64_t rows, int cols) {
    if (m.q8) {
        const std::int64_t codes = rows * std::int64_t(cols);
        return (codes + 255) / 256 * 256 + rows * (cols / 128) * 2;
    }
    return m.coded ? rows * (cols / 256) * 400 : rows * cols * std::int64_t(sizeof(B));
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream);

} // namespace ninfer::models::mistral5::kernels
