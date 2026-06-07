#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "mlx/backend/cpu/encoder.h"
#include "mlx/utils.h"
#include "tiny_llm_ext.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace tiny_llm_ext {

mx::array paged_attention(const mx::array &q, const mx::array &key_pages, const mx::array &value_pages,
                          const mx::array &block_table, const mx::array &context_lens, const float scale,
                          const bool is_causal, const int num_kv_heads, const int num_heads, mx::StreamOrDevice s) {
    if (q.dtype() != mx::float32 || key_pages.dtype() != mx::float32 || value_pages.dtype() != mx::float32) {
        throw std::runtime_error("paged_attention: q, key_pages, and value_pages must be float32");
    }
    if (block_table.dtype() != mx::int32 || context_lens.dtype() != mx::int32) {
        throw std::runtime_error("paged_attention: block_table and context_lens must be int32");
    }
    if (q.shape().size() != 3) {
        throw std::runtime_error("paged_attention: q must be 3D [B * H_q, L, D]");
    }
    if (key_pages.shape().size() != 4 || value_pages.shape().size() != 4) {
        throw std::runtime_error("paged_attention: page tensors must be 4D [P, H_kv, page_size, D]");
    }
    if (block_table.shape().size() != 2 || context_lens.shape().size() != 1) {
        throw std::runtime_error("paged_attention: block_table must be 2D and context_lens must be 1D");
    }
    if (num_heads % num_kv_heads != 0) {
        throw std::runtime_error("paged_attention: num_heads must be divisible by num_kv_heads");
    }
    if (q.shape()[0] % num_heads != 0) {
        throw std::runtime_error("paged_attention: q.shape[0] must be divisible by num_heads");
    }
    if (key_pages.shape() != value_pages.shape()) {
        throw std::runtime_error("paged_attention: key_pages and value_pages must have the same shape");
    }
    if (key_pages.shape()[1] != num_kv_heads) {
        throw std::runtime_error("paged_attention: page tensor head count must equal num_kv_heads");
    }
    if (q.shape()[2] != key_pages.shape()[3]) {
        throw std::runtime_error("paged_attention: q and page tensors must have the same head dimension");
    }
    if (block_table.shape()[0] != context_lens.shape()[0]) {
        throw std::runtime_error("paged_attention: block_table and context_lens batch sizes must match");
    }
    if (q.shape()[0] / num_heads != block_table.shape()[0]) {
        throw std::runtime_error("paged_attention: q batch size must match block_table batch size");
    }

    return mx::array(q.shape(), mx::float32,
                     std::make_shared<PagedAttention>(to_stream(s), scale, is_causal, num_kv_heads, num_heads),
                     {q, key_pages, value_pages, block_table, context_lens});
}

void PagedAttention::eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) {
    // Inputs follow the Python wrapper:
    // q: [B * H_q, L, D], pages: [P, H_kv, page_size, D],
    // block_table: [B, max_pages], context_lens: [B].
    auto &q = inputs[0];
    auto &key_pages = inputs[1];
    auto &value_pages = inputs[2];
    auto &block_table = inputs[3];
    auto &context_lens = inputs[4];
    auto &out = outputs[0];

    if (out.dtype() != mx::float32) {
        throw std::runtime_error("paged_attention: output dtype must be float32");
    }
    if (!q.flags().row_contiguous || !key_pages.flags().row_contiguous || !value_pages.flags().row_contiguous ||
        !block_table.flags().row_contiguous || !context_lens.flags().row_contiguous) {
        throw std::runtime_error("paged_attention: all inputs must be contiguous");
    }

    // MLX primitives are lazy. eval_cpu owns materializing the output buffer
    // before scheduling the actual CPU work below.
    out.set_data(mx::allocator::malloc(out.nbytes()));

    // Register array dependencies with MLX's CPU command encoder. The dispatch
    // lambda may run later, so the encoder must know which arrays it reads/writes.
    auto &encoder = mx::cpu::get_command_encoder(stream());
    encoder.set_input_array(q);
    encoder.set_input_array(key_pages);
    encoder.set_input_array(value_pages);
    encoder.set_input_array(block_table);
    encoder.set_input_array(context_lens);
    encoder.set_output_array(out);

    encoder.dispatch([out_ptr = out.data<float>(), q = mx::array::unsafe_weak_copy(q),
                      key_pages = mx::array::unsafe_weak_copy(key_pages),
                      value_pages = mx::array::unsafe_weak_copy(value_pages),
                      block_table = mx::array::unsafe_weak_copy(block_table),
                      context_lens = mx::array::unsafe_weak_copy(context_lens), scale = scale_,
                      is_causal = is_causal_, num_kv_heads = num_kv_heads_, num_heads = num_heads_]() {
        const int64_t num_query_heads_flat = q.shape()[0];
        const int64_t query_len = q.shape()[1];
        const int64_t head_dim = q.shape()[2];
        const int64_t page_size = key_pages.shape()[2];
        const int64_t max_pages = block_table.shape()[1];
        const int64_t q_kv_ratio = num_heads / num_kv_heads;

        const float *q_ptr = q.data<float>();
        const float *key_ptr = key_pages.data<float>();
        const float *value_ptr = value_pages.data<float>();
        const int32_t *block_ptr = block_table.data<int32_t>();
        const int32_t *lens_ptr = context_lens.data<int32_t>();

        const int64_t query_tile_size = 32;
        const int64_t kv_tile_size = 32;
        const int64_t num_query_tiles = (query_len + query_tile_size - 1) / query_tile_size;
        const int64_t context_capacity = max_pages * page_size;
        // Formula aliases used by FlashAttention-style descriptions:
        // query_len = L, head_dim = D
        // query_tile_size = Br, kv_tile_size = Bc
        // num_query_tiles = Tr, num_kv_tiles = Tc

        for (int64_t query_head_idx = 0; query_head_idx < num_query_heads_flat; query_head_idx++) {
            // q is flattened by batch and query-head. Map the flattened row
            // back to request batch, Q head, and the shared KV head for GQA.
            const int64_t batch = query_head_idx / num_heads;
            const int64_t q_head = query_head_idx % num_heads;
            const int64_t kv_head = q_head / q_kv_ratio;
            const int64_t context_len = lens_ptr[batch];
            if (context_len <= 0) {
                std::fill(out_ptr + query_head_idx * query_len * head_dim,
                          out_ptr + (query_head_idx + 1) * query_len * head_dim, 0.0f);
                continue;
            }

            const int64_t context_limit = std::min<int64_t>(context_len, context_capacity);
            const int64_t num_kv_tiles = (context_limit + kv_tile_size - 1) / kv_tile_size;
            const int64_t causal_offset = context_len - query_len;

            for (int64_t query_tile_idx = 0; query_tile_idx < num_query_tiles; query_tile_idx++) {
                // Process queries in row tiles and scan KV pages in column
                // tiles. This mirrors the FlashAttention-style online softmax,
                // but runs on CPU and gathers K/V through the block table.
                const int64_t query_start = query_tile_idx * query_tile_size;
                const int64_t query_count = std::min<int64_t>(query_len - query_start, query_tile_size);
                auto query_value = [&](int64_t query_pos, int64_t dim) -> float {
                    return q_ptr[query_head_idx * query_len * head_dim + query_pos * head_dim + dim];
                };

                std::vector<float> output_accum(query_tile_size * head_dim, 0.0f);
                std::vector<float> softmax_denominator(query_tile_size, 0.0f);
                std::vector<float> softmax_max(query_tile_size, -std::numeric_limits<float>::infinity());
                // Formula aliases:
                // softmax_max = m_i, softmax_denominator = l_i,
                // output_accum = o_i.

                for (int64_t kv_tile_idx = 0; kv_tile_idx < num_kv_tiles; kv_tile_idx++) {
                    const int64_t kv_start = kv_tile_idx * kv_tile_size;
                    const int64_t query_tile_max = query_start + query_count - 1;
                    // If this whole key tile is to the right of every query in
                    // the tile, causal attention would mask all of it.
                    if (is_causal && kv_start > query_tile_max + causal_offset) {
                        continue;
                    }

                    const int64_t kv_count = std::min<int64_t>(context_limit - kv_start, kv_tile_size);
                    std::vector<float> scores(query_tile_size * kv_tile_size,
                                              -std::numeric_limits<float>::infinity());
                    std::vector<char> valid(query_tile_size * kv_tile_size, 0);
                    std::vector<int64_t> page_ids(kv_tile_size, -1);
                    std::vector<int64_t> page_slots(kv_tile_size, 0);

                    for (int64_t kv_tile_col = 0; kv_tile_col < kv_count; kv_tile_col++) {
                        const int64_t key_pos = kv_start + kv_tile_col;
                        // Logical token position -> logical page index ->
                        // physical page id -> slot inside that physical page.
                        const int64_t page_idx = key_pos / page_size;
                        if (page_idx >= max_pages) {
                            continue;
                        }
                        const int64_t page_id = block_ptr[batch * max_pages + page_idx];
                        if (page_id < 0) {
                            continue;
                        }
                        const int64_t slot = key_pos - page_idx * page_size;
                        page_ids[kv_tile_col] = page_id;
                        page_slots[kv_tile_col] = slot;
                        for (int64_t query_tile_row = 0; query_tile_row < query_count; query_tile_row++) {
                            const int64_t query_pos = query_start + query_tile_row;
                            if (is_causal && key_pos > query_pos + causal_offset) {
                                continue;
                            }
                            float score = 0.0f;
                            for (int64_t dim = 0; dim < head_dim; dim++) {
                                const int64_t key_idx =
                                    ((page_id * num_kv_heads + kv_head) * page_size + slot) * head_dim + dim;
                                score += query_value(query_pos, dim) * key_ptr[key_idx];
                            }
                            scores[query_tile_row * kv_tile_size + kv_tile_col] = score * scale;
                            valid[query_tile_row * kv_tile_size + kv_tile_col] = 1;
                        }
                    }

                    for (int64_t query_tile_row = 0; query_tile_row < query_count; query_tile_row++) {
                        // Online softmax state for each query row:
                        // softmax_max is the running max, softmax_denominator
                        // the running denominator, and output_accum the
                        // unnormalized weighted value sum.
                        float rowmax = -std::numeric_limits<float>::infinity();
                        for (int64_t kv_tile_col = 0; kv_tile_col < kv_count; kv_tile_col++) {
                            if (valid[query_tile_row * kv_tile_size + kv_tile_col]) {
                                rowmax = std::max(rowmax, scores[query_tile_row * kv_tile_size + kv_tile_col]);
                            }
                        }
                        if (rowmax == -std::numeric_limits<float>::infinity()) {
                            continue;
                        }

                        const float new_max = std::max(softmax_max[query_tile_row], rowmax);
                        const float old_scale = std::exp(softmax_max[query_tile_row] - new_max);
                        float rowsum = 0.0f;
                        for (int64_t kv_tile_col = 0; kv_tile_col < kv_count; kv_tile_col++) {
                            if (valid[query_tile_row * kv_tile_size + kv_tile_col]) {
                                rowsum += std::exp(scores[query_tile_row * kv_tile_size + kv_tile_col] - new_max);
                            }
                        }

                        for (int64_t dim = 0; dim < head_dim; dim++) {
                            float weighted_value_sum = 0.0f;
                            // For one query row, this is the row-vector times
                            // value-matrix part of attention:
                            //
                            // weights: [w0, w1, ..., w_kv_count]
                            // values:
                            //   token0: [v00, v01, ..., v0D]
                            //   token1: [v10, v11, ..., v1D]
                            //
                            // For this output dim:
                            //   output[dim] += sum_j weights[j] * values[j, dim]
                            //
                            // kv_tile_col selects token j; dim selects the
                            // component inside that token's value vector.
                            for (int64_t kv_tile_col = 0; kv_tile_col < kv_count; kv_tile_col++) {
                                if (!valid[query_tile_row * kv_tile_size + kv_tile_col]) {
                                    continue;
                                }
                                const int64_t page_id = page_ids[kv_tile_col];
                                const int64_t slot = page_slots[kv_tile_col];
                                const int64_t value_idx =
                                    ((page_id * num_kv_heads + kv_head) * page_size + slot) * head_dim + dim;
                                weighted_value_sum +=
                                    std::exp(scores[query_tile_row * kv_tile_size + kv_tile_col] - new_max) *
                                    value_ptr[value_idx];
                            }
                            output_accum[query_tile_row * head_dim + dim] =
                                old_scale * output_accum[query_tile_row * head_dim + dim] + weighted_value_sum;
                        }

                        softmax_denominator[query_tile_row] =
                            old_scale * softmax_denominator[query_tile_row] + rowsum;
                        softmax_max[query_tile_row] = new_max;
                    }
                }

                for (int64_t query_tile_row = 0; query_tile_row < query_count; query_tile_row++) {
                    for (int64_t dim = 0; dim < head_dim; dim++) {
                        const int64_t out_idx =
                            query_head_idx * query_len * head_dim + (query_start + query_tile_row) * head_dim + dim;
                        out_ptr[out_idx] = softmax_denominator[query_tile_row] > 0.0f
                                               ? output_accum[query_tile_row * head_dim + dim] /
                                                     softmax_denominator[query_tile_row]
                                               : 0.0f;
                    }
                }
            }
        }
    });
}

#ifdef _METAL_
void PagedAttention::eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) {
    const auto &q = inputs[0];
    const auto &key_pages = inputs[1];
    const auto &value_pages = inputs[2];
    const auto &block_table = inputs[3];
    const auto &context_lens = inputs[4];
    auto &out = outputs[0];

    if (out.dtype() != mx::float32) {
        throw std::runtime_error("paged_attention: output dtype must be float32");
    }
    if (!q.flags().row_contiguous || !key_pages.flags().row_contiguous || !value_pages.flags().row_contiguous ||
        !block_table.flags().row_contiguous || !context_lens.flags().row_contiguous) {
        throw std::runtime_error("paged_attention: all inputs must be contiguous");
    }

    out.set_data(mx::allocator::malloc(out.nbytes()));

    auto &s = stream();
    auto &d = mx::metal::device(s.device);
    auto library = d.get_library("tiny_llm_ext");
    auto kernel = d.get_kernel("paged_attention_f32", library);

    auto &compute_encoder = d.get_command_encoder(s.index);
    compute_encoder.set_compute_pipeline_state(kernel);
    compute_encoder.set_input_array(q, 0);
    compute_encoder.set_input_array(key_pages, 1);
    compute_encoder.set_input_array(value_pages, 2);
    compute_encoder.set_input_array(block_table, 3);
    compute_encoder.set_input_array(context_lens, 4);
    compute_encoder.set_output_array(out, 5);

    const int N = q.shape()[0];
    const int L = q.shape()[1];
    const int D = q.shape()[2];
    const int page_size = key_pages.shape()[2];
    const int max_pages = block_table.shape()[1];
    compute_encoder.set_bytes(N, 6);
    compute_encoder.set_bytes(L, 7);
    compute_encoder.set_bytes(D, 8);
    compute_encoder.set_bytes(page_size, 9);
    compute_encoder.set_bytes(max_pages, 10);
    compute_encoder.set_bytes(static_cast<int>(is_causal_), 11);
    compute_encoder.set_bytes(num_kv_heads_, 12);
    compute_encoder.set_bytes(num_heads_, 13);
    compute_encoder.set_bytes(scale_, 14);

    size_t tgp_size = kernel->maxTotalThreadsPerThreadgroup();
    size_t simd_width = kernel->threadExecutionWidth();

    const int Br = 32;
    const int Bc = 32;
    if (simd_width * Br > tgp_size) {
        throw std::runtime_error("paged_attention: simd_width * Br must fit in the threadgroup");
    }
    if (Bc > simd_width) {
        throw std::runtime_error("paged_attention: Bc must be less than or equal to simd_width");
    }
    if (D > 128) {
        throw std::runtime_error("paged_attention: head dimension must be less than or equal to 128");
    }

    const int Tr = (L + Br - 1) / Br;
    const int Tc = (max_pages * page_size + Bc - 1) / Bc;

    compute_encoder.set_bytes(Br, 15);
    compute_encoder.set_bytes(Bc, 16);
    compute_encoder.set_bytes(Tr, 17);
    compute_encoder.set_bytes(Tc, 18);

    compute_encoder.dispatch_threadgroups(MTL::Size(N, Tr, 1), MTL::Size(Br, simd_width, 1));
}
#else
void PagedAttention::eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) {
    throw std::runtime_error("PagedAttention has no GPU implementation.");
}
#endif

}  // namespace tiny_llm_ext
