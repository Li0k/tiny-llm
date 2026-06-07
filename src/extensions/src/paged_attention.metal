#include <metal_stdlib>

using namespace metal;

[[kernel]] void paged_attention_f32(
    device const float* q [[buffer(0)]],
    device const float* key_pages [[buffer(1)]],
    device const float* value_pages [[buffer(2)]],
    device const int* block_table [[buffer(3)]],
    device const int* context_lens [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant const int& N [[buffer(6)]],
    constant const int& L [[buffer(7)]],
    constant const int& D [[buffer(8)]],
    constant const int& page_size [[buffer(9)]],
    constant const int& max_pages [[buffer(10)]],
    constant const int& is_causal [[buffer(11)]],
    constant const int& num_kv_heads [[buffer(12)]],
    constant const int& num_heads [[buffer(13)]],
    constant const float& scale [[buffer(14)]],
    constant const int& Br [[buffer(15)]],
    constant const int& Bc [[buffer(16)]],
    [[maybe_unused]] constant const int& Tr [[buffer(17)]],
    constant const int& Tc [[buffer(18)]],
    uint2 group_id [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  // One threadgroup handles one flattened query head and one query tile.
  // simd_gid selects the query row; simd_lid selects the KV-token column
  // inside the current KV tile. dim is still looped locally by each lane.
  const int n = group_id.x;
  const int query_tile_idx = group_id.y;
  const int query_tile_row = simd_gid;
  const int kv_tile_col = simd_lid;
  const int query_pos = query_tile_idx * Br + query_tile_row;
  const bool query_in_range = n < N && query_pos < L && query_tile_row < Br;

  const int batch = n / num_heads;
  const int q_head = n % num_heads;
  const int q_kv_ratio = num_heads / num_kv_heads;
  const int kv_head = q_head / q_kv_ratio;
  const int context_len = context_lens[batch];
  const int causal_offset = context_len - L;

  threadgroup float q_local[32][128];
  threadgroup float output_accum[32 * 128];

  if (simd_lid == 0) {
    for (int dim = 0; dim < D; dim++) {
      q_local[query_tile_row][dim] =
          query_in_range ? q[n * L * D + query_pos * D + dim] : 0.0f;
      output_accum[query_tile_row * D + dim] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float softmax_max = -INFINITY;
  float softmax_denominator = 0.0f;

  for (int kv_tile_idx = 0; kv_tile_idx < Tc; kv_tile_idx++) {
    const int key_pos = kv_tile_idx * Bc + kv_tile_col;
    if (kv_tile_idx * Bc >= context_len) {
      continue;
    }
    if (is_causal) {
      const int query_tile_max = min((query_tile_idx + 1) * Br - 1, L - 1);
      if (kv_tile_idx * Bc > query_tile_max + causal_offset) {
        continue;
      }
    }

    const int page_idx = key_pos / page_size;
    const int slot = key_pos - page_idx * page_size;
    int page_id = -1;
    bool key_in_range = key_pos < context_len && kv_tile_col < Bc && page_idx < max_pages;
    if (key_in_range) {
      page_id = block_table[batch * max_pages + page_idx];
      key_in_range = page_id >= 0;
    }

    bool visible = query_in_range && key_in_range;
    if (visible && is_causal) {
      visible = key_pos <= query_pos + causal_offset;
    }

    float score = -INFINITY;
    if (visible) {
      float dot = 0.0f;
      for (int dim = 0; dim < D; dim++) {
        const int key_idx =
            ((page_id * num_kv_heads + kv_head) * page_size + slot) * D + dim;
        dot += q_local[query_tile_row][dim] * key_pages[key_idx];
      }
      score = dot * scale;
    }

    const float rowmax = simd_max(score);
    const float new_max = max(softmax_max, rowmax);
    const float old_scale = exp(softmax_max - new_max);
    softmax_max = new_max;

    const float weight = visible ? exp(score - softmax_max) : 0.0f;
    const float rowsum = simd_sum(weight);
    softmax_denominator = old_scale * softmax_denominator + rowsum;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int dim = 0; dim < D; dim++) {
      float partial = 0.0f;
      if (visible) {
        const int value_idx =
            ((page_id * num_kv_heads + kv_head) * page_size + slot) * D + dim;
        partial = weight * value_pages[value_idx];
      }
      const float weighted_value_sum = simd_sum(partial);
      if (simd_lid == 0 && query_in_range) {
        output_accum[query_tile_row * D + dim] =
            old_scale * output_accum[query_tile_row * D + dim] + weighted_value_sum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (simd_lid == 0) {
    for (int dim = 0; dim < D; dim++) {
      if (query_in_range) {
        out[n * L * D + query_pos * D + dim] =
            softmax_denominator > 0.0f
                ? output_accum[query_tile_row * D + dim] / softmax_denominator
                : 0.0f;
      }
    }
  }
}
