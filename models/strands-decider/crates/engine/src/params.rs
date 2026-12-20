//! `#[repr(C)]` parameter structs shared identically across Rust, Metal (`gemma4_decider.metal`),
//! and CUDA (`gemma4_decider.cu`) (`clade:RFC-135`).

/// Parameters for Gemma 4 RMSNorm (`with_weight = 1` or parameter-free `0` for `v_norm`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// `1` if multiplying by weight `w`, `0` for parameter-free `v_norm`.
    pub has_weight: u32,
    /// Epsilon (`1e-6`).
    pub eps: f32,
}

/// Parameters for fused `hidden = (hidden + delta) * scalar` followed by
/// `out = clamp(RMSNorm(hidden, w, eps), out_lo, out_hi)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ResidualAddRmsNormParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// Epsilon (`1e-6`).
    pub eps: f32,
    /// Optional scalar applied to `hidden + delta` before writing back (`1.0` normally).
    pub scalar: f32,
    /// Optional post-norm clamp lower bound (`-1e30` when unused).
    pub out_lo: f32,
    /// Optional post-norm clamp upper bound (`1e30` when unused).
    pub out_hi: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for the fused post-attention sequence
/// `rmsnorm(delta, post_weight)`, `hidden += delta`, and `rmsnorm(hidden, pre_weight)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormResidualAddRmsNormParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Scalar applied to the residual sum.
    pub scalar: f32,
    /// Padding for 16-byte alignment.
    pub _pad0: u32,
    /// Padding for 16-byte alignment.
    pub _pad1: u32,
}

/// Parameters for fused `rmsnorm(delta, w)` followed by an in-place residual add.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormResidualAddScaledParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Scalar applied to the residual sum.
    pub scalar: f32,
}

/// Parameters for fused residual update followed by the next layer's RMSNorm.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormResidualAddScaledNextNormParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Scalar applied to the residual sum.
    pub scalar: f32,
}

/// Parameters for scaled BF16 embedding gather (`out[s, d] = table[ids[s], d] * scale`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmbedGatherParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Row width `D` (`hidden_size` or `num_layers * ple_dim`).
    pub d: u32,
    /// Vocabulary size `V`.
    pub vocab: u32,
    /// Scaling factor (`sqrt(hidden_size)` or `sqrt(ple_dim)`).
    pub scale: f32,
}

/// Parameters for fused PLE projection scale + RMSNorm + token PLE combine + layer-major transpose:
/// `out[l, s, p] = (RMSNorm(ctx[s, l*P + p] * ctx_scale, norm_w) + tok[s, l*P + p]) * inv_sqrt2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleCombineParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Number of layers `L`.
    pub num_layers: u32,
    /// Per-layer embedding width `P` (`256`).
    pub ple_dim: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Pre-norm scale applied to `ctx_ple` (`D^-0.5`).
    pub ctx_scale: f32,
    /// Padding for 8-byte / 16-byte struct alignment.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
    /// Padding.
    pub _pad2: u32,
}

/// Parameters for in-place half-rotated RoPE (`rotate_half`) on `[S, H, D]` using `pos_ids[s]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RopeParamsGpu {
    /// Number of token rows `S`.
    pub s: u32,
    /// Number of heads `H`.
    pub heads: u32,
    /// Head dimension `D` (`256` or `512`).
    pub head_dim: u32,
    /// Unused padding for 16-byte alignment.
    pub _pad: u32,
}

/// Parameters for fused per-head Q RMSNorm plus half-rotated RoPE.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QNormRopeParams {
    /// Number of token rows `S`.
    pub s: u32,
    /// Number of query heads `H`.
    pub heads: u32,
    /// Head dimension `D`.
    pub head_dim: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// Parameters for fused QKV split + per-head `q_norm` / `k_norm` / `v_norm` + RoPE on Q & K.
///
/// Reads contiguous `qkv[S, (n_heads + (k_eq_v ? 1 : 2) * kv_heads) * head_dim]` and writes
/// normalized/rotated `q[S, n_heads, head_dim]`, `k[S, kv_heads, head_dim]`, and
/// `v[S, kv_heads, head_dim]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QkvNormRopeSplitParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Query heads `H_q`.
    pub n_heads: u32,
    /// KV heads `H_kv`.
    pub kv_heads: u32,
    /// Head dimension `D` (`256` or `512`).
    pub head_dim: u32,
    /// `1` if `attention_k_eq_v` (`v` shares `k`'s pre-norm projection), `0` otherwise.
    pub k_eq_v: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for single-pass `prefix_bidir` SDPA.
/// - If `split == 0`: every query `[0..q_len)` attends to every key `[0..kv_len)` (used for
///   state-only pass AND sliced single-question KV-shared layers where `q_len = 1`).
/// - If `split > 0`: queries `< split` attend to keys `[0..split)`; queries `>= split` attend to
///   keys `[0..kv_len)` (`StateSplit`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrefixBidirSdpaParams {
    /// Number of query positions `q_len`.
    pub q_len: u32,
    /// Number of key/value positions `kv_len`.
    pub kv_len: u32,
    /// Number of query heads `H_q`.
    pub n_heads: u32,
    /// Number of KV heads `H_kv`.
    pub kv_heads: u32,
    /// Head dimension (`256` or `512`).
    pub head_dim: u32,
    /// `StateSplit` boundary (`0` = full bidirectional over `[0..kv_len)`).
    pub split: u32,
    /// Softmax attention scale (`1.0` for Gemma 4).
    pub scale: f32,
    /// Absolute position of the first query row.
    pub q_position_offset: u32,
    /// `1` to apply an autoregressive causal mask.
    pub causal: u32,
    /// Sliding window size. `0` keeps the full key range.
    pub sliding_window: u32,
}

/// Parameters for zero-copy multi-question shared-prefix bidirectional SDPA:
/// Each query `t in 0..total_q_tokens` belongs to question `r = q_owner[t]` whose question tokens
/// occupy `[q_start[r] .. q_start[r] + q_len[r])` in `(k_q, v_q)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SharedPrefixSdpaParams {
    /// Total query tokens (`sum(q_len)` before KV-shared slice, or `Q` after slice).
    pub total_q_tokens: u32,
    /// Shared state prefix length `S_state`.
    pub state_len: u32,
    /// Number of query heads `H_q`.
    pub n_heads: u32,
    /// Number of KV heads `H_kv`.
    pub kv_heads: u32,
    /// Head dimension (`256` or `512`).
    pub head_dim: u32,
    /// Softmax attention scale (`1.0` for Gemma 4).
    pub scale: f32,
    /// Absolute position of the first key row in `k_state`.
    pub state_start: u32,
    /// Absolute position of the first key row in `k_q`.
    pub q_base: u32,
    /// `1` to apply an autoregressive causal mask.
    pub causal: u32,
    /// Sliding window size. `0` keeps the full key range.
    pub sliding_window: u32,
    /// `1` when each output row represents the last token of its owner question.
    pub query_from_owner: u32,
}

/// Returns the inclusive/exclusive key bounds for a query over a contiguous key span.
///
/// `key_start` and `key_len` are expressed in absolute sequence positions. A zero `window`
/// disables the sliding-window lower bound. The function is shared by the CPU reference tests
/// and the GPU-kernel parameter construction, which keeps the mask contract explicit.
#[must_use]
pub fn causal_key_bounds(
    query_position: usize,
    key_start: usize,
    key_len: usize,
    causal: bool,
    window: usize,
) -> (usize, usize) {
    let key_end = key_start.saturating_add(key_len);
    let causal_end = if causal {
        let end = query_position.saturating_add(1);
        if end < key_end { end } else { key_end }
    } else {
        key_end
    };
    let window_start = if causal && window > 0 {
        let start = query_position.saturating_add(1).saturating_sub(window);
        if start > key_start { start } else { key_start }
    } else {
        key_start
    };
    (
        if window_start < causal_end {
            window_start
        } else {
            causal_end
        },
        causal_end,
    )
}

/// Parameters for elementwise kernels (`geglu_mul`, `residual_add`, `scale_inplace`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ElemParams {
    /// Total element count.
    pub count: u32,
    /// Optional scalar factor (e.g., `layer_scalar`).
    pub scalar: f32,
    /// Padding for 16-byte alignment.
    pub _pad0: u32,
    /// Padding for 16-byte alignment.
    pub _pad1: u32,
}

/// Parameters for fused split GeGLU (`gate_up[m, 0..inter]` & `gate_up[m, inter..2*inter]` ->
/// `out[m, inter]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GegluSplitParams {
    /// Number of token rows `M`.
    pub m: u32,
    /// Intermediate width `I` (half of `gate_up` row width).
    pub inter: u32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for elementwise BF16 clamp (`out[i] = clamp(x[i], lo, hi)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ClampParams {
    /// Total element count.
    pub count: u32,
    /// Lower bound.
    pub lo: f32,
    /// Upper bound.
    pub hi: f32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for row gather (`out[i, d] = src[row_indices[i], d]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GatherRowsParams {
    /// Number of rows to extract (`Q`).
    pub num_rows: u32,
    /// Row width `D`.
    pub width: u32,
    /// Layer stride in elements when gathering `[L, S, P]` -> `[L, Q, P]` (`src_s * width`).
    pub src_layer_stride: u32,
    /// Destination layer stride (`num_rows * width`).
    pub dst_layer_stride: u32,
}

/// Parameters for GPU row scatter (`dst[dst_offset + r, d] = src[r, d]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ScatterRowsParams {
    /// Number of rows to copy (`num_soft_tokens`).
    pub num_rows: u32,
    /// Row width `D` (`text_hidden_size`).
    pub width: u32,
    /// Destination starting row index in `hidden` (`span_start`).
    pub dst_row_offset: u32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for Gemma 4 ViT 2D learned position embedding addition:
/// `hidden[py * patch_w + px, d] += table[0, px, d] + table[1, py, d]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionPosAddParams {
    /// Patch grid width `patch_w`.
    pub patch_w: u32,
    /// Patch grid height `patch_h`.
    pub patch_h: u32,
    /// Vision hidden width `D_v` (`768` or `1152`).
    pub hidden_size: u32,
    /// `position_embedding_size` per axis (`10240`).
    pub pos_table_len: u32,
}

/// Parameters for Gemma 4 ViT 2D axial RoPE on `[N, H, D_h]` (`dims 0..D_h/2` by `px`,
/// `dims D_h/2..D_h` by `py`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionRope2dParams {
    /// Patch grid width `patch_w`.
    pub patch_w: u32,
    /// Patch grid height `patch_h`.
    pub patch_h: u32,
    /// Number of heads `H` (`12` or `16`).
    pub heads: u32,
    /// Per-head dimension `D_h` (`64` or `72`).
    pub head_dim: u32,
}

/// Parameters for tiled full-bidirectional ViT SDPA (`N <= 2520`, `head_dim = 64` or `72`,
/// `scale = 1.0`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionSdpaParams {
    /// Number of valid patches `N = patch_w * patch_h`.
    pub seq_len: u32,
    /// Number of heads `H` (`12` or `16`).
    pub n_heads: u32,
    /// Per-head dimension `D_h` (`64` or `72`).
    pub head_dim: u32,
    /// Attention scale (`1.0`).
    pub scale: f32,
}

/// Parameters for Gemma 4 RMSNorm with optional pre-clamp and post-clamp (`ClippableLinear`
/// fusion in Vision Tower).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormClampedParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Pre-norm input clamp lower bound (`-inf` to disable).
    pub in_lo: f32,
    /// Pre-norm input clamp upper bound (`+inf` to disable).
    pub in_hi: f32,
    /// Post-norm output clamp lower bound (`-inf` to disable).
    pub out_lo: f32,
    /// Post-norm output clamp upper bound (`+inf` to disable).
    pub out_hi: f32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for fused Vision Tower QKV output-clamp + per-head norm + 2D axial RoPE + split.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionQkvSplitParams {
    /// Patch grid width `patch_w`.
    pub patch_w: u32,
    /// Patch grid height `patch_h`.
    pub patch_h: u32,
    /// Query / KV heads `H` (`12` or `16`).
    pub heads: u32,
    /// Per-head dimension `D_h` (`64` or `72`).
    pub head_dim: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// `q_proj` output clamp lower bound.
    pub q_lo: f32,
    /// `q_proj` output clamp upper bound.
    pub q_hi: f32,
    /// `k_proj` output clamp lower bound.
    pub k_lo: f32,
    /// `k_proj` output clamp upper bound.
    pub k_hi: f32,
    /// `v_proj` output clamp lower bound.
    pub v_lo: f32,
    /// `v_proj` output clamp upper bound.
    pub v_hi: f32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for fused Vision Tower split GeGLU with gate/up output clamps + down_proj input
/// clamp (`out = clamp(gelu_tanh(clamp(gate)) * clamp(up), down_in_lo, down_in_hi)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionGegluSplitParams {
    /// Number of patch rows `M`.
    pub m: u32,
    /// Intermediate width `I` (`3072` or `4304`).
    pub inter: u32,
    /// `gate_proj` output clamp lower bound.
    pub gate_lo: f32,
    /// `gate_proj` output clamp upper bound.
    pub gate_hi: f32,
    /// `up_proj` output clamp lower bound.
    pub up_lo: f32,
    /// `up_proj` output clamp upper bound.
    pub up_hi: f32,
    /// `down_proj` input clamp lower bound.
    pub out_lo: f32,
    /// `down_proj` input clamp upper bound.
    pub out_hi: f32,
}

/// Parameters for Gemma 4 ViT `k x k` spatial average pooling + `sqrt(D_v)` scaling (+ optional
/// standardization `(x - std_bias) * std_scale`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionPoolParams {
    /// Patch grid width `patch_w`.
    pub patch_w: u32,
    /// Patch grid height `patch_h`.
    pub patch_h: u32,
    /// Pooling kernel edge `k` (`3`).
    pub kernel: u32,
    /// Vision hidden width `D_v` (`768` or `1152`).
    pub hidden_size: u32,
    /// `sqrt(hidden_size)` multiplier.
    pub root_hidden: f32,
    /// `1` if `std_bias` / `std_scale` standardization is enabled, `0` otherwise.
    pub standardize: u32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

#[cfg(test)]
mod tests {
    use super::causal_key_bounds;

    fn reference_attention(
        query: &[f32],
        keys: &[Vec<f32>],
        values: &[Vec<f32>],
        query_position: usize,
        key_start: usize,
        window: usize,
        causal: bool,
    ) -> Vec<f32> {
        let (begin, end) = causal_key_bounds(query_position, key_start, keys.len(), causal, window);
        let mut scores = Vec::new();
        for key in begin..end {
            let local = key - key_start;
            let score = query
                .iter()
                .enumerate()
                .map(|(idx, value)| value * keys[local][idx])
                .sum::<f32>();
            scores.push((score.exp(), local));
        }
        let normalizer = scores.iter().map(|(weight, _)| weight).sum::<f32>();
        let mut output = vec![0.0; query.len()];
        for (weight, local) in scores {
            for (idx, slot) in output.iter_mut().enumerate() {
                *slot += weight / normalizer * values[local][idx];
            }
        }
        output
    }

    #[test]
    fn test_should_apply_causal_and_sliding_bounds_beyond_window() {
        let keys = (0..8)
            .map(|value| vec![value as f32, 1.0])
            .collect::<Vec<_>>();
        let values = keys.clone();
        let query = vec![1.0, 0.0];
        let full = reference_attention(&query, &keys, &values, 6, 0, 0, true);
        let sliding = reference_attention(&query, &keys, &values, 6, 0, 3, true);
        assert_ne!(full, sliding);
        assert_eq!(causal_key_bounds(6, 0, 8, true, 3), (4, 7));
        assert_eq!(causal_key_bounds(6, 0, 8, true, 0), (0, 7));
    }

    #[test]
    fn test_should_wrap_sliding_cache_without_losing_absolute_positions() {
        let window = 4;
        let total = 11;
        let retained_start = total - window;
        let (begin, end) = causal_key_bounds(total, retained_start, window, true, window);
        assert_eq!((begin, end), (8, 11));

        let next_position = total;
        let (begin, end) = causal_key_bounds(next_position, retained_start, window, true, window);
        assert_eq!((begin, end), (8, 11));
        assert!(begin >= retained_start && end <= total);
    }
}
