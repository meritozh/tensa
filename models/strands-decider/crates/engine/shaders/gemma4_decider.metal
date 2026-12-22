// Native Metal 3 / Metal 4 NAX compute kernels for Gemma 4 Strands Decider v2
// (E2B / E4B / 12B / 31B, `clade:RFC-135`).
//
// Dense BF16 GEMM/GEMV is delegated directly to `tensa-ops` (`TENSA_OPS_METALLIB`, Metal 4 NAX
// multi-tile + Split-K + vectorized `bf16_gemv`). This shader provides:
// - Metal 4 NAX `matmul2d` FlashAttention-2 bidirectional SDPA for Gemma 4 Vision Tower (`D=64`)
// - Fused Vision Tower QKV clamp+norm+2D-RoPE+split, clamped split-GeGLU, and clamped RMSNorm
// - Zero-barrier L1-cached GQA-native `prefix_bidir` & `shared_prefix` text SDPA
// - Fused text QKV norm+RoPE+split, fused residual_add+RMSNorm, fused PLE combine, and row ops

#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

struct RmsNormParams {
    uint s;
    uint d;
    uint has_weight;
    float eps;
};

struct ResidualAddRmsNormParams {
    uint s;
    uint d;
    float eps;
    float scalar;
    float out_lo;
    float out_hi;
    uint _pad0;
    uint _pad1;
};

struct RmsNormResidualAddRmsNormParams {
    uint s;
    uint d;
    float eps;
    float scalar;
    uint _pad0;
    uint _pad1;
};

struct RmsNormResidualAddScaledParams {
    uint s;
    uint d;
    float eps;
    float scalar;
};

struct RmsNormResidualAddScaledNextNormParams {
    uint s;
    uint d;
    float eps;
    float scalar;
};

struct EmbedGatherParams {
    uint s;
    uint d;
    uint vocab;
    float scale;
};

struct PleCombineParams {
    uint s;
    uint num_layers;
    uint ple_dim;
    float eps;
    float ctx_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct RopeParamsGpu {
    uint s;
    uint heads;
    uint head_dim;
    uint _pad;
};

struct QNormRopeParams {
    uint s;
    uint heads;
    uint head_dim;
    float eps;
};

struct QkvNormRopeSplitParams {
    uint s;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint k_eq_v;
    float eps;
    uint _pad0;
    uint _pad1;
};

struct PrefixBidirSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint split;
    float scale;
    uint q_position_offset;
    uint causal;
    uint sliding_window;
};

struct SharedPrefixSdpaParams {
    uint total_q_tokens;
    uint state_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    float scale;
    uint state_start;
    uint q_base;
    uint causal;
    uint sliding_window;
    uint query_from_owner;
};

struct ElemParams {
    uint count;
    float scalar;
    uint _pad0;
    uint _pad1;
};

struct GegluSplitParams {
    uint m;
    uint inter;
    uint _pad0;
    uint _pad1;
};

struct ClampParams {
    uint count;
    float lo;
    float hi;
    uint _pad;
};

struct GatherRowsParams {
    uint num_rows;
    uint width;
    uint src_layer_stride;
    uint dst_layer_stride;
};

struct ScatterRowsParams {
    uint num_rows;
    uint width;
    uint dst_row_offset;
    uint _pad;
};

struct VisionPosAddParams {
    uint patch_w;
    uint patch_h;
    uint hidden_size;
    uint pos_table_len;
};

struct VisionRope2dParams {
    uint patch_w;
    uint patch_h;
    uint heads;
    uint head_dim;
};

struct VisionSdpaParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    float scale;
};

struct RmsNormClampedParams {
    uint s;
    uint d;
    float eps;
    float in_lo;
    float in_hi;
    float out_lo;
    float out_hi;
    uint _pad;
};

struct VisionQkvSplitParams {
    uint patch_w;
    uint patch_h;
    uint heads;
    uint head_dim;
    float eps;
    float q_lo;
    float q_hi;
    float k_lo;
    float k_hi;
    float v_lo;
    float v_hi;
    uint _pad;
};

struct VisionGegluSplitParams {
    uint m;
    uint inter;
    float gate_lo;
    float gate_hi;
    float up_lo;
    float up_hi;
    float out_lo;
    float out_hi;
};

struct VisionPoolParams {
    uint patch_w;
    uint patch_h;
    uint kernel_sz;
    uint hidden_size;
    float root_hidden;
    uint standardize;
    uint _pad0;
    uint _pad1;
};

inline float gelu_pytorch_tanh(float x) {
    float x3 = x * x * x;
    float inner = fma(0.044715f, x3, x) * 0.7978845608028654f;
    inner = clamp(inner, -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

// ---------------------------------------------------------------------------
// 0. Native Hardware `bfloat4` NR=2 GEMV (`M == 1`) for Apple M5 Pro Bandwidth Saturation
//    Reads `x` ONCE across 2 output rows per simdgroup (8 rows/TG, 2x less `x` bandwidth,
//    native hardware `bfloat4` conversion instead of software bit-shifts).
//    Threadgroup: (128, 1, 1), Grid (threadgroups): (ceil(N / 8), 1, 1)
// ---------------------------------------------------------------------------

kernel void bf16_gemv_nr2(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& k_dim [[buffer(3)]],
    constant uint& n_dim [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) {
        return;
    }
    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_dim - 1u);

    const device bfloat* w0 = w + size_t(r0) * size_t(k_dim);
    const device bfloat* w1 = w + size_t(r1) * size_t(k_dim);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if ((k_dim & 7u) == 0u) {
        uint k8 = k_dim >> 3;
        const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);
        const device bfloat4* w0_4 = reinterpret_cast<const device bfloat4*>(w0);
        const device bfloat4* w1_4 = reinterpret_cast<const device bfloat4*>(w1);
        for (uint i = lane; i < k8; i += 32u) {
            uint j = i << 1;
            float4 xa = float4(x4[j]);
            float4 xb = float4(x4[j + 1u]);
            acc0 += dot(xa, float4(w0_4[j])) + dot(xb, float4(w0_4[j + 1u]));
            acc1 += dot(xa, float4(w1_4[j])) + dot(xb, float4(w1_4[j + 1u]));
        }
    } else {
        for (uint i = lane; i < k_dim; i += 32u) {
            float xv = float(x[i]);
            acc0 = fma(xv, float(w0[i]), acc0);
            acc1 = fma(xv, float(w1[i]), acc1);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        y[r0] = bfloat(acc0);
        if (row0 + 1u < n_dim) {
            y[r1] = bfloat(acc1);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Gemma 4 RMSNorm (weighted or parameter-free `v_norm`) + Clamped Variant
// ---------------------------------------------------------------------------

kernel void rmsnorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) {
        return;
    }
    size_t base = size_t(s) * size_t(p.d);

    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(x[base + i]);
        sq = fma(v, v, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(x[base + i]) * ir;
        if (p.has_weight != 0u) {
            v *= float(w[i]);
        }
        out[base + i] = bfloat(v);
    }
}

kernel void rmsnorm_clamped_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant RmsNormClampedParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) {
        return;
    }
    size_t base = size_t(s) * size_t(p.d);

    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = clamp(float(x[base + i]), p.in_lo, p.in_hi);
        v = float(bfloat(v));
        sq = fma(v, v, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    for (uint i = tid; i < p.d; i += 256u) {
        float xc = float(bfloat(clamp(float(x[base + i]), p.in_lo, p.in_hi)));
        float v = float(bfloat(xc * ir * float(w[i])));
        out[base + i] = bfloat(clamp(v, p.out_lo, p.out_hi));
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Residual Add + RMSNorm (+ optional post-norm clamp)
// ---------------------------------------------------------------------------

kernel void residual_add_rmsnorm_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant ResidualAddRmsNormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) {
        return;
    }
    size_t base = size_t(s) * size_t(p.d);

    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        bfloat h_new = bfloat((float(hidden[base + i]) + float(delta[base + i])) * p.scalar);
        hidden[base + i] = h_new;
        float v = float(h_new);
        sq = fma(v, v, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(bfloat(float(hidden[base + i]) * ir * float(w[i])));
        out[base + i] = bfloat(clamp(v, p.out_lo, p.out_hi));
    }
}

// ---------------------------------------------------------------------------
// 3. Fused post-attention norm + residual + pre-feedforward norm
// ---------------------------------------------------------------------------

kernel void rmsnorm_residual_add_rmsnorm_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* post_w [[buffer(2)]],
    const device bfloat* pre_w [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant RmsNormResidualAddRmsNormParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) {
        return;
    }
    size_t base = size_t(s) * size_t(p.d);

    float sq_delta = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(delta[base + i]);
        sq_delta = fma(v, v, sq_delta);
    }
    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum_delta = simd_sum(sq_delta);
    if (lane == 0u) {
        sg_sums[sg] = ssum_delta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_delta;
    if (sg == 0u) {
        float total = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_delta = rsqrt(total / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sq_hidden = 0.0f;
    float id = inv_delta;
    for (uint i = tid; i < p.d; i += 256u) {
        bfloat norm_delta = bfloat(float(delta[base + i]) * id * float(post_w[i]));
        bfloat h_new = bfloat((float(hidden[base + i]) + float(norm_delta)) * p.scalar);
        hidden[base + i] = h_new;
        sq_hidden = fma(float(h_new), float(h_new), sq_hidden);
    }
    float ssum_hidden = simd_sum(sq_hidden);
    if (lane == 0u) {
        sg_sums[sg] = ssum_hidden;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_hidden;
    if (sg == 0u) {
        float total = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_hidden = rsqrt(total / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ih = inv_hidden;
    for (uint i = tid; i < p.d; i += 256u) {
        out[base + i] = bfloat(float(hidden[base + i]) * ih * float(pre_w[i]));
    }
}

// Fused RMSNorm of a delta row and scaled in-place residual addition.
kernel void rmsnorm_residual_add_scaled_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    constant RmsNormResidualAddScaledParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) {
        return;
    }
    size_t base = size_t(s) * size_t(p.d);
    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(delta[base + i]);
        sq = fma(v, v, sq);
    }
    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_rms;
    if (sg == 0u) {
        float total = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(total / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ir = inv_rms;
    for (uint i = tid; i < p.d; i += 256u) {
        bfloat norm_delta = bfloat(float(delta[base + i]) * ir * float(w[i]));
        hidden[base + i] = bfloat((float(hidden[base + i]) + float(norm_delta)) * p.scalar);
    }
}

// Fused residual update and next-layer input RMSNorm. This keeps the updated hidden row in
// threadgroup execution while producing the next layer's normalized input, removing one serial
// dispatch from every transformer-layer transition.
kernel void rmsnorm_residual_add_scaled_next_norm_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    const device bfloat* next_w [[buffer(3)]],
    device bfloat* next_out [[buffer(4)]],
    constant RmsNormResidualAddScaledNextNormParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) {
        return;
    }
    size_t base = size_t(s) * size_t(p.d);
    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(delta[base + i]);
        sq = fma(v, v, sq);
    }
    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_delta;
    if (sg == 0u) {
        float total = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_delta = rsqrt(total / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float id = inv_delta;
    float sq_hidden = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        bfloat norm_delta = bfloat(float(delta[base + i]) * id * float(w[i]));
        bfloat h_new = bfloat((float(hidden[base + i]) + float(norm_delta)) * p.scalar);
        hidden[base + i] = h_new;
        sq_hidden = fma(float(h_new), float(h_new), sq_hidden);
    }
    float ssum_hidden = simd_sum(sq_hidden);
    if (lane == 0u) {
        sg_sums[sg] = ssum_hidden;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_hidden;
    if (sg == 0u) {
        float total = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_hidden = rsqrt(total / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ih = inv_hidden;
    for (uint i = tid; i < p.d; i += 256u) {
        next_out[base + i] = bfloat(float(hidden[base + i]) * ih * float(next_w[i]));
    }
}

// ---------------------------------------------------------------------------
// 4. Scaled BF16 Embedding Gather (64-bit indexing for 4.4 GiB PLE tables)
// ---------------------------------------------------------------------------

kernel void embed_gather_scaled_bf16(
    const device uint* token_ids [[buffer(0)]],
    const device bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant EmbedGatherParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    uint tok = token_ids[s];
    float v = (tok < p.vocab) ? (float(table[size_t(tok) * size_t(p.d) + size_t(d)]) * p.scale) : 0.0f;
    out[size_t(s) * size_t(p.d) + size_t(d)] = bfloat(v);
}

// ---------------------------------------------------------------------------
// 4. Fused PLE Scale + RMSNorm + Combine + Layer-Major [L, S, P] Transpose
// ---------------------------------------------------------------------------

kernel void ple_combine_bf16(
    const device bfloat* ctx_ple [[buffer(0)]],
    const device bfloat* tok_ple [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    device bfloat* out_layer_major [[buffer(3)]],
    constant PleCombineParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint l = tgid.y;
    uint s = tgid.z;
    if (l >= p.num_layers || s >= p.s) {
        return;
    }
    size_t in_base = (size_t(s) * size_t(p.num_layers) + size_t(l)) * size_t(p.ple_dim);
    size_t out_base = (size_t(l) * size_t(p.s) + size_t(s)) * size_t(p.ple_dim);

    float sq = 0.0f;
    for (uint i = tid; i < p.ple_dim; i += 256u) {
        float c = float(bfloat(float(ctx_ple[in_base + i]) * p.ctx_scale));
        sq = fma(c, c, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(p.ple_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float INV_SQRT2 = 0.7071067811865476f;
    float ir = inv_rms;
    for (uint i = tid; i < p.ple_dim; i += 256u) {
        float c = float(bfloat(float(ctx_ple[in_base + i]) * p.ctx_scale));
        bfloat normed = bfloat(c * ir * float(norm_w[i]));
        float combined = (float(normed) + float(tok_ple[in_base + i])) * INV_SQRT2;
        out_layer_major[out_base + i] = bfloat(combined);
    }
}

// ---------------------------------------------------------------------------
// 5. In-Place Half-Rotated RoPE on [S, H, D]
// ---------------------------------------------------------------------------

kernel void rope_half_bf16(
    device bfloat* x [[buffer(0)]],
    const device uint* pos_ids [[buffer(1)]],
    const device float* cos_tbl [[buffer(2)]],
    const device float* sin_tbl [[buffer(3)]],
    constant RopeParamsGpu& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint i = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    if (i >= half_d || h >= p.heads || s >= p.s) {
        return;
    }
    uint pos = pos_ids[s];
    float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    size_t base = (size_t(s) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
    float x0 = float(x[base + i]);
    float x1 = float(x[base + half_d + i]);
    x[base + i] = bfloat(x0 * c - x1 * sn);
    x[base + half_d + i] = bfloat(x1 * c + x0 * sn);
}

// Fused per-head Q RMSNorm plus half-rotated RoPE for KV-shared layers.
kernel void q_norm_rope_bf16(
    device bfloat* q [[buffer(0)]],
    const device bfloat* norm_w [[buffer(1)]],
    const device uint* pos_ids [[buffer(2)]],
    const device float* cos_tbl [[buffer(3)]],
    const device float* sin_tbl [[buffer(4)]],
    constant QNormRopeParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x;
    uint s = tgid.y;
    if (h >= p.heads || s >= p.s) {
        return;
    }
    uint half_d = p.head_dim >> 1;
    size_t base = (size_t(s) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
    threadgroup float vec[512];
    float sq = 0.0f;
    for (uint i = tid; i < p.head_dim; i += 256u) {
        float v = float(q[base + i]);
        vec[i] = v;
        sq = fma(v, v, sq);
    }
    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_rms;
    if (sg == 0u) {
        float total = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(total / float(p.head_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = pos_ids[s];
    float ir = inv_rms;
    for (uint i = tid; i < half_d; i += 256u) {
        float x0 = float(bfloat(vec[i] * ir * float(norm_w[i])));
        float x1 = float(bfloat(vec[half_d + i] * ir * float(norm_w[half_d + i])));
        float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
        float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
        q[base + i] = bfloat(x0 * c - x1 * sn);
        q[base + half_d + i] = bfloat(x1 * c + x0 * sn);
    }
}

// ---------------------------------------------------------------------------
// 6. Fused Text QKV Split + Per-Head Norm (`q_norm` / `k_norm` / `v_norm`) + RoPE
// ---------------------------------------------------------------------------

kernel void qkv_norm_rope_split_bf16(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]],
    const device uint* pos_ids [[buffer(3)]],
    const device float* cos_tbl [[buffer(4)]],
    const device float* sin_tbl [[buffer(5)]],
    device bfloat* q_out [[buffer(6)]],
    device bfloat* k_out [[buffer(7)]],
    device bfloat* v_out [[buffer(8)]],
    constant QkvNormRopeSplitParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint h_slot = tgid.x;
    uint s = tgid.y;
    uint total_heads = p.n_heads + ((p.k_eq_v != 0u) ? p.kv_heads : (2u * p.kv_heads));
    if (h_slot >= total_heads || s >= p.s) {
        return;
    }

    uint hd = p.head_dim;
    uint half_d = hd >> 1;
    size_t in_base = (size_t(s) * size_t(total_heads) + size_t(h_slot)) * size_t(hd);

    threadgroup float vec[512];
    float sq = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float v = float(qkv[in_base + i]);
        vec[i] = v;
        sq = fma(v, v, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(hd) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    if (h_slot < p.n_heads) {
        uint pos = pos_ids[s];
        size_t out_base = (size_t(s) * size_t(p.n_heads) + size_t(h_slot)) * size_t(hd);
        for (uint i = tid; i < half_d; i += 256u) {
            float x0 = float(bfloat(vec[i] * ir * float(q_norm_w[i])));
            float x1 = float(bfloat(vec[half_d + i] * ir * float(q_norm_w[half_d + i])));
            float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            q_out[out_base + i] = bfloat(x0 * c - x1 * sn);
            q_out[out_base + half_d + i] = bfloat(x1 * c + x0 * sn);
        }
    } else if (h_slot < p.n_heads + p.kv_heads) {
        uint kvh = h_slot - p.n_heads;
        uint pos = pos_ids[s];
        size_t out_base = (size_t(s) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        for (uint i = tid; i < half_d; i += 256u) {
            float r0 = vec[i];
            float r1 = vec[half_d + i];
            float x0 = float(bfloat(r0 * ir * float(k_norm_w[i])));
            float x1 = float(bfloat(r1 * ir * float(k_norm_w[half_d + i])));
            float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            k_out[out_base + i] = bfloat(x0 * c - x1 * sn);
            k_out[out_base + half_d + i] = bfloat(x1 * c + x0 * sn);
            if (p.k_eq_v != 0u) {
                v_out[out_base + i] = bfloat(r0 * ir);
                v_out[out_base + half_d + i] = bfloat(r1 * ir);
            }
        }
    } else {
        uint kvh = h_slot - p.n_heads - p.kv_heads;
        size_t out_base = (size_t(s) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        for (uint i = tid; i < hd; i += 256u) {
            v_out[out_base + i] = bfloat(vec[i] * ir);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Elementwise GeGLU, Split-GeGLU, Clamp, Residual Add, Scale
// ---------------------------------------------------------------------------

kernel void geglu_mul_bf16(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    float g = float(gate[gid]);
    float u = float(up[gid]);
    out[gid] = bfloat(gelu_pytorch_tanh(g) * u);
}

kernel void geglu_split_bf16(
    const device bfloat* gate_up [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant GegluSplitParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.inter || m >= p.m) {
        return;
    }
    size_t row2 = size_t(m) * size_t(p.inter) * 2u;
    float g = float(gate_up[row2 + size_t(i)]);
    float u = float(gate_up[row2 + size_t(p.inter) + size_t(i)]);
    out[size_t(m) * size_t(p.inter) + size_t(i)] = bfloat(gelu_pytorch_tanh(g) * u);
}

kernel void clamp_bf16(
    const device bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant ClampParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    out[gid] = bfloat(clamp(float(x[gid]), p.lo, p.hi));
}

kernel void residual_add_scaled_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    hidden[gid] = bfloat((float(hidden[gid]) + float(delta[gid])) * p.scalar);
}

kernel void scale_inplace_bf16(
    device bfloat* x [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    x[gid] = bfloat(float(x[gid]) * p.scalar);
}

// ---------------------------------------------------------------------------
// 8. Row Gather & Row Scatter
// ---------------------------------------------------------------------------

kernel void gather_rows_bf16(
    const device bfloat* src [[buffer(0)]],
    const device uint* row_indices [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant GatherRowsParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint r = gid.y;
    uint slice = gid.z;
    if (col >= p.width || r >= p.num_rows) {
        return;
    }
    uint src_row = row_indices[r];
    size_t src_idx = size_t(slice) * size_t(p.src_layer_stride) + size_t(src_row) * size_t(p.width) + size_t(col);
    size_t dst_idx = size_t(slice) * size_t(p.dst_layer_stride) + size_t(r) * size_t(p.width) + size_t(col);
    dst[dst_idx] = src[src_idx];
}

kernel void scatter_rows_bf16(
    const device bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant ScatterRowsParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint r = gid.y;
    if (col >= p.width || r >= p.num_rows) {
        return;
    }
    dst[size_t(p.dst_row_offset + r) * size_t(p.width) + size_t(col)] =
        src[size_t(r) * size_t(p.width) + size_t(col)];
}

// ---------------------------------------------------------------------------
// 9. Zero-Barrier L1-Cached GQA-Native `prefix_bidir` SDPA (D=256/512)
//    Threadgroup: (32, 4, 1), Grid (threadgroups): (1, ceil(q_len / 4), n_heads)
// ---------------------------------------------------------------------------

kernel void prefix_bidir_sdpa_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant PrefixBidirSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_idx = tgid.y * 4u + sg_id;
    uint h = tgid.z;
    if (q_idx >= p.q_len || h >= p.n_heads) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5;

    const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
        q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    float4 q_reg[4];
    float4 acc[4];
    for (uint j = 0u; j < v4_per_lane; ++j) {
        q_reg[j] = float4(q_ptr[lane + j * 32u]);
        acc[j] = float4(0.0f);
    }

    uint query_position = p.q_position_offset + q_idx;
    uint k_begin = 0u;
    uint k_end = p.kv_len;
    if (p.causal != 0u) {
        k_end = min(k_end, query_position + 1u);
        if (p.sliding_window > 0u && query_position + 1u > p.sliding_window) {
            k_begin = query_position + 1u - p.sliding_window;
        }
    } else if (p.split > 0u && q_idx < p.split) {
        k_end = p.split;
    }
    k_begin = min(k_begin, k_end);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint ki = k_begin; ki < k_end; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = (ki == k_begin) ? score : max(m_max, score);
        float alpha = (ki == k_begin) ? 0.0f : exp(m_max - m_new);
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(
        out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    for (uint j = 0u; j < v4_per_lane; ++j) {
        o_ptr[lane + j * 32u] = bfloat4(acc[j] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 10. Zero-Barrier L1-Cached Multi-Question Shared-Prefix Bidirectional SDPA
//     Threadgroup: (32, 4, 1), Grid (threadgroups): (1, ceil(total_q_tokens / 4), n_heads)
// ---------------------------------------------------------------------------

kernel void shared_prefix_sdpa_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_state [[buffer(1)]],
    const device bfloat* v_state [[buffer(2)]],
    const device bfloat* k_q [[buffer(3)]],
    const device bfloat* v_q [[buffer(4)]],
    const device uint* q_owner [[buffer(5)]],
    const device uint* q_starts [[buffer(6)]],
    const device uint* q_lens [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant SharedPrefixSdpaParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_idx = tgid.y * 4u + sg_id;
    uint h = tgid.z;
    if (q_idx >= p.total_q_tokens || h >= p.n_heads) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5;

    const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
        q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    float4 q_reg[4];
    float4 acc[4];
    for (uint j = 0u; j < v4_per_lane; ++j) {
        q_reg[j] = float4(q_ptr[lane + j * 32u]);
        acc[j] = float4(0.0f);
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    bool has_any = false;

    uint owner = q_owner[q_idx];
    uint query_position = p.q_base + q_idx;
    if (p.query_from_owner != 0u) {
        query_position = p.q_base + q_starts[owner] + q_lens[owner] - 1u;
    }
    uint state_begin = 0u;
    uint state_end = p.state_len;
    if (p.causal != 0u) {
        uint state_absolute_end = min(
            p.state_start + p.state_len,
            query_position + 1u
        );
        state_end = state_absolute_end > p.state_start
            ? state_absolute_end - p.state_start
            : 0u;
        if (p.sliding_window > 0u && query_position + 1u > p.sliding_window) {
            uint absolute_begin = query_position + 1u - p.sliding_window;
            state_begin = absolute_begin > p.state_start
                ? absolute_begin - p.state_start
                : 0u;
        }
        state_begin = min(state_begin, state_end);
    }
    for (uint state_index = state_begin; state_index < state_end; ++state_index) {
        uint ki = state_index;
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k_state + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v_state + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = has_any ? max(m_max, score) : score;
        float alpha = has_any ? exp(m_max - m_new) : 0.0f;
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;
        has_any = true;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    uint q_start = q_starts[owner];
    uint q_end = q_start + q_lens[owner];
    uint q_key_begin = q_start;
    uint q_key_end = q_end;
    if (p.causal != 0u) {
        uint absolute_q_begin = p.q_base + q_key_begin;
        uint absolute_q_end = p.q_base + q_key_end;
        uint absolute_begin = 0u;
        if (p.sliding_window > 0u && query_position + 1u > p.sliding_window) {
            absolute_begin = query_position + 1u - p.sliding_window;
        }
        uint absolute_end = query_position + 1u;
        q_key_begin = absolute_begin > absolute_q_begin
            ? q_key_begin + (absolute_begin - absolute_q_begin)
            : q_key_begin;
        q_key_end = min(
            q_key_end,
            absolute_end > p.q_base ? absolute_end - p.q_base : 0u
        );
        q_key_begin = min(q_key_begin, q_key_end);
    }
    for (uint ki = q_key_begin; ki < q_key_end; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k_q + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v_q + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = has_any ? max(m_max, score) : score;
        float alpha = has_any ? exp(m_max - m_new) : 0.0f;
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;
        has_any = true;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(
        out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    for (uint j = 0u; j < v4_per_lane; ++j) {
        o_ptr[lane + j * 32u] = bfloat4(acc[j] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 10b. GQA4/MQA8 decode SDPA. One threadgroup owns all eight query heads for two or one KV
// heads, staging each K/V tile once in threadgroup memory and reusing it across the query heads.
// ---------------------------------------------------------------------------

kernel void shared_prefix_sdpa_gqa4_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_state [[buffer(1)]],
    const device bfloat* v_state [[buffer(2)]],
    const device bfloat* k_q [[buffer(3)]],
    const device bfloat* v_q [[buffer(4)]],
    const device uint* q_owner [[buffer(5)]],
    const device uint* q_starts [[buffer(6)]],
    const device uint* q_lens [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant SharedPrefixSdpaParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    constexpr uint MAX_TILE_ELEMS = 8192u;
    uint sg_count = p.kv_heads == 1u ? 8u : 4u;
    if (sg_id >= sg_count || p.n_heads != 8u || (p.kv_heads != 1u && p.kv_heads != 2u)
        || (p.head_dim != 256u && p.head_dim != 512u)) {
        return;
    }
    uint q_idx = tgid.y;
    if (q_idx >= p.total_q_tokens) {
        return;
    }
    uint tile_keys = p.head_dim == 256u ? 32u : 16u;
    uint kvh = p.kv_heads == 1u ? 0u : tgid.z;
    uint h = p.kv_heads == 1u ? sg_id : kvh * 4u + sg_id;
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5;
    const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
        q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    float4 q_reg[4];
    float4 acc[4];
    for (uint j = 0u; j < v4_per_lane; ++j) {
        q_reg[j] = float4(q_ptr[lane + j * 32u]);
        acc[j] = float4(0.0f);
    }

    uint owner = q_owner[q_idx];
    uint query_position = p.q_base + q_idx;
    if (p.query_from_owner != 0u) {
        query_position = p.q_base + q_starts[owner] + q_lens[owner] - 1u;
    }
    uint state_begin = 0u;
    uint state_end = p.state_len;
    if (p.causal != 0u) {
        uint state_absolute_end = min(p.state_start + p.state_len, query_position + 1u);
        state_end = state_absolute_end > p.state_start
            ? state_absolute_end - p.state_start
            : 0u;
        if (p.sliding_window > 0u && query_position + 1u > p.sliding_window) {
            uint absolute_begin = query_position + 1u - p.sliding_window;
            state_begin = absolute_begin > p.state_start
                ? absolute_begin - p.state_start
                : 0u;
        }
        state_begin = min(state_begin, state_end);
    }
    uint q_start = q_starts[owner];
    uint q_end = q_start + q_lens[owner];
    uint q_key_begin = q_start;
    uint q_key_end = q_end;
    if (p.causal != 0u) {
        uint absolute_q_begin = p.q_base + q_key_begin;
        uint absolute_q_end = p.q_base + q_key_end;
        uint absolute_begin = 0u;
        if (p.sliding_window > 0u && query_position + 1u > p.sliding_window) {
            absolute_begin = query_position + 1u - p.sliding_window;
        }
        uint absolute_end = query_position + 1u;
        q_key_begin = absolute_begin > absolute_q_begin
            ? q_key_begin + (absolute_begin - absolute_q_begin)
            : q_key_begin;
        q_key_end = min(q_key_end, absolute_end > p.q_base ? absolute_end - p.q_base : 0u);
        q_key_begin = min(q_key_begin, q_key_end);
    }
    uint state_count = state_end - state_begin;
    uint q_count = q_key_end - q_key_begin;
    uint total_keys = state_count + q_count;
    if (total_keys == 0u || size_t(tile_keys) * size_t(p.head_dim) > size_t(MAX_TILE_ELEMS)) {
        return;
    }

    threadgroup bfloat k_tile[MAX_TILE_ELEMS];
    threadgroup bfloat v_tile[MAX_TILE_ELEMS];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    bool has_any = false;
    for (uint tile_base = 0u; tile_base < total_keys; tile_base += tile_keys) {
        uint tile_count = min(tile_keys, total_keys - tile_base);
        uint elems = tile_count * p.head_dim;
        uint loader_tid = sg_id * 32u + lane;
        for (uint idx = loader_tid; idx < elems; idx += 128u) {
            uint key_rel = idx / p.head_dim;
            uint dim = idx - key_rel * p.head_dim;
            uint logical = tile_base + key_rel;
            bool from_state = logical < state_count;
            uint ki = from_state
                ? state_begin + logical
                : q_key_begin + logical - state_count;
            size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh))
                * size_t(p.head_dim) + size_t(dim);
            k_tile[idx] = from_state ? k_state[kv_off] : k_q[kv_off];
            v_tile[idx] = from_state ? v_state[kv_off] : v_q[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint key_rel = 0u; key_rel < tile_count; ++key_rel) {
            const threadgroup bfloat4* k_ptr = reinterpret_cast<const threadgroup bfloat4*>(
                k_tile + size_t(key_rel) * size_t(p.head_dim)
            );
            const threadgroup bfloat4* v_ptr = reinterpret_cast<const threadgroup bfloat4*>(
                v_tile + size_t(key_rel) * size_t(p.head_dim)
            );
            float dot_val = 0.0f;
            for (uint j = 0u; j < v4_per_lane; ++j) {
                float4 kv = float4(k_ptr[lane + j * 32u]);
                dot_val = fma(q_reg[j].x, kv.x, dot_val);
                dot_val = fma(q_reg[j].y, kv.y, dot_val);
                dot_val = fma(q_reg[j].z, kv.z, dot_val);
                dot_val = fma(q_reg[j].w, kv.w, dot_val);
            }
            float score = simd_sum(dot_val) * p.scale;
            float m_new = has_any ? max(m_max, score) : score;
            float alpha = has_any ? fast::exp(m_max - m_new) : 0.0f;
            float weight = fast::exp(score - m_new);
            l_sum = fma(l_sum, alpha, weight);
            m_max = m_new;
            has_any = true;
            for (uint j = 0u; j < v4_per_lane; ++j) {
                float4 vv = float4(v_ptr[lane + j * 32u]);
                acc[j] = fma(acc[j], alpha, weight * vv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = l_sum > 0.0f ? 1.0f / l_sum : 0.0f;
    device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(
        out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    for (uint j = 0u; j < v4_per_lane; ++j) {
        o_ptr[lane + j * 32u] = bfloat4(acc[j] * inv_l);
    }
}

// Split-KV decode attention. A single GQA4 threadgroup keeps all eight heads together, which is
// efficient for short prefills but leaves most of a wide GPU idle for one-token decode. This path
// assigns one key-range split to each SIMD group and combines the partial log-sum-exp state in a
// second small dispatch. The partial layout is
// `[head, split, max, sum, head_dim values]` in FP32.
// Specialize the register arrays and unroll the vector loads for each head width.
template <uint Vectors>
inline void split_sdpa_range(
    const device bfloat* q, const device bfloat* k_state, const device bfloat* v_state,
    const device bfloat* k_q, const device bfloat* v_q, device float* partial,
    constant SharedPrefixSdpaParams& p, uint lane, uint h, uint split, uint splits,
    uint state_begin, uint state_end, uint q_key_begin, uint q_key_end)
{
    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;

    const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
        q + size_t(h) * (Vectors * 128u)
    );
    float4 q_reg[Vectors];
    float4 acc[Vectors];
    for (uint j = 0u; j < Vectors; ++j) {
        q_reg[j] = float4(q_ptr[lane + j * 32u]);
        acc[j] = float4(0.0f);
    }

    uint state_count = state_end - state_begin;
    uint q_count = q_key_end - q_key_begin;
    uint total_keys = state_count + q_count;
    uint split_begin = (total_keys * split) / splits;
    uint split_end = (total_keys * (split + 1u)) / splits;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    bool has_any = false;
    for (uint logical = split_begin; logical < split_end; ++logical) {
        bool from_state = logical < state_count;
        uint ki = from_state
            ? state_begin + logical
            : q_key_begin + logical - state_count;
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * (Vectors * 128u);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(
            from_state ? k_state + kv_off : k_q + kv_off
        );
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(
            from_state ? v_state + kv_off : v_q + kv_off
        );
        float dot_val = 0.0f;
        for (uint j = 0u; j < Vectors; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;
        float m_new = has_any ? max(m_max, score) : score;
        float alpha = has_any ? fast::exp(m_max - m_new) : 0.0f;
        float weight = fast::exp(score - m_new);
        l_sum = fma(l_sum, alpha, weight);
        m_max = m_new;
        has_any = true;
        for (uint j = 0u; j < Vectors; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, weight * vv);
        }
    }

    constexpr uint STRIDE = 2u + 512u;
    size_t base = (size_t(h) * splits + split) * STRIDE;
    if (lane == 0u) {
        partial[base] = m_max;
        partial[base + 1u] = l_sum;
    }
    for (uint j = 0u; j < Vectors; ++j) {
        float4 a = acc[j];
        size_t out = base + 2u + size_t(j * 32u + lane) * 4u;
        partial[out] = a.x;
        partial[out + 1u] = a.y;
        partial[out + 2u] = a.z;
        partial[out + 3u] = a.w;
    }
}

kernel void shared_prefix_sdpa_split_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_state [[buffer(1)]],
    const device bfloat* v_state [[buffer(2)]],
    const device bfloat* k_q [[buffer(3)]],
    const device bfloat* v_q [[buffer(4)]],
    const device uint* q_owner [[buffer(5)]],
    const device uint* q_starts [[buffer(6)]],
    const device uint* q_lens [[buffer(7)]],
    device float* partial [[buffer(8)]],
    constant SharedPrefixSdpaParams& p [[buffer(9)]],
    uint3 grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    uint splits = grid.z;
    uint q_idx = tgid.x;
    uint h = tgid.y;
    uint split = tgid.z;
    if (q_idx >= p.total_q_tokens || h >= p.n_heads || split >= splits) {
        return;
    }

    uint owner = q_owner[q_idx];
    uint query_position = p.q_base + q_idx;
    if (p.query_from_owner != 0u) {
        query_position = p.q_base + q_starts[owner] + q_lens[owner] - 1u;
    }
    uint state_begin = 0u;
    uint state_end = p.state_len;
    if (p.causal != 0u) {
        uint state_absolute_end = min(p.state_start + p.state_len, query_position + 1u);
        state_end = state_absolute_end > p.state_start
            ? state_absolute_end - p.state_start
            : 0u;
        if (p.sliding_window > 0u && query_position + 1u > p.sliding_window) {
            uint absolute_begin = query_position + 1u - p.sliding_window;
            state_begin = absolute_begin > p.state_start
                ? absolute_begin - p.state_start
                : 0u;
        }
        state_begin = min(state_begin, state_end);
    }
    uint q_start = q_starts[owner];
    uint q_end = q_start + q_lens[owner];
    uint q_key_begin = q_start;
    uint q_key_end = q_end;
    if (p.causal != 0u) {
        uint absolute_q_begin = p.q_base + q_key_begin;
        uint absolute_q_end = p.q_base + q_key_end;
        uint absolute_begin = 0u;
        if (p.sliding_window > 0u && query_position + 1u > p.sliding_window) {
            absolute_begin = query_position + 1u - p.sliding_window;
        }
        uint absolute_end = query_position + 1u;
        q_key_begin = absolute_begin > absolute_q_begin
            ? q_key_begin + (absolute_begin - absolute_q_begin)
            : q_key_begin;
        q_key_end = min(q_key_end, absolute_end > p.q_base ? absolute_end - p.q_base : 0u);
        q_key_begin = min(q_key_begin, q_key_end);
    }

    if (p.head_dim == 256u) {
        split_sdpa_range<2>(q, k_state, v_state, k_q, v_q, partial, p, lane, h, split, splits,
                            state_begin, state_end, q_key_begin, q_key_end);
    } else {
        split_sdpa_range<4>(q, k_state, v_state, k_q, v_q, partial, p, lane, h, split, splits,
                            state_begin, state_end, q_key_begin, q_key_end);
    }
}

kernel void shared_prefix_sdpa_split_reduce_bf16(
    const device float* partial [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant SharedPrefixSdpaParams& p [[buffer(2)]],
    constant uint& splits [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    constexpr uint STRIDE = 2u + 512u;
    uint h = tgid.x;
    if (h >= p.n_heads) {
        return;
    }
    // One SIMD group computes the normalizer and caches the rescaling factors
    // for all output dimensions. Empty partitions contribute zero mass.
    threadgroup float weights[128];
    threadgroup float global_l;
    if (tid < 32u) {
        float m = -1e30f;
        for (uint split = tid; split < splits; split += 32u) {
            m = max(m, partial[(size_t(h) * splits + split) * STRIDE]);
        }
        m = simd_max(m);
        float l = 0.0f;
        for (uint split = tid; split < splits; split += 32u) {
            size_t base = (size_t(h) * splits + split) * STRIDE;
            float w = fast::exp(partial[base] - m);
            weights[split] = w;
            l += partial[base + 1u] * w;
        }
        l = simd_sum(l);
        if (tid == 0u) global_l = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_l = global_l > 0.0f ? 1.0f / global_l : 0.0f;
    size_t out_base = size_t(h) * size_t(p.head_dim);
    for (uint i = tid; i < p.head_dim; i += 256u) {
        float value = 0.0f;
        for (uint split = 0u; split < splits; ++split) {
            size_t base = (size_t(h) * splits + split) * STRIDE;
            value += partial[base + 2u + i] * weights[split];
        }
        out[out_base + i] = bfloat(value * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 11. Gemma 4 Vision Tower Fused Kernels + Metal 4 NAX FlashAttention-2
// ---------------------------------------------------------------------------

kernel void vision_patch_pos_add_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* pos_table [[buffer(1)]],
    constant VisionPosAddParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint patch = gid.y;
    uint num_patches = p.patch_w * p.patch_h;
    if (d >= p.hidden_size || patch >= num_patches) {
        return;
    }
    uint px = patch % p.patch_w;
    uint py = patch / p.patch_w;
    size_t axis_stride = size_t(p.pos_table_len) * size_t(p.hidden_size);
    float ex = float(pos_table[size_t(px) * size_t(p.hidden_size) + size_t(d)]);
    float ey = float(pos_table[axis_stride + size_t(py) * size_t(p.hidden_size) + size_t(d)]);
    size_t h_idx = size_t(patch) * size_t(p.hidden_size) + size_t(d);
    hidden[h_idx] = bfloat(float(hidden[h_idx]) + float(bfloat(ex + ey)));
}

// Fused Vision QKV output-clamp + per-head RMSNorm + 2D Axial RoPE + Split!
// Replaces 10 dispatches per ViT layer with 1 kernel!
// Threadgroup: (32, 3, 1) -> 3 simdgroups (Q, K, V) for one `(head, patch)`!
// Grid (threadgroups): (heads, patch_w * patch_h, 1)
kernel void vision_qkv_clamp_norm_rope_split_bf16(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]],
    const device float* inv_freq [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]],
    device bfloat* k_out [[buffer(5)]],
    device bfloat* v_out [[buffer(6)]],
    constant VisionQkvSplitParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x;
    uint patch = tgid.y;
    uint num_patches = p.patch_w * p.patch_h;
    if (h >= p.heads || patch >= num_patches || sg_id >= 3u) {
        return;
    }

    uint hd = p.head_dim;
    uint total_heads = p.heads * 3u;
    uint h_slot = sg_id * p.heads + h;
    size_t in_base = (size_t(patch) * size_t(total_heads) + size_t(h_slot)) * size_t(hd);
    // Head-major layout `[H, N, hd]` so every attention head is 100% contiguous for NAX / FlashAttn!
    size_t out_base = (size_t(h) * size_t(num_patches) + size_t(patch)) * size_t(hd);

    float lo = (sg_id == 0u) ? p.q_lo : ((sg_id == 1u) ? p.k_lo : p.v_lo);
    float hi = (sg_id == 0u) ? p.q_hi : ((sg_id == 1u) ? p.k_hi : p.v_hi);

    // Load clamped values into registers (up to 128 dims = 4 floats/lane)
    float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        uint c = lane + j * 32u;
        if (c < hd) {
            float v = float(bfloat(clamp(float(qkv[in_base + c]), lo, hi)));
            vals[j] = v;
            sq = fma(v, v, sq);
        }
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(hd) + p.eps);

    if (sg_id == 2u) {
        // V head: parameter-free v_norm only
        for (uint j = 0u; j < 4u; ++j) {
            uint c = lane + j * 32u;
            if (c < hd) {
                v_out[out_base + c] = bfloat(vals[j] * inv_rms);
            }
        }
        return;
    }

    // Q or K head: weighted norm + 2D Axial RoPE via tiny per-sg threadgroup scratch
    threadgroup float buf[3][128];
    const device bfloat* nw = (sg_id == 0u) ? q_norm_w : k_norm_w;
    for (uint j = 0u; j < 4u; ++j) {
        uint c = lane + j * 32u;
        if (c < hd) {
            buf[sg_id][c] = float(bfloat(vals[j] * inv_rms * float(nw[c])));
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint spatial_dim = hd >> 1;
    uint quarter = spatial_dim >> 1;
    uint px = patch % p.patch_w;
    uint py = patch / p.patch_w;
    device bfloat* dst = (sg_id == 0u) ? q_out : k_out;
    if (lane < quarter) {
        float freq = inv_freq[lane];
        float ax = float(px) * freq;
        float ay = float(py) * freq;
        float cx = cos(ax), sx = sin(ax);
        float cy = cos(ay), sy = sin(ay);

        float x0 = buf[sg_id][lane];
        float x1 = buf[sg_id][quarter + lane];
        dst[out_base + lane] = bfloat(x0 * cx - x1 * sx);
        dst[out_base + quarter + lane] = bfloat(x1 * cx + x0 * sx);

        float y0 = buf[sg_id][spatial_dim + lane];
        float y1 = buf[sg_id][spatial_dim + quarter + lane];
        dst[out_base + spatial_dim + lane] = bfloat(y0 * cy - y1 * sy);
        dst[out_base + spatial_dim + quarter + lane] = bfloat(y1 * cy + y0 * sy);
    }
}

// Fused Vision Split-GeGLU with gate/up output clamps + down_proj input clamp!
// Grid (threads): (inter, M, 1)
kernel void vision_geglu_clamped_split_bf16(
    const device bfloat* gate_up [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant VisionGegluSplitParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.inter || m >= p.m) {
        return;
    }
    size_t row2 = size_t(m) * size_t(p.inter) * 2u;
    float g = float(bfloat(clamp(float(gate_up[row2 + size_t(i)]), p.gate_lo, p.gate_hi)));
    float u = float(bfloat(clamp(float(gate_up[row2 + size_t(p.inter) + size_t(i)]), p.up_lo, p.up_hi)));
    float act = float(bfloat(gelu_pytorch_tanh(g) * u));
    out[size_t(m) * size_t(p.inter) + size_t(i)] = bfloat(clamp(act, p.out_lo, p.out_hi));
}

kernel void vision_rope_2d_bf16(
    device bfloat* x [[buffer(0)]],
    const device float* inv_freq [[buffer(1)]],
    constant VisionRope2dParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint spatial_dim = p.head_dim >> 1;
    uint quarter = spatial_dim >> 1;
    uint j = gid.x;
    uint h = gid.y;
    uint patch = gid.z;
    uint num_patches = p.patch_w * p.patch_h;
    if (j >= quarter || h >= p.heads || patch >= num_patches) {
        return;
    }
    uint px = patch % p.patch_w;
    uint py = patch / p.patch_w;
    float freq = inv_freq[j];
    float ax = float(px) * freq;
    float ay = float(py) * freq;
    float cx = cos(ax), sx = sin(ax);
    float cy = cos(ay), sy = sin(ay);

    size_t base = (size_t(patch) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
    float x0 = float(x[base + j]);
    float x1 = float(x[base + quarter + j]);
    x[base + j] = bfloat(x0 * cx - x1 * sx);
    x[base + quarter + j] = bfloat(x1 * cx + x0 * sx);

    float y0 = float(x[base + spatial_dim + j]);
    float y1 = float(x[base + spatial_dim + quarter + j]);
    x[base + spatial_dim + j] = bfloat(y0 * cy - y1 * sy);
    x[base + spatial_dim + quarter + j] = bfloat(y1 * cy + y0 * sy);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Metal 4 NAX Direct-Device FlashAttention-2 Bidirectional ViT SDPA (`head_dim == 64`):
// Reads head-major contiguous `Q, K, V [H, N, 64]` DIRECTLY from device memory into NAX units
// (`BQ = 32, BK = 64, D = 64`) — ZERO `sQ/sK/sV` threadgroup staging, 2x fewer tiles, 3x fewer
// barriers, and writes `[N, H, 64]` directly to `out`!
// Threadgroup: (128, 1, 1) (4 simdgroups), Grid (threadgroups): (1, ceil(seq_len / 32), n_heads)
kernel void vision_bidir_sdpa_d64_nax_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisionSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 64u;
    constexpr uint D = 64u;
    uint h = tgid.z;
    uint q0 = tgid.y * BQ;
    if (h >= p.n_heads || q0 >= p.seq_len) {
        return;
    }

    uint tid = sg_id * 32u + lane;
    size_t head_stride = size_t(p.seq_len) * size_t(D);
    device bfloat* q_head = const_cast<device bfloat*>(q) + size_t(h) * head_stride;
    device bfloat* k_head = const_cast<device bfloat*>(k) + size_t(h) * head_stride;
    device bfloat* v_head = const_cast<device bfloat*>(v) + size_t(h) * head_stride;

    // 4 + 8 + 0.125 = 12.125 KiB SMEM (register-resident cO_acc, ZERO sQ/sK/sV/sO!)
    threadgroup bfloat sP[BQ * BK];
    threadgroup float sTmp[BQ * BK];
    threadgroup float sAlpha[BQ];

    float m_row[8];
    float l_row[8];
    for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -1e30f;
        l_row[r] = 0.0f;
    }

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(D),
        false, true, true,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        int(BQ), int(D), int(BK),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto cO_acc = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO_acc.get_capacity(); ++i) {
        if (cO_acc.is_valid_element(i)) {
            cO_acc[i] = 0.0f;
        }
    }

    int q_rem = int(min(BQ, p.seq_len - q0));
    auto tQ = DevBf16Tensor(
        q_head + size_t(q0) * size_t(D),
        dextents<int, 2>(int(D), q_rem),
        array<int, 2>{1, int(D)}
    );
    auto tS = TgF32Tensor(
        sTmp,
        dextents<int, 2>(int(BK), int(BQ)),
        array<int, 2>{1, int(BK)}
    );
    auto tP = TgBf16Tensor(
        sP,
        dextents<int, 2>(int(BK), int(BQ)),
        array<int, 2>{1, int(BK)}
    );

    for (uint k0 = 0u; k0 < p.seq_len; k0 += BK) {
        int k_rem = int(min(BK, p.seq_len - k0));
        auto tK = DevBf16Tensor(
            k_head + size_t(k0) * size_t(D),
            dextents<int, 2>(int(D), k_rem),
            array<int, 2>{1, int(D)}
        );
        auto tV = DevBf16Tensor(
            v_head + size_t(k0) * size_t(D),
            dextents<int, 2>(int(D), k_rem),
            array<int, 2>{1, int(D)}
        );

        // 1. Direct-device NAX matmul: S[32, 64] = Q[32, 64] @ K[64, 64]^T
        auto cS = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        mm_qk.run(tQ, tK, cS);
        cS.store(tS);
        // Barrier A: finishes cS.store(tS) AND previous iteration's mm_pv reads of sP/sAlpha
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online row-wise softmax over 64 columns (2 cols/lane: `lane` and `lane + 32`)
        bool v0 = (k0 + lane) < p.seq_len;
        bool v1 = (k0 + 32u + lane) < p.seq_len;
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            float sc0 = v0 ? (sTmp[row * BK + lane] * p.scale) : -1e30f;
            float sc1 = v1 ? (sTmp[row * BK + 32u + lane] * p.scale) : -1e30f;
            float tile_max = simd_max(max(sc0, sc1));
            float m_new = (k0 == 0u) ? tile_max : max(m_row[r], tile_max);
            float alpha = (k0 == 0u) ? 0.0f : exp(m_row[r] - m_new);
            float pv0 = v0 ? exp(sc0 - m_new) : 0.0f;
            float pv1 = v1 ? exp(sc1 - m_new) : 0.0f;
            float tile_sum = simd_sum(pv0 + pv1);
            l_row[r] = fma(l_row[r], alpha, tile_sum);
            m_row[r] = m_new;
            sP[row * BK + lane] = bfloat(pv0);
            sP[row * BK + 32u + lane] = bfloat(pv1);
            if (lane == 0u) {
                sAlpha[row] = alpha;
            }
        }
        // Barrier B: finishes sTmp reads AND sP/sAlpha writes
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale register-resident cO_acc in place and accumulate cO_acc += P @ V
        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cO_acc.get_capacity(); ++i) {
                if (cO_acc.is_valid_element(i)) {
                    auto coord = cO_acc.get_multidimensional_index(i);
                    cO_acc[i] *= sAlpha[uint(coord[1])];
                }
            }
        }
        mm_pv.run(tP, tV, cO_acc);
    }

    // Need one barrier before writing inv_l into sAlpha so all simdgroups finish reading sAlpha above
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 8u; ++r) {
        if (lane == 0u) {
            sAlpha[sg_id * 8u + r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Direct register-to-device scatter write of [N, H, 64]
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO_acc.get_capacity(); ++i) {
        if (cO_acc.is_valid_element(i)) {
            auto coord = cO_acc.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            uint gq = q0 + row;
            if (gq < p.seq_len && col < D) {
                float ov = cO_acc[i] * sAlpha[row];
                size_t o_off = (size_t(gq) * size_t(p.n_heads) + size_t(h)) * D + size_t(col);
                out[o_off] = bfloat(ov);
            }
        }
    }
    (void)tid;
}
#endif

// Portable Metal 3 Tiled Bidirectional ViT SDPA (`head_dim == 64`, head-major Q/K/V `[H, N, 64]`)
kernel void vision_bidir_sdpa_d64_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisionSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BK = 32u;
    constexpr uint Q_PER_SG = 4u;
    uint h = tgid.z;
    if (h >= p.n_heads) {
        return;
    }

    size_t head_stride = size_t(p.seq_len) * 64u;
    const device bfloat* q_head = q + size_t(h) * head_stride;
    const device bfloat* k_head = k + size_t(h) * head_stride;
    const device bfloat* v_head = v + size_t(h) * head_stride;

    uint q_base = tgid.y * 32u + sg_id * Q_PER_SG;
    float2 q_reg[Q_PER_SG];
    float2 acc[Q_PER_SG];
    float m_max[Q_PER_SG];
    float l_sum[Q_PER_SG];
    bool valid[Q_PER_SG];

    for (uint r = 0u; r < Q_PER_SG; ++r) {
        uint qi = q_base + r;
        valid[r] = (qi < p.seq_len);
        acc[r] = float2(0.0f);
        m_max[r] = -1e30f;
        l_sum[r] = 0.0f;
        if (valid[r]) {
            size_t q_off = size_t(qi) * 64u;
            q_reg[r] = float2(float(q_head[q_off + lane]), float(q_head[q_off + 32u + lane]));
        } else {
            q_reg[r] = float2(0.0f);
        }
    }

    threadgroup bfloat sK[BK * 64u];
    threadgroup bfloat sV[BK * 64u];
    uint tid = sg_id * 32u + lane;
    bool has_any = false;

    for (uint k0 = 0u; k0 < p.seq_len; k0 += BK) {
        uint tile_len = min(BK, p.seq_len - k0);
        for (uint idx = tid; idx < BK * 16u; idx += 256u) {
            uint row = idx >> 4;
            uint col4 = (idx & 15u) << 2;
            if (row < tile_len) {
                size_t kv_off = size_t(k0 + row) * 64u + size_t(col4);
                *reinterpret_cast<threadgroup bfloat4*>(sK + row * 64u + col4) =
                    *reinterpret_cast<const device bfloat4*>(k_head + kv_off);
                *reinterpret_cast<threadgroup bfloat4*>(sV + row * 64u + col4) =
                    *reinterpret_cast<const device bfloat4*>(v_head + kv_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = 0u; ki < tile_len; ++ki) {
            uint row_off = ki * 64u;
            float2 kv = float2(float(sK[row_off + lane]), float(sK[row_off + 32u + lane]));
            float2 vv = float2(float(sV[row_off + lane]), float(sV[row_off + 32u + lane]));
            for (uint r = 0u; r < Q_PER_SG; ++r) {
                float dot_val = fma(q_reg[r].x, kv.x, q_reg[r].y * kv.y);
                float score = simd_sum(dot_val) * p.scale;
                float m_new = has_any ? max(m_max[r], score) : score;
                float alpha = has_any ? exp(m_max[r] - m_new) : 0.0f;
                float w = exp(score - m_new);
                l_sum[r] = fma(l_sum[r], alpha, w);
                m_max[r] = m_new;
                acc[r] = fma(acc[r], alpha, w * vv);
            }
            has_any = true;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < Q_PER_SG; ++r) {
        if (valid[r]) {
            float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
            size_t o_off = (size_t(q_base + r) * size_t(p.n_heads) + size_t(h)) * 64u;
            out[o_off + lane] = bfloat(acc[r].x * inv_l);
            out[o_off + 32u + lane] = bfloat(acc[r].y * inv_l);
        }
    }
}

kernel void vision_bidir_sdpa_general_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisionSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BK = 32u;
    uint h = tgid.z;
    if (h >= p.n_heads) {
        return;
    }
    uint q_idx = tgid.y * 8u + sg_id;
    bool active = (q_idx < p.seq_len);
    uint hd = p.head_dim;
    size_t head_stride = size_t(p.seq_len) * size_t(hd);
    const device bfloat* q_head = q + size_t(h) * head_stride;
    const device bfloat* k_head = k + size_t(h) * head_stride;
    const device bfloat* v_head = v + size_t(h) * head_stride;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        size_t q_off = size_t(q_idx) * size_t(hd);
        for (uint j = 0u; j < 4u; ++j) {
            uint c = lane + j * 32u;
            if (c < hd) {
                q_reg[j] = float(q_head[q_off + c]);
            }
        }
    }

    threadgroup bfloat sK[BK * 128u];
    threadgroup bfloat sV[BK * 128u];
    uint tid = sg_id * 32u + lane;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    bool has_any = false;

    for (uint k0 = 0u; k0 < p.seq_len; k0 += BK) {
        uint tile_len = min(BK, p.seq_len - k0);
        for (uint idx = tid; idx < tile_len * hd; idx += 256u) {
            uint row = idx / hd;
            uint col = idx % hd;
            size_t kv_off = size_t(k0 + row) * size_t(hd) + size_t(col);
            sK[row * hd + col] = k_head[kv_off];
            sV[row * hd + col] = v_head[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint ki = 0u; ki < tile_len; ++ki) {
                uint row_off = ki * hd;
                float dot_val = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uint c = lane + j * 32u;
                    if (c < hd) {
                        dot_val = fma(q_reg[j], float(sK[row_off + c]), dot_val);
                    }
                }
                float score = simd_sum(dot_val) * p.scale;
                float m_new = has_any ? max(m_max, score) : score;
                float alpha = has_any ? exp(m_max - m_new) : 0.0f;
                float w = exp(score - m_new);
                l_sum = fma(l_sum, alpha, w);
                m_max = m_new;
                has_any = true;
                for (uint j = 0u; j < 4u; ++j) {
                    uint c = lane + j * 32u;
                    if (c < hd) {
                        acc[j] = fma(acc[j], alpha, w * float(sV[row_off + c]));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        size_t o_off = (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(hd);
        for (uint j = 0u; j < 4u; ++j) {
            uint c = lane + j * 32u;
            if (c < hd) {
                out[o_off + c] = bfloat(acc[j] * inv_l);
            }
        }
    }
}

kernel void vision_pool_scale_bf16(
    const device bfloat* hidden [[buffer(0)]],
    const device float* std_bias [[buffer(1)]],
    const device float* std_scale [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisionPoolParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint soft_idx = gid.y;
    uint soft_w = p.patch_w / p.kernel_sz;
    uint soft_h = p.patch_h / p.kernel_sz;
    uint num_soft = soft_w * soft_h;
    if (d >= p.hidden_size || soft_idx >= num_soft) {
        return;
    }
    uint sx = soft_idx % soft_w;
    uint sy = soft_idx / soft_w;
    uint py0 = sy * p.kernel_sz;
    uint px0 = sx * p.kernel_sz;

    float sum = 0.0f;
    for (uint dy = 0u; dy < p.kernel_sz; ++dy) {
        for (uint dx = 0u; dx < p.kernel_sz; ++dx) {
            uint patch = (py0 + dy) * p.patch_w + (px0 + dx);
            sum += float(hidden[size_t(patch) * size_t(p.hidden_size) + size_t(d)]);
        }
    }
    float k2 = float(p.kernel_sz * p.kernel_sz);
    float pooled = float(bfloat(sum / k2)) * p.root_hidden;
    if (p.standardize != 0u) {
        pooled = (pooled - std_bias[d]) * std_scale[d];
    }
    out[size_t(soft_idx) * size_t(p.hidden_size) + size_t(d)] = bfloat(pooled);
}

// BF16 has only 65536 bit patterns. Map them to descending numerical order so
// truncation never rounds a k or nucleus boundary to an approximate logit bin.
struct GemmaSample { uint vocab, k; float cap, inv_temp, p, draw; };

inline uint gemma_rank(uint bits) {
    return (bits & 32768u) ? bits : (32767u - bits);
}

inline float gemma_score(uint rank, float cap) {
    uint bits = rank >= 32768u ? rank : 32767u - rank;
    return cap * tanh(as_type<float>(bits << 16) / cap);
}

kernel void gemma_clear(
    device uint* hist [[buffer(0)]],
    uint i [[thread_position_in_grid]]) {
    hist[i] = 0;
    hist[i + 65536] = 0xffffffffu;
}

kernel void gemma_count(
    device const ushort* logits [[buffer(0)]],
    device atomic_uint* hist [[buffer(1)]],
    constant GemmaSample& s [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i < s.vocab) {
        uint rank = gemma_rank(logits[i]);
        atomic_fetch_add_explicit(&hist[rank], 1u, memory_order_relaxed);
        atomic_fetch_min_explicit(&hist[65536 + rank], i, memory_order_relaxed);
    }
}

// One lane per consecutive block of 256 distinct BF16 values. Compute the
// exact top-k mass, round the nucleus up to a whole token, then draw by mass.
// Equal logits are ordered by token ID, including at both cutoffs.
kernel void gemma_sample(
    device const ushort* logits [[buffer(0)]],
    device const uint* hist [[buffer(1)]],
    device uint* out [[buffer(2)]],
    constant GemmaSample& s [[buffer(3)]],
    uint lane [[thread_position_in_grid]]) {
    threadgroup uint counts[256], first[256], selected, ordinal;
    threadgroup float masses[256], peak, target, total_mass;
    uint base = lane * 256;
    uint n = 0, best = 65536;
    for (uint j = base; j < base + 256; ++j) {
        uint c = hist[j];
        if (c && !n) best = j;
        n += c;
    }
    counts[lane] = n;
    first[lane] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        uint left = s.k, top = 65536;
        for (uint j = 0; j < 256; ++j) {
            top = min(top, first[j]);
            counts[j] = min(left, counts[j]);
            left -= counts[j];
        }
        peak = gemma_score(top, s.cap);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mass = 0;
    uint left = counts[lane];
    for (uint j = base; left && j < base + 256; ++j) {
        uint c = min(left, hist[j]);
        if (c) mass += float(c) * exp((gemma_score(j, s.cap) - peak) * s.inv_temp);
        left -= c;
    }
    masses[lane] = mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        float total = 0;
        for (uint j = 0; j < 256; ++j) total += masses[j];
        total_mass = total; target = total * s.p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0; pass < 2; ++pass) {
        if (!lane) {
            float before = 0, offset = 0;
            for (uint j = 0; j < 256; ++j) {
                if (masses[j] > 0) {
                    selected = j;
                    offset = before;
                    if (before + masses[j] >= target) break;
                }
                before += masses[j];
            }
            uint remain = counts[selected];
            uint start = first[selected];
            uint limit = selected * 256 + 256;
            for (uint j = start; remain && j < limit; ++j) {
                uint c = min(remain, hist[j]);
                if (!c) continue;
                remain -= c;
                float w = exp((gemma_score(j, s.cap) - peak) * s.inv_temp);
                if (w <= 0) break;
                selected = j;
                ordinal = c - 1;
                if (offset + float(c) * w >= target) {
                    float num = clamp(ceil((target - offset) / w), 1.0f, float(c));
                    ordinal = uint(num) - 1;
                    offset += num * w;
                    break;
                }
                offset += float(c) * w;
            }
            if (!pass) target = (s.p >= 1.0f ? total_mass : offset) * s.draw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The first token of a bin (including all unique scores) is already known.
    if (!ordinal) {
        if (!lane) out[0] = hist[65536 + selected];
        return;
    }
    uint begin = lane * ((s.vocab + 255) / 256);
    uint end = min(s.vocab, begin + (s.vocab + 255) / 256);
    n = 0;
    for (uint j = begin; j < end; ++j) n += uint(gemma_rank(logits[j]) == selected);
    counts[lane] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        uint skip = ordinal;
        for (uint j = 0; j < 256; ++j) {
            uint c = counts[j];
            counts[j] = skip;
            skip = skip >= c ? skip - c : 0xffffffffu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint skip = counts[lane];
    if (skip < n) {
        for (uint j = begin; j < end; ++j) {
            if (gemma_rank(logits[j]) == selected && skip-- == 0) {
                out[0] = j;
                break;
            }
        }
    }
}
