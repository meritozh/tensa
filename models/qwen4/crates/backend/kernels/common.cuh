// Shared CUDA prelude for the qwen4-rs kernels (clade:DES-439 §8).
//
// The CUDA kernels are line-by-line ports of crates/metal-runtime/shaders/*.metal, so this
// header provides the subset of the Metal Shading Language vocabulary they use: bf16/f16
// storage types with implicit float conversion, SIMD-group (warp) collectives, threadgroup
// position helpers, and the launch ABI shared with crates/backend-cuda/src/batch.rs.
//
// Launch ABI: every kernel's FIRST parameter is Q4_GRID_PARAM, which expands to two uint3
// parameters: q4_threads_per_grid (the exact Metal threads-per-grid, which matters for
// dispatch_threads launches whose last blocks are only partially inside the grid) and
// q4_block_offset (CUDA caps gridDim.y/z at 65535, so the launcher splits larger Metal grids into
// several launches and passes each launch's first block). They are followed by the Metal
// [[buffer(i)]] arguments in index order: device buffers as pointers, set_bytes uniforms by value.
//
// The grid-position helpers below are macros reading q4_block_offset / q4_threads_per_grid, so
// call them in the kernel body (like Metal attributes) and pass the values to helper functions;
// never read blockIdx directly.
//
// The loader concatenates this header with every kernel file into one NVRTC translation unit,
// so file-local helpers live in a per-file namespace and file-local macros are #undef'd.
#ifndef QWEN4_COMMON_CUH
#define QWEN4_COMMON_CUH

typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;
typedef signed char int8_t;
typedef unsigned char uint8_t;

#define Q4_GRID_PARAM const uint3 q4_threads_per_grid, const uint3 q4_block_offset
#define Q4_KERNEL extern "C" __global__ void
#define Q4_KERNEL_BOUNDS(MAX_THREADS, MIN_BLOCKS) \
    extern "C" __global__ __launch_bounds__(MAX_THREADS, MIN_BLOCKS) void

// NVRTC compiles without host headers, so <cmath>'s INFINITY is not available.
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

// Scalar storage types ------------------------------------------------------------------------

__device__ __forceinline__ float q4_bf16_to_f32(ushort bits) {
    return __uint_as_float(static_cast<uint>(bits) << 16);
}

// Round-to-nearest-even, NaN-preserving (matches Metal's float -> bfloat conversion).
__device__ __forceinline__ ushort q4_f32_to_bf16(float f) {
    uint u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<ushort>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<ushort>(u >> 16);
}

__device__ __forceinline__ float q4_f16_to_f32(ushort bits) {
    float f;
    asm("{ .reg .b16 h; mov.b16 h, %1; cvt.f32.f16 %0, h; }" : "=f"(f) : "h"(bits));
    return f;
}

__device__ __forceinline__ ushort q4_f32_to_f16(float f) {
    ushort bits;
    asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; mov.b16 %0, h; }" : "=h"(bits) : "f"(f));
    return bits;
}

// Metal bfloat: 16-bit storage, arithmetic in f32 through the implicit conversions.
struct bfloat {
    ushort bits;
    bfloat() = default;
    __device__ __forceinline__ bfloat(float f) : bits(q4_f32_to_bf16(f)) {}
    __device__ __forceinline__ operator float() const { return q4_bf16_to_f32(bits); }
};

// Metal half: 16-bit IEEE storage, arithmetic in f32 through the implicit conversions.
struct half {
    ushort bits;
    half() = default;
    __device__ __forceinline__ half(float f) : bits(q4_f32_to_f16(f)) {}
    __device__ __forceinline__ operator float() const { return q4_f16_to_f32(bits); }
};

// Thread / threadgroup positions (Metal attribute equivalents) --------------------------------

namespace q4_detail {
__device__ __forceinline__ uint3 block_position(const uint3 offset) {
    return make_uint3(offset.x + blockIdx.x, offset.y + blockIdx.y, offset.z + blockIdx.z);
}
__device__ __forceinline__ uint3 grid_position(const uint3 offset) {
    const uint3 b = block_position(offset);
    return make_uint3(b.x * blockDim.x + threadIdx.x, b.y * blockDim.y + threadIdx.y,
                      b.z * blockDim.z + threadIdx.z);
}
__device__ __forceinline__ uint3 group_count(const uint3 threads) {
    return make_uint3((threads.x + blockDim.x - 1u) / blockDim.x, (threads.y + blockDim.y - 1u) / blockDim.y,
                      (threads.z + blockDim.z - 1u) / blockDim.z);
}
__device__ __forceinline__ bool in_grid(const uint3 offset, const uint3 threads) {
    const uint3 p = grid_position(offset);
    return p.x < threads.x && p.y < threads.y && p.z < threads.z;
}
}  // namespace q4_detail

// Metal [[thread_position_in_grid]], [[threadgroup_position_in_grid]], [[threadgroups_per_grid]]
// and [[threads_per_grid]]; valid inside a Q4_KERNEL body.
#define thread_position_in_grid() q4_detail::grid_position(q4_block_offset)
#define threadgroup_position_in_grid() q4_detail::block_position(q4_block_offset)
#define threadgroups_per_grid() q4_detail::group_count(q4_threads_per_grid)
#define threads_per_grid() (q4_threads_per_grid)
// True when this thread lies inside the exact Metal grid (always true for dispatch_threadgroups).
#define q4_in_grid(grid) q4_detail::in_grid(q4_block_offset, (grid))

__device__ __forceinline__ uint3 thread_position_in_threadgroup() {
    return make_uint3(threadIdx.x, threadIdx.y, threadIdx.z);
}
__device__ __forceinline__ uint3 threads_per_threadgroup() {
    return make_uint3(blockDim.x, blockDim.y, blockDim.z);
}
__device__ __forceinline__ uint thread_index_in_threadgroup() {
    return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}
__device__ __forceinline__ uint thread_index_in_simdgroup() { return thread_index_in_threadgroup() & 31u; }
__device__ __forceinline__ uint simdgroup_index_in_threadgroup() { return thread_index_in_threadgroup() >> 5; }
__device__ __forceinline__ uint simdgroups_per_threadgroup() {
    return (blockDim.x * blockDim.y * blockDim.z + 31u) >> 5;
}

#define threadgroup_barrier_all() __syncthreads()
#define simdgroup_barrier_all() __syncwarp()

// SIMD-group (warp) collectives ---------------------------------------------------------------
// All 32 lanes of the warp must execute them, exactly like Metal's simd_* functions require every
// active lane: keep lanes alive with an "active" flag instead of returning early before a
// collective or a barrier.

#define Q4_FULL_MASK 0xffffffffu

template <typename T> __device__ __forceinline__ T simd_shuffle(T v, uint lane) {
    return __shfl_sync(Q4_FULL_MASK, v, static_cast<int>(lane));
}
template <typename T> __device__ __forceinline__ T simd_broadcast(T v, uint lane) {
    return __shfl_sync(Q4_FULL_MASK, v, static_cast<int>(lane));
}
template <typename T> __device__ __forceinline__ T simd_broadcast_first(T v) {
    return __shfl_sync(Q4_FULL_MASK, v, 0);
}
template <typename T> __device__ __forceinline__ T simd_shuffle_xor(T v, uint mask) {
    return __shfl_xor_sync(Q4_FULL_MASK, v, static_cast<int>(mask));
}
template <typename T> __device__ __forceinline__ T simd_shuffle_down(T v, uint delta) {
    return __shfl_down_sync(Q4_FULL_MASK, v, delta);
}
template <typename T> __device__ __forceinline__ T simd_shuffle_up(T v, uint delta) {
    return __shfl_up_sync(Q4_FULL_MASK, v, delta);
}
template <typename T> __device__ __forceinline__ T simd_sum(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(Q4_FULL_MASK, v, o);
    return v;
}
template <typename T> __device__ __forceinline__ T simd_max(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const T other = __shfl_xor_sync(Q4_FULL_MASK, v, o);
        v = other > v ? other : v;
    }
    return v;
}
template <typename T> __device__ __forceinline__ T simd_min(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const T other = __shfl_xor_sync(Q4_FULL_MASK, v, o);
        v = other < v ? other : v;
    }
    return v;
}
template <typename T> __device__ __forceinline__ T simd_prefix_inclusive_sum(T v) {
    const uint lane = thread_index_in_simdgroup();
#pragma unroll
    for (uint o = 1; o < 32; o <<= 1) {
        const T other = __shfl_up_sync(Q4_FULL_MASK, v, o);
        if (lane >= o) v += other;
    }
    return v;
}
template <typename T> __device__ __forceinline__ T simd_prefix_exclusive_sum(T v) {
    return simd_prefix_inclusive_sum(v) - v;
}
__device__ __forceinline__ uint simd_ballot(bool p) { return __ballot_sync(Q4_FULL_MASK, p); }
__device__ __forceinline__ bool simd_any(bool p) { return __any_sync(Q4_FULL_MASK, p) != 0; }
__device__ __forceinline__ bool simd_all(bool p) { return __all_sync(Q4_FULL_MASK, p) != 0; }

// Small math helpers shared by several kernel families ----------------------------------------

__device__ __forceinline__ float q4_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Affine-quantized (MLX layout) row dot products ---------------------------------------------
//
// Decode is a long chain of small matrix-vector products, so the kernels are bound by memory
// latency rather than bandwidth unless every lane keeps several wide loads in flight. These
// primitives give each lane a run of CW consecutive weights per step (a "chunk": 8, 12 or 16
// bytes), unroll U steps into straight-line code with masked tails (so the compiler can issue
// every load of a step up front), and let one warp split into 32 / LPR sub-groups that each own
// different rows (short rows such as K = 256 then still use the whole warp).
//
// Packing: weights are a little-endian bit stream, BITS bits each (MLX affine layout). A chunk
// starts at a multiple of CW weights, so it never straddles a quantization group (G is 64 or
// 128) and needs exactly one scale and one bias.
namespace q4q {

template <int BITS, uint CW> struct ChunkSpec {
    static constexpr uint BYTES = CW * BITS / 8;
    static_assert(BYTES == 8 || BYTES == 12 || BYTES == 16 || BYTES == 20, "chunk must be 8, 12, 16 or 20 bytes");
};

// Up to 20 raw bytes of one chunk. The fifth word is used by the native 5-bit path, while the
// extra zero words for 12-byte chunks let 6/3-bit extraction read one word past the last field.
struct Raw {
    uint w[5];
};

__device__ __forceinline__ uint ldg_u32(const uchar* p) { return __ldg(reinterpret_cast<const uint*>(p)); }

// Cache-global loads (bypass L1, read coherent L2): used by last-block atomic reductions so
// writes flushed by other blocks via __threadfence() are never shadowed by stale L1 lines.
__device__ __forceinline__ float q4_ldcg_f32(const float* p) {
    float v;
    asm("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint q4_ldcg_u32(const uint* p) {
    uint v;
    asm("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// Loads one chunk. 16- and 8-byte chunks use one vector load when the address allows it and fall
// back to 4-byte loads otherwise (rows are always 4-byte aligned: K is a multiple of 64).
template <int BITS, uint CW> __device__ __forceinline__ Raw load_raw(const uchar* p) {
    constexpr uint BYTES = ChunkSpec<BITS, CW>::BYTES;
    Raw r;
    const size_t addr = reinterpret_cast<size_t>(p);
    if constexpr (BYTES == 16) {
        if ((addr & 15u) == 0) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
            r.w[0] = v.x; r.w[1] = v.y; r.w[2] = v.z; r.w[3] = v.w; r.w[4] = 0u;
        } else {
            r.w[0] = ldg_u32(p); r.w[1] = ldg_u32(p + 4); r.w[2] = ldg_u32(p + 8); r.w[3] = ldg_u32(p + 12); r.w[4] = 0u;
        }
    } else if constexpr (BYTES == 8) {
        if ((addr & 7u) == 0) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
            r.w[0] = v.x; r.w[1] = v.y;
        } else {
            r.w[0] = ldg_u32(p); r.w[1] = ldg_u32(p + 4);
        }
        r.w[2] = 0u; r.w[3] = 0u; r.w[4] = 0u;
    } else if constexpr (BYTES == 20) {
        r.w[0] = ldg_u32(p); r.w[1] = ldg_u32(p + 4); r.w[2] = ldg_u32(p + 8);
        r.w[3] = ldg_u32(p + 12); r.w[4] = ldg_u32(p + 16);
    } else {
        r.w[0] = ldg_u32(p); r.w[1] = ldg_u32(p + 4); r.w[2] = ldg_u32(p + 8); r.w[3] = 0u; r.w[4] = 0u;
    }
    return r;
}

// Integer weight i of a chunk.
template <int BITS> __device__ __forceinline__ float weight_at(const Raw& r, uint i) {
    constexpr uint MASK = (1u << BITS) - 1u;
    if constexpr (BITS == 8 || BITS == 4) {
        constexpr uint PER_WORD = 32 / BITS;
        return static_cast<float>((r.w[i / PER_WORD] >> (BITS * (i % PER_WORD))) & MASK);
    } else {
        const uint bit = BITS * i;
        return static_cast<float>(__funnelshift_r(r.w[bit >> 5], r.w[(bit >> 5) + 1], bit & 31u) & MASK);
    }
}

// Partial dot of 8 weights starting at weight offset 8 * s8 inside r against xv[0..8], using four
// independent accumulators so Ampere's 4-cycle FMA latency stays hidden.
template <int BITS> __device__ __forceinline__ float dot8_raw(const Raw& r, uint s8, const float (&xv)[8]) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if constexpr (BITS == 4) {
        // Bit-exact IEEE-754 4-bit -> f32 unpack without `I2F` (`cvt.rn.f32.u32` runs at 1/4
        // FFMA throughput on Ampere) and with only 1 shift for all 8 nibbles:
        // `as_float(0x4B000000 | (q << s)) * 2^-s - (2^(23-s))` is bit-identical to `float(q)`.
        const uint lo = r.w[s8];
        const uint hi = lo >> 16;
        const float q0 = __uint_as_float(0x4B000000u | (lo & 0x000Fu)) - 8388608.0f;
        const float q1 = fmaf(__uint_as_float(0x4B000000u | (lo & 0x00F0u)), 0.0625f, -524288.0f);
        const float q2 = fmaf(__uint_as_float(0x4B000000u | (lo & 0x0F00u)), 0.00390625f, -32768.0f);
        const float q3 = fmaf(__uint_as_float(0x4B000000u | (lo & 0xF000u)), 0.000244140625f, -2048.0f);
        const float q4 = __uint_as_float(0x4B000000u | (hi & 0x000Fu)) - 8388608.0f;
        const float q5 = fmaf(__uint_as_float(0x4B000000u | (hi & 0x00F0u)), 0.0625f, -524288.0f);
        const float q6 = fmaf(__uint_as_float(0x4B000000u | (hi & 0x0F00u)), 0.00390625f, -32768.0f);
        const float q7 = fmaf(__uint_as_float(0x4B000000u | (hi & 0xF000u)), 0.000244140625f, -2048.0f);
        a0 = fmaf(q0, xv[0], a0);
        a1 = fmaf(q1, xv[1], a1);
        a2 = fmaf(q2, xv[2], a2);
        a3 = fmaf(q3, xv[3], a3);
        a0 = fmaf(q4, xv[4], a0);
        a1 = fmaf(q5, xv[5], a1);
        a2 = fmaf(q6, xv[6], a2);
        a3 = fmaf(q7, xv[7], a3);
    } else if constexpr (BITS == 8) {
        const uint w0 = r.w[2u * s8];
        const uint w1 = r.w[2u * s8 + 1u];
        a0 = fmaf(static_cast<float>((w0) & 0xFFu), xv[0], a0);
        a1 = fmaf(static_cast<float>((w0 >> 8) & 0xFFu), xv[1], a1);
        a2 = fmaf(static_cast<float>((w0 >> 16) & 0xFFu), xv[2], a2);
        a3 = fmaf(static_cast<float>((w0 >> 24) & 0xFFu), xv[3], a3);
        a0 = fmaf(static_cast<float>((w1) & 0xFFu), xv[4], a0);
        a1 = fmaf(static_cast<float>((w1 >> 8) & 0xFFu), xv[5], a1);
        a2 = fmaf(static_cast<float>((w1 >> 16) & 0xFFu), xv[6], a2);
        a3 = fmaf(static_cast<float>((w1 >> 24) & 0xFFu), xv[7], a3);
    } else {
        const uint base = s8 * 8u;
        a0 = fmaf(weight_at<BITS>(r, base + 0u), xv[0], a0);
        a1 = fmaf(weight_at<BITS>(r, base + 1u), xv[1], a1);
        a2 = fmaf(weight_at<BITS>(r, base + 2u), xv[2], a2);
        a3 = fmaf(weight_at<BITS>(r, base + 3u), xv[3], a3);
        a0 = fmaf(weight_at<BITS>(r, base + 4u), xv[4], a0);
        a1 = fmaf(weight_at<BITS>(r, base + 5u), xv[5], a1);
        a2 = fmaf(weight_at<BITS>(r, base + 6u), xv[6], a2);
        a3 = fmaf(weight_at<BITS>(r, base + 7u), xv[7], a3);
    }
    return (a0 + a1) + (a2 + a3);
}

// sum_i q_i * x_i over the chunk's integer weights, with four independent accumulators.
template <int BITS, uint CW> __device__ __forceinline__ float dot_raw(const Raw& r, const float (&x)[CW]) {
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint i = 0; i < CW; ++i) {
        a[i & 3u] = fmaf(weight_at<BITS>(r, i), x[i], a[i & 3u]);
    }
    return (a[0] + a[1]) + (a[2] + a[3]);
}

__device__ __forceinline__ float ldg_bf16(const bfloat* p) {
    return q4_bf16_to_f32(__ldg(reinterpret_cast<const ushort*>(p)));
}

// Activation source reading 8 bf16 values at a time (one 16-byte load when aligned, two 8-byte
// loads otherwise), keeping only 8 floats live in registers instead of CW (saves 8..24 regs/thread).
struct XBf16 {
    const bfloat* p;
    __device__ __forceinline__ float load8(uint k, float (&x)[8]) const {
        uint w[4];
        if ((reinterpret_cast<size_t>(p) & 15u) == 0) {
            const uint4 v = *reinterpret_cast<const uint4*>(p + k);
            w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        } else {
            const uint2* q = reinterpret_cast<const uint2*>(p + k);
            const uint2 a = q[0];
            const uint2 b = q[1];
            w[0] = a.x; w[1] = a.y; w[2] = b.x; w[3] = b.y;
        }
        float s = 0.0f;
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            x[2 * j] = __uint_as_float(w[j] << 16);
            x[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
            s += x[2 * j] + x[2 * j + 1];
        }
        return s;
    }
};

// Activation source over a 16-byte aligned f32 array (shared memory), read as two float4 loads.
struct XF32 {
    const float* p;
    __device__ __forceinline__ float load8(uint k, float (&x)[8]) const {
        const float4* q = reinterpret_cast<const float4*>(p + k);
        const float4 a = q[0];
        const float4 b = q[1];
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        return ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
    }
};

// Read-only global f32 activation source cached via __ldg (e.g. pre-SiLU HC weights in L1).
struct XF32Ldg {
    const float* p;
    __device__ __forceinline__ float load8(uint k, float (&x)[8]) const {
        const float4* q = reinterpret_cast<const float4*>(p + k);
        const float4 a = __ldg(q);
        const float4 b = __ldg(q + 1);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        return ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
    }
};

// One quantized row as seen by a lane: weight bytes, scales and biases of the row.
struct Row {
    const uchar* w;
    const bfloat* s;
    const bfloat* b;
};

// Builds the Row for row index `row` of a [rows, K] quantized matrix.
template <int BITS> __device__ __forceinline__ Row row_of(const uchar* w_q, const bfloat* scales, const bfloat* biases,
                                                          size_t row, uint K, uint g_shift) {
    const size_t n_groups = static_cast<size_t>(K >> g_shift);
    return Row{w_q + row * ((static_cast<size_t>(K) * BITS) >> 3), scales + row * n_groups, biases + row * n_groups};
}

// Per-lane partial dot products of NR rows with M activation vectors (M > 1 shares each weight
// load between tokens: MTP verify, small-M products): acc[r][m] += the terms of row r . x[m] owned
// by this lane (sub-lane `sl` of an LPR-lane sub-group). Reduce with subgroup_sum<LPR>.
//
// Each step first issues the weight, scale and bias loads of all U chunks, then reads the
// activations (cache-resident: every warp shares them) and computes, so a warp keeps NR * U
// independent DRAM loads in flight instead of exposing their latency chunk by chunk.
template <int BITS, uint CW, uint NR, uint M, uint U, uint LPR, class X>
__device__ __forceinline__ void rows_dot_multi(const Row (&rows)[NR], const X (&x)[M], uint K, uint g_shift, uint sl,
                                               float (&acc)[NR][M]) {
    constexpr uint STEP = LPR * CW;
    for (uint kb = 0; kb < K; kb += STEP * U) {
        Raw raw[U][NR];
        float sc[U][NR];
        float bi[U][NR];
        uint kk[U];
        bool valid[U];
#pragma unroll
        for (uint u = 0; u < U; ++u) {
            const uint k = kb + u * STEP + sl * CW;
            valid[u] = k < K;
            kk[u] = valid[u] ? k : 0u;  // in-bounds and branch-free; masked below
            const uint g = kk[u] >> g_shift;
            const size_t byte = (static_cast<size_t>(kk[u]) * BITS) >> 3;
#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                raw[u][r] = load_raw<BITS, CW>(rows[r].w + byte);
                sc[u][r] = ldg_bf16(rows[r].s + g);
                bi[u][r] = ldg_bf16(rows[r].b + g);
            }
        }
#pragma unroll
        for (uint u = 0; u < U; ++u) {
#pragma unroll
            for (uint m = 0; m < M; ++m) {
                float dot[NR];
#pragma unroll
                for (uint r = 0; r < NR; ++r) dot[r] = 0.0f;
                float xs = 0.0f;
#pragma unroll
                for (uint s8 = 0; s8 < CW / 8u; ++s8) {
                    float xv[8];
                    xs += x[m].load8(kk[u] + s8 * 8u, xv);
#pragma unroll
                    for (uint r = 0; r < NR; ++r) {
                        dot[r] += dot8_raw<BITS>(raw[u][r], s8, xv);
                    }
                }
#pragma unroll
                for (uint r = 0; r < NR; ++r) {
                    const float c = fmaf(dot[r], sc[u][r], xs * bi[u][r]);
                    acc[r][m] += valid[u] ? c : 0.0f;
                }
            }
        }
    }
}

// rows_dot_multi for a single activation vector: acc[r] += row r . x over this lane's terms.
template <int BITS, uint CW, uint NR, uint U, uint LPR, class X>
__device__ __forceinline__ void rows_dot(const Row (&rows)[NR], const X& x, uint K, uint g_shift, uint sl, float (&acc)[NR]) {
    const X xs[1] = {x};
    float a[NR][1];
#pragma unroll
    for (uint r = 0; r < NR; ++r) a[r][0] = acc[r];
    rows_dot_multi<BITS, CW, NR, 1, U, LPR>(rows, xs, K, g_shift, sl, a);
#pragma unroll
    for (uint r = 0; r < NR; ++r) acc[r] = a[r][0];
}

// Sum over the LPR lanes of an aligned sub-group (all 32 lanes must participate).
template <uint LPR> __device__ __forceinline__ float subgroup_sum(float v) {
#pragma unroll
    for (uint o = LPR / 2; o > 0; o >>= 1) {
        v += __shfl_xor_sync(Q4_FULL_MASK, v, o);
    }
    return v;
}

// Default chunk width per bit width: 16 bytes for 8/4-bit, 12 bytes for 6/3-bit.
template <int BITS> struct DefaultCw {
    static constexpr uint value = (BITS == 8 || BITS == 6) ? 16u : 32u;
};

// Chunks per row a full warp keeps in flight: enough to cover a 2048-wide row in one pass, capped
// to stay at or below 64 registers/thread (50% occupancy on Ampere): 8-bit 16-byte chunks hold 4
// words per chunk so cap at 4 chunks/lane across ROWS; narrower bit-widths cap at 8 chunks/lane.
template <int BITS, uint ROWS> struct WarpUnroll {
    static constexpr uint cover = 2048u / (32u * DefaultCw<BITS>::value);
    static constexpr uint budget = (BITS == 8) ? 4u : 8u;
    static constexpr uint cap = ROWS >= budget ? 1u : budget / ROWS;
    static constexpr uint value = cover < cap ? cover : cap;
};

}  // namespace q4q

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// SM80+ BF16 Tensor Core MMA & ldmatrix helpers for quantized tiled GEMM.
__device__ __forceinline__ uint q4_f32x2_to_bf16x2(float lo, float hi) {
    uint out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ uint q4_smem_addr(const void* ptr) {
    return static_cast<uint>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void q4_cp_async_16(void* smem_dst, const void* gmem_src, bool pred) {
    const uint addr = q4_smem_addr(smem_dst);
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(addr), "l"(gmem_src), "r"(src_bytes)
    );
}

__device__ __forceinline__ void q4_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void q4_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void q4_cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void q4_ldmatrix_x4(uint (&r)[4], const void* smem_ptr) {
    const uint addr = q4_smem_addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void q4_mma_m16n8k16_bf16(
    float (&d)[4],
    const uint (&a)[4],
    const uint (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}
#endif  // __CUDA_ARCH__ >= 800

#endif  // QWEN4_COMMON_CUH
