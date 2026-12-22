//! GPU kernel wrappers and [`StrandsDeciderBackend`] trait for `strands-decider`
//! (`clade:RFC-135`).
//!
//! Dense BF16 GEMM/GEMV is delegated directly to `tensa-ops` (`TENSA_OPS_METALLIB` on Metal 3/4
//! NAX; `TENSA_OPS_CUDA_BUNDLE` on CUDA SM80+ Tensor Cores), while Gemma 4 Decider's fused
//! QKV/PLE/SDPA/Vision kernels live in `gemma4_decider.{metal,cu}`.

use qwen4_rs_backend::{EmbedParams, Qwen4Backend, Qwen4Kernels};
use tensa_core::{
    Backend, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, Placement,
    Result as CoreResult,
};

use crate::params::{
    ClampParams, ElemParams, EmbedGatherParams, GatherRowsParams, GegluSplitParams,
    PleCombineParams, PrefixBidirSdpaParams, QNormRopeParams, QkvNormRopeSplitParams,
    ResidualAddRmsNormParams, RmsNormClampedParams, RmsNormParams, RmsNormResidualAddRmsNormParams,
    RmsNormResidualAddScaledNextNormParams, RmsNormResidualAddScaledParams, RopeParamsGpu,
    ScatterRowsParams, SharedPrefixSdpaParams, VisionGegluSplitParams, VisionPoolParams,
    VisionPosAddParams, VisionQkvSplitParams, VisionRope2dParams, VisionSdpaParams,
};

/// Backend extension loading both the Gemma 4 Decider kernel library and shared `tensa-ops`
/// dense BF16 GEMM/GEMV library on Metal and CUDA.
pub trait StrandsDeciderBackend: Backend + Qwen4Backend {
    /// Loads the crate's Gemma 4 Decider shader/kernel library on this GPU device.
    ///
    /// # Errors
    ///
    /// Propagates backend library load/compile errors.
    fn load_gemma4_decider_library(&self) -> CoreResult<Self::Library>;

    /// Loads the shared `tensa-ops` dense BF16 library (`TENSA_OPS_METALLIB` /
    /// `TENSA_OPS_CUDA_BUNDLE`) on this GPU device.
    ///
    /// # Errors
    ///
    /// Propagates backend library load/compile errors.
    fn load_tensa_ops_library(&self) -> CoreResult<Self::Library>;

    /// Returns `true` on NVIDIA CUDA backends (128x128 / 32x64 Tensor Core tile grids).
    #[must_use]
    fn is_cuda_backend(&self) -> bool {
        false
    }
}

#[cfg(target_os = "macos")]
mod metal_impl {
    use tensa_core::Result;
    use tensa_metal::{MetalContext, MetalLibrary};

    use super::StrandsDeciderBackend;

    include!(concat!(env!("OUT_DIR"), "/gemma4_decider_metallib.rs"));

    impl StrandsDeciderBackend for MetalContext {
        fn load_gemma4_decider_library(&self) -> Result<MetalLibrary> {
            self.load_tiered_library(&GEMMA4_DECIDER_METALLIB)
        }

        fn load_tensa_ops_library(&self) -> Result<MetalLibrary> {
            self.load_tiered_library(&tensa_ops::TENSA_OPS_METALLIB)
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use tensa_core::{CudaSourceBundle, Result};
    use tensa_cuda::{CudaContext, CudaLibrary};

    use super::StrandsDeciderBackend;

    /// Embedded Gemma 4 Decider CUDA kernel bundle compiled via NVRTC on first load using
    /// `tensa-ops`'s `common.cuh` ABI prelude.
    pub const GEMMA4_DECIDER_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
        name: "gemma4_decider.cu",
        prelude_name: "common.cuh",
        prelude: tensa_ops::TENSA_CUDA_PRELUDE,
        sources: &[(
            "gemma4_decider.cu",
            include_str!("../kernels/gemma4_decider.cu"),
        )],
    };

    impl StrandsDeciderBackend for CudaContext {
        fn load_gemma4_decider_library(&self) -> Result<CudaLibrary> {
            self.load_source_bundle(&GEMMA4_DECIDER_CUDA_BUNDLE)
        }

        fn load_tensa_ops_library(&self) -> Result<CudaLibrary> {
            self.load_source_bundle(&tensa_ops::TENSA_OPS_CUDA_BUNDLE)
        }

        fn is_cuda_backend(&self) -> bool {
            true
        }
    }
}

// One FP32 maximum, denominator and numerator vector per query head and split.
const MAX_SDPA_SPLITS: u32 = 128;
pub(crate) const SDPA_PARTIAL_BYTES: usize =
    8 * MAX_SDPA_SPLITS as usize * (512 + 2) * size_of::<f32>();

// One counter and one minimum token ID for every possible BF16 bit pattern.
pub(crate) const HISTOGRAM_BYTES: usize = (1 << 16) * 2 * size_of::<u32>();

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct GemmaSample {
    pub vocab: u32,
    pub k: u32,
    pub cap: f32,
    pub inv_temp: f32,
    pub p: f32,
    pub draw: f32,
}

/// Compiled GPU kernels for Gemma 4 Strands Decider v2 (text decoder + vision tower).
pub struct Gemma4DeciderKernels<B: Backend> {
    is_cuda: bool,
    quant: Qwen4Kernels<B>,
    // Shared `tensa-ops` dense BF16 GEMV/GEMM pipelines (Metal 4 NAX & CUDA SM80+ Tensor Cores)
    bf16_gemv: B::Kernel,
    bf16_gemv_nr2: Option<B::Kernel>,
    bf16_gemv_smallm: B::Kernel,
    bf16_gemm: B::Kernel,
    bf16_gemm_bm32_bn64: Option<B::Kernel>,
    bf16_gemm_bm64: Option<B::Kernel>,
    bf16_gemm_nax: Option<B::Kernel>,
    bf16_gemm_nax_bm64: Option<B::Kernel>,
    bf16_gemm_nax_bm32_bn32: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm32: Option<B::Kernel>,
    bf16_gemm_nax_bm16: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm16: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm8: Option<B::Kernel>,
    // Gemma 4 Decider model-specific fused kernels
    rmsnorm_bf16: B::Kernel,
    rmsnorm_clamped_bf16: B::Kernel,
    residual_add_rmsnorm_bf16: B::Kernel,
    rmsnorm_residual_add_rmsnorm_bf16: B::Kernel,
    rmsnorm_residual_add_scaled_bf16: B::Kernel,
    rmsnorm_residual_add_scaled_next_norm_bf16: B::Kernel,
    embed_gather_scaled_bf16: B::Kernel,
    ple_combine_bf16: B::Kernel,
    rope_half_bf16: B::Kernel,
    q_norm_rope_bf16: B::Kernel,
    qkv_norm_rope_split_bf16: B::Kernel,
    geglu_mul_bf16: B::Kernel,
    geglu_split_bf16: B::Kernel,
    clamp_bf16: B::Kernel,
    residual_add_scaled_bf16: B::Kernel,
    scale_inplace_bf16: B::Kernel,
    gather_rows_bf16: B::Kernel,
    sampler: [B::Kernel; 3],
    scatter_rows_bf16: B::Kernel,
    prefix_bidir_sdpa_bf16: B::Kernel,
    prefix_bidir_sdpa_mqa8_d256_tc_bf16: Option<B::Kernel>,
    prefix_bidir_sdpa_mqa8_d512_tc_bf16: Option<B::Kernel>,
    shared_prefix_sdpa_bf16: B::Kernel,
    shared_prefix_sdpa_gqa4_bf16: Option<B::Kernel>,
    shared_prefix_sdpa_split_bf16: Option<B::Kernel>,
    shared_prefix_sdpa_split_reduce_bf16: Option<B::Kernel>,
    shared_prefix_sdpa_mqa8_d256_tc_bf16: Option<B::Kernel>,
    shared_prefix_sdpa_mqa8_d512_tc_bf16: Option<B::Kernel>,
    // Gemma 4 Vision Tower kernels
    vision_patch_pos_add_bf16: B::Kernel,
    vision_qkv_clamp_norm_rope_split_bf16: B::Kernel,
    vision_geglu_clamped_split_bf16: B::Kernel,
    vision_rope_2d_bf16: B::Kernel,
    vision_bidir_sdpa_d64_nax_bf16: Option<B::Kernel>,
    vision_bidir_sdpa_d64_bf16: B::Kernel,
    vision_bidir_sdpa_general_bf16: B::Kernel,
    vision_pool_scale_bf16: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for Gemma4DeciderKernels<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4DeciderKernels")
            .field("is_cuda", &self.is_cuda)
            .field("has_nax_or_tc", &self.bf16_gemm_nax.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: StrandsDeciderBackend> Gemma4DeciderKernels<B> {
    /// Compiles/loads all Gemma 4 Decider + shared `tensa-ops` GPU kernels on `dev`.
    ///
    /// # Errors
    ///
    /// Propagates GPU library load or kernel lookup errors.
    pub fn load(dev: &B) -> CoreResult<Self> {
        let ops = dev.load_tensa_ops_library()?;
        let lib = dev.load_gemma4_decider_library()?;
        let quant = Qwen4Kernels::load(dev)?;
        let has_matrix_units = dev.caps().has_matrix_units;
        Ok(Self {
            is_cuda: dev.is_cuda_backend(),
            quant,
            bf16_gemv: ops.kernel("bf16_gemv")?,
            bf16_gemv_nr2: lib.kernel("bf16_gemv_nr2").ok(),
            bf16_gemv_smallm: ops.kernel("bf16_gemv_smallm")?,
            bf16_gemm: ops.kernel("bf16_gemm")?,
            bf16_gemm_bm32_bn64: ops.kernel("bf16_gemm_bm32_bn64").ok(),
            bf16_gemm_bm64: ops.kernel("bf16_gemm_bm64").ok(),
            bf16_gemm_nax: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax").ok())
                .flatten(),
            bf16_gemm_nax_bm64: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_bm64").ok())
                .flatten(),
            bf16_gemm_nax_bm32_bn32: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_bm32_bn32").ok())
                .flatten(),
            bf16_gemm_nax_splitk_bm32: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_splitk_bm32").ok())
                .flatten(),
            bf16_gemm_nax_bm16: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_bm16").ok())
                .flatten(),
            bf16_gemm_nax_splitk_bm16: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_splitk_bm16").ok())
                .flatten(),
            bf16_gemm_nax_splitk_bm8: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_splitk_bm8").ok())
                .flatten(),
            rmsnorm_bf16: lib.kernel("rmsnorm_bf16")?,
            rmsnorm_clamped_bf16: lib.kernel("rmsnorm_clamped_bf16")?,
            residual_add_rmsnorm_bf16: lib.kernel("residual_add_rmsnorm_bf16")?,
            rmsnorm_residual_add_rmsnorm_bf16: lib.kernel("rmsnorm_residual_add_rmsnorm_bf16")?,
            rmsnorm_residual_add_scaled_bf16: lib.kernel("rmsnorm_residual_add_scaled_bf16")?,
            rmsnorm_residual_add_scaled_next_norm_bf16: lib
                .kernel("rmsnorm_residual_add_scaled_next_norm_bf16")?,
            embed_gather_scaled_bf16: lib.kernel("embed_gather_scaled_bf16")?,
            ple_combine_bf16: lib.kernel("ple_combine_bf16")?,
            rope_half_bf16: lib.kernel("rope_half_bf16")?,
            q_norm_rope_bf16: lib.kernel("q_norm_rope_bf16")?,
            qkv_norm_rope_split_bf16: lib.kernel("qkv_norm_rope_split_bf16")?,
            geglu_mul_bf16: lib.kernel("geglu_mul_bf16")?,
            geglu_split_bf16: lib.kernel("geglu_split_bf16")?,
            clamp_bf16: lib.kernel("clamp_bf16")?,
            residual_add_scaled_bf16: lib.kernel("residual_add_scaled_bf16")?,
            scale_inplace_bf16: lib.kernel("scale_inplace_bf16")?,
            gather_rows_bf16: lib.kernel("gather_rows_bf16")?,
            sampler: [
                lib.kernel("gemma_clear")?,
                lib.kernel("gemma_count")?,
                lib.kernel("gemma_sample")?,
            ],
            scatter_rows_bf16: lib.kernel("scatter_rows_bf16")?,
            prefix_bidir_sdpa_bf16: lib.kernel("prefix_bidir_sdpa_bf16")?,
            prefix_bidir_sdpa_mqa8_d256_tc_bf16: has_matrix_units
                .then(|| lib.kernel("prefix_bidir_sdpa_mqa8_d256_tc_bf16").ok())
                .flatten(),
            prefix_bidir_sdpa_mqa8_d512_tc_bf16: has_matrix_units
                .then(|| lib.kernel("prefix_bidir_sdpa_mqa8_d512_tc_bf16").ok())
                .flatten(),
            shared_prefix_sdpa_bf16: lib.kernel("shared_prefix_sdpa_bf16")?,
            shared_prefix_sdpa_gqa4_bf16: lib.kernel("shared_prefix_sdpa_gqa4_bf16").ok(),
            shared_prefix_sdpa_split_bf16: lib.kernel("shared_prefix_sdpa_split_bf16").ok(),
            shared_prefix_sdpa_split_reduce_bf16: lib
                .kernel("shared_prefix_sdpa_split_reduce_bf16")
                .ok(),
            shared_prefix_sdpa_mqa8_d256_tc_bf16: has_matrix_units
                .then(|| lib.kernel("shared_prefix_sdpa_mqa8_d256_tc_bf16").ok())
                .flatten(),
            shared_prefix_sdpa_mqa8_d512_tc_bf16: has_matrix_units
                .then(|| lib.kernel("shared_prefix_sdpa_mqa8_d512_tc_bf16").ok())
                .flatten(),
            vision_patch_pos_add_bf16: lib.kernel("vision_patch_pos_add_bf16")?,
            vision_qkv_clamp_norm_rope_split_bf16: lib
                .kernel("vision_qkv_clamp_norm_rope_split_bf16")?,
            vision_geglu_clamped_split_bf16: lib.kernel("vision_geglu_clamped_split_bf16")?,
            vision_rope_2d_bf16: lib.kernel("vision_rope_2d_bf16")?,
            vision_bidir_sdpa_d64_nax_bf16: has_matrix_units
                .then(|| lib.kernel("vision_bidir_sdpa_d64_nax_bf16").ok())
                .flatten(),
            vision_bidir_sdpa_d64_bf16: lib.kernel("vision_bidir_sdpa_d64_bf16")?,
            vision_bidir_sdpa_general_bf16: lib.kernel("vision_bidir_sdpa_general_bf16")?,
            vision_pool_scale_bf16: lib.kernel("vision_pool_scale_bf16")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Encodes an affine-quantized matrix multiply using the shared Qwen4 3/4/6/8-bit kernels.
    ///
    /// # Errors
    /// Returns the backend error when the quantized dimensions or buffers are invalid.
    pub fn linear_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        weight: tensa_core::QuantView<'_, B>,
        out: B::View<'_>,
        rows: u32,
    ) -> CoreResult<()> {
        self.quant.qmv_or_qmm(batch, x, weight, out, rows)
    }

    /// Encodes the optional single-token quantized gate/up + GeGLU fusion.
    ///
    /// # Errors
    /// Returns the backend error when the quantized dimensions or buffers are invalid.
    pub fn linear_quantized_geglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        weight: tensa_core::QuantView<'_, B>,
        out: B::View<'_>,
    ) -> CoreResult<bool> {
        self.quant.qmv_geglu(batch, x, weight, out)
    }

    /// Encodes the optional single-token quantized PLE input-gate + GeGLU fusion.
    ///
    /// # Errors
    /// Returns the backend error when the quantized dimensions or buffers are invalid.
    pub fn linear_quantized_ple_geglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        weight: tensa_core::QuantView<'_, B>,
        ple_in: B::View<'_>,
        out: B::View<'_>,
    ) -> CoreResult<bool> {
        self.quant.qmv_ple_geglu(batch, x, weight, ple_in, out)
    }

    /// Encodes a quantized embedding lookup and applies the model embedding scale in place.
    ///
    /// # Errors
    /// Returns the backend error when the quantized dimensions or buffers are invalid.
    pub fn embed_lookup_quantized(
        &self,
        batch: &mut B::Batch,
        ids: B::View<'_>,
        weight: tensa_core::QuantView<'_, B>,
        out: B::View<'_>,
        rows: u32,
        scale: f32,
    ) -> CoreResult<()> {
        self.quant.embedding_tile(
            batch,
            ids,
            weight.w_q,
            weight.scales,
            weight.biases,
            B::reborrow(out),
            EmbedParams {
                s: rows,
                d: weight.in_dim,
                hc: 1,
                bits: weight.bits,
                g: weight.group_size,
            },
        )?;
        self.scale_inplace(batch, out, rows.saturating_mul(weight.in_dim), scale)
    }

    pub(crate) fn sample(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        token: B::View<'_>,
        params: GemmaSample,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.sampler[0])?;
        batch.set_buffer(0, hist)?;
        batch.dispatch_threadgroups((256, 1, 1), (256, 1, 1))?;
        batch.barrier()?;
        batch.set_kernel(&self.sampler[1])?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, hist)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threadgroups(((params.vocab as usize).div_ceil(256), 1, 1), (256, 1, 1))?;
        batch.barrier()?;
        batch.set_kernel(&self.sampler[2])?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, hist)?;
        batch.set_buffer(2, token)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Encodes a GPU argmax over BF16 logits and writes the token ID to a four-byte buffer.
    ///
    /// # Errors
    /// Returns the backend error when the vocabulary dimensions or buffers are invalid.
    pub fn argmax_bf16(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        token_id: B::View<'_>,
        vocab: u32,
    ) -> CoreResult<()> {
        self.quant.argmax_bf16(batch, logits, token_id, 1, vocab)
    }

    /// Encodes BF16 matrix multiply `out[m, n] = x[m, k] @ w[n, k]^T` via shared `tensa-ops`
    /// (Metal 4 NAX multi-tile + Split-K on Apple Silicon; SM80+ 146 TFLOPS Tensor Core on CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        m: u32,
        n: u32,
        k: u32,
    ) -> CoreResult<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let m_s = m as usize;
        let n_s = n as usize;
        let k_s = k as usize;
        let has_bias = 0_u32;

        if m_s == 1 {
            if let Some(nr2) = &self.bf16_gemv_nr2 {
                batch.set_kernel(nr2)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w)?;
                batch.set_buffer(2, out)?;
                batch.set_bytes(3, &k)?;
                batch.set_bytes(4, &n)?;
                return batch.dispatch_threadgroups((n_s.div_ceil(8), 1, 1), (128, 1, 1));
            }
            batch.set_kernel(&self.bf16_gemv)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, self.dummy_buf.view())?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &k)?;
            batch.set_bytes(5, &n)?;
            batch.set_bytes(6, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(4), 1, 1), (128, 1, 1));
        }
        if (2..=4).contains(&m_s) {
            batch.set_kernel(&self.bf16_gemv_smallm)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, self.dummy_buf.view())?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &m)?;
            batch.set_bytes(5, &k)?;
            batch.set_bytes(6, &n)?;
            batch.set_bytes(7, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(8), 1, 1), (128, 1, 1));
        }

        if self.is_cuda {
            if let Some(nax) = &self.bf16_gemm_nax
                && m_s >= 64
                && n_s >= 64
            {
                batch.set_kernel(nax)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w)?;
                batch.set_buffer(2, self.dummy_buf.view())?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &m)?;
                batch.set_bytes(5, &k)?;
                batch.set_bytes(6, &n)?;
                batch.set_bytes(7, &has_bias)?;
                return batch
                    .dispatch_threadgroups((n_s.div_ceil(128), m_s.div_ceil(128), 1), (256, 1, 1));
            }
            batch.set_kernel(&self.bf16_gemm)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, self.dummy_buf.view())?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &m)?;
            batch.set_bytes(5, &k)?;
            batch.set_bytes(6, &n)?;
            batch.set_bytes(7, &has_bias)?;
            return batch
                .dispatch_threadgroups((n_s.div_ceil(64), m_s.div_ceil(32), 1), (128, 1, 1));
        }

        // Apple Silicon Metal 4 NAX multi-tile + Split-K selection (matching `tensa-ops::metal`)
        if let Some(nax_32) = &self.bf16_gemm_nax {
            let (pso, grid) = if m_s <= 8
                && k_s >= 256
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm8
            {
                (p, (n_s.div_ceil(16), m_s.div_ceil(8), 1))
            } else if m_s <= 16
                && n_s <= 1024
                && k_s >= 512
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm16
            {
                (p, (n_s.div_ceil(16), m_s.div_ceil(16), 1))
            } else if m_s <= 16
                && let Some(p) = &self.bf16_gemm_nax_bm16
            {
                (p, (n_s.div_ceil(64), m_s.div_ceil(16), 1))
            } else if m_s <= 32
                && n_s <= 1024
                && k_s >= 512
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm32
            {
                (p, (n_s.div_ceil(16), m_s.div_ceil(32), 1))
            } else if m_s <= 32
                && n_s <= 4096
                && let Some(p) = &self.bf16_gemm_nax_bm32_bn32
            {
                (p, (n_s.div_ceil(32), m_s.div_ceil(32), 1))
            } else if m_s >= 64
                && n_s >= 64
                && let Some(p) = &self.bf16_gemm_nax_bm64
            {
                (p, (n_s.div_ceil(64), m_s.div_ceil(64), 1))
            } else {
                (nax_32, (n_s.div_ceil(64), m_s.div_ceil(32), 1))
            };
            batch.set_kernel(pso)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, self.dummy_buf.view())?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &m)?;
            batch.set_bytes(5, &k)?;
            batch.set_bytes(6, &n)?;
            batch.set_bytes(7, &has_bias)?;
            return batch.dispatch_threadgroups(grid, (128, 1, 1));
        }

        // Metal 2.4 / Metal 3 (`simdgroup_bfloat8x8` on Metal 3.1+, `simdgroup_float8x8` on Metal
        // 2.4)
        let (pso, grid) = if m_s >= 64
            && n_s >= 64
            && (m_s.is_multiple_of(64) || m_s % 64 > 32)
            && let Some(p) = &self.bf16_gemm_bm64
        {
            (p, (n_s.div_ceil(64), m_s.div_ceil(64), 1))
        } else if m_s >= 17
            && n_s >= 64
            && let Some(p) = &self.bf16_gemm_bm32_bn64
        {
            (p, (n_s.div_ceil(64), m_s.div_ceil(32), 1))
        } else {
            (&self.bf16_gemm, (n_s.div_ceil(32), m_s.div_ceil(32), 1))
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, self.dummy_buf.view())?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &m)?;
        batch.set_bytes(5, &k)?;
        batch.set_bytes(6, &n)?;
        batch.set_bytes(7, &has_bias)?;
        batch.dispatch_threadgroups(grid, (128, 1, 1))
    }

    /// Encodes Gemma 4 RMSNorm (weighted when `w` is `Some`, parameter-free `v_norm` when `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: Option<B::View<'_>>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
    ) -> CoreResult<()> {
        let params = RmsNormParams {
            s,
            d,
            has_weight: u32::from(w.is_some()),
            eps,
        };
        batch.set_kernel(&self.rmsnorm_bf16)?;
        batch.set_buffer(0, x)?;
        match w {
            Some(v) => batch.set_buffer(1, v)?,
            None => batch.set_buffer(1, self.dummy_buf.view())?,
        }
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes Gemma 4 RMSNorm with optional pre- and post-norm finite clamps (Vision Tower).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_clamped(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        params: RmsNormClampedParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.rmsnorm_clamped_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused `hidden = (hidden + delta) * scalar` + `out = RMSNorm(hidden, w, eps)`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add_rmsnorm(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
    ) -> CoreResult<()> {
        self.residual_add_rmsnorm_clamped(
            batch, hidden, delta, w, out, s, d, eps, scalar, -1e30, 1e30,
        )
    }

    /// Encodes fused `hidden = (hidden + delta) * scalar` + `out = clamp(RMSNorm(hidden, w, eps))`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add_rmsnorm_clamped(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
        out_lo: f32,
        out_hi: f32,
    ) -> CoreResult<()> {
        let params = ResidualAddRmsNormParams {
            s,
            d,
            eps,
            scalar,
            out_lo,
            out_hi,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.residual_add_rmsnorm_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_buffer(2, w)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused post-attention normalization, residual addition, and pre-feedforward
    /// normalization. The intermediate post-attention normalized row is kept in registers.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_residual_add_rmsnorm(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        post_weight: B::View<'_>,
        pre_weight: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = RmsNormResidualAddRmsNormParams {
            s,
            d,
            eps,
            scalar,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.rmsnorm_residual_add_rmsnorm_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_buffer(2, post_weight)?;
        batch.set_buffer(3, pre_weight)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused RMSNorm of a delta row followed by an in-place scaled residual addition.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_residual_add_scaled(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        weight: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = RmsNormResidualAddScaledParams { s, d, eps, scalar };
        batch.set_kernel(&self.rmsnorm_residual_add_scaled_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_buffer(2, weight)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes a fused RMSNorm delta update, residual write, and next-layer input RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_residual_add_scaled_next_norm(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        weight: B::View<'_>,
        next_weight: B::View<'_>,
        next_out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = RmsNormResidualAddScaledNextNormParams { s, d, eps, scalar };
        batch.set_kernel(&self.rmsnorm_residual_add_scaled_next_norm_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_buffer(2, weight)?;
        batch.set_buffer(3, next_weight)?;
        batch.set_buffer(4, next_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes scaled BF16 embedding table lookup.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_gather_scaled(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        table: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        vocab: u32,
        scale: f32,
    ) -> CoreResult<()> {
        let params = EmbedGatherParams { s, d, vocab, scale };
        batch.set_kernel(&self.embed_gather_scaled_bf16)?;
        batch.set_buffer(0, token_ids)?;
        batch.set_buffer(1, table)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (d as usize).min(256);
        batch.dispatch_threads((d as usize, s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes fused PLE projection scale + RMSNorm + token PLE combine + layer-major `[L, S, P]`
    /// transpose.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_combine(
        &self,
        batch: &mut B::Batch,
        ctx_ple: B::View<'_>,
        tok_ple: B::View<'_>,
        norm_w: B::View<'_>,
        out_layer_major: B::View<'_>,
        s: u32,
        num_layers: u32,
        ple_dim: u32,
        eps: f32,
        ctx_scale: f32,
    ) -> CoreResult<()> {
        let params = PleCombineParams {
            s,
            num_layers,
            ple_dim,
            eps,
            ctx_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(&self.ple_combine_bf16)?;
        batch.set_buffer(0, ctx_ple)?;
        batch.set_buffer(1, tok_ple)?;
        batch.set_buffer(2, norm_w)?;
        batch.set_buffer(3, out_layer_major)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((1, num_layers as usize, s as usize), (256, 1, 1))
    }

    /// Encodes in-place half-rotated RoPE on `[S, H, D]` using `pos_ids[s]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_half(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        s: u32,
        heads: u32,
        head_dim: u32,
    ) -> CoreResult<()> {
        let params = RopeParamsGpu {
            s,
            heads,
            head_dim,
            _pad: 0,
        };
        batch.set_kernel(&self.rope_half_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, pos_ids)?;
        batch.set_buffer(2, cos_tbl)?;
        batch.set_buffer(3, sin_tbl)?;
        batch.set_bytes(4, &params)?;
        let half_d = (head_dim / 2) as usize;
        batch.dispatch_threads(
            (half_d, heads as usize, s as usize),
            (half_d.min(128), 1, 1),
        )
    }

    /// Encodes per-head RMSNorm and RoPE in one pass for KV-shared Q projections.
    #[allow(clippy::too_many_arguments)]
    pub fn q_norm_rope(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        q_norm_w: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        s: u32,
        heads: u32,
        head_dim: u32,
        eps: f32,
    ) -> CoreResult<()> {
        let params = QNormRopeParams {
            s,
            heads,
            head_dim,
            eps,
        };
        batch.set_kernel(&self.q_norm_rope_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, pos_ids)?;
        batch.set_buffer(3, cos_tbl)?;
        batch.set_buffer(4, sin_tbl)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((heads as usize, s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused QKV split + per-head `q_norm` / `k_norm` / `v_norm` + RoPE on Q & K.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_norm_rope_split(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out: B::View<'_>,
        k_out: B::View<'_>,
        v_out: B::View<'_>,
        params: QkvNormRopeSplitParams,
    ) -> CoreResult<()> {
        let total_heads = params.n_heads
            + if params.k_eq_v != 0 {
                params.kv_heads
            } else {
                2 * params.kv_heads
            };
        batch.set_kernel(&self.qkv_norm_rope_split_bf16)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, pos_ids)?;
        batch.set_buffer(4, cos_tbl)?;
        batch.set_buffer(5, sin_tbl)?;
        batch.set_buffer(6, q_out)?;
        batch.set_buffer(7, k_out)?;
        batch.set_buffer(8, v_out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((total_heads as usize, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes `out[i] = gelu_pytorch_tanh(gate[i]) * up[i]`.
    pub fn geglu_mul(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: u32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar: 1.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.geglu_mul_bf16)?;
        batch.set_buffer(0, gate)?;
        batch.set_buffer(1, up)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes fused split GeGLU reading `[m, 2 * inter]` gate+up projection -> `[m, inter]`.
    pub fn geglu_split(
        &self,
        batch: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        m: u32,
        inter: u32,
    ) -> CoreResult<()> {
        let params = GegluSplitParams {
            m,
            inter,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.geglu_split_bf16)?;
        batch.set_buffer(0, gate_up)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (inter as usize).min(256);
        batch.dispatch_threads((inter as usize, m as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes elementwise BF16 clamp `out[i] = clamp(x[i], lo, hi)`.
    pub fn clamp_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        out: B::View<'_>,
        count: u32,
        lo: f32,
        hi: f32,
    ) -> CoreResult<()> {
        let params = ClampParams {
            count,
            lo,
            hi,
            _pad: 0,
        };
        batch.set_kernel(&self.clamp_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes `hidden[i] = (hidden[i] + delta[i]) * scalar`.
    pub fn residual_add_scaled(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        count: u32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.residual_add_scaled_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes `x[i] *= scalar` in place.
    pub fn scale_inplace(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        count: u32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.scale_inplace_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_bytes(1, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes row gather across `num_slices` slices (`1` for `hidden`, `num_layers` for PLE).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        row_indices: B::View<'_>,
        dst: B::View<'_>,
        num_rows: u32,
        width: u32,
        num_slices: u32,
        src_layer_stride: u32,
        dst_layer_stride: u32,
    ) -> CoreResult<()> {
        let params = GatherRowsParams {
            num_rows,
            width,
            src_layer_stride,
            dst_layer_stride,
        };
        batch.set_kernel(&self.gather_rows_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, row_indices)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (width as usize).min(256);
        batch.dispatch_threads(
            (width as usize, num_rows as usize, num_slices as usize),
            (tg_x, 1, 1),
        )
    }

    /// Encodes GPU row scatter (`dst[dst_row_offset + r, d] = src[r, d]`).
    pub fn scatter_rows(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        num_rows: u32,
        width: u32,
        dst_row_offset: u32,
    ) -> CoreResult<()> {
        let params = ScatterRowsParams {
            num_rows,
            width,
            dst_row_offset,
            _pad: 0,
        };
        batch.set_kernel(&self.scatter_rows_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (width as usize).min(256);
        batch.dispatch_threads((width as usize, num_rows as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes zero-barrier L1-cached GQA-native `prefix_bidir` SDPA (`StateSplit` or full).
    #[allow(clippy::too_many_arguments)]
    pub fn prefix_bidir_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        params: PrefixBidirSdpaParams,
    ) -> CoreResult<()> {
        if self.is_cuda && params.causal == 0 && params.n_heads == 8 && params.kv_heads == 1 {
            let tc_kernel = match params.head_dim {
                256 => self.prefix_bidir_sdpa_mqa8_d256_tc_bf16.as_ref(),
                512 => self.prefix_bidir_sdpa_mqa8_d512_tc_bf16.as_ref(),
                _ => None,
            };
            if let Some(k_tc) = tc_kernel {
                batch.set_kernel(k_tc)?;
                batch.set_buffer(0, q)?;
                batch.set_buffer(1, k)?;
                batch.set_buffer(2, v)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &params)?;
                return batch.dispatch_threadgroups((1, params.q_len as usize, 1), (128, 1, 1));
            }
        }
        batch.set_kernel(&self.prefix_bidir_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k)?;
        batch.set_buffer(2, v)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups(
            (
                1,
                (params.q_len as usize).div_ceil(4),
                params.n_heads as usize,
            ),
            (32, 4, 1),
        )
    }

    /// Encodes zero-barrier L1-cached multi-question shared-prefix bidirectional SDPA.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_prefix_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        k_q: B::View<'_>,
        v_q: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        out: B::View<'_>,
        params: SharedPrefixSdpaParams,
    ) -> CoreResult<()> {
        if self.is_cuda && params.causal == 0 && params.n_heads == 8 && params.kv_heads == 1 {
            let tc_kernel = match params.head_dim {
                256 => self.shared_prefix_sdpa_mqa8_d256_tc_bf16.as_ref(),
                512 => self.shared_prefix_sdpa_mqa8_d512_tc_bf16.as_ref(),
                _ => None,
            };
            if let Some(k_tc) = tc_kernel {
                batch.set_kernel(k_tc)?;
                batch.set_buffer(0, q)?;
                batch.set_buffer(1, k_state)?;
                batch.set_buffer(2, v_state)?;
                batch.set_buffer(3, k_q)?;
                batch.set_buffer(4, v_q)?;
                batch.set_buffer(5, q_owner)?;
                batch.set_buffer(6, q_starts)?;
                batch.set_buffer(7, q_lens)?;
                batch.set_buffer(8, out)?;
                batch.set_bytes(9, &params)?;
                return batch
                    .dispatch_threadgroups((1, params.total_q_tokens as usize, 1), (128, 1, 1));
            }
        }
        if params.n_heads == 8
            && matches!(params.kv_heads, 1 | 2)
            && matches!(params.head_dim, 256 | 512)
            && let Some(kernel) = &self.shared_prefix_sdpa_gqa4_bf16
        {
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k_state)?;
            batch.set_buffer(2, v_state)?;
            batch.set_buffer(3, k_q)?;
            batch.set_buffer(4, v_q)?;
            batch.set_buffer(5, q_owner)?;
            batch.set_buffer(6, q_starts)?;
            batch.set_buffer(7, q_lens)?;
            batch.set_buffer(8, out)?;
            batch.set_bytes(9, &params)?;
            let (kv_grid, simdgroups) = if params.kv_heads == 1 {
                (1_usize, 8_usize)
            } else {
                (2_usize, 4_usize)
            };
            return batch.dispatch_threadgroups(
                (1, params.total_q_tokens as usize, kv_grid),
                (32, simdgroups, 1),
            );
        }
        batch.set_kernel(&self.shared_prefix_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k_state)?;
        batch.set_buffer(2, v_state)?;
        batch.set_buffer(3, k_q)?;
        batch.set_buffer(4, v_q)?;
        batch.set_buffer(5, q_owner)?;
        batch.set_buffer(6, q_starts)?;
        batch.set_buffer(7, q_lens)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups(
            (
                1,
                (params.total_q_tokens as usize).div_ceil(4),
                params.n_heads as usize,
            ),
            (32, 4, 1),
        )
    }

    /// Encodes split-KV decode attention and its FP32 partial reduction when the Metal library
    /// provides the specialized kernels. The split path is limited to one-token Gemma MQA/GQA
    /// decode because that is the regime where a single attention threadgroup underutilizes a
    /// wide Apple GPU. Returns `false` when the portable path should be used.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_prefix_sdpa_split(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        k_q: B::View<'_>,
        v_q: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        out: B::View<'_>,
        partial: B::View<'_>,
        params: SharedPrefixSdpaParams,
    ) -> CoreResult<bool> {
        let Some(split_kernel) = &self.shared_prefix_sdpa_split_bf16 else {
            return Ok(false);
        };
        let Some(reduce_kernel) = &self.shared_prefix_sdpa_split_reduce_bf16 else {
            return Ok(false);
        };
        if self.is_cuda
            || params.total_q_tokens != 1
            || params.n_heads != 8
            || !matches!(params.kv_heads, 1 | 2)
            || !matches!(params.head_dim, 256 | 512)
        {
            return Ok(false);
        }
        // Keep the serial online softmax loop short. Only the cached prefix length is
        // known on the host, so partition the actual masked range in the shader.
        let keys = if params.sliding_window == 0 {
            params.state_len
        } else {
            params.state_len.min(params.sliding_window)
        };
        let splits = keys.div_ceil(16).clamp(8, MAX_SDPA_SPLITS);
        batch.set_kernel(split_kernel)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k_state)?;
        batch.set_buffer(2, v_state)?;
        batch.set_buffer(3, k_q)?;
        batch.set_buffer(4, v_q)?;
        batch.set_buffer(5, q_owner)?;
        batch.set_buffer(6, q_starts)?;
        batch.set_buffer(7, q_lens)?;
        batch.set_buffer(8, partial)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((1, 8, splits as usize), (32, 1, 1))?;

        batch.set_kernel(reduce_kernel)?;
        batch.set_buffer(0, partial)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &params)?;
        batch.set_bytes(3, &splits)?;
        batch.dispatch_threadgroups((8, 1, 1), (256, 1, 1))?;
        Ok(true)
    }

    /// Encodes fused Vision Tower QKV output-clamp + per-head norm + 2D RoPE + split.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_qkv_clamp_norm_rope_split(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        inv_freq: B::View<'_>,
        q_out: B::View<'_>,
        k_out: B::View<'_>,
        v_out: B::View<'_>,
        params: VisionQkvSplitParams,
    ) -> CoreResult<()> {
        let num_patches = (params.patch_w as usize) * (params.patch_h as usize);
        batch.set_kernel(&self.vision_qkv_clamp_norm_rope_split_bf16)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, inv_freq)?;
        batch.set_buffer(4, q_out)?;
        batch.set_buffer(5, k_out)?;
        batch.set_buffer(6, v_out)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups((params.heads as usize, num_patches, 1), (32, 3, 1))
    }

    /// Encodes fused Vision Tower split-GeGLU with gate/up output clamps + down_proj input clamp.
    pub fn vision_geglu_clamped_split(
        &self,
        batch: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        params: VisionGegluSplitParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.vision_geglu_clamped_split_bf16)?;
        batch.set_buffer(0, gate_up)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (params.inter as usize).min(256);
        batch.dispatch_threads((params.inter as usize, params.m as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes Gemma 4 ViT 2D patch position embedding addition.
    pub fn vision_patch_pos_add(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        pos_table: B::View<'_>,
        params: VisionPosAddParams,
    ) -> CoreResult<()> {
        let num_patches = (params.patch_w as usize) * (params.patch_h as usize);
        let d = params.hidden_size as usize;
        batch.set_kernel(&self.vision_patch_pos_add_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, pos_table)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((d, num_patches, 1), (d.min(256), 1, 1))
    }

    /// Encodes Gemma 4 ViT 2D axial RoPE in place on `[N, H, D_h]`.
    pub fn vision_rope_2d(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        inv_freq: B::View<'_>,
        params: VisionRope2dParams,
    ) -> CoreResult<()> {
        let quarter = (params.head_dim / 4) as usize;
        let num_patches = (params.patch_w as usize) * (params.patch_h as usize);
        batch.set_kernel(&self.vision_rope_2d_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, inv_freq)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads(
            (quarter, params.heads as usize, num_patches),
            (quarter.min(64), 1, 1),
        )
    }

    /// Encodes hardware-accelerated FlashAttention-2 bidirectional ViT SDPA:
    /// - Metal 4 NAX (`BQ=32`, `mpp::tensor_ops::matmul2d`) / CUDA SM80+ Tensor Core (`BQ=64`,
    ///   `mma.sync.aligned.m16n8k16`) when `head_dim == 64`
    /// - Portable tiled fallback otherwise (`head_dim == 64` or general `head_dim <= 128`).
    #[allow(clippy::too_many_arguments)]
    pub fn vision_bidir_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        params: VisionSdpaParams,
    ) -> CoreResult<()> {
        if params.head_dim == 64
            && let Some(nax) = &self.vision_bidir_sdpa_d64_nax_bf16
        {
            let bq = if self.is_cuda { 64 } else { 32 };
            batch.set_kernel(nax)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            return batch.dispatch_threadgroups(
                (
                    1,
                    (params.seq_len as usize).div_ceil(bq),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            );
        }
        if params.head_dim == 64 {
            batch.set_kernel(&self.vision_bidir_sdpa_d64_bf16)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            batch.dispatch_threadgroups(
                (
                    1,
                    (params.seq_len as usize).div_ceil(32),
                    params.n_heads as usize,
                ),
                (32, 8, 1),
            )
        } else {
            batch.set_kernel(&self.vision_bidir_sdpa_general_bf16)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            batch.dispatch_threadgroups(
                (
                    1,
                    (params.seq_len as usize).div_ceil(8),
                    params.n_heads as usize,
                ),
                (32, 8, 1),
            )
        }
    }

    /// Encodes Gemma 4 ViT `k x k` spatial average pooler + `sqrt(hidden_size)` + optional
    /// standardization.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_pool_scale(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        std_bias: Option<B::View<'_>>,
        std_scale: Option<B::View<'_>>,
        out: B::View<'_>,
        params: VisionPoolParams,
    ) -> CoreResult<()> {
        let soft_w = (params.patch_w / params.kernel) as usize;
        let soft_h = (params.patch_h / params.kernel) as usize;
        let num_soft = soft_w * soft_h;
        let d = params.hidden_size as usize;
        batch.set_kernel(&self.vision_pool_scale_bf16)?;
        batch.set_buffer(0, hidden)?;
        match std_bias {
            Some(b) => batch.set_buffer(1, b)?,
            None => batch.set_buffer(1, self.dummy_buf.view())?,
        }
        match std_scale {
            Some(s) => batch.set_buffer(2, s)?,
            None => batch.set_buffer(2, self.dummy_buf.view())?,
        }
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((d, num_soft, 1), (d.min(256), 1, 1))
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn gpu_sampling_matches_softcapped_nucleus() -> Result<(), Box<dyn std::error::Error>> {
    use half::bf16;
    use tensa_metal::MetalContext;
    let dev = MetalContext::new()?;
    let kernels = Gemma4DeciderKernels::load(&dev)?;
    let values = [-1.0_f32, 4.0, 2.0, 2.0, 0.0];
    let logits = dev.buffer_from_slice(&values.map(bf16::from_f32))?;
    let hist = dev.alloc_buffer(HISTOGRAM_BYTES, Placement::Device)?;
    let token = dev.buffer_from_slice(&[0_u32])?;
    for (cap, temp, k, p) in [
        (1.0_f32, 1.0_f32, 5_u32, 0.95_f32),
        (30., 0.7, 5, 0.95),
        (1., 2., 2, 1.),
        (1., 1., 3, 0.5),
        (30., 1., 1, 0.),
        (1., 3., 5, 1.),
    ] {
        let mut ranked = vec![1_usize, 2, 3, 4, 0];
        ranked.truncate(k as usize);
        let weight = |i: usize| ((values[i] / cap).tanh() * cap / temp).exp();
        let target = p * ranked.iter().map(|&i| weight(i)).sum::<f32>();
        let mut sum = 0.;
        for (n, &i) in ranked.iter().enumerate() {
            sum += weight(i);
            if sum >= target {
                ranked.truncate(n + 1);
                break;
            }
        }
        for draw in [0.0_f32, 0.34, 0.62, 0.85, 0.999] {
            let mut batch = dev.begin_batch()?;
            kernels.sample(
                &mut batch,
                logits.view(),
                hist.view(),
                token.view(),
                GemmaSample {
                    vocab: 5,
                    k,
                    cap,
                    inv_temp: temp.recip(),
                    p,
                    draw,
                },
            )?;
            batch.commit_and_wait()?;
            let mut mass = 0.;
            let expected = ranked.iter().copied().find(|&i| {
                mass += weight(i);
                mass >= draw * sum
            });
            assert_eq!(Some(token.read_scalar::<u32>(0)? as usize), expected);
        }
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn split_decode_matches_reference_sdpa() -> Result<(), Box<dyn std::error::Error>> {
    use half::bf16;
    use tensa_metal::MetalContext;

    let dev = MetalContext::new()?;
    let mut kernels = Gemma4DeciderKernels::load(&dev)?;
    // Force the portable reference, bypassing the separate GQA prefill optimization.
    kernels.shared_prefix_sdpa_gqa4_bf16 = None;
    let partial = dev.alloc_buffer(SDPA_PARTIAL_BYTES, Placement::Device)?;
    let zero = dev.buffer_from_slice(&[0_u32])?;
    let lens = dev.buffer_from_slice(&[17_u32])?;
    let mut seed = 42_u32;
    let mut data = |len: usize| {
        let values: Vec<_> = (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bf16::from_f32(f32::from(seed.to_be_bytes()[0]) / 256.0 - 0.5)
            })
            .collect();
        dev.buffer_from_slice(&values)
    };
    for head_dim in [256, 512] {
        for kv_heads in [1, 2] {
            let width = (head_dim * kv_heads) as usize;
            let count = 8 * head_dim as usize;
            let q = data(count)?;
            let k = data(32768 * width)?;
            let v = data(32768 * width)?;
            let tail_k = data(17 * width)?;
            let tail_v = data(17 * width)?;
            let reference = dev.alloc_buffer(count * 2, Placement::Host)?;
            let actual = dev.alloc_buffer(count * 2, Placement::Host)?;
            for (state_len, sliding_window) in
                [(32, 0), (512, 512), (4096, 0), (8192, 0), (32768, 0)]
            {
                let params = SharedPrefixSdpaParams {
                    total_q_tokens: 1,
                    state_len,
                    n_heads: 8,
                    kv_heads,
                    head_dim,
                    scale: 1.0,
                    state_start: 0,
                    q_base: state_len,
                    causal: 1,
                    sliding_window,
                    query_from_owner: 1,
                };
                let mut batch = dev.begin_batch()?;
                kernels.shared_prefix_sdpa(
                    &mut batch,
                    q.view(),
                    k.view(),
                    v.view(),
                    tail_k.view(),
                    tail_v.view(),
                    zero.view(),
                    zero.view(),
                    lens.view(),
                    reference.view(),
                    params,
                )?;
                assert!(kernels.shared_prefix_sdpa_split(
                    &mut batch,
                    q.view(),
                    k.view(),
                    v.view(),
                    tail_k.view(),
                    tail_v.view(),
                    zero.view(),
                    zero.view(),
                    lens.view(),
                    actual.view(),
                    partial.view(),
                    params,
                )?);
                batch.commit_and_wait()?;
                let mut expected = vec![bf16::ZERO; count];
                let mut observed = vec![bf16::ZERO; count];
                reference.read_into(&mut expected)?;
                actual.read_into(&mut observed)?;
                let (mut max_err, mut dot, mut xx, mut yy) = (0.0_f64, 0.0, 0.0, 0.0);
                for (x, y) in expected.iter().zip(&observed) {
                    let (x, y) = (x.to_f64(), y.to_f64());
                    max_err = max_err.max((x - y).abs());
                    dot += x * y;
                    xx += x * x;
                    yy += y * y;
                }
                let cosine = dot / (xx * yy).sqrt();
                assert!(
                    max_err <= 0.002 && cosine >= 0.99999,
                    "{params:?}: max error {max_err}, cosine {cosine}"
                );
            }
        }
    }
    Ok(())
}
