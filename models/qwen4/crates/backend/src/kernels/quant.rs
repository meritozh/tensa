//! Affine quantized linear projection launcher (`clade:DES-398` Phase M0, `clade:DES-439`):
//! - `M == 1`: `qmv_affine_{3,4,6,8}b` / `qmv_narrow_{3,4,6,8}b` matrix-vector kernels
//! - `2 <= M <= 8`: weight-reusing `qmm_m{2,3,4}_*` / `qmm_small_m_*` kernels
//! - `1 <= M <= 4` on narrow shapes, on backends that split those rows across SIMD groups:
//!   `qmv_splitk_*` / `qmm_splitk_m{2,3,4}_*`, chosen by shape alone so every `M` sums each token
//!   in the same order (MTP verification stays bit-identical to single-token decode)
//! - `M >= 9`: `qmm_tiled_{3,4,6,8}b` 64x64 tiled GEMM (hardware matrix units where the backend has
//!   them)

use tensa_core::{
    Backend, BackendError, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary, Placement,
    QuantView, Result,
};

use crate::qwen4_backend::LaunchTuning;

/// Uniform parameter block of the quantized matmul kernels (`QuantParams`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct QuantParams {
    m: u32,
    n: u32,
    k: u32,
    g: u32,
}

/// Extended uniform parameter block for SM80+ continuous-batching Tensor Core QMM.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct QuantSplitParams {
    m: u32,
    n: u32,
    k: u32,
    g: u32,
    split_k: u32,
}

/// Maximum number of `(tile_id, split)` FP32 accumulators backed by `tc_partial`
/// (`1024 * 32 * 16 * 4 = 2 MiB`).
const TC_SPLIT_K_MAX_TILE_SPLITS: usize = 1024;
/// Maximum number of output tiles tracked by `tc_done` (`N <= 2048` -> `<= 128` tiles of 16 cols).
const TC_SPLIT_K_MAX_TILES: usize = 128;

/// SM80+ continuous-batching Tensor Core QMM kernels and Split-K reduction workspace.
#[derive(Debug)]
struct TcCbKernels<B: Backend> {
    k16: [B::Kernel; 5],
    k32: [B::Kernel; 5],
    wide16: [B::Kernel; 5],
    wide32: [B::Kernel; 5],
    partial: B::Buffer,
    done: B::Buffer,
}

/// Metal 4 NAX tight-M continuous-batching QMM kernels (`BM=8/16`, wide `BN=64` & narrow `BN=16`).
#[derive(Debug)]
struct NaxCbKernels<B: Backend> {
    wide8: [B::Kernel; 5],
    wide16: [B::Kernel; 5],
    narrow8: [B::Kernel; 5],
    narrow16: [B::Kernel; 5],
}

/// Kernels for every affine quantized matmul regime (`3/4/5/6/8-bit`).
#[derive(Debug)]
pub(crate) struct QuantKernels<B: Backend> {
    qmv: [B::Kernel; 5],
    qmv_narrow: [B::Kernel; 5],
    /// Optional Metal decode kernels that fuse the two gate/up rows with GeGLU.
    qmv_geglu: Option<[B::Kernel; 5]>,
    /// Optional Metal decode kernels that fuse PLE input-gate QMV with GeGLU multiplication.
    qmv_ple_geglu: Option<[B::Kernel; 5]>,
    qmv_mid: Option<[B::Kernel; 5]>,
    split_k_long: Option<[B::Kernel; 5]>,
    qmm_m2: [B::Kernel; 5],
    qmm_m3: [B::Kernel; 5],
    qmm_m4: [B::Kernel; 5],
    small_m: [B::Kernel; 5],
    tiled: [B::Kernel; 5],
    /// Split-K kernels indexed by `M - 1` for `M = 1..=4`; present when
    /// [`LaunchTuning::qmv_split_k_warps`] is above 1.
    split_k: Option<[[B::Kernel; 5]; 4]>,
    /// General Split-K kernel for `M >= 5` on ultra-narrow `N <= splitk_small_m_max_n` shapes
    /// (e.g. `hc.up` N=20, `shared_gate` N=1 on wide CUDA GPUs).
    split_k_small_m: Option<[B::Kernel; 5]>,
    /// SM80+ continuous-batching Tensor Core QMM (`BM=16` for `5 <= M <= 16`, `BM=32` for
    /// `17 <= M <= 32`, `BN=16`, `BK=128`, 2-stage SMEM, optional Split-K).
    tc_cb: Option<TcCbKernels<B>>,
    /// Metal 4 NAX tight-M continuous-batching QMM (`BM=8` for `5 <= M <= 8`, `BM=16` for
    /// `9 <= M <= 16`, wide `BN=64` and narrow 4-way Split-K `BN=16`).
    nax_cb: Option<NaxCbKernels<B>>,
    tuning: LaunchTuning,
}

impl<B: Backend> QuantKernels<B> {
    /// Loads every quantized matmul kernel from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates [`BackendError::Pipeline`] if any kernel is absent.
    pub(crate) fn load(dev: &B, lib: &B::Library, tuning: LaunchTuning) -> Result<Self> {
        let load5 = |prefix: &str| -> Result<[B::Kernel; 5]> {
            Ok([
                lib.kernel(&format!("{prefix}_8b"))?,
                lib.kernel(&format!("{prefix}_6b"))?,
                lib.kernel(&format!("{prefix}_5b"))?,
                lib.kernel(&format!("{prefix}_4b"))?,
                lib.kernel(&format!("{prefix}_3b"))?,
            ])
        };
        let tc_cb = if tuning.tc_cb_qmm {
            let k16 = load5("qmm_tc16")?;
            let k32 = load5("qmm_tc32")?;
            let wide16 = load5("qmm_tc_wide16")?;
            let wide32 = load5("qmm_tc_wide32")?;
            let partial = dev
                .alloc_zeroed_buffer(TC_SPLIT_K_MAX_TILE_SPLITS * 32 * 16 * 4, Placement::Device)?;
            let done = dev.alloc_zeroed_buffer(TC_SPLIT_K_MAX_TILES * 4, Placement::Device)?;
            Some(TcCbKernels {
                k16,
                k32,
                wide16,
                wide32,
                partial,
                done,
            })
        } else {
            None
        };
        Ok(Self {
            qmv: load5("qmv_affine")?,
            qmv_narrow: load5("qmv_narrow")?,
            qmv_geglu: match lib.kernel("qmv_geglu_8b") {
                Ok(first) => Some([
                    first,
                    lib.kernel("qmv_geglu_6b")?,
                    lib.kernel("qmv_geglu_5b")?,
                    lib.kernel("qmv_geglu_4b")?,
                    lib.kernel("qmv_geglu_3b")?,
                ]),
                Err(_) => None,
            },
            qmv_ple_geglu: match lib.kernel("qmv_ple_geglu_8b") {
                Ok(first) => Some([
                    first,
                    lib.kernel("qmv_ple_geglu_6b")?,
                    lib.kernel("qmv_ple_geglu_5b")?,
                    lib.kernel("qmv_ple_geglu_4b")?,
                    lib.kernel("qmv_ple_geglu_3b")?,
                ]),
                Err(_) => None,
            },
            qmv_mid: match lib.kernel("qmv_mid_8b") {
                Ok(first) => Some([
                    first,
                    lib.kernel("qmv_mid_6b")?,
                    lib.kernel("qmv_mid_5b")?,
                    lib.kernel("qmv_mid_4b")?,
                    lib.kernel("qmv_mid_3b")?,
                ]),
                Err(_) => None,
            },
            split_k_long: match lib.kernel("qmv_splitk_long_8b") {
                Ok(first) => Some([
                    first,
                    lib.kernel("qmv_splitk_long_6b")?,
                    lib.kernel("qmv_splitk_long_5b")?,
                    lib.kernel("qmv_splitk_long_4b")?,
                    lib.kernel("qmv_splitk_long_3b")?,
                ]),
                Err(_) => None,
            },
            qmm_m2: load5("qmm_m2")?,
            qmm_m3: load5("qmm_m3")?,
            qmm_m4: load5("qmm_m4")?,
            small_m: load5("qmm_small_m")?,
            tiled: load5("qmm_tiled")?,
            split_k: if tuning.qmv_split_k_warps > 1 {
                Some([
                    load5("qmv_splitk")?,
                    load5("qmm_splitk_m2")?,
                    load5("qmm_splitk_m3")?,
                    load5("qmm_splitk_m4")?,
                ])
            } else {
                None
            },
            split_k_small_m: if tuning.splitk_small_m_max_n > 0 && tuning.qmv_split_k_warps > 1 {
                Some(load5("qmm_splitk_small_m")?)
            } else {
                None
            },
            tc_cb,
            nax_cb: if tuning.nax_cb_qmm {
                Some(NaxCbKernels {
                    wide8: load5("qmm_nax8")?,
                    wide16: load5("qmm_nax16")?,
                    narrow8: load5("qmm_nax8_narrow")?,
                    narrow16: load5("qmm_nax16_narrow")?,
                })
            } else {
                None
            },
            tuning,
        })
    }

    /// The device's launch heuristics, shared with the non-quant launchers.
    pub(crate) const fn tuning(&self) -> LaunchTuning {
        self.tuning
    }

    /// Binds the arguments every quantized matmul kernel shares.
    fn bind(
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        y: B::View<'_>,
        params: &QuantParams,
    ) -> Result<()> {
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, y)?;
        batch.set_bytes(5, params)
    }

    fn bits_slot(bits: u32) -> Result<usize> {
        match bits {
            8 => Ok(0),
            6 => Ok(1),
            5 => Ok(2),
            4 => Ok(3),
            3 => Ok(4),
            _ => Err(BackendError::InvalidArgs {
                kernel: "QuantKernels",
                reason: format!("unsupported quantization bit-width {bits}"),
            }),
        }
    }

    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` into `batch`, selecting the kernel for `m`:
    /// - `m == 1` -> `qmv_affine` (`NR=4` rows/simdgroup, 16 rows/TG)
    /// - `2 <= m <= 8` -> `qmm_small_m` (`NR=2` rows/simdgroup reading weights once across all `M`
    ///   rows)
    /// - `m >= 9` -> `qmm_tiled` (`64x64` output tile per threadgroup)
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on mismatched buffer sizes or unsupported
    /// `bits`/`group_size`.
    pub(crate) fn qmv_or_qmm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        const NAME: &str = "qmv_or_qmm";
        if m == 0
            || w.out_dim == 0
            || w.in_dim == 0
            || w.group_size == 0
            || !matches!(w.group_size, 64 | 128)
            || !w.in_dim.is_multiple_of(w.group_size)
            || !matches!(w.bits, 3 | 4 | 5 | 6 | 8)
        {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "invalid dims/spec: M={m}, N={}, K={}, bits={}, G={}",
                    w.out_dim, w.in_dim, w.bits, w.group_size
                ),
            });
        }

        let overflow_err = || BackendError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "buffer size overflow: M={m}, N={}, K={}, bits={}, G={}",
                w.out_dim, w.in_dim, w.bits, w.group_size
            ),
        };
        let x_need = (m as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow_err)?;
        let y_need = (m as usize)
            .checked_mul(w.out_dim as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow_err)?;
        let w_need = (w.out_dim as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(w.bits as usize))
            .ok_or_else(overflow_err)?
            / 8;
        let groups = w
            .in_dim
            .checked_div(w.group_size)
            .ok_or_else(overflow_err)? as usize;
        let sb_need = (w.out_dim as usize)
            .checked_mul(groups)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow_err)?;
        if x.len_bytes() < x_need
            || y.len_bytes() < y_need
            || w.w_q.len_bytes() < w_need
            || w.scales.len_bytes() < sb_need
            || w.biases.len_bytes() < sb_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "buffer too small: x={} (need {x_need}), y={} (need {y_need}), w={} (need \
                     {w_need}), s={} (need {sb_need}), b={} (need {sb_need})",
                    x.len_bytes(),
                    y.len_bytes(),
                    w.w_q.len_bytes(),
                    w.scales.len_bytes(),
                    w.biases.len_bytes()
                ),
            });
        }

        let params = QuantParams {
            m,
            n: w.out_dim,
            k: w.in_dim,
            g: w.group_size,
        };

        let slot = Self::bits_slot(w.bits)?;
        // `qmv_narrow` (`NR = 1`) launches 4x more threadgroups than `qmv_affine` (`NR = 4`),
        // which keeps wide GPUs saturated on narrow-N / deep-K shapes; the backend decides where
        // that pays off, and may split those rows further across SIMD groups.
        let use_narrow = self.tuning.prefer_narrow_qmv(w.out_dim, w.in_dim);
        let split = self.tuning.qmv_split_k_warps;
        let split_k = self.split_k.as_ref().filter(|_| {
            use_narrow
                && (2..=32).contains(&split)
                && w.in_dim.is_multiple_of(split.saturating_mul(w.group_size))
        });
        if let (Some(kernels), 1..=4) = (split_k, m) {
            batch.set_kernel(&kernels[(m - 1) as usize][slot])?;
            Self::bind(batch, x, w, y, &params)?;
            batch.dispatch_threadgroups((w.out_dim as usize, 1, 1), (32, split as usize, 1))?;
            return Ok(());
        }
        if m >= 5
            && w.out_dim <= self.tuning.splitk_small_m_max_n
            && let Some(kernels) = &self.split_k_small_m
            && (2..=32).contains(&split)
            && w.in_dim.is_multiple_of(split.saturating_mul(w.group_size))
        {
            // For ultra-narrow projections (e.g. `shared_gate` N=1, K=2048), fan out M tokens
            // across `grid.y = M` CTAs (`clade:RFC-131`), turning 1-SM ~80 us into 64-SM ~3 us!
            let (grid_y, eff_split) = if w.out_dim <= 4 {
                let sp = if w.in_dim.is_multiple_of(8_u32.saturating_mul(w.group_size)) {
                    8_u32
                } else {
                    split
                };
                (m as usize, sp)
            } else {
                (1_usize, split)
            };
            batch.set_kernel(&kernels[slot])?;
            Self::bind(batch, x, w, y, &params)?;
            batch.dispatch_threadgroups(
                (w.out_dim as usize, grid_y, 1),
                (32, eff_split as usize, 1),
            )?;
            return Ok(());
        }
        if (5..=32).contains(&m)
            && w.out_dim > self.tuning.splitk_small_m_max_n
            && let Some(tc) = &self.tc_cb
        {
            // Wide projections (`N >= 12000`: `gdn.in_proj` 12,352 and `lm_head` 248,320) fill
            // >= 2 full waves on 108 SMs with `BN = 64` and ZERO intra-CTA K-reduction, cutting
            // A-matrix traffic by 4x! Narrower `qsa.in_proj` (6,656) stays on `BN = 16` (416
            // blocks).
            if w.out_dim >= 12_000 {
                let (bm, pipe) = if m <= 16 {
                    (16_usize, &tc.wide16[slot])
                } else {
                    (32_usize, &tc.wide32[slot])
                };
                let tg_x = (w.out_dim as usize).div_ceil(64);
                let tg_y = (m as usize).div_ceil(bm);
                batch.set_kernel(pipe)?;
                Self::bind(batch, x, w, y, &params)?;
                batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))?;
                return Ok(());
            }
            let (bm, pipe) = if m <= 16 {
                (16_usize, &tc.k16[slot])
            } else {
                (32_usize, &tc.k32[slot])
            };
            let tg_x = (w.out_dim as usize).div_ceil(16);
            let tg_y = (m as usize).div_ceil(bm);
            let total_tiles = tg_x.saturating_mul(tg_y);
            let k_tiles = (w.in_dim as usize).div_ceil(128);
            // Enable deterministic Split-K only when the grid is narrower than 2 waves on wide
            // GPUs and never for concurrent `N == 2048, K == 2048` PLE pairs.
            let allow_split_k = total_tiles <= TC_SPLIT_K_MAX_TILES
                && (w.out_dim < 2048 || (w.out_dim == 2048 && w.in_dim >= 4096));
            let split_k = if allow_split_k && k_tiles >= 8 {
                let target_blocks = 256_usize;
                let desired = target_blocks.div_ceil(total_tiles.max(1));
                let max_by_k = k_tiles / 4;
                let max_by_buf = TC_SPLIT_K_MAX_TILE_SPLITS / total_tiles.max(1);
                let raw = desired.min(max_by_k).min(max_by_buf).min(16);
                if raw >= 16 {
                    16_u32
                } else if raw >= 8 {
                    8_u32
                } else if raw >= 4 {
                    4_u32
                } else if raw >= 2 {
                    2_u32
                } else {
                    1_u32
                }
            } else {
                1_u32
            };
            let sp = QuantSplitParams {
                m,
                n: w.out_dim,
                k: w.in_dim,
                g: w.group_size,
                split_k,
            };
            batch.set_kernel(pipe)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, y)?;
            batch.set_buffer(5, tc.partial.view())?;
            batch.set_buffer(6, tc.done.view())?;
            batch.set_bytes(7, &sp)?;
            batch.dispatch_threadgroups((tg_x, tg_y, split_k as usize), (32, 4, 1))?;
            return Ok(());
        }
        if (5..=16).contains(&m)
            && let Some(nax) = &self.nax_cb
        {
            if w.out_dim >= self.tuning.tiled_qmm_min_n {
                let (bm, pipe) = if m <= 8 {
                    (8_usize, &nax.wide8[slot])
                } else {
                    (16_usize, &nax.wide16[slot])
                };
                batch.set_kernel(pipe)?;
                Self::bind(batch, x, w, y, &params)?;
                let tg_x = (w.out_dim as usize).div_ceil(64);
                let tg_y = (m as usize).div_ceil(bm);
                batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))?;
                return Ok(());
            }
            if w.out_dim >= 32 && w.in_dim >= 256 && w.in_dim.is_multiple_of(256) {
                let (bm, pipe) = if m <= 8 {
                    (8_usize, &nax.narrow8[slot])
                } else {
                    (16_usize, &nax.narrow16[slot])
                };
                batch.set_kernel(pipe)?;
                Self::bind(batch, x, w, y, &params)?;
                let tg_x = (w.out_dim as usize).div_ceil(16);
                let tg_y = (m as usize).div_ceil(bm);
                batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))?;
                return Ok(());
            }
        }
        let prefer_small_m_narrow = (5..=32).contains(&m)
            && self.tuning.tiled_qmm_min_n > 0
            && w.out_dim < self.tuning.tiled_qmm_min_n;
        if m == 1
            && w.in_dim >= 8_192
            && w.out_dim <= 4_096
            && w.in_dim.is_multiple_of(8 * 256)
            && let Some(kernels) = &self.split_k_long
        {
            // Deep decode projections benefit from eight-way K fan-out across each four-row tile.
            batch.set_kernel(&kernels[slot])?;
            Self::bind(batch, x, w, y, &params)?;
            let tiles = (w.out_dim as usize).div_ceil(4);
            batch.dispatch_threadgroups((tiles, 1, 1), (32, 16, 1))?;
        } else if m == 1
            && w.in_dim >= 2_048
            && w.in_dim <= 4_096
            && w.out_dim >= 1_024
            && w.out_dim <= 65_536
            && let Some(kernels) = &self.qmv_mid
        {
            batch.set_kernel(&kernels[slot])?;
            Self::bind(batch, x, w, y, &params)?;
            let num_sgs = (w.out_dim as usize).div_ceil(4);
            let grid_y = num_sgs
                .div_ceil(8)
                .checked_mul(8)
                .ok_or_else(overflow_err)?;
            batch.dispatch_threads((32, grid_y, 1), (32, 8, 1))?;
        } else if m == 1 {
            let (pipe, nr) = if use_narrow {
                (&self.qmv_narrow[slot], 1_usize)
            } else {
                (&self.qmv[slot], 4_usize)
            };
            batch.set_kernel(pipe)?;
            Self::bind(batch, x, w, y, &params)?;
            let num_sgs = (w.out_dim as usize).div_ceil(nr);
            let grid_y = num_sgs
                .div_ceil(8)
                .checked_mul(8)
                .ok_or_else(overflow_err)?;
            batch.dispatch_threads((32, grid_y, 1), (32, 8, 1))?;
        } else if (m < self.tuning.tiled_qmm_min_m && m <= 8) || prefer_small_m_narrow {
            let small_nr = self.tuning.small_m_nr.max(1) as usize;
            let (pipe, nr) = match m {
                2 => (&self.qmm_m2[slot], 4_usize),
                3 => (&self.qmm_m3[slot], 4_usize),
                4 => (&self.qmm_m4[slot], 2_usize),
                _ => (&self.small_m[slot], small_nr),
            };
            batch.set_kernel(pipe)?;
            Self::bind(batch, x, w, y, &params)?;
            let num_sgs = (w.out_dim as usize).div_ceil(nr);
            let grid_y = num_sgs
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(overflow_err)?;
            batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))?;
        } else {
            let pipe = &self.tiled[slot];
            batch.set_kernel(pipe)?;
            Self::bind(batch, x, w, y, &params)?;
            let tg_x = (w.out_dim as usize).div_ceil(64);
            let tg_y = (m as usize).div_ceil(64);
            batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))?;
        }
        Ok(())
    }

    /// Encodes a single-token gate/up projection and GeGLU directly into `y`.
    ///
    /// This is optional because CUDA intentionally keeps the established QMV path. Metal's
    /// kernel reads the two adjacent output rows together and avoids the temporary `[2 * I]`
    /// write followed by a separate GeGLU dispatch.
    pub(crate) fn qmv_geglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        y: B::View<'_>,
    ) -> Result<bool> {
        const NAME: &str = "qmv_geglu";
        let Some(kernels) = &self.qmv_geglu else {
            return Ok(false);
        };
        if w.out_dim == 0
            || !w.out_dim.is_multiple_of(2)
            || w.in_dim == 0
            || w.group_size == 0
            || !matches!(w.group_size, 64 | 128)
            || !w.in_dim.is_multiple_of(w.group_size)
            || !matches!(w.bits, 3 | 4 | 5 | 6 | 8)
        {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "invalid dims/spec: N={}, K={}, bits={}, G={}",
                    w.out_dim, w.in_dim, w.bits, w.group_size
                ),
            });
        }
        let inter = w.out_dim / 2;
        let groups = w.in_dim / w.group_size;
        let w_need = (w.out_dim as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(w.bits as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: NAME,
                reason: "buffer size overflow".to_owned(),
            })?
            / 8;
        let sb_need = (w.out_dim as usize)
            .checked_mul(groups as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: NAME,
                reason: "buffer size overflow".to_owned(),
            })?;
        if x.len_bytes() < (w.in_dim as usize) * 2
            || y.len_bytes() < (inter as usize) * 2
            || w.w_q.len_bytes() < w_need
            || w.scales.len_bytes() < sb_need
            || w.biases.len_bytes() < sb_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: "buffer too small".to_owned(),
            });
        }
        let params = QuantParams {
            m: 1,
            n: inter,
            k: w.in_dim,
            g: w.group_size,
        };
        let slot = Self::bits_slot(w.bits)?;
        batch.set_kernel(&kernels[slot])?;
        Self::bind(batch, x, w, y, &params)?;
        let num_sgs = (inter as usize).div_ceil(4);
        let grid_y =
            num_sgs
                .div_ceil(8)
                .checked_mul(8)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: "dispatch size overflow".to_owned(),
                })?;
        batch.dispatch_threads((32, grid_y, 1), (32, 8, 1))?;
        Ok(true)
    }

    /// Encodes a single-token PLE input-gate projection and GeGLU multiplication directly into
    /// `y`, using the already materialized PLE input vector.
    pub(crate) fn qmv_ple_geglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        ple_in: B::View<'_>,
        y: B::View<'_>,
    ) -> Result<bool> {
        const NAME: &str = "qmv_ple_geglu";
        let Some(kernels) = &self.qmv_ple_geglu else {
            return Ok(false);
        };
        if w.out_dim == 0
            || w.in_dim == 0
            || w.group_size == 0
            || !matches!(w.group_size, 64 | 128)
            || !w.in_dim.is_multiple_of(w.group_size)
            || !matches!(w.bits, 3 | 4 | 5 | 6 | 8)
        {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "invalid dims/spec: N={}, K={}, bits={}, G={}",
                    w.out_dim, w.in_dim, w.bits, w.group_size
                ),
            });
        }
        let params = QuantParams {
            m: 1,
            n: w.out_dim,
            k: w.in_dim,
            g: w.group_size,
        };
        let slot = Self::bits_slot(w.bits)?;
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, ple_in)?;
        batch.set_buffer(5, y)?;
        batch.set_bytes(6, &params)?;
        let grid_y = (w.out_dim as usize)
            .div_ceil(8)
            .checked_mul(8)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: NAME,
                reason: "dispatch size overflow".to_owned(),
            })?;
        batch.dispatch_threads((32, grid_y, 1), (32, 8, 1))?;
        Ok(true)
    }
}
