//! Affine-quantized weights in device memory (MLX bit packing) and backend-neutral host-visible
//! transforms (`clade:DES-439`, `clade:RFC-109`): row slicing, concatenation, and vocabulary
//! compaction.

use std::fmt;

use crate::{
    device::{Backend, DeviceBuffer, Placement},
    error::{BackendError, Result},
};

/// Borrowed affine-quantized linear projection weight views matching MLX bit packing.
pub struct QuantView<'a, B: Backend> {
    /// Packed `u32` quantized weights `[out_dim, in_dim * bits / 32]`.
    pub w_q: B::View<'a>,
    /// Per-group BF16 scales `[out_dim, in_dim / group_size]`.
    pub scales: B::View<'a>,
    /// Per-group BF16 biases `[out_dim, in_dim / group_size]`.
    pub biases: B::View<'a>,
    /// Output features `N`.
    pub out_dim: u32,
    /// Input features `K` (must be a multiple of `group_size` and 8).
    pub in_dim: u32,
    /// Bit width (`3`, `4`, `5`, `6`, or `8`).
    pub bits: u32,
    /// Group size (`32`, `64`, or `128`).
    pub group_size: u32,
}

impl<B: Backend> Clone for QuantView<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for QuantView<'_, B> {}

impl<B: Backend> fmt::Debug for QuantView<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuantView")
            .field("w_q", &self.w_q)
            .field("scales", &self.scales)
            .field("biases", &self.biases)
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("bits", &self.bits)
            .field("group_size", &self.group_size)
            .finish()
    }
}

/// Owned affine-quantized linear weight in device memory (MLX bit packing).
#[derive(Debug)]
pub struct QuantWeight<B: Backend> {
    /// Packed `u32` quantized weights `[out_dim, in_dim * bits / 32]`.
    pub w_q: B::Buffer,
    /// Per-group BF16 scales `[out_dim, in_dim / group_size]`.
    pub scales: B::Buffer,
    /// Per-group BF16 biases `[out_dim, in_dim / group_size]`.
    pub biases: B::Buffer,
    /// Output rows `N`.
    pub out_dim: u32,
    /// Input columns `K`.
    pub in_dim: u32,
    /// Bit width (`3`, `4`, `5`, `6`, or `8`).
    pub bits: u32,
    /// Group size (`32`, `64`, or `128`).
    pub group_size: u32,
}

impl<B: Backend> QuantWeight<B> {
    /// Borrows this owned weight as a zero-cost [`QuantView`] for kernel dispatch.
    #[must_use]
    pub fn as_view(&self) -> QuantView<'_, B> {
        QuantView {
            w_q: self.w_q.view(),
            scales: self.scales.view(),
            biases: self.biases.view(),
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            bits: self.bits,
            group_size: self.group_size,
        }
    }

    /// Zero-copy prefix row view `[0..max_rows]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `max_rows == 0 || max_rows > self.out_dim`,
    /// `self.group_size == 0`, or the computed byte sizes overflow `usize`.
    pub fn slice_rows_view(&self, max_rows: u32) -> Result<QuantView<'_, B>> {
        if max_rows == 0 || max_rows > self.out_dim {
            return Err(BackendError::InvalidArgs {
                kernel: "QuantWeight::slice_rows_view",
                reason: format!(
                    "max_rows={max_rows} out of bounds for out_dim={}",
                    self.out_dim
                ),
            });
        }
        let groups_per_row =
            self.in_dim
                .checked_div(self.group_size)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "QuantWeight::slice_rows_view",
                    reason: "group_size must be non-zero".to_owned(),
                })?;
        let w_bits = (max_rows as usize)
            .checked_mul(self.in_dim as usize)
            .and_then(|v| v.checked_mul(self.bits as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "QuantWeight::slice_rows_view",
                reason: format!(
                    "weight byte size overflow for max_rows={max_rows}, in_dim={}, bits={}",
                    self.in_dim, self.bits
                ),
            })?;
        let w_bytes = w_bits / 8;
        let sb_bytes = (max_rows as usize)
            .checked_mul(groups_per_row as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "QuantWeight::slice_rows_view",
                reason: format!(
                    "scale/bias byte size overflow for max_rows={max_rows}, in_dim={}, \
                     group_size={}",
                    self.in_dim, self.group_size
                ),
            })?;
        Ok(QuantView {
            w_q: self.w_q.slice(0, w_bytes)?,
            scales: self.scales.slice(0, sb_bytes)?,
            biases: self.biases.slice(0, sb_bytes)?,
            out_dim: max_rows,
            in_dim: self.in_dim,
            bits: self.bits,
            group_size: self.group_size,
        })
    }

    /// Concatenates multiple affine quantized projections along axis 0 (`out_dim`) when all share
    /// identical `(in_dim, bits, group_size)`, producing one fused projection.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `parts` is empty or specs differ.
    pub fn concat_rows(dev: &B, parts: &[&Self]) -> Result<Self> {
        let Some(first) = parts.first() else {
            return Err(BackendError::InvalidArgs {
                kernel: "QuantWeight::concat_rows",
                reason: "parts must be non-empty".to_owned(),
            });
        };
        let (in_dim, bits, group_size) = (first.in_dim, first.bits, first.group_size);
        let mut total_out = 0_u32;
        let mut total_w_bytes = 0_usize;
        let mut total_sb_bytes = 0_usize;
        for p in parts {
            if p.in_dim != in_dim || p.bits != bits || p.group_size != group_size {
                return Err(BackendError::InvalidArgs {
                    kernel: "QuantWeight::concat_rows",
                    reason: format!(
                        "mismatched specs: ({}, {}, {}) vs ({in_dim}, {bits}, {group_size})",
                        p.in_dim, p.bits, p.group_size
                    ),
                });
            }
            total_out += p.out_dim;
            total_w_bytes += p.w_q.len_bytes();
            total_sb_bytes += p.scales.len_bytes();
        }

        let mut w_buf = dev.alloc_buffer(total_w_bytes, Placement::Host)?;
        let mut s_buf = dev.alloc_buffer(total_sb_bytes, Placement::Host)?;
        let mut b_buf = dev.alloc_buffer(total_sb_bytes, Placement::Host)?;

        let mut w_off = 0_usize;
        let mut sb_off = 0_usize;
        for p in parts {
            let wb = p.w_q.as_bytes()?;
            let sb = p.scales.as_bytes()?;
            let bb = p.biases.as_bytes()?;
            w_buf.as_mut_bytes()?[w_off..w_off + wb.len()].copy_from_slice(wb);
            s_buf.as_mut_bytes()?[sb_off..sb_off + sb.len()].copy_from_slice(sb);
            b_buf.as_mut_bytes()?[sb_off..sb_off + bb.len()].copy_from_slice(bb);
            w_off += wb.len();
            sb_off += sb.len();
        }

        Ok(Self {
            w_q: w_buf,
            scales: s_buf,
            biases: b_buf,
            out_dim: total_out,
            in_dim,
            bits,
            group_size,
        })
    }

    /// Compacts `self` to keep only the rows listed in `keep_orig_ids`, returning a new contiguous
    /// [`QuantWeight`] in host-visible memory.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `keep_orig_ids` is empty or any index is out of
    /// bounds (`>= self.out_dim`).
    pub fn compact_rows(&self, dev: &B, keep_orig_ids: &[u32]) -> Result<Self> {
        const NAME: &str = "QuantWeight::compact_rows";
        if keep_orig_ids.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: "keep_orig_ids must be non-empty".to_owned(),
            });
        }
        if self.group_size == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: "group_size must be positive".to_owned(),
            });
        }
        let new_rows = keep_orig_ids.len();
        let w_row_bytes = (self.in_dim as usize)
            .checked_mul(self.bits as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "weight row size overflow: in_dim={}, bits={}",
                    self.in_dim, self.bits
                ),
            })?
            / 8;
        let groups =
            self.in_dim
                .checked_div(self.group_size)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "group count overflow: in_dim={}, group_size={}",
                        self.in_dim, self.group_size
                    ),
                })? as usize;
        let sb_row_bytes = groups
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!("scales/biases row size overflow: groups={groups}"),
            })?;
        let total_w_bytes =
            new_rows
                .checked_mul(w_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "compacted weight size overflow: new_rows={new_rows}, \
                         w_row_bytes={w_row_bytes}"
                    ),
                })?;
        let total_sb_bytes =
            new_rows
                .checked_mul(sb_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "compacted scales/biases size overflow: new_rows={new_rows}, \
                         sb_row_bytes={sb_row_bytes}"
                    ),
                })?;

        let src_w = self.w_q.as_bytes()?;
        let src_s = self.scales.as_bytes()?;
        let src_b = self.biases.as_bytes()?;

        let mut dst_w = dev.alloc_buffer(total_w_bytes, Placement::Host)?;
        let mut dst_s = dev.alloc_buffer(total_sb_bytes, Placement::Host)?;
        let mut dst_b = dev.alloc_buffer(total_sb_bytes, Placement::Host)?;

        let dw = dst_w.as_mut_bytes()?;
        let ds = dst_s.as_mut_bytes()?;
        let db = dst_b.as_mut_bytes()?;

        for (dst_idx, &orig_id) in keep_orig_ids.iter().enumerate() {
            if orig_id >= self.out_dim {
                return Err(BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "orig_id={orig_id} out of bounds for out_dim={}",
                        self.out_dim
                    ),
                });
            }
            let r = orig_id as usize;
            let sw0 = r
                .checked_mul(w_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("source weight row offset overflow for orig_id={orig_id}"),
                })?;
            let sw1 = sw0
                .checked_add(w_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("source weight row end overflow for orig_id={orig_id}"),
                })?;
            let dw0 = dst_idx * w_row_bytes;
            let src_w_row = src_w
                .get(sw0..sw1)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "source weight buffer too small ({}B) for row {orig_id}",
                        src_w.len()
                    ),
                })?;
            dw[dw0..dw0 + w_row_bytes].copy_from_slice(src_w_row);

            let ss0 = r
                .checked_mul(sb_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "source scales/biases row offset overflow for orig_id={orig_id}"
                    ),
                })?;
            let ss1 = ss0
                .checked_add(sb_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("source scales/biases row end overflow for orig_id={orig_id}"),
                })?;
            let ds0 = dst_idx * sb_row_bytes;
            let src_s_row = src_s
                .get(ss0..ss1)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "source scales buffer too small ({}B) for row {orig_id}",
                        src_s.len()
                    ),
                })?;
            let src_b_row = src_b
                .get(ss0..ss1)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "source biases buffer too small ({}B) for row {orig_id}",
                        src_b.len()
                    ),
                })?;
            ds[ds0..ds0 + sb_row_bytes].copy_from_slice(src_s_row);
            db[ds0..ds0 + sb_row_bytes].copy_from_slice(src_b_row);
        }

        Ok(Self {
            w_q: dst_w,
            scales: dst_s,
            biases: dst_b,
            out_dim: u32::try_from(new_rows).map_err(|_| BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!("new_rows={new_rows} exceeds u32::MAX"),
            })?,
            in_dim: self.in_dim,
            bits: self.bits,
            group_size: self.group_size,
        })
    }
}
