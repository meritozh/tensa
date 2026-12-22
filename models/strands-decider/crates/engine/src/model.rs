//! Native Metal 4 NAX / CUDA SM80+ Gemma 4 Strands Decider v2 inference engine (`clade:RFC-135`).
//!
//! Supports E2B, E4B, 12B, and 31B dense checkpoints (text + `vision_tower` images) with:
//! - Shared `tensa-ops` dense BF16 GEMM/GEMV (Metal 4 NAX multi-tile/Split-K & CUDA 146 TFLOPS TC)
//! - Load-time fused `qkv_proj` + fused `qkv_norm_rope_split` and fused `gate_up_proj` +
//!   `geglu_split`
//! - Full Per-Layer Embeddings (PLE) + KV-Sharing + Double-Wide MLP
//! - GQA-shared tiled `prefix_bidir` attention + tiled FlashAttention-2 Vision Tower SDPA
//! - Zero-copy multi-question shared-prefix KV caching + append-only decode KV rows
//! - Pre-cached GPU RoPE tables and monotonically-grown GPU scratch workspace (zero per-request
//!   large allocations in steady state)

use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, DeviceView, Placement, QuantWeight, SafetensorsRepo,
};
use tokenizers::Tokenizer;

use crate::{
    codes::MAX_CODES,
    config::{Gemma4DeciderTextConfig, LayerAttentionType, StrandsDeciderConfig},
    error::{Result, StrandsDeciderError},
    kernels::{Gemma4DeciderKernels, GemmaSample, HISTOGRAM_BYTES, StrandsDeciderBackend},
    params::{PrefixBidirSdpaParams, QkvNormRopeSplitParams, SharedPrefixSdpaParams},
    prompt::{RenderedRequest, render_request},
    readout::{code_probabilities, format_answer, readout_logits_bf16},
    request::{DecideRequest, DecideResponse, DecideUsage, OrderedMap},
    vision::{PreparedImage, VisionScratch, VisionTower},
};

const INITIAL_ROPE_CACHE_POS: usize = 4096;
/// Default GPU VRAM budget for the cross-request state prefix KV cache (1.5 GiB).
const DEFAULT_STATE_KV_CACHE_BYTES: usize = 1536 * 1024 * 1024;
/// Maximum number of cached state prefix KV entries kept in LRU order.
const DEFAULT_STATE_KV_CACHE_MAX_ENTRIES: usize = 32;
const GEMMA4_SLIDING_WINDOW: usize = 512;
const PREFILL_CHUNK_SIZE: usize = 512;

const fn sliding_window_bounds(
    state_len: usize,
    question_len: usize,
    window: usize,
) -> (usize, usize, usize, usize) {
    let window_start = state_len
        .saturating_add(question_len)
        .saturating_sub(window);
    let state_start = if window_start < state_len {
        window_start
    } else {
        state_len
    };
    let question_start = window_start.saturating_sub(state_len);
    (
        state_start,
        question_start,
        state_len.saturating_sub(state_start),
        question_len.saturating_sub(question_start),
    )
}

struct PleWeights<B: Backend> {
    embed_tokens_per_layer: WeightMatrix<B>,
    per_layer_model_projection: WeightMatrix<B>,
    per_layer_projection_norm: B::Buffer,
}

struct LayerPleWeights<B: Backend> {
    input_gate: WeightMatrix<B>,
    projection: WeightMatrix<B>,
    post_norm: B::Buffer,
}

enum AttnProj<B: Backend> {
    /// Non-KV-shared layer: fused `[q_proj; k_proj (; v_proj)]` weight + `k_norm`.
    FusedQkv {
        qkv_proj: WeightMatrix<B>,
        k_norm: B::Buffer,
        k_eq_v: bool,
    },
    /// KV-shared layer (`l >= first_kv_shared_layer`): Q projection only.
    SharedQOnly { q_proj: WeightMatrix<B> },
}

/// A text projection resident either as dense BF16 or as MLX affine quantized buffers.
#[derive(Debug)]
enum WeightMatrix<B: Backend> {
    /// Dense BF16 row-major matrix.
    DenseBf16(B::Buffer),
    /// MLX affine matrix with packed weights and BF16 scale/bias groups.
    AffineQuant(QuantWeight<B>),
}

impl<B: Backend> WeightMatrix<B> {
    fn memory_bytes(&self) -> usize {
        match self {
            Self::DenseBf16(buffer) => buffer.len_bytes(),
            Self::AffineQuant(weight) => {
                weight.w_q.len_bytes() + weight.scales.len_bytes() + weight.biases.len_bytes()
            }
        }
    }

    fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        match self {
            Self::DenseBf16(buffer) => out.push(buffer),
            Self::AffineQuant(weight) => {
                out.push(&weight.w_q);
                out.push(&weight.scales);
                out.push(&weight.biases);
            }
        }
    }
}

struct DeciderLayer<B: Backend> {
    attn_type: LayerAttentionType,
    head_dim: usize,
    kv_heads: usize,
    inter_dim: usize,
    stores_shared_kv: bool,
    input_layernorm: B::Buffer,
    attn_proj: AttnProj<B>,
    q_norm: B::Buffer,
    o_proj: WeightMatrix<B>,
    post_attention_layernorm: B::Buffer,
    pre_feedforward_layernorm: B::Buffer,
    /// Load-time fused `[gate_proj; up_proj]` (`[2 * inter_dim, hidden_size]`).
    gate_up_proj: WeightMatrix<B>,
    down_proj: WeightMatrix<B>,
    post_feedforward_layernorm: B::Buffer,
    ple: Option<LayerPleWeights<B>>,
    layer_scalar: f32,
}

impl<B: Backend> DeciderLayer<B> {
    fn memory_bytes(&self) -> usize {
        let proj_bytes = match &self.attn_proj {
            AttnProj::FusedQkv {
                qkv_proj, k_norm, ..
            } => qkv_proj.memory_bytes() + k_norm.len_bytes(),
            AttnProj::SharedQOnly { q_proj } => q_proj.memory_bytes(),
        };
        let mut total = self.input_layernorm.len_bytes()
            + proj_bytes
            + self.q_norm.len_bytes()
            + self.o_proj.memory_bytes()
            + self.post_attention_layernorm.len_bytes()
            + self.pre_feedforward_layernorm.len_bytes()
            + self.gate_up_proj.memory_bytes()
            + self.down_proj.memory_bytes()
            + self.post_feedforward_layernorm.len_bytes();
        if let Some(ple) = &self.ple {
            total += ple.input_gate.memory_bytes()
                + ple.projection.memory_bytes()
                + ple.post_norm.len_bytes();
        }
        total
    }

    fn collect_weight_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.push(&self.input_layernorm);
        match &self.attn_proj {
            AttnProj::FusedQkv {
                qkv_proj, k_norm, ..
            } => {
                qkv_proj.collect_buffers(out);
                out.push(k_norm);
            }
            AttnProj::SharedQOnly { q_proj } => q_proj.collect_buffers(out),
        }
        out.push(&self.q_norm);
        self.o_proj.collect_buffers(out);
        out.push(&self.post_attention_layernorm);
        out.push(&self.pre_feedforward_layernorm);
        self.gate_up_proj.collect_buffers(out);
        self.down_proj.collect_buffers(out);
        out.push(&self.post_feedforward_layernorm);
        if let Some(ple) = &self.ple {
            ple.input_gate.collect_buffers(out);
            ple.projection.collect_buffers(out);
            out.push(&ple.post_norm);
        }
    }
}

struct RopeCache<B: Backend> {
    max_pos: usize,
    sl_cos: B::Buffer,
    sl_sin: B::Buffer,
    fl_cos: B::Buffer,
    fl_sin: B::Buffer,
}

impl<B: Backend> RopeCache<B> {
    fn build(dev: &B, tc: &Gemma4DeciderTextConfig, max_pos: usize) -> Result<Self> {
        let (sl_cos, sl_sin) = Gemma4DeciderTextConfig::build_rope_tables(
            max_pos,
            tc.head_dim,
            &tc.rope_parameters.sliding_attention,
        );
        let (fl_cos, fl_sin) = Gemma4DeciderTextConfig::build_rope_tables(
            max_pos,
            tc.global_head_dim,
            &tc.rope_parameters.full_attention,
        );
        Ok(Self {
            max_pos,
            sl_cos: dev.buffer_from_slice(&sl_cos)?,
            sl_sin: dev.buffer_from_slice(&sl_sin)?,
            fl_cos: dev.buffer_from_slice(&fl_cos)?,
            fl_sin: dev.buffer_from_slice(&fl_sin)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        needed_pos: usize,
    ) -> Result<()> {
        if needed_pos > self.max_pos {
            let next = needed_pos.next_power_of_two().max(self.max_pos * 2);
            *self = Self::build(dev, tc, next)?;
        }
        Ok(())
    }
}

/// Monotonically-grown GPU activation scratchpad for zero-allocation steady-state inference.
struct TextScratch<B: Backend> {
    cap_seq: usize,
    cap_q: usize,
    // Primary working buffers
    hidden: B::Buffer,
    hidden_sliced: B::Buffer,
    norm: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    o_out: B::Buffer,
    gate_up: B::Buffer,
    ff_mid: B::Buffer,
    // Shared KV buffers (for sliding & full layers)
    shared_sl_k: B::Buffer,
    shared_sl_v: B::Buffer,
    shared_fl_k: B::Buffer,
    shared_fl_v: B::Buffer,
    // Optional PLE scratch buffers
    ple_tok: Option<B::Buffer>,
    ple_ctx: Option<B::Buffer>,
    ple_layer_major: Option<B::Buffer>,
    ple_sliced: Option<B::Buffer>,
    ple_gate: Option<B::Buffer>,
    // Vision -> text embedding scatter staging buffer (`[max_soft_tokens, D]`)
    vision_embeds: Option<B::Buffer>,
    // Reusable host-visible readout buffer (`[cap_q, D]`)
    out_host: B::Buffer,
    // Split-KV decode attention partials (`[8 heads, 8 splits, max head dim + 2]` FP32).
    attn_partial: B::Buffer,
}

impl<B: Backend> TextScratch<B> {
    fn allocate(
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        has_vision: bool,
        cap_seq: usize,
        cap_q: usize,
    ) -> Result<Self> {
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let n_heads = tc.num_attention_heads;
        let max_q_dim = (n_heads * tc.head_dim).max(n_heads * tc.global_head_dim);
        let fl_kv_h = tc
            .num_global_key_value_heads
            .unwrap_or(tc.num_key_value_heads);
        let max_kv_heads = tc.num_key_value_heads.max(fl_kv_h);
        let max_kv_dim = (max_kv_heads * tc.head_dim).max(max_kv_heads * tc.global_head_dim);
        let max_qkv_dim = (n_heads * tc.head_dim + 2 * tc.num_key_value_heads * tc.head_dim)
            .max(n_heads * tc.global_head_dim + 2 * fl_kv_h * tc.global_head_dim);

        let max_inter_non_shared = (0..first_shared.max(1))
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let max_inter_shared = (first_shared..num_layers)
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let mlp_elems = (cap_seq * max_inter_non_shared).max(cap_q * max_inter_shared);

        let (ple_tok, ple_ctx, ple_layer_major, ple_sliced, ple_gate) = if ple_dim > 0 {
            let ple_total = cap_seq * num_layers * ple_dim;
            (
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(num_layers * cap_q * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_seq * ple_dim * 2, Placement::Device)?),
            )
        } else {
            (None, None, None, None, None)
        };

        let vision_embeds = if has_vision {
            // 280 soft tokens max per image (reserve up to 512 for safety).
            Some(dev.alloc_buffer(512 * d * 2, Placement::Device)?)
        } else {
            None
        };

        Ok(Self {
            cap_seq,
            cap_q,
            hidden: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            hidden_sliced: dev.alloc_buffer(cap_q * d * 2, Placement::Device)?,
            norm: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            qkv: dev.alloc_buffer(cap_seq * max_qkv_dim * 2, Placement::Device)?,
            q: dev.alloc_buffer(cap_seq * max_q_dim * 2, Placement::Device)?,
            k: dev.alloc_buffer(cap_seq * max_kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(cap_seq * max_kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap_seq * max_q_dim * 2, Placement::Device)?,
            o_out: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            gate_up: dev.alloc_buffer(mlp_elems * 2 * 2, Placement::Device)?,
            ff_mid: dev.alloc_buffer(mlp_elems * 2, Placement::Device)?,
            shared_sl_k: dev.alloc_buffer(
                cap_seq * tc.num_key_value_heads * tc.head_dim * 2,
                Placement::Device,
            )?,
            shared_sl_v: dev.alloc_buffer(
                cap_seq * tc.num_key_value_heads * tc.head_dim * 2,
                Placement::Device,
            )?,
            shared_fl_k: dev.alloc_buffer(
                cap_seq * fl_kv_h * tc.global_head_dim * 2,
                Placement::Device,
            )?,
            shared_fl_v: dev.alloc_buffer(
                cap_seq * fl_kv_h * tc.global_head_dim * 2,
                Placement::Device,
            )?,
            ple_tok,
            ple_ctx,
            ple_layer_major,
            ple_sliced,
            ple_gate,
            vision_embeds,
            out_host: dev.alloc_buffer(cap_q * d * 2, Placement::Host)?,
            attn_partial: dev.alloc_buffer(
                8 * 8 * (512 + 2) * std::mem::size_of::<f32>(),
                Placement::Device,
            )?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        has_vision: bool,
        need_seq: usize,
        need_q: usize,
    ) -> Result<()> {
        if need_seq <= self.cap_seq && need_q <= self.cap_q {
            return Ok(());
        }
        let next_seq = need_seq.max(self.cap_seq).next_power_of_two().max(512);
        let next_q = need_q.max(self.cap_q).next_power_of_two().max(32);
        *self = Self::allocate(dev, tc, has_vision, next_seq, next_q)?;
        Ok(())
    }

    fn compact_after_prefill(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        has_vision: bool,
    ) -> Result<()> {
        if self.cap_seq > 1024 {
            *self = Self::allocate(dev, tc, has_vision, 512, 32)?;
        }
        Ok(())
    }
}

/// Collision-resistant key identifying an exact tokenized state + prepared image batch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StateCacheKey {
    digest: [u8; 32],
    state_len: usize,
    num_images: usize,
    causal: bool,
}

/// Identity of a cached causal image prompt, including ordered patch data and spans.
#[derive(Debug)]
pub struct ImagePrefix(StateCacheKey);

impl StateCacheKey {
    fn compute(state_ids: &[u32], images: &[PreparedImage], causal: bool) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"strands-decider-state-kv-v2");
        h.update(&[u8::from(causal)]);
        h.update(&(state_ids.len() as u64).to_le_bytes());
        for &id in state_ids {
            h.update(&id.to_le_bytes());
        }
        h.update(&(images.len() as u64).to_le_bytes());
        for im in images {
            h.update(&(im.span_start as u64).to_le_bytes());
            h.update(&(im.num_soft_tokens as u64).to_le_bytes());
            h.update(&(im.patch_w as u64).to_le_bytes());
            h.update(&(im.patch_h as u64).to_le_bytes());
            h.update(&(im.patches_bf16.len() as u64).to_le_bytes());
            for &v in &im.patches_bf16 {
                h.update(&v.to_bits().to_le_bytes());
            }
        }
        Self {
            digest: *h.finalize().as_bytes(),
            state_len: state_ids.len(),
            num_images: images.len(),
            causal,
        }
    }
}

/// GPU-resident state prefix KV snapshot across layers `0..first_kv_shared_layer`.
struct CachedStateKv<Buf> {
    k: Vec<Buf>,
    v: Vec<Buf>,
    sl_state_src: usize,
    fl_state_src: usize,
    sl_state_start: usize,
    bytes: usize,
    last_used: u64,
    text_ids: Vec<u32>,
}

/// Per-request question-token KV cache used by incremental Gemma 4 decoding.
struct DecodeKv<Buf> {
    key: StateCacheKey,
    capacity: usize,
    q_len: usize,
    ids: Vec<u32>,
    k: Vec<Buf>,
    v: Vec<Buf>,
}

impl<Buf> DecodeKv<Buf> {
    fn allocate<B: Backend<Buffer = Buf>>(
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        key: StateCacheKey,
        capacity: usize,
    ) -> Result<Self> {
        let first_shared = tc.first_kv_shared_layer();
        let mut k = Vec::with_capacity(first_shared);
        let mut v = Vec::with_capacity(first_shared);
        for l in 0..first_shared {
            let (hd, kvh, _) = tc.layer_attn_dims(l);
            let rows = if tc.layer_types[l] == LayerAttentionType::SlidingAttention {
                GEMMA4_SLIDING_WINDOW
            } else {
                capacity
            };
            let bytes = rows
                .saturating_mul(kvh)
                .saturating_mul(hd)
                .saturating_mul(2);
            k.push(dev.alloc_buffer(bytes.max(64), Placement::Device)?);
            v.push(dev.alloc_buffer(bytes.max(64), Placement::Device)?);
        }
        Ok(Self {
            key,
            capacity,
            q_len: 0,
            ids: Vec::with_capacity(capacity),
            k,
            v,
        })
    }
}

impl<Buf> CachedStateKv<Buf> {
    fn estimate_bytes(tc: &Gemma4DeciderTextConfig, state_len: usize) -> usize {
        if state_len == 0 {
            return 0;
        }
        let first_shared = tc.first_kv_shared_layer();
        (0..first_shared)
            .map(|l| {
                let (hd, kvh, _) = tc.layer_attn_dims(l);
                let stored_len = if tc.layer_types[l] == LayerAttentionType::SlidingAttention {
                    state_len.min(GEMMA4_SLIDING_WINDOW)
                } else {
                    state_len
                };
                stored_len
                    .saturating_mul(kvh)
                    .saturating_mul(hd)
                    .saturating_mul(4)
            })
            .fold(0_usize, usize::saturating_add)
    }

    fn allocate<B: Backend<Buffer = Buf>>(
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        state_len: usize,
    ) -> Result<Self> {
        let first_shared = tc.first_kv_shared_layer();
        let mut k = Vec::with_capacity(first_shared);
        let mut v = Vec::with_capacity(first_shared);
        let mut sl_state_src = 0_usize;
        let mut fl_state_src = 0_usize;
        let sl_state_start = state_len.saturating_sub(GEMMA4_SLIDING_WINDOW);
        let mut bytes = 0_usize;
        for l in 0..first_shared {
            if tc.stores_shared_kv(l) {
                match tc.layer_types[l] {
                    LayerAttentionType::SlidingAttention => sl_state_src = l,
                    LayerAttentionType::FullAttention => fl_state_src = l,
                }
            }
            let (hd, kvh, _) = tc.layer_attn_dims(l);
            let stored_len = if tc.layer_types[l] == LayerAttentionType::SlidingAttention {
                state_len.min(GEMMA4_SLIDING_WINDOW)
            } else {
                state_len
            };
            let buf_bytes = (stored_len * kvh * hd * 2).max(64);
            k.push(dev.alloc_buffer(buf_bytes, Placement::Device)?);
            v.push(dev.alloc_buffer(buf_bytes, Placement::Device)?);
            bytes = bytes.saturating_add(buf_bytes * 2);
        }
        Ok(Self {
            k,
            v,
            sl_state_src,
            fl_state_src,
            sl_state_start,
            bytes,
            last_used: 0,
            text_ids: Vec::new(),
        })
    }
}

/// Bounded LRU cache of GPU-resident state prefix KV tensors.
struct StateKvCache<Buf> {
    entries: HashMap<StateCacheKey, CachedStateKv<Buf>>,
    total_bytes: usize,
    max_bytes: usize,
    max_entries: usize,
    clock: u64,
}

impl<Buf> StateKvCache<Buf> {
    fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            max_bytes,
            max_entries,
            clock: 0,
        }
    }

    const fn can_cache(&self, entry_bytes: usize) -> bool {
        entry_bytes > 0 && entry_bytes <= self.max_bytes && self.max_entries > 0
    }

    fn get(&mut self, key: &StateCacheKey) -> Option<&CachedStateKv<Buf>> {
        if !self.entries.contains_key(key) {
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.last_used = tick;
        }
        self.entries.get(key)
    }

    fn insert(&mut self, key: StateCacheKey, mut entry: CachedStateKv<Buf>) {
        if !self.can_cache(entry.bytes) {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while (self.total_bytes.saturating_add(entry.bytes) > self.max_bytes
            || self.entries.len() >= self.max_entries)
            && let Some(victim_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
        {
            if let Some(victim) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(victim.bytes);
            }
        }
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        self.total_bytes = self.total_bytes.saturating_add(entry.bytes);
        self.entries.insert(key, entry);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }
}

struct RuntimeScratch<B: Backend> {
    rope: RopeCache<B>,
    text: TextScratch<B>,
    vision: Option<VisionScratch<B>>,
    state_kv: StateKvCache<B::Buffer>,
    decode_kv: Option<DecodeKv<B::Buffer>>,
    decode_inputs: DecodeInputBuffers<B::Buffer>,
    readout: ReadoutBuffers<B::Buffer>,
}

struct DecodeInputBuffers<Buf> {
    ids: Buf,
    position: Buf,
    owner: Buf,
    starts: Buf,
    full_lens: Buf,
    sliding_lens: Buf,
}

impl<Buf> DecodeInputBuffers<Buf> {
    fn allocate<B: Backend<Buffer = Buf>>(dev: &B) -> Result<Self> {
        Ok(Self {
            ids: dev.device_buffer_from_slice(&[0_u32])?,
            position: dev.device_buffer_from_slice(&[0_u32])?,
            owner: dev.device_buffer_from_slice(&[0_u32])?,
            starts: dev.device_buffer_from_slice(&[0_u32])?,
            full_lens: dev.device_buffer_from_slice(&[0_u32])?,
            sliding_lens: dev.device_buffer_from_slice(&[0_u32])?,
        })
    }
}

struct ReadoutBuffers<Buf> {
    input: Buf,
    fused_input: Buf,
    logits: Buf,
    histogram: Buf,
    token_id: Buf,
}

/// Distribution and independent uniform draw for one GPU token readout.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sampling {
    /// Zero selects greedy decoding.
    pub temperature: f32,
    /// Maximum retained tokens, or zero for all.
    pub top_k: usize,
    /// Cumulative mass after top-k truncation.
    pub top_p: f32,
    /// Uniform variate in [0, 1).
    pub draw: f32,
}

enum IncrementalReadout {
    Hidden(Vec<bf16>),
    Token(u32),
}

impl<Buf> ReadoutBuffers<Buf> {
    fn allocate<B: Backend<Buffer = Buf>>(dev: &B, hidden: usize, vocab: usize) -> Result<Self> {
        Ok(Self {
            input: dev.alloc_buffer(hidden * 2, Placement::Host)?,
            fused_input: dev.alloc_buffer(hidden * 2, Placement::Device)?,
            logits: dev.alloc_buffer(vocab * 2, Placement::Device)?,
            histogram: dev.alloc_buffer(HISTOGRAM_BYTES, Placement::Device)?,
            token_id: dev.buffer_from_slice(&[0_u32])?,
        })
    }
}

/// GPU-resident Gemma 4 Strands Decider v2 model (`E2B` / `E4B` / `12B` / `31B`, text + vision).
pub struct StrandsDeciderModel<B: Backend> {
    dev: Arc<B>,
    config: StrandsDeciderConfig,
    kernels: Gemma4DeciderKernels<B>,
    tokenizer: Tokenizer,
    embed_tokens: WeightMatrix<B>,
    ple: Option<PleWeights<B>>,
    vision: Option<VisionTower<B>>,
    layers: Vec<DeciderLayer<B>>,
    final_norm: B::Buffer,
    readout_weight: Option<Vec<bf16>>,
    memory_bytes: usize,
    _residency: B::Residency,
    scratch: Mutex<RuntimeScratch<B>>,
}

impl<B: Backend> std::fmt::Debug for StrandsDeciderModel<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrandsDeciderModel")
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.config.text.hidden_size)
            .field("has_vision", &self.vision.is_some())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: StrandsDeciderBackend> StrandsDeciderModel<B> {
    /// Loads a Strands Decider v2 checkpoint directory onto `dev`.
    ///
    /// Automatically loads `vision_tower` + `embed_vision` when present, fuses `qkv_proj` and
    /// `gate_up_proj` weights on load, and skips unused `audio_tower.*` and redundant `k_proj` /
    /// `v_proj` / `k_norm` tensors on KV-shared layers (`l >= first_kv_shared_layer`).
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if config, tokenizer, weights, or GPU kernels fail to load.
    #[allow(clippy::disallowed_methods)]
    pub fn load(dev: Arc<B>, model_dir: &Path) -> Result<Self> {
        Self::load_with_vision(dev, model_dir, true)
    }

    /// Loads only the text backbone from a checkpoint, leaving optional vision weights unloaded.
    ///
    /// This is the appropriate entry point for text-only Gemma 4 chat. It keeps the public
    /// [`Self::load`] behavior used by the multimodal Strands Decider unchanged while avoiding
    /// residency for the unused `vision_tower` and `embed_vision` tensors.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if config, tokenizer, weights, or GPU kernels fail to load.
    #[allow(clippy::disallowed_methods)]
    pub fn load_text_only(dev: Arc<B>, model_dir: &Path) -> Result<Self> {
        Self::load_with_vision(dev, model_dir, false)
    }

    #[allow(clippy::disallowed_methods)]
    fn load_with_vision(dev: Arc<B>, model_dir: &Path, load_vision: bool) -> Result<Self> {
        let config = StrandsDeciderConfig::load_from_dir(model_dir)?;
        let kernels = Gemma4DeciderKernels::load(dev.as_ref())?;
        let repo = SafetensorsRepo::open(model_dir)?;

        let mut tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| StrandsDeciderError::Tokenizer(e.to_string()))?;
        tokenizer.set_encode_special_tokens(true);

        let pfx = if repo.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else if repo.contains("language_model.model.embed_tokens.weight") {
            "language_model.model"
        } else {
            "model"
        };

        let readout_weight = if model_dir.join("readout.safetensors").is_file() {
            let readout_repo = SafetensorsRepo::open_file(&model_dir.join("readout.safetensors"))?;
            let readout = load_bf16_vec(&readout_repo, "weight")?;
            let expected_readout = MAX_CODES * config.text.hidden_size;
            if readout.len() != expected_readout {
                return Err(StrandsDeciderError::Weight {
                    name: "readout.safetensors:weight".to_owned(),
                    reason: format!(
                        "expected {expected_readout} BF16 elements ([{MAX_CODES}, {}]), got {}",
                        config.text.hidden_size,
                        readout.len()
                    ),
                });
            }
            Some(readout)
        } else {
            None
        };

        let tc = &config.text;
        let embed_tokens =
            load_weight_matrix(dev.as_ref(), &repo, &format!("{pfx}.embed_tokens.weight"))?;
        let ple: Option<PleWeights<B>> = if tc.hidden_size_per_layer_input > 0 {
            Some(PleWeights {
                embed_tokens_per_layer: load_weight_matrix(
                    dev.as_ref(),
                    &repo,
                    &format!("{pfx}.embed_tokens_per_layer.weight"),
                )?,
                per_layer_model_projection: load_weight_matrix(
                    dev.as_ref(),
                    &repo,
                    &format!("{pfx}.per_layer_model_projection.weight"),
                )?,
                per_layer_projection_norm: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{pfx}.per_layer_projection_norm.weight"),
                )?,
            })
        } else {
            None
        };

        let vision = if load_vision
            && let Some(vcfg) = &config.vision
            && (repo.contains("model.vision_tower.patch_embedder.input_proj.weight")
                || repo.contains("vision_tower.patch_embedder.input_proj.weight"))
        {
            Some(VisionTower::load(
                dev.as_ref(),
                &repo,
                vcfg,
                tc.hidden_size,
            )?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let lp = format!("{pfx}.layers.{l}");
            let attn_type = tc.layer_types[l];
            let (head_dim, kv_heads, k_eq_v) = tc.layer_attn_dims(l);
            let inter_dim = tc.layer_intermediate_size(l);
            let is_shared = tc.is_kv_shared_layer(l);
            let stores_shared_kv = tc.stores_shared_kv(l);

            let input_layernorm =
                load_bf16_buf(dev.as_ref(), &repo, &format!("{lp}.input_layernorm.weight"))?;
            let q_norm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.self_attn.q_norm.weight"),
            )?;

            let attn_proj = if is_shared {
                AttnProj::SharedQOnly {
                    q_proj: load_weight_matrix(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.self_attn.q_proj.weight"),
                    )?,
                }
            } else {
                let q_name = format!("{lp}.self_attn.q_proj.weight");
                let k_name = format!("{lp}.self_attn.k_proj.weight");
                let v_name = format!("{lp}.self_attn.v_proj.weight");
                let qkv_proj = if k_eq_v {
                    load_concat_weight_matrix(dev.as_ref(), &repo, &[&q_name, &k_name])?
                } else {
                    load_concat_weight_matrix(dev.as_ref(), &repo, &[&q_name, &k_name, &v_name])?
                };
                let k_norm = load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.self_attn.k_norm.weight"),
                )?;
                AttnProj::FusedQkv {
                    qkv_proj,
                    k_norm,
                    k_eq_v,
                }
            };

            let o_proj = load_weight_matrix(
                dev.as_ref(),
                &repo,
                &format!("{lp}.self_attn.o_proj.weight"),
            )?;
            let post_attention_layernorm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.post_attention_layernorm.weight"),
            )?;
            let pre_feedforward_layernorm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.pre_feedforward_layernorm.weight"),
            )?;
            let gate_up_proj = load_concat_weight_matrix(
                dev.as_ref(),
                &repo,
                &[
                    &format!("{lp}.mlp.gate_proj.weight"),
                    &format!("{lp}.mlp.up_proj.weight"),
                ],
            )?;
            let down_proj =
                load_weight_matrix(dev.as_ref(), &repo, &format!("{lp}.mlp.down_proj.weight"))?;
            let post_feedforward_layernorm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.post_feedforward_layernorm.weight"),
            )?;

            let layer_ple = if tc.hidden_size_per_layer_input > 0 {
                Some(LayerPleWeights {
                    input_gate: load_weight_matrix(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.per_layer_input_gate.weight"),
                    )?,
                    projection: load_weight_matrix(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.per_layer_projection.weight"),
                    )?,
                    post_norm: load_bf16_buf(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.post_per_layer_input_norm.weight"),
                    )?,
                })
            } else {
                None
            };

            let layer_scalar = {
                let sname = format!("{lp}.layer_scalar");
                if repo.contains(&sname) {
                    let vals = load_bf16_vec(&repo, &sname)?;
                    vals.first().map_or(1.0, |v| v.to_f32())
                } else {
                    1.0
                }
            };

            layers.push(DeciderLayer {
                attn_type,
                head_dim,
                kv_heads,
                inter_dim,
                stores_shared_kv,
                input_layernorm,
                attn_proj,
                q_norm,
                o_proj,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                gate_up_proj,
                down_proj,
                post_feedforward_layernorm,
                ple: layer_ple,
                layer_scalar,
            });
        }

        let final_norm = load_bf16_buf(dev.as_ref(), &repo, &format!("{pfx}.norm.weight"))?;

        let mut memory_bytes = embed_tokens.memory_bytes()
            + final_norm.len_bytes()
            + readout_weight.as_ref().map_or(0, |weight| weight.len() * 2);
        if let Some(p) = &ple {
            memory_bytes += p.embed_tokens_per_layer.memory_bytes()
                + p.per_layer_model_projection.memory_bytes()
                + p.per_layer_projection_norm.len_bytes();
        }
        if let Some(v) = &vision {
            memory_bytes += v.memory_bytes();
        }
        for layer in &layers {
            memory_bytes += layer.memory_bytes();
        }

        let rope = RopeCache::build(dev.as_ref(), tc, INITIAL_ROPE_CACHE_POS)?;
        let text = TextScratch::allocate(dev.as_ref(), tc, vision.is_some(), 512, 32)?;

        // Wire & prefetch 100% of weights into GPU VRAM (CUDA `cuMemPrefetchAsync` / Metal
        // `MTLResidencySet`) so kernels stream at full VRAM bandwidth instead of PCIe faults!
        let mut weight_bufs: Vec<&B::Buffer> = Vec::with_capacity(512);
        embed_tokens.collect_buffers(&mut weight_bufs);
        weight_bufs.push(&final_norm);
        weight_bufs.push(&rope.sl_cos);
        weight_bufs.push(&rope.sl_sin);
        weight_bufs.push(&rope.fl_cos);
        weight_bufs.push(&rope.fl_sin);
        if let Some(p) = &ple {
            p.embed_tokens_per_layer.collect_buffers(&mut weight_bufs);
            p.per_layer_model_projection
                .collect_buffers(&mut weight_bufs);
            weight_bufs.push(&p.per_layer_projection_norm);
        }
        if let Some(v) = &vision {
            v.collect_weight_buffers(&mut weight_bufs);
        }
        for layer in &layers {
            layer.collect_weight_buffers(&mut weight_bufs);
        }
        let residency = dev.wire_buffers(&weight_bufs)?;
        let scratch = Mutex::new(RuntimeScratch {
            rope,
            text,
            vision: None,
            state_kv: StateKvCache::new(
                DEFAULT_STATE_KV_CACHE_BYTES,
                DEFAULT_STATE_KV_CACHE_MAX_ENTRIES,
            ),
            decode_kv: None,
            decode_inputs: DecodeInputBuffers::allocate(dev.as_ref())?,
            readout: ReadoutBuffers::allocate(dev.as_ref(), tc.hidden_size, tc.vocab_size)?,
        });

        let pad_tok = tc.pad_token_id;
        let model = Self {
            dev,
            config,
            kernels,
            tokenizer,
            embed_tokens,
            ple,
            vision,
            layers,
            final_norm,
            readout_weight,
            memory_bytes,
            _residency: residency,
            scratch,
        };
        // Touch every layer's GPU weight pages and warm Metal/CUDA pipeline caches during load so
        // the very first user request avoids a cold GPU page-fault spike.
        let _ = model.forward_single(&[pad_tok], &[], &[pad_tok], false, false);
        Ok(model)
    }

    /// Returns the loaded checkpoint configuration.
    #[must_use]
    pub const fn config(&self) -> &StrandsDeciderConfig {
        &self.config
    }

    /// Returns the loaded tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Returns whether this loaded checkpoint supports image inputs (`vision_tower` resident).
    #[must_use]
    pub const fn supports_images(&self) -> bool {
        self.vision.is_some()
    }

    /// Resident GPU + readout memory footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_weight_linear(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        weight: &WeightMatrix<B>,
        out: B::View<'_>,
        rows: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        match weight {
            WeightMatrix::DenseBf16(buffer) => self
                .kernels
                .linear_bf16(batch, x, buffer.view(), out, rows, n, k)
                .map_err(Into::into),
            WeightMatrix::AffineQuant(weight) => self
                .kernels
                .linear_quantized(batch, x, weight.as_view(), out, rows)
                .map_err(Into::into),
        }
    }

    fn profile_gpu_op(&self, batch: &mut B::Batch, label: &str) -> Result<()> {
        if std::env::var_os("TENSA_PROFILE_OPS").is_none() {
            return Ok(());
        }
        batch.set_label(label)?;
        let next = self.dev.begin_batch()?;
        let current = std::mem::replace(batch, next);
        current.commit_and_wait()?;
        Ok(())
    }

    fn encode_gate_up_geglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        weight: &WeightMatrix<B>,
        out: B::View<'_>,
        rows: u32,
    ) -> Result<bool> {
        if rows != 1 {
            return Ok(false);
        }
        let WeightMatrix::AffineQuant(weight) = weight else {
            return Ok(false);
        };
        self.kernels
            .linear_quantized_geglu(batch, x, weight.as_view(), out)
            .map_err(Into::into)
    }

    fn encode_ple_gate_geglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        weight: &WeightMatrix<B>,
        ple_in: B::View<'_>,
        out: B::View<'_>,
        rows: u32,
    ) -> Result<bool> {
        if rows != 1 {
            return Ok(false);
        }
        let WeightMatrix::AffineQuant(weight) = weight else {
            return Ok(false);
        };
        self.kernels
            .linear_quantized_ple_geglu(batch, x, weight.as_view(), ple_in, out)
            .map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_weight_embedding(
        &self,
        batch: &mut B::Batch,
        ids: B::View<'_>,
        weight: &WeightMatrix<B>,
        out: B::View<'_>,
        rows: u32,
        dim: u32,
        vocab: u32,
        scale: f32,
    ) -> Result<()> {
        match weight {
            WeightMatrix::DenseBf16(buffer) => self
                .kernels
                .embed_gather_scaled(batch, ids, buffer.view(), out, rows, dim, vocab, scale)
                .map_err(Into::into),
            WeightMatrix::AffineQuant(weight) => self
                .kernels
                .embed_lookup_quantized(batch, ids, weight.as_view(), out, rows, scale)
                .map_err(Into::into),
        }
    }

    /// Clears all entries from the cross-request state prefix KV cache, freeing their GPU buffers.
    pub fn clear_state_kv_cache(&self) {
        if let Ok(mut rt) = self.scratch.lock() {
            rt.decode_kv = None;
            rt.state_kv.clear();
        }
    }

    /// Returns `(cached_entries, cached_bytes)` currently held in the cross-request state prefix
    /// KV cache.
    #[must_use]
    pub fn state_kv_cache_stats(&self) -> (usize, usize) {
        self.scratch.lock().map_or((0, 0), |rt| {
            (rt.state_kv.entries.len(), rt.state_kv.total_bytes)
        })
    }

    /// Runs the native Gemma 4 text backbone and returns the final hidden state for the last
    /// token. This is used by the chat wrapper for tied-vocabulary projection and generation.
    ///
    /// # Errors
    /// Returns [`StrandsDeciderError`] when the token sequence is empty or GPU execution fails.
    pub fn forward_hidden_token_ids(&self, token_ids: &[u32]) -> Result<Vec<bf16>> {
        if token_ids.is_empty() {
            return Err(StrandsDeciderError::InvalidRequest(
                "token_ids must not be empty".to_owned(),
            ));
        }
        if token_ids.len() > PREFILL_CHUNK_SIZE {
            return self.forward_hidden_token_ids_chunked(token_ids);
        }
        self.forward_single(&[], &[], token_ids, false, true)
    }

    fn forward_hidden_token_ids_chunked(&self, token_ids: &[u32]) -> Result<Vec<bf16>> {
        let first_len = PREFILL_CHUNK_SIZE.min(token_ids.len().saturating_sub(1));
        let prefix = token_ids.get(..first_len).ok_or_else(|| {
            StrandsDeciderError::InvalidRequest(
                "token sequence is too short for chunked prefill".to_owned(),
            )
        })?;
        let rest = token_ids.get(first_len..).ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("token sequence slice is out of bounds".to_owned())
        })?;
        // Seed a bounded state-prefix cache. Subsequent chunks append into DecodeKv, whose full
        // attention rows grow contiguously and whose sliding rows use the existing 512-row ring.
        self.forward_single(prefix, &[], &[], true, true)?;
        let first_chunk_len = PREFILL_CHUNK_SIZE.min(rest.len());
        let first_chunk = rest.get(..first_chunk_len).ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("first prefill chunk is out of bounds".to_owned())
        })?;
        let (mut hidden, _) = self.forward_with_cache(prefix, &[], &[first_chunk], true, true)?;
        let d = self.config.text.hidden_size;
        let mut output = hidden.split_off(hidden.len().saturating_sub(d));
        let key = StateCacheKey::compute(prefix, &[], true);
        let remaining = rest.get(first_chunk_len..).ok_or_else(|| {
            StrandsDeciderError::InvalidRequest(
                "remaining prefill chunk is out of bounds".to_owned(),
            )
        })?;
        if !remaining.is_empty() {
            let mut rt = self.scratch.lock().map_err(|_| {
                StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
            })?;
            self.grow_decode_kv(&mut rt, rest.len())?;
        }
        for &token_id in remaining {
            let mut rt = self.scratch.lock().map_err(|_| {
                StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
            })?;
            let result = self.forward_incremental_from_cached_state_inner(
                &mut rt,
                &key,
                prefix.len(),
                token_id,
                None,
            )?;
            if let Some(IncrementalReadout::Hidden(next)) = result {
                output = next;
            } else {
                return Err(StrandsDeciderError::InvalidRequest(
                    "chunked prefill did not produce a hidden state".to_owned(),
                ));
            }
        }
        if let Ok(mut rt) = self.scratch.lock() {
            rt.decode_kv = None;
            rt.state_kv.clear();
        }
        Ok(output)
    }

    /// Grows the full-attention portion of the append-only question KV cache without touching
    /// the bounded text scratch arena. Sliding-attention rows remain a fixed-size ring buffer.
    fn grow_decode_kv(&self, rt: &mut RuntimeScratch<B>, capacity: usize) -> Result<()> {
        let Some(old) = rt.decode_kv.take() else {
            return Ok(());
        };
        if old.capacity >= capacity {
            rt.decode_kv = Some(old);
            return Ok(());
        }

        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let old_q_len = old.q_len;
        let mut grown = DecodeKv::allocate(dev, tc, old.key.clone(), capacity)?;
        let mut batch = dev.begin_batch()?;
        for l in 0..tc.first_kv_shared_layer() {
            let (head_dim, kv_heads, _) = tc.layer_attn_dims(l);
            let width = kv_heads.saturating_mul(head_dim);
            let rows = if tc.layer_types[l] == LayerAttentionType::SlidingAttention {
                GEMMA4_SLIDING_WINDOW
            } else {
                old_q_len
            };
            if rows == 0 {
                continue;
            }
            let bytes = rows.saturating_mul(width).saturating_mul(2);
            self.kernels.scatter_rows(
                &mut batch,
                old.k[l].slice(0, bytes.max(64))?,
                grown.k[l].view(),
                rows as u32,
                width as u32,
                0,
            )?;
            self.kernels.scatter_rows(
                &mut batch,
                old.v[l].slice(0, bytes.max(64))?,
                grown.v[l].view(),
                rows as u32,
                width as u32,
                0,
            )?;
        }
        batch.commit_and_wait()?;
        grown.q_len = old_q_len;
        grown.ids.extend_from_slice(&old.ids);
        rt.decode_kv = Some(grown);
        Ok(())
    }

    fn materialize_state_cache(
        &self,
        rt: &mut RuntimeScratch<B>,
        prefix_key: &StateCacheKey,
        full_key: &StateCacheKey,
        prefix_len: usize,
        state_len: usize,
    ) -> Result<()> {
        let prefix = rt.state_kv.entries.remove(prefix_key).ok_or_else(|| {
            StrandsDeciderError::Config("chunked state prefix cache is missing".to_owned())
        })?;
        rt.state_kv.total_bytes = rt.state_kv.total_bytes.saturating_sub(prefix.bytes);
        let decode = rt.decode_kv.take().ok_or_else(|| {
            StrandsDeciderError::Config("chunked state decode cache is missing".to_owned())
        })?;
        let rest_len = state_len.saturating_sub(prefix_len);
        if decode.key != *prefix_key || decode.q_len != rest_len {
            return Err(StrandsDeciderError::Config(
                "chunked state decode cache length mismatch".to_owned(),
            ));
        }

        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let mut full = CachedStateKv::allocate(dev, tc, state_len)?;
        full.text_ids = prefix.text_ids;
        full.text_ids.extend_from_slice(&decode.ids);
        let mut batch = dev.begin_batch()?;
        for l in 0..tc.first_kv_shared_layer() {
            let (head_dim, kv_heads, _) = tc.layer_attn_dims(l);
            let width = kv_heads.saturating_mul(head_dim);
            let row_bytes = width.saturating_mul(2);
            if tc.layer_types[l] == LayerAttentionType::FullAttention {
                if prefix_len > 0 {
                    self.kernels.scatter_rows(
                        &mut batch,
                        prefix.k[l].slice(0, prefix_len.saturating_mul(row_bytes).max(64))?,
                        full.k[l].view(),
                        prefix_len as u32,
                        width as u32,
                        0,
                    )?;
                }
                if rest_len > 0 {
                    self.kernels.scatter_rows(
                        &mut batch,
                        decode.k[l].slice(0, rest_len.saturating_mul(row_bytes).max(64))?,
                        full.k[l].view(),
                        rest_len as u32,
                        width as u32,
                        prefix_len as u32,
                    )?;
                    self.kernels.scatter_rows(
                        &mut batch,
                        decode.v[l].slice(0, rest_len.saturating_mul(row_bytes).max(64))?,
                        full.v[l].view(),
                        rest_len as u32,
                        width as u32,
                        prefix_len as u32,
                    )?;
                }
                if prefix_len > 0 {
                    self.kernels.scatter_rows(
                        &mut batch,
                        prefix.v[l].slice(0, prefix_len.saturating_mul(row_bytes).max(64))?,
                        full.v[l].view(),
                        prefix_len as u32,
                        width as u32,
                        0,
                    )?;
                }
                continue;
            }

            let keep = state_len.min(GEMMA4_SLIDING_WINDOW);
            let target_start = state_len.saturating_sub(keep);
            let prefix_count = prefix_len.saturating_sub(target_start).min(keep);
            if prefix_count > 0 {
                let source_start = target_start.saturating_sub(prefix.sl_state_start);
                let bytes = prefix_count.saturating_mul(row_bytes);
                self.kernels.scatter_rows(
                    &mut batch,
                    prefix.k[l].slice(source_start.saturating_mul(row_bytes), bytes.max(64))?,
                    full.k[l].view(),
                    prefix_count as u32,
                    width as u32,
                    0,
                )?;
                self.kernels.scatter_rows(
                    &mut batch,
                    prefix.v[l].slice(source_start.saturating_mul(row_bytes), bytes.max(64))?,
                    full.v[l].view(),
                    prefix_count as u32,
                    width as u32,
                    0,
                )?;
            }
            let rest_count = keep.saturating_sub(prefix_count);
            if rest_count > 0 {
                let relative_start = target_start.max(prefix_len).saturating_sub(prefix_len);
                let ring_start = relative_start % GEMMA4_SLIDING_WINDOW;
                let first = rest_count.min(GEMMA4_SLIDING_WINDOW - ring_start);
                let first_bytes = first.saturating_mul(row_bytes);
                self.kernels.scatter_rows(
                    &mut batch,
                    decode.k[l].slice(ring_start.saturating_mul(row_bytes), first_bytes.max(64))?,
                    full.k[l].view(),
                    first as u32,
                    width as u32,
                    prefix_count as u32,
                )?;
                self.kernels.scatter_rows(
                    &mut batch,
                    decode.v[l].slice(ring_start.saturating_mul(row_bytes), first_bytes.max(64))?,
                    full.v[l].view(),
                    first as u32,
                    width as u32,
                    prefix_count as u32,
                )?;
                if first < rest_count {
                    let second = rest_count - first;
                    let second_bytes = second.saturating_mul(row_bytes);
                    self.kernels.scatter_rows(
                        &mut batch,
                        decode.k[l].slice(0, second_bytes.max(64))?,
                        full.k[l].view(),
                        second as u32,
                        width as u32,
                        (prefix_count + first) as u32,
                    )?;
                    self.kernels.scatter_rows(
                        &mut batch,
                        decode.v[l].slice(0, second_bytes.max(64))?,
                        full.v[l].view(),
                        second as u32,
                        width as u32,
                        (prefix_count + first) as u32,
                    )?;
                }
            }
        }
        batch.commit_and_wait()?;
        rt.state_kv.insert(full_key.clone(), full);
        Ok(())
    }

    /// Runs one causal question sequence after a reusable state prefix and returns its last
    /// hidden row. The state prefix KV tensors are retained by the model's GPU cache.
    ///
    /// # Errors
    /// Returns [`StrandsDeciderError`] when either sequence is empty or GPU execution fails.
    pub fn forward_hidden_with_state_prefix(
        &self,
        state_ids: &[u32],
        question_ids: &[u32],
    ) -> Result<Vec<bf16>> {
        if state_ids.is_empty() || question_ids.is_empty() {
            return Err(StrandsDeciderError::InvalidRequest(
                "state and question token IDs must not be empty".to_owned(),
            ));
        }
        self.forward_hidden_with_state_prefix_chunked(state_ids, question_ids)
    }

    fn forward_hidden_with_state_prefix_chunked(
        &self,
        state_ids: &[u32],
        question_ids: &[u32],
    ) -> Result<Vec<bf16>> {
        let mut processed_len = {
            let mut rt = self.scratch.lock().map_err(|_| {
                StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
            })?;
            if !rt
                .state_kv
                .can_cache(CachedStateKv::<B::Buffer>::estimate_bytes(
                    &self.config.text,
                    state_ids.len(),
                ))
            {
                return Err(StrandsDeciderError::InvalidRequest(
                    "prompt exceeds state KV cache budget".into(),
                ));
            }
            let mut matched = rt
                .state_kv
                .entries
                .iter()
                .filter(|(key, entry)| {
                    key.causal
                        && key.num_images == 0
                        && entry.text_ids.len() == key.state_len
                        && state_ids.starts_with(&entry.text_ids)
                })
                .map(|(key, _)| key.state_len)
                .max()
                .unwrap_or(0);
            // Only promote a complete, verified suffix. A partially matching ring may
            // already have overwritten rows required by the shorter prefix.
            if let Some(decode) = rt.decode_kv.as_ref()
                && decode.key.num_images == 0
                && decode.key.causal
                && decode.ids.len() == decode.q_len
                && decode.q_len > 0
                && let Some(entry) = rt.state_kv.entries.get(&decode.key)
                && entry.text_ids.len() == decode.key.state_len
                && let Some(rest) = state_ids.strip_prefix(entry.text_ids.as_slice())
                && rest.starts_with(&decode.ids)
                && decode.key.state_len + decode.q_len > matched
            {
                let key = decode.key.clone();
                matched = key.state_len + decode.q_len;
                let full = StateCacheKey::compute(&state_ids[..matched], &[], true);
                self.materialize_state_cache(&mut rt, &key, &full, key.state_len, matched)?;
            }
            rt.decode_kv = None;
            matched
        };
        if processed_len == 0 {
            processed_len = PREFILL_CHUNK_SIZE.min(state_ids.len());
            self.forward_single(&state_ids[..processed_len], &[], &[], true, true)?;
        }
        let mut old_key = StateCacheKey::compute(&state_ids[..processed_len], &[], true);
        while processed_len < state_ids.len() {
            let chunk_end = state_ids.len().min(processed_len + PREFILL_CHUNK_SIZE);
            let chunk = state_ids.get(processed_len..chunk_end).ok_or_else(|| {
                StrandsDeciderError::InvalidRequest("state chunk is out of bounds".to_owned())
            })?;
            self.try_forward_from_cached_state(&old_key, processed_len, &[chunk], true)?
                .ok_or_else(|| {
                    StrandsDeciderError::Config("state prefix evicted during prefill".into())
                })?;
            let new_state = state_ids.get(..chunk_end).ok_or_else(|| {
                StrandsDeciderError::InvalidRequest("new state prefix is out of bounds".to_owned())
            })?;
            let new_key = StateCacheKey::compute(new_state, &[], true);
            let mut rt = self.scratch.lock().map_err(|_| {
                StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
            })?;
            self.materialize_state_cache(&mut rt, &old_key, &new_key, processed_len, chunk_end)?;
            old_key = new_key;
            processed_len = chunk_end;
        }
        let hidden = self
            .try_forward_from_cached_state(&old_key, processed_len, &[question_ids], true)?
            .ok_or_else(|| {
                StrandsDeciderError::Config("state prefix evicted during prefill".into())
            })?;
        let width = self.config.text.hidden_size;
        let last = hidden
            .len()
            .checked_sub(width)
            .ok_or_else(|| StrandsDeciderError::InvalidRequest("empty hidden output".to_owned()))?;
        Ok(hidden[last..].to_vec())
    }

    /// Prefills a causal multimodal state once. Subsequent steps need only the returned key.
    ///
    /// # Errors
    /// Fails if the tower or cache is unavailable, or prefill fails.
    pub fn image_prefix(&self, ids: &[u32], images: &[PreparedImage]) -> Result<ImagePrefix> {
        if ids.is_empty() || images.is_empty() || !self.supports_images() {
            return Err(StrandsDeciderError::InvalidRequest(
                "expected a nonempty prompt and a loaded vision tower".into(),
            ));
        }
        let key = StateCacheKey::compute(ids, images, true);
        let cached = {
            let mut rt = self.scratch.lock().map_err(|_| {
                StrandsDeciderError::Config("internal scratch lock poisoned".into())
            })?;
            if !rt
                .state_kv
                .can_cache(CachedStateKv::<B::Buffer>::estimate_bytes(
                    &self.config.text,
                    ids.len(),
                ))
            {
                return Err(StrandsDeciderError::InvalidRequest(
                    "image prompt exceeds state KV cache budget".into(),
                ));
            }
            rt.decode_kv = None;
            rt.state_kv.entries.contains_key(&key)
        };
        if !cached {
            self.forward_single(ids, images, &[], true, true)?;
        }
        Ok(ImagePrefix(key))
    }

    /// Seeds or appends to the generated suffix of a cached image prompt.
    ///
    /// # Errors
    /// Fails on an empty suffix, cache eviction, or GPU failure.
    pub fn image_prefix_hidden(&self, prefix: &ImagePrefix, suffix: &[u32]) -> Result<Vec<bf16>> {
        self.try_forward_from_cached_state(&prefix.0, prefix.0.state_len, &[suffix], true)?
            .ok_or_else(|| {
                StrandsDeciderError::InvalidRequest(
                    "empty suffix or image prefix no longer cached".into(),
                )
            })
    }

    /// Returns the greedy next token using the exact multimodal state key.
    ///
    /// # Errors
    /// Fails on an empty suffix, cache eviction, or GPU failure.
    pub fn image_prefix_greedy(&self, prefix: &ImagePrefix, suffix: &[u32]) -> Result<u32> {
        self.image_prefix_token(prefix, suffix, Sampling::default())
    }

    /// Selects a token using the configured GPU distribution.
    ///
    /// # Errors
    /// Returns an error for invalid inputs or GPU failures.
    pub fn image_prefix_token(
        &self,
        prefix: &ImagePrefix,
        suffix: &[u32],
        sampling: Sampling,
    ) -> Result<u32> {
        if let Some(token) =
            self.try_token_from_cached_state(&prefix.0, prefix.0.state_len, suffix, sampling)?
        {
            return Ok(token);
        }
        self.token_from_hidden(&self.image_prefix_hidden(prefix, suffix)?, sampling)
    }

    /// Runs a question sequence while retaining its KV rows for append-only single-token decode.
    ///
    /// The first call may use the existing batched question path to seed the cache. Subsequent
    /// calls with one appended token reuse all earlier question K/V rows without recomputation.
    ///
    /// # Errors
    /// Returns [`StrandsDeciderError`] when either sequence is empty or GPU execution fails.
    pub fn forward_hidden_with_state_prefix_incremental(
        &self,
        state_ids: &[u32],
        question_ids: &[u32],
    ) -> Result<Vec<bf16>> {
        if state_ids.is_empty() || question_ids.is_empty() {
            return Err(StrandsDeciderError::InvalidRequest(
                "state and question token IDs must not be empty".to_owned(),
            ));
        }
        let (hidden, _) = self.forward_with_cache(state_ids, &[], &[question_ids], true, true)?;
        let width = self.config.text.hidden_size;
        let last = hidden
            .len()
            .checked_sub(width)
            .ok_or_else(|| StrandsDeciderError::InvalidRequest("empty hidden output".to_owned()))?;
        Ok(hidden[last..].to_vec())
    }

    /// Computes one append-only greedy decode token with a single GPU submission after the
    /// question KV cache has been seeded.
    ///
    /// The first call seeds the cache and falls back to the public hidden-state path.  Later
    /// calls fuse the final RMSNorm, tied vocabulary GEMV, and GPU argmax into the transformer
    /// command buffer, copying only the resulting four-byte token ID to the host.
    ///
    /// # Errors
    /// Returns [`StrandsDeciderError`] when either sequence is empty or GPU execution fails.
    pub fn greedy_token_with_state_prefix_incremental(
        &self,
        state_ids: &[u32],
        question_ids: &[u32],
    ) -> Result<u32> {
        self.token_with_state_prefix_incremental(state_ids, question_ids, Sampling::default())
    }

    /// Selects a token using the configured GPU distribution.
    ///
    /// # Errors
    /// Returns an error for invalid inputs or GPU failures.
    pub fn token_with_state_prefix_incremental(
        &self,
        state_ids: &[u32],
        question_ids: &[u32],
        sampling: Sampling,
    ) -> Result<u32> {
        if state_ids.is_empty() || question_ids.is_empty() {
            return Err(StrandsDeciderError::InvalidRequest(
                "state and question token IDs must not be empty".to_owned(),
            ));
        }
        // Once the append-only decode cache is seeded, its key is already the exact state used by
        // this generation session. Reusing it avoids hashing a long prompt for every token. The
        // non-incremental entry point clears this cache before starting a new session.
        if question_ids.len() > 1 {
            let mut rt = self.scratch.lock().map_err(|_| {
                StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
            })?;
            let fast_key = rt.decode_kv.as_ref().and_then(|decode| {
                (decode.q_len.saturating_add(1) == question_ids.len()
                    && decode.key.num_images == 0
                    && decode.key.causal
                    && decode.key.state_len == state_ids.len()
                    && rt.state_kv.entries.contains_key(&decode.key))
                .then(|| decode.key.clone())
            });
            if let Some(key) = fast_key {
                let token_id = *question_ids.last().ok_or_else(|| {
                    StrandsDeciderError::InvalidRequest(
                        "question token IDs must not be empty".to_owned(),
                    )
                })?;
                let result = self.forward_incremental_from_cached_state_inner(
                    &mut rt,
                    &key,
                    state_ids.len(),
                    token_id,
                    Some(sampling),
                )?;
                if let Some(IncrementalReadout::Token(token)) = result {
                    return Ok(token);
                }
            }
        }
        let key = StateCacheKey::compute(state_ids, &[], true);
        if let Some(token) =
            self.try_token_from_cached_state(&key, state_ids.len(), question_ids, sampling)?
        {
            return Ok(token);
        }
        let hidden = self.forward_hidden_with_state_prefix_incremental(state_ids, question_ids)?;
        self.token_from_hidden(&hidden, sampling)
    }

    /// Computes tied `embed_tokens` vocabulary logits from one final hidden state on the GPU.
    ///
    /// # Errors
    /// Returns [`StrandsDeciderError`] when the hidden width is invalid or GPU execution fails.
    pub fn logits_from_hidden(&self, hidden: &[bf16]) -> Result<Vec<f32>> {
        let d = self.config.text.hidden_size;
        if hidden.len() != d {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "hidden state width {} does not match model width {d}",
                hidden.len()
            )));
        }
        let vocab = self.config.text.vocab_size;
        let input = self.dev.buffer_from_slice(hidden)?;
        let output = self.dev.alloc_buffer(vocab * 2, Placement::Host)?;
        let mut batch = self.dev.begin_batch()?;
        self.encode_weight_linear(
            &mut batch,
            input.view(),
            &self.embed_tokens,
            output.view(),
            1,
            u32::try_from(vocab).map_err(|_| {
                StrandsDeciderError::InvalidRequest("vocabulary size exceeds u32".to_owned())
            })?,
            u32::try_from(d).map_err(|_| {
                StrandsDeciderError::InvalidRequest("hidden size exceeds u32".to_owned())
            })?,
        )?;
        batch.commit_and_wait()?;
        let bytes = output.as_bytes()?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&raw| bf16::from_le_bytes(raw).to_f32())
            .collect())
    }

    /// Computes the greedy next token fully on the GPU and copies only its four-byte ID back.
    ///
    /// # Errors
    /// Returns [`StrandsDeciderError`] when the hidden width is invalid or GPU execution fails.
    pub fn greedy_token_from_hidden(&self, hidden: &[bf16]) -> Result<u32> {
        self.token_from_hidden(hidden, Sampling::default())
    }

    /// Selects a token using the configured GPU distribution.
    ///
    /// # Errors
    /// Returns an error for invalid inputs or GPU failures.
    pub fn token_from_hidden(&self, hidden: &[bf16], sampling: Sampling) -> Result<u32> {
        let d = self.config.text.hidden_size;
        if hidden.len() != d {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "hidden state width {} does not match model width {d}",
                hidden.len()
            )));
        }
        let vocab = self.config.text.vocab_size;
        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        self.dev.write_device_slice(&mut rt.readout.input, hidden)?;
        let mut batch = self.dev.begin_batch()?;
        self.encode_weight_linear(
            &mut batch,
            rt.readout.input.view(),
            &self.embed_tokens,
            rt.readout.logits.view(),
            1,
            u32::try_from(vocab).map_err(|_| {
                StrandsDeciderError::InvalidRequest("vocabulary size exceeds u32".to_owned())
            })?,
            u32::try_from(d).map_err(|_| {
                StrandsDeciderError::InvalidRequest("hidden size exceeds u32".to_owned())
            })?,
        )?;
        batch.barrier()?;
        self.select_token(&mut batch, &rt.readout, sampling)?;
        batch.commit_and_wait()?;
        rt.readout
            .token_id
            .read_scalar::<u32>(0)
            .map_err(Into::into)
    }

    fn select_token(
        &self,
        batch: &mut B::Batch,
        buffers: &ReadoutBuffers<B::Buffer>,
        sampling: Sampling,
    ) -> Result<()> {
        let vocab = u32::try_from(self.config.text.vocab_size).map_err(|_| {
            StrandsDeciderError::InvalidRequest("vocabulary size exceeds u32".into())
        })?;
        if sampling.temperature == 0.0 {
            self.kernels.argmax_bf16(
                batch,
                buffers.logits.view(),
                buffers.token_id.view(),
                vocab,
            )?;
        } else {
            let cap = self.config.text.final_logit_softcapping;
            let cap = if cap.is_finite() && cap > 0.0 {
                cap
            } else {
                30.0
            };
            let k = if sampling.top_k == 0 {
                vocab
            } else {
                sampling.top_k.min(vocab as usize) as u32
            };
            self.kernels.sample(
                batch,
                buffers.logits.view(),
                buffers.histogram.view(),
                buffers.token_id.view(),
                GemmaSample {
                    vocab,
                    k,
                    cap,
                    inv_temp: sampling.temperature.max(f32::EPSILON).recip(),
                    p: sampling.top_p.clamp(0.0, 1.0),
                    draw: sampling.draw,
                },
            )?;
        }
        Ok(())
    }

    /// Evaluates a System-One [`DecideRequest`] end-to-end and returns calibrated probabilities,
    /// answers, confidences, and latency metrics.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid request, missing vision tower for image inputs,
    /// context overflow, or GPU execution error.
    pub fn decide(&self, request: &DecideRequest, model_id: &str) -> Result<DecideResponse> {
        let t0 = Instant::now();
        let rendered = render_request(
            request,
            &self.tokenizer,
            self.config.decision.max_length_validated,
        )?;
        let (final_hidden, state_cache_hit) = self.forward_rendered(&rendered)?;
        let d = self.config.text.hidden_size;

        let mut answers = OrderedMap::new();
        for (idx, q) in rendered.questions.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let readout = self.readout_weight.as_ref().ok_or_else(|| {
                StrandsDeciderError::InvalidRequest(
                    "decision readout is unavailable for tied-vocabulary checkpoints".to_owned(),
                )
            })?;
            let raw_logits = readout_logits_bf16(readout, row, d);
            let probs = code_probabilities(
                &raw_logits[..q.options.len()],
                self.config.decision.final_logit_softcapping,
                self.config.decision.temperature,
            );
            let answer = format_answer(q, &probs);
            answers.push(q.name.clone(), answer);
        }

        let state_tokens = rendered.state_ids.len();
        let question_tokens: usize = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.len())
            .sum();
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(DecideResponse {
            model: model_id.to_owned(),
            answers,
            usage: DecideUsage {
                state_tokens,
                question_tokens,
                total_tokens: state_tokens + question_tokens,
                latency_ms,
                state_cache_hit,
            },
        })
    }

    /// Low-level probability forward over pre-tokenized `state_ids` + `question_ids` slices
    /// (optional `images`), returning one calibrated probability vector per question.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors or invalid input errors.
    pub fn forward_token_ids(
        &self,
        state_ids: &[u32],
        question_ids: &[&[u32]],
        option_counts: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        self.forward_token_ids_with_images(state_ids, &[], question_ids, option_counts)
    }

    /// Low-level probability forward supporting both pre-tokenized IDs and prepared images.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors or invalid input errors.
    pub fn forward_token_ids_with_images(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        question_ids: &[&[u32]],
        option_counts: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        let (final_hidden, _) =
            self.forward_with_cache(state_ids, images, question_ids, false, false)?;
        let d = self.config.text.hidden_size;
        let mut out = Vec::with_capacity(question_ids.len());
        for (idx, &n_opts) in option_counts.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let readout = self.readout_weight.as_ref().ok_or_else(|| {
                StrandsDeciderError::InvalidRequest(
                    "decision readout is unavailable for tied-vocabulary checkpoints".to_owned(),
                )
            })?;
            let raw_logits = readout_logits_bf16(readout, row, d);
            out.push(code_probabilities(
                &raw_logits[..n_opts],
                self.config.decision.final_logit_softcapping,
                self.config.decision.temperature,
            ));
        }
        Ok(out)
    }

    fn forward_rendered(&self, rendered: &RenderedRequest) -> Result<(Vec<bf16>, bool)> {
        let q_slices: Vec<&[u32]> = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.as_slice())
            .collect();
        self.forward_with_cache(
            &rendered.state_ids,
            &rendered.images,
            &q_slices,
            false,
            false,
        )
    }

    fn try_token_from_cached_state(
        &self,
        cache_key: &StateCacheKey,
        s_state: usize,
        question_ids: &[u32],
        sampling: Sampling,
    ) -> Result<Option<u32>> {
        let Some(&token_id) = question_ids.last() else {
            return Ok(None);
        };
        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        let Some(decode) = rt.decode_kv.as_ref() else {
            return Ok(None);
        };
        if decode.key != *cache_key
            || decode.q_len.saturating_add(1) != question_ids.len()
            || !rt.state_kv.entries.contains_key(cache_key)
        {
            return Ok(None);
        }
        self.forward_incremental_from_cached_state_inner(
            &mut rt,
            cache_key,
            s_state,
            token_id,
            Some(sampling),
        )
        .map(|result| match result {
            Some(IncrementalReadout::Token(token)) => Some(token),
            Some(IncrementalReadout::Hidden(_)) | None => None,
        })
    }

    fn forward_with_cache(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        questions: &[&[u32]],
        incremental: bool,
        causal: bool,
    ) -> Result<(Vec<bf16>, bool)> {
        if !images.is_empty() && self.vision.is_none() {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        }

        let cache_key = StateCacheKey::compute(state_ids, images, causal);
        if !incremental {
            let mut rt = self.scratch.lock().map_err(|_| {
                StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
            })?;
            // A non-incremental request starts a new generation session. Dropping the previous
            // decode rows lets the hot append-only path below trust its resident key without
            // hashing the complete state prefix on every token.
            rt.decode_kv = None;
        }
        if let Some(hidden) =
            self.try_forward_from_cached_state(&cache_key, state_ids.len(), questions, incremental)?
        {
            return Ok((hidden, true));
        }

        let hidden = if questions.len() == 1 {
            self.forward_single(state_ids, images, questions[0], true, causal)?
        } else {
            self.forward_shared_prefix(state_ids, images, questions, true, causal)?
        };
        Ok((hidden, false))
    }

    /// Encodes `images` via `vision_tower` + `embed_vision` and scatters them into `hidden` at
    /// each image's `[span_start .. span_start + num_soft_tokens]` inside the active `batch`.
    #[allow(clippy::too_many_arguments)]
    fn encode_and_scatter_images(
        &self,
        batch: &mut B::Batch,
        vision_scratch: &VisionScratch<B>,
        vision_embeds: B::View<'_>,
        hidden: B::View<'_>,
        images: &[PreparedImage],
        patch_bufs: &[B::Buffer],
    ) -> Result<()> {
        let Some(vision) = &self.vision else {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        };
        let d = self.config.text.hidden_size as u32;
        for (img, pbuf) in images.iter().zip(patch_bufs) {
            vision.encode_image(
                &self.kernels,
                batch,
                vision_scratch,
                pbuf.view(),
                img.patch_w,
                img.patch_h,
                B::reborrow(vision_embeds),
            )?;
            self.kernels.scatter_rows(
                batch,
                B::reborrow(vision_embeds),
                B::reborrow(hidden),
                img.num_soft_tokens as u32,
                d,
                img.span_start as u32,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    /// Fast path when the state prefix KV (`0..first_shared`) is already cached on GPU:
    /// skips Vision Tower encoding and ALL state tokens, running ONLY the `total_q` question
    /// tokens across `0..first_shared` (attending directly over cached `K_state/V_state` with zero
    /// copy) and `num_q` last tokens across `first_shared..num_layers`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    fn try_forward_from_cached_state(
        &self,
        cache_key: &StateCacheKey,
        s_state: usize,
        questions: &[&[u32]],
        incremental: bool,
    ) -> Result<Option<Vec<bf16>>> {
        let num_q = questions.len();
        let total_q: usize = questions.iter().map(|q| q.len()).sum();
        if num_q == 0 || total_q == 0 {
            return Ok(None);
        }

        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;

        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        if !rt.state_kv.entries.contains_key(cache_key) {
            return Ok(None);
        }

        let incremental_q_len = rt
            .decode_kv
            .as_ref()
            .filter(|decode| decode.key == *cache_key && decode.q_len + 1 == total_q)
            .map(|decode| decode.q_len);
        if incremental
            && num_q == 1
            && let Some(old_q_len) = incremental_q_len
        {
            return match self.forward_incremental_from_cached_state_inner(
                &mut rt,
                cache_key,
                s_state,
                questions[0][old_q_len],
                None,
            )? {
                Some(IncrementalReadout::Hidden(hidden)) => Ok(Some(hidden)),
                Some(IncrementalReadout::Token(_)) | None => Ok(None),
            };
        }

        let mut q_all_ids = Vec::with_capacity(total_q);
        let mut q_pos_ids = Vec::with_capacity(total_q);
        let mut q_owner = Vec::with_capacity(total_q);
        let mut q_starts = Vec::with_capacity(num_q);
        let mut q_lens = Vec::with_capacity(num_q);
        let mut last_row_indices = Vec::with_capacity(num_q);
        let mut last_pos_ids = Vec::with_capacity(num_q);
        let mut last_owner = Vec::with_capacity(num_q);
        let mut max_q_len = 0_usize;

        for (r, q) in questions.iter().enumerate() {
            let start = q_all_ids.len();
            let qlen = q.len();
            max_q_len = max_q_len.max(qlen);
            q_starts.push(start as u32);
            q_lens.push(qlen as u32);
            q_all_ids.extend_from_slice(q);
            for offset in 0..qlen {
                q_pos_ids.push((s_state + offset) as u32);
                q_owner.push(r as u32);
            }
            last_row_indices.push((start + qlen - 1) as u32);
            last_pos_ids.push((s_state + qlen - 1) as u32);
            last_owner.push(r as u32);
        }

        let max_pos = s_state + max_q_len;
        let dev = self.dev.as_ref();
        let q_ids_buf = dev.device_buffer_from_slice(&q_all_ids)?;
        let q_pos_buf = dev.device_buffer_from_slice(&q_pos_ids)?;
        let q_owner_buf = dev.device_buffer_from_slice(&q_owner)?;
        let q_starts_buf = dev.device_buffer_from_slice(&q_starts)?;
        let q_lens_buf = dev.device_buffer_from_slice(&q_lens)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_row_indices)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos_ids)?;
        let last_owner_buf = dev.device_buffer_from_slice(&last_owner)?;

        rt.rope.ensure_capacity(dev, tc, max_pos)?;
        rt.text
            .ensure_capacity(dev, tc, self.vision.is_some(), total_q, num_q)?;

        let seed_decode = incremental
            && total_q <= 2048
            && !rt
                .decode_kv
                .as_ref()
                .is_some_and(|decode| decode.key == *cache_key && decode.q_len == total_q);
        if seed_decode {
            let capacity = total_q.saturating_add(256).next_power_of_two().max(1024);
            rt.decode_kv = Some(DecodeKv::allocate(dev, tc, cache_key.clone(), capacity)?);
        }

        let RuntimeScratch {
            rope,
            text: ts,
            state_kv,
            decode_kv,
            ..
        } = &mut *rt;
        let Some(cached) = state_kv.get(cache_key) else {
            return Ok(None);
        };
        let decode = if seed_decode {
            decode_kv.as_mut()
        } else {
            None
        };

        let mut batch = dev.begin_batch()?;

        self.encode_weight_embedding(
            &mut batch,
            q_ids_buf.view(),
            &self.embed_tokens,
            ts.hidden.view(),
            total_q as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.encode_weight_embedding(
                &mut batch,
                q_ids_buf.view(),
                &ple_w.embed_tokens_per_layer,
                tok_ple.view(),
                total_q as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            batch.barrier()?;
            self.encode_weight_linear(
                &mut batch,
                ts.hidden.view(),
                &ple_w.per_layer_model_projection,
                ctx_ple.view(),
                total_q as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_q as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
        }
        batch.barrier()?;

        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let (kq_dst, vq_dst) = if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => {
                        (ts.shared_sl_k.view(), ts.shared_sl_v.view())
                    }
                    LayerAttentionType::FullAttention => {
                        (ts.shared_fl_k.view(), ts.shared_fl_v.view())
                    }
                }
            } else {
                (ts.k.view(), ts.v.view())
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * total_q * ple_dim * 2, total_q * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            let cached_state_start = if layer.attn_type == LayerAttentionType::SlidingAttention {
                cached.sl_state_start
            } else {
                0
            };
            let (cached_head_dim, cached_kv_heads, _) = tc.layer_attn_dims(l);
            let cached_state_len = s_state.saturating_sub(cached_state_start);
            let cached_bytes = cached_state_len
                .saturating_mul(cached_kv_heads)
                .saturating_mul(cached_head_dim)
                .saturating_mul(2);
            let cached_k = cached.k[l].slice(0, cached_bytes.max(64))?;
            let cached_v = cached.v[l].slice(0, cached_bytes.max(64))?;
            self.encode_non_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                cached_k,
                cached_v,
                kq_dst,
                vq_dst,
                None,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                q_pos_buf.view(),
                q_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                cached_state_len as u32,
                total_q as u32,
                cached_state_start as u32,
                s_state as u32,
                cache_key.causal,
            )?;
            if let Some(decode) = decode.as_ref() {
                let width = layer.kv_heads * layer.head_dim;
                if layer.attn_type == LayerAttentionType::SlidingAttention {
                    let keep = total_q.min(GEMMA4_SLIDING_WINDOW);
                    let source_start = total_q - keep;
                    let destination_start = source_start % GEMMA4_SLIDING_WINDOW;
                    let first = keep.min(GEMMA4_SLIDING_WINDOW - destination_start);
                    let row_bytes = width.saturating_mul(2);
                    self.kernels.scatter_rows(
                        &mut batch,
                        kq_dst.subslice(
                            source_start.saturating_mul(row_bytes),
                            first.saturating_mul(row_bytes).max(64),
                        )?,
                        decode.k[l].view(),
                        first as u32,
                        width as u32,
                        destination_start as u32,
                    )?;
                    self.kernels.scatter_rows(
                        &mut batch,
                        vq_dst.subslice(
                            source_start.saturating_mul(row_bytes),
                            first.saturating_mul(row_bytes).max(64),
                        )?,
                        decode.v[l].view(),
                        first as u32,
                        width as u32,
                        destination_start as u32,
                    )?;
                    if first < keep {
                        let second = keep - first;
                        self.kernels.scatter_rows(
                            &mut batch,
                            kq_dst.subslice(
                                (source_start + first).saturating_mul(row_bytes),
                                second.saturating_mul(row_bytes).max(64),
                            )?,
                            decode.k[l].view(),
                            second as u32,
                            width as u32,
                            0,
                        )?;
                        self.kernels.scatter_rows(
                            &mut batch,
                            vq_dst.subslice(
                                (source_start + first).saturating_mul(row_bytes),
                                second.saturating_mul(row_bytes).max(64),
                            )?,
                            decode.v[l].view(),
                            second as u32,
                            width as u32,
                            0,
                        )?;
                    }
                } else {
                    self.kernels.scatter_rows(
                        &mut batch,
                        kq_dst,
                        decode.k[l].view(),
                        total_q as u32,
                        width as u32,
                        0,
                    )?;
                    self.kernels.scatter_rows(
                        &mut batch,
                        vq_dst,
                        decode.v[l].view(),
                        total_q as u32,
                        width as u32,
                        0,
                    )?;
                }
            }
        }

        // Exact last-token slice (`total_q -> Q`) + KV-shared layers (`first_shared..num_layers`)
        self.kernels.gather_rows(
            &mut batch,
            ts.hidden.view(),
            last_row_buf.view(),
            ts.hidden_sliced.view(),
            num_q as u32,
            d as u32,
            1,
            (total_q * d) as u32,
            (num_q * d) as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            self.kernels.gather_rows(
                &mut batch,
                layer_ple.view(),
                last_row_buf.view(),
                sliced_ple.view(),
                num_q as u32,
                ple_dim as u32,
                num_layers as u32,
                (total_q * ple_dim) as u32,
                (num_q * ple_dim) as u32,
            )?;
        }
        batch.barrier()?;

        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (
                cos_v,
                sin_v,
                ks_src,
                vs_src,
                kq_src,
                vq_src,
                cached_state_len,
                cached_state_start,
            ) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => {
                    let (head_dim, kv_heads, _) = tc.layer_attn_dims(cached.sl_state_src);
                    let state_start = cached.sl_state_start;
                    let state_len = s_state.saturating_sub(state_start);
                    let bytes = state_len
                        .saturating_mul(kv_heads)
                        .saturating_mul(head_dim)
                        .saturating_mul(2);
                    (
                        rope.sl_cos.view(),
                        rope.sl_sin.view(),
                        cached.k[cached.sl_state_src].slice(0, bytes.max(64))?,
                        cached.v[cached.sl_state_src].slice(0, bytes.max(64))?,
                        ts.shared_sl_k.view(),
                        ts.shared_sl_v.view(),
                        state_len,
                        state_start,
                    )
                }
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    cached.k[cached.fl_state_src].view(),
                    cached.v[cached.fl_state_src].view(),
                    ts.shared_fl_k.view(),
                    ts.shared_fl_v.view(),
                    s_state,
                    0,
                ),
            };
            let ple_view = match (ts.ple_sliced.as_ref(), ts.ple_gate.as_ref()) {
                (Some(sliced_ple), Some(ple_gate)) => Some((
                    sliced_ple.slice(l * num_q * ple_dim * 2, num_q * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden_sliced.view(),
                ts.norm.view(),
                ts.q.view(),
                ks_src,
                vs_src,
                kq_src,
                vq_src,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                last_pos_buf.view(),
                last_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                cached_state_len as u32,
                num_q as u32,
                cached_state_start as u32,
                s_state as u32,
                cache_key.causal,
            )?;
        }

        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden_sliced.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            num_q as u32,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        if let Some(decode) = decode {
            decode.q_len = total_q;
            if num_q == 1 {
                decode.ids.extend_from_slice(questions[0]);
            }
        }

        let bytes = &ts.out_host.as_bytes()?[..num_q * d * 2];
        let output = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect();
        if total_q > 1024 {
            rt.text
                .compact_after_prefill(dev, tc, self.vision.is_some())?;
        }
        Ok(Some(output))
    }

    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn forward_incremental_from_cached_state_inner(
        &self,
        rt: &mut RuntimeScratch<B>,
        cache_key: &StateCacheKey,
        s_state: usize,
        token_id: u32,
        sampling: Option<Sampling>,
    ) -> Result<Option<IncrementalReadout>> {
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        if let Some(capacity) = rt
            .decode_kv
            .as_ref()
            .filter(|d| d.q_len == d.capacity)
            .map(|d| d.capacity * 2)
        {
            self.grow_decode_kv(rt, capacity)?;
        }
        let Some(cached) = rt.state_kv.get(cache_key) else {
            return Ok(None);
        };
        let Some(decode) = rt.decode_kv.as_mut() else {
            return Ok(None);
        };
        let old_q_len = decode.q_len;
        let new_q_len = old_q_len.saturating_add(1);
        if new_q_len > decode.capacity {
            return Ok(None);
        }

        let dev = self.dev.as_ref();
        rt.rope
            .ensure_capacity(dev, tc, s_state.saturating_add(new_q_len))?;
        rt.text
            .ensure_capacity(dev, tc, self.vision.is_some(), 1, 1)?;
        let (state_start, q_start, _state_window_len, q_window_len) =
            sliding_window_bounds(s_state, new_q_len, GEMMA4_SLIDING_WINDOW);

        let RuntimeScratch {
            rope,
            text: ts,
            decode_kv,
            decode_inputs,
            readout,
            ..
        } = rt;
        dev.write_device_slice(&mut decode_inputs.ids, &[token_id])?;
        dev.write_device_slice(&mut decode_inputs.position, &[(s_state + old_q_len) as u32])?;
        dev.write_device_slice(&mut decode_inputs.owner, &[0_u32])?;
        dev.write_device_slice(&mut decode_inputs.starts, &[0_u32])?;
        dev.write_device_slice(&mut decode_inputs.full_lens, &[new_q_len as u32])?;
        dev.write_device_slice(&mut decode_inputs.sliding_lens, &[q_window_len as u32])?;
        let ids_buf = &decode_inputs.ids;
        let pos_buf = &decode_inputs.position;
        let owner_buf = &decode_inputs.owner;
        let starts_buf = &decode_inputs.starts;
        let full_lens_buf = &decode_inputs.full_lens;
        let sliding_lens_buf = &decode_inputs.sliding_lens;
        let Some(decode) = decode_kv.as_mut() else {
            return Ok(None);
        };
        let profile_stages = std::env::var_os("TENSA_PROFILE_STAGES").is_some();
        let profile_layers = std::env::var_os("TENSA_PROFILE_LAYERS").is_some();
        let mut batch = dev.begin_unretained_batch()?;
        self.encode_weight_embedding(
            &mut batch,
            ids_buf.view(),
            &self.embed_tokens,
            ts.hidden.view(),
            1,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.encode_weight_embedding(
                &mut batch,
                ids_buf.view(),
                &ple_w.embed_tokens_per_layer,
                tok_ple.view(),
                1,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            batch.barrier()?;
            self.encode_weight_linear(
                &mut batch,
                ts.hidden.view(),
                &ple_w.per_layer_model_projection,
                ctx_ple.view(),
                1,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                1,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
        }
        batch.barrier()?;
        if profile_stages {
            batch.set_label("embed_ple")?;
            batch.commit_and_wait()?;
            batch = dev.begin_unretained_batch()?;
        }

        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let width = layer.kv_heads * layer.head_dim;
            let slot_row = if layer.attn_type == LayerAttentionType::SlidingAttention {
                old_q_len % GEMMA4_SLIDING_WINDOW
            } else {
                old_q_len
            };
            let slot = slot_row.saturating_mul(width).saturating_mul(2);
            let k_slot = decode.k[l].slice(slot, width.saturating_mul(2))?;
            let v_slot = decode.v[l].slice(slot, width.saturating_mul(2))?;
            let (
                k_state,
                v_state,
                k_q_all,
                v_q_all,
                state_len,
                q_lens,
                actual_state_start,
                q_base,
                ring_src_k,
                ring_src_v,
            ) = if layer.attn_type == LayerAttentionType::SlidingAttention {
                let actual_state_start = state_start.max(cached.sl_state_start);
                let actual_state_len = s_state.saturating_sub(actual_state_start);
                // Once the question has advanced past the sliding window, the cached state
                // contributes zero rows. Keep the view anchored at the start of the allocation
                // in that case because a zero-row logical range can have an absolute start just
                // beyond the compact cached prefix buffer.
                let state_offset = if actual_state_len == 0 {
                    0
                } else {
                    actual_state_start
                        .saturating_sub(cached.sl_state_start)
                        .saturating_mul(width)
                        .saturating_mul(2)
                };
                let state_bytes = actual_state_len.saturating_mul(width).saturating_mul(2);
                (
                    cached.k[l].slice(state_offset, state_bytes.max(64))?,
                    cached.v[l].slice(state_offset, state_bytes.max(64))?,
                    ts.shared_sl_k.view(),
                    ts.shared_sl_v.view(),
                    actual_state_len as u32,
                    sliding_lens_buf.view(),
                    actual_state_start,
                    s_state.saturating_add(q_start),
                    Some(decode.k[l].view()),
                    Some(decode.v[l].view()),
                )
            } else {
                (
                    cached.k[l].view(),
                    cached.v[l].view(),
                    decode.k[l].view(),
                    decode.v[l].view(),
                    s_state as u32,
                    full_lens_buf.view(),
                    0,
                    s_state,
                    None,
                    None,
                )
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * ple_dim * 2, ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_non_shared_layer_incremental(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                k_state,
                v_state,
                k_slot,
                v_slot,
                k_q_all,
                v_q_all,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                ts.attn_partial.view(),
                pos_buf.view(),
                owner_buf.view(),
                starts_buf.view(),
                q_lens,
                cos_v,
                sin_v,
                ple_view,
                state_len,
                new_q_len as u32,
                actual_state_start as u32,
                q_base as u32,
                true,
                ring_src_k,
                ring_src_v,
                q_start % GEMMA4_SLIDING_WINDOW,
                q_window_len,
                width,
                self.layers
                    .get(l + 1)
                    .map(|next| next.input_layernorm.view()),
            )?;
            if profile_layers {
                batch.set_label(&format!("non_shared_{l}"))?;
                batch.commit_and_wait()?;
                batch = dev.begin_unretained_batch()?;
            }
        }

        if profile_stages {
            batch.set_label("non_shared_layers")?;
            batch.commit_and_wait()?;
            batch = dev.begin_unretained_batch()?;
        }

        if q_window_len > 0 {
            let (hd, kvh, _) = tc.layer_attn_dims(cached.sl_state_src);
            let width = kvh.saturating_mul(hd);
            let ring_start = q_start % GEMMA4_SLIDING_WINDOW;
            let row_bytes = width.saturating_mul(2);
            let first_len = q_window_len.min(GEMMA4_SLIDING_WINDOW.saturating_sub(ring_start));
            let first_bytes = first_len.saturating_mul(row_bytes);
            self.kernels.scatter_rows(
                &mut batch,
                decode.k[cached.sl_state_src]
                    .slice(ring_start.saturating_mul(row_bytes), first_bytes.max(64))?,
                ts.shared_sl_k.view(),
                first_len as u32,
                width as u32,
                0,
            )?;
            self.kernels.scatter_rows(
                &mut batch,
                decode.v[cached.sl_state_src]
                    .slice(ring_start.saturating_mul(row_bytes), first_bytes.max(64))?,
                ts.shared_sl_v.view(),
                first_len as u32,
                width as u32,
                0,
            )?;
            if first_len < q_window_len {
                let second_len = q_window_len - first_len;
                let second_bytes = second_len.saturating_mul(row_bytes);
                self.kernels.scatter_rows(
                    &mut batch,
                    decode.k[cached.sl_state_src].slice(0, second_bytes.max(64))?,
                    ts.shared_sl_k.view(),
                    second_len as u32,
                    width as u32,
                    first_len as u32,
                )?;
                self.kernels.scatter_rows(
                    &mut batch,
                    decode.v[cached.sl_state_src].slice(0, second_bytes.max(64))?,
                    ts.shared_sl_v.view(),
                    second_len as u32,
                    width as u32,
                    first_len as u32,
                )?;
            }
            batch.barrier()?;
        }

        if profile_stages {
            batch.set_label("sliding_ring_scatter")?;
            batch.commit_and_wait()?;
            batch = dev.begin_unretained_batch()?;
        }

        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (
                cos_v,
                sin_v,
                ks_src,
                vs_src,
                kq_src,
                vq_src,
                state_len,
                q_lens,
                actual_state_start,
                q_base,
            ) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => {
                    let (hd, kvh, _) = tc.layer_attn_dims(cached.sl_state_src);
                    let width = kvh.saturating_mul(hd);
                    let actual_state_start = state_start.max(cached.sl_state_start);
                    let actual_state_len = s_state.saturating_sub(actual_state_start);
                    // See the non-shared path above. A zero-row state view still needs a valid
                    // backend slice, even when its logical absolute start is beyond the cache.
                    let state_offset = if actual_state_len == 0 {
                        0
                    } else {
                        actual_state_start
                            .saturating_sub(cached.sl_state_start)
                            .saturating_mul(width)
                            .saturating_mul(2)
                    };
                    let state_bytes = actual_state_len.saturating_mul(width).saturating_mul(2);
                    (
                        rope.sl_cos.view(),
                        rope.sl_sin.view(),
                        cached.k[cached.sl_state_src].slice(state_offset, state_bytes.max(64))?,
                        cached.v[cached.sl_state_src].slice(state_offset, state_bytes.max(64))?,
                        ts.shared_sl_k.view(),
                        ts.shared_sl_v.view(),
                        actual_state_len as u32,
                        sliding_lens_buf.view(),
                        actual_state_start,
                        s_state.saturating_add(q_start),
                    )
                }
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    cached.k[cached.fl_state_src].view(),
                    cached.v[cached.fl_state_src].view(),
                    decode.k[cached.fl_state_src].view(),
                    decode.v[cached.fl_state_src].view(),
                    s_state as u32,
                    full_lens_buf.view(),
                    0,
                    s_state,
                ),
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * ple_dim * 2, ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_incremental(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.q.view(),
                ks_src,
                vs_src,
                kq_src,
                vq_src,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                ts.attn_partial.view(),
                pos_buf.view(),
                owner_buf.view(),
                starts_buf.view(),
                q_lens,
                cos_v,
                sin_v,
                ple_view,
                state_len,
                new_q_len as u32,
                actual_state_start as u32,
                q_base as u32,
                true,
                self.layers
                    .get(l + 1)
                    .map(|next| next.input_layernorm.view()),
            )?;
            if profile_layers {
                batch.set_label(&format!("shared_{l}"))?;
                batch.commit_and_wait()?;
                batch = dev.begin_unretained_batch()?;
            }
        }

        if profile_stages {
            batch.set_label("shared_layers")?;
            batch.commit_and_wait()?;
            batch = dev.begin_unretained_batch()?;
        }

        if let Some(sampling) = sampling {
            self.kernels.rmsnorm(
                &mut batch,
                ts.hidden.view(),
                Some(self.final_norm.view()),
                readout.fused_input.view(),
                1,
                d as u32,
                eps,
            )?;
            batch.barrier()?;
            let vocab = u32::try_from(tc.vocab_size).map_err(|_| {
                StrandsDeciderError::InvalidRequest("vocabulary size exceeds u32".to_owned())
            })?;
            self.encode_weight_linear(
                &mut batch,
                readout.fused_input.view(),
                &self.embed_tokens,
                readout.logits.view(),
                1,
                vocab,
                d as u32,
            )?;
            batch.barrier()?;
            self.select_token(&mut batch, readout, sampling)?;
            if profile_stages {
                batch.set_label("readout_argmax")?;
            }
            batch.commit_and_wait()?;
            decode.q_len = new_q_len;
            decode.ids.push(token_id);
            return Ok(Some(IncrementalReadout::Token(
                readout.token_id.read_scalar::<u32>(0)?,
            )));
        }

        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            1,
            d as u32,
            eps,
        )?;
        if profile_stages {
            batch.set_label("readout_hidden")?;
        }
        batch.commit_and_wait()?;
        decode.q_len = new_q_len;
        decode.ids.push(token_id);
        let bytes = &ts.out_host.as_bytes()?[..d * 2];
        Ok(Some(IncrementalReadout::Hidden(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b))
                .collect(),
        )))
    }

    /// Single-question fast path: one `StateSplit` pass over layers `0..first_kv_shared`, then
    /// exact slice to `S = 1` (last token only!) across all `num_kv_shared_layers` layers.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn forward_single(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        question_ids: &[u32],
        store_state_kv: bool,
        causal: bool,
    ) -> Result<Vec<bf16>> {
        if !images.is_empty() && self.vision.is_none() {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        }

        let s_state = state_ids.len();
        let total_s = s_state + question_ids.len();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let img_tok = self.config.image_token_id;
        let pad_tok = tc.pad_token_id;

        // Replace `<|image|>` placeholders with `pad_token_id` for text & PLE embedding tables
        // (matching `Gemma4Model.forward` lines 2375-2390).
        let mut llm_ids = Vec::with_capacity(total_s);
        for &id in state_ids {
            llm_ids.push(if !images.is_empty() && id == img_tok {
                pad_tok
            } else {
                id
            });
        }
        llm_ids.extend_from_slice(question_ids);
        let pos_all: Vec<u32> = (0..total_s as u32).collect();
        let last_pos = [(total_s - 1) as u32];

        let dev = self.dev.as_ref();
        let ids_buf = dev.device_buffer_from_slice(&llm_ids)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_pos)?;
        let patch_bufs: Vec<B::Buffer> = images
            .iter()
            .map(|im| dev.device_buffer_from_slice(&im.patches_bf16))
            .collect::<std::result::Result<_, _>>()?;

        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        rt.rope.ensure_capacity(dev, tc, total_s)?;
        rt.text
            .ensure_capacity(dev, tc, self.vision.is_some(), total_s, 1)?;
        if !images.is_empty()
            && let Some(vis) = &self.vision
        {
            let max_p = images
                .iter()
                .map(|im| im.patch_w * im.patch_h)
                .max()
                .unwrap_or(2520);
            match rt.vision.as_mut() {
                Some(vs) => vs.ensure_capacity(dev, vis.config(), max_p)?,
                None => {
                    rt.vision = Some(VisionScratch::allocate(dev, vis.config(), max_p.max(2520))?)
                }
            }
        }

        let RuntimeScratch {
            rope,
            text: ts,
            vision: vis_scratch,
            state_kv,
            ..
        } = &mut *rt;

        let pending_cache = if store_state_kv
            && s_state > 0
            && state_kv.can_cache(CachedStateKv::<B::Buffer>::estimate_bytes(tc, s_state))
        {
            Some((
                StateCacheKey::compute(state_ids, images, causal),
                CachedStateKv::allocate(dev, tc, s_state)?,
            ))
        } else {
            None
        };

        let mut batch = dev.begin_batch()?;

        // 1. Text token embeddings + optional Vision Tower scatter
        self.encode_weight_embedding(
            &mut batch,
            ids_buf.view(),
            &self.embed_tokens,
            ts.hidden.view(),
            total_s as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        if !images.is_empty()
            && let (Some(vs), Some(vemb)) = (vis_scratch.as_ref(), ts.vision_embeds.as_ref())
        {
            self.encode_and_scatter_images(
                &mut batch,
                vs,
                vemb.view(),
                ts.hidden.view(),
                images,
                &patch_bufs,
            )?;
        }

        // 2. Per-Layer Embeddings (computed AFTER vision embeddings are scattered into `hidden`)
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.encode_weight_embedding(
                &mut batch,
                ids_buf.view(),
                &ple_w.embed_tokens_per_layer,
                tok_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            self.encode_weight_linear(
                &mut batch,
                ts.hidden.view(),
                &ple_w.per_layer_model_projection,
                ctx_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_s as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        // 3. Non-KV-shared layers (`0..first_shared`) on full `[total_s]` sequence with
        //    `StateSplit`
        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let (k_dst, v_dst) = if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => {
                        (ts.shared_sl_k.view(), ts.shared_sl_v.view())
                    }
                    LayerAttentionType::FullAttention => {
                        (ts.shared_fl_k.view(), ts.shared_fl_v.view())
                    }
                }
            } else {
                (ts.k.view(), ts.v.view())
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * total_s * ple_dim * 2, total_s * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            let cache_dst = pending_cache.as_ref().map(|(_, c)| {
                let source_start = if layer.attn_type == LayerAttentionType::SlidingAttention {
                    s_state.saturating_sub(GEMMA4_SLIDING_WINDOW)
                } else {
                    0
                };
                (
                    c.k[l].view(),
                    c.v[l].view(),
                    s_state.saturating_sub(source_start) as u32,
                    source_start as u32,
                )
            });
            self.encode_non_shared_layer_single(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                k_dst,
                v_dst,
                cache_dst,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                pos_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                total_s as u32,
                s_state as u32,
                0,
                causal,
            )?;
        }

        // 4. Exact last-token slice before KV-shared layers
        self.kernels.gather_rows(
            &mut batch,
            ts.hidden.view(),
            last_row_buf.view(),
            ts.hidden_sliced.view(),
            1,
            d as u32,
            1,
            (total_s * d) as u32,
            d as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            self.kernels.gather_rows(
                &mut batch,
                layer_ple.view(),
                last_row_buf.view(),
                sliced_ple.view(),
                1,
                ple_dim as u32,
                num_layers as u32,
                (total_s * ple_dim) as u32,
                ple_dim as u32,
            )?;
        }
        batch.barrier()?;

        // 5. KV-shared layers (`first_shared..num_layers`) on `S = 1` ONLY!
        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, k_src, v_src) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    rope.sl_cos.view(),
                    rope.sl_sin.view(),
                    ts.shared_sl_k.view(),
                    ts.shared_sl_v.view(),
                ),
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    ts.shared_fl_k.view(),
                    ts.shared_fl_v.view(),
                ),
            };
            let ple_view = match (ts.ple_sliced.as_ref(), ts.ple_gate.as_ref()) {
                (Some(sliced_ple), Some(ple_gate)) => Some((
                    sliced_ple.slice(l * ple_dim * 2, ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_single(
                &mut batch,
                layer,
                ts.hidden_sliced.view(),
                ts.norm.view(),
                ts.q.view(),
                k_src,
                v_src,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                last_row_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                total_s as u32,
                causal,
            )?;
        }

        // 6. Final RMSNorm directly into host-visible `out_host`
        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden_sliced.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            1,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        if let Some((key, mut entry)) = pending_cache {
            if causal && images.is_empty() {
                entry.text_ids.extend_from_slice(state_ids);
            }
            state_kv.insert(key, entry);
        }

        let output = ts.out_host.as_bytes()?[..d * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect();
        if total_s > 1024 {
            rt.text
                .compact_after_prefill(dev, tc, self.vision.is_some())?;
        }
        Ok(output)
    }

    /// Multi-question single-pass fused shared-prefix fast path:
    /// 1. Fused pass (`0..first_shared`): packs `[state || q0 || q1 || ...]` into `total_s` tokens
    ///    and evaluates all linear projections (`qkv`, `o`, `gate_up`, `down`, PLE) ONCE per layer
    ///    while `shared_prefix_sdpa` isolates state tokens (`owner = 0` -> state-only bidir) and
    ///    each question (`owner = r + 1` -> shared state + own question tokens) with zero state KV
    ///    copy and no separate state pass.
    /// 2. Exact last-token slice (`total_s -> Q` rows) before `first_shared`.
    /// 3. Batched KV-shared layers (`first_shared..num_layers`) on ONLY `Q` rows!
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    fn forward_shared_prefix(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        questions: &[&[u32]],
        store_state_kv: bool,
        causal: bool,
    ) -> Result<Vec<bf16>> {
        if !images.is_empty() && self.vision.is_none() {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        }

        let s_state = state_ids.len();
        let num_q = questions.len();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let img_tok = self.config.image_token_id;
        let pad_tok = tc.pad_token_id;

        let total_q: usize = questions.iter().map(|q| q.len()).sum();
        let total_s = s_state + total_q;

        let mut all_ids = Vec::with_capacity(total_s);
        let mut all_pos_ids = Vec::with_capacity(total_s);
        let mut all_owner = Vec::with_capacity(total_s);
        // Owner 0 represents state tokens (`q_lens[0] == 0` -> attends only to `[0..s_state)`).
        // Owners `1..=num_q` represent each question (`[start_r .. start_r + qlen)`).
        let mut q_starts = Vec::with_capacity(num_q + 1);
        let mut q_lens = Vec::with_capacity(num_q + 1);
        q_starts.push(0_u32);
        q_lens.push(0_u32);

        for (pos, &id) in state_ids.iter().enumerate() {
            all_ids.push(if !images.is_empty() && id == img_tok {
                pad_tok
            } else {
                id
            });
            all_pos_ids.push(pos as u32);
            all_owner.push(0_u32);
        }

        let mut last_row_indices = Vec::with_capacity(num_q);
        let mut last_pos_ids = Vec::with_capacity(num_q);
        let mut last_owner = Vec::with_capacity(num_q);
        let mut max_q_len = 0_usize;

        for (r, q) in questions.iter().enumerate() {
            let start = all_ids.len();
            let qlen = q.len();
            let owner = (r + 1) as u32;
            max_q_len = max_q_len.max(qlen);
            q_starts.push(start as u32);
            q_lens.push(qlen as u32);
            all_ids.extend_from_slice(q);
            for offset in 0..qlen {
                all_pos_ids.push((s_state + offset) as u32);
                all_owner.push(owner);
            }
            last_row_indices.push((start + qlen - 1) as u32);
            last_pos_ids.push((s_state + qlen - 1) as u32);
            last_owner.push(owner);
        }

        let max_pos = s_state + max_q_len;

        let dev = self.dev.as_ref();
        let all_ids_buf = dev.device_buffer_from_slice(&all_ids)?;
        let all_pos_buf = dev.device_buffer_from_slice(&all_pos_ids)?;
        let all_owner_buf = dev.device_buffer_from_slice(&all_owner)?;
        let q_starts_buf = dev.device_buffer_from_slice(&q_starts)?;
        let q_lens_buf = dev.device_buffer_from_slice(&q_lens)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_row_indices)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos_ids)?;
        let last_owner_buf = dev.device_buffer_from_slice(&last_owner)?;
        let patch_bufs: Vec<B::Buffer> = images
            .iter()
            .map(|im| dev.device_buffer_from_slice(&im.patches_bf16))
            .collect::<std::result::Result<_, _>>()?;

        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        rt.rope.ensure_capacity(dev, tc, max_pos)?;
        rt.text
            .ensure_capacity(dev, tc, self.vision.is_some(), total_s, num_q)?;
        if !images.is_empty()
            && let Some(vis) = &self.vision
        {
            let max_p = images
                .iter()
                .map(|im| im.patch_w * im.patch_h)
                .max()
                .unwrap_or(2520);
            match rt.vision.as_mut() {
                Some(vs) => vs.ensure_capacity(dev, vis.config(), max_p)?,
                None => {
                    rt.vision = Some(VisionScratch::allocate(dev, vis.config(), max_p.max(2520))?)
                }
            }
        }

        let RuntimeScratch {
            rope,
            text: ts,
            vision: vis_scratch,
            state_kv,
            ..
        } = &mut *rt;

        let pending_cache = if store_state_kv
            && s_state > 0
            && state_kv.can_cache(CachedStateKv::<B::Buffer>::estimate_bytes(tc, s_state))
        {
            Some((
                StateCacheKey::compute(state_ids, images, causal),
                CachedStateKv::allocate(dev, tc, s_state)?,
            ))
        } else {
            None
        };

        let mut batch = dev.begin_batch()?;

        // ===================================================================
        // PASS 1: Fused Shared State + Batched Questions (`0..first_shared`)
        // ===================================================================
        self.encode_weight_embedding(
            &mut batch,
            all_ids_buf.view(),
            &self.embed_tokens,
            ts.hidden.view(),
            total_s as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        if !images.is_empty()
            && let (Some(vs), Some(vemb)) = (vis_scratch.as_ref(), ts.vision_embeds.as_ref())
        {
            self.encode_and_scatter_images(
                &mut batch,
                vs,
                vemb.view(),
                ts.hidden.view(),
                images,
                &patch_bufs,
            )?;
        }

        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.encode_weight_embedding(
                &mut batch,
                all_ids_buf.view(),
                &ple_w.embed_tokens_per_layer,
                tok_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            self.encode_weight_linear(
                &mut batch,
                ts.hidden.view(),
                &ple_w.per_layer_model_projection,
                ctx_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_s as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let (kv_k, kv_v) = if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => (&ts.shared_sl_k, &ts.shared_sl_v),
                    LayerAttentionType::FullAttention => (&ts.shared_fl_k, &ts.shared_fl_v),
                }
            } else {
                (&ts.k, &ts.v)
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * total_s * ple_dim * 2, total_s * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            let cache_dst = pending_cache.as_ref().map(|(_, c)| {
                let source_start = if layer.attn_type == LayerAttentionType::SlidingAttention {
                    s_state.saturating_sub(GEMMA4_SLIDING_WINDOW)
                } else {
                    0
                };
                (
                    c.k[l].view(),
                    c.v[l].view(),
                    s_state.saturating_sub(source_start) as u32,
                    source_start as u32,
                )
            });
            self.encode_non_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                kv_k.view(),
                kv_v.view(),
                kv_k.view(),
                kv_v.view(),
                cache_dst,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                all_pos_buf.view(),
                all_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                total_s as u32,
                0,
                0,
                causal,
            )?;
        }

        // ===================================================================
        // PASS 2: Exact Last-Token Slice (`total_s -> Q`) + KV-Shared Layers
        // ===================================================================
        self.kernels.gather_rows(
            &mut batch,
            ts.hidden.view(),
            last_row_buf.view(),
            ts.hidden_sliced.view(),
            num_q as u32,
            d as u32,
            1,
            (total_s * d) as u32,
            (num_q * d) as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            self.kernels.gather_rows(
                &mut batch,
                layer_ple.view(),
                last_row_buf.view(),
                sliced_ple.view(),
                num_q as u32,
                ple_dim as u32,
                num_layers as u32,
                (total_s * ple_dim) as u32,
                (num_q * ple_dim) as u32,
            )?;
        }
        batch.barrier()?;

        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, kv_k, kv_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    rope.sl_cos.view(),
                    rope.sl_sin.view(),
                    &ts.shared_sl_k,
                    &ts.shared_sl_v,
                ),
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    &ts.shared_fl_k,
                    &ts.shared_fl_v,
                ),
            };
            let ple_view = match (ts.ple_sliced.as_ref(), ts.ple_gate.as_ref()) {
                (Some(sliced_ple), Some(ple_gate)) => Some((
                    sliced_ple.slice(l * num_q * ple_dim * 2, num_q * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden_sliced.view(),
                ts.norm.view(),
                ts.q.view(),
                kv_k.view(),
                kv_v.view(),
                kv_k.view(),
                kv_v.view(),
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                last_pos_buf.view(),
                last_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                num_q as u32,
                0,
                0,
                causal,
            )?;
        }

        // Final RMSNorm directly into host-visible `out_host` (`[num_q, D]`)
        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden_sliced.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            num_q as u32,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        if let Some((key, mut entry)) = pending_cache {
            if causal && images.is_empty() {
                entry.text_ids.extend_from_slice(state_ids);
            }
            state_kv.insert(key, entry);
        }

        let bytes = &ts.out_host.as_bytes()?[..num_q * d * 2];
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect())
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer_single(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        qkv_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_dst: B::View<'_>,
        v_dst: B::View<'_>,
        cache_kv_dst: Option<(B::View<'_>, B::View<'_>, u32, u32)>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
        split: u32,
        q_position_offset: u32,
        causal: bool,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let eps = tc.rms_norm_eps;

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let qkv_dim = (n_heads + if *k_eq_v { kv_heads } else { 2 * kv_heads }) * hd;

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;

        self.encode_weight_linear(
            batch,
            B::reborrow(norm_buf),
            qkv_proj,
            B::reborrow(qkv_buf),
            seq_len,
            qkv_dim,
            d,
        )?;
        batch.barrier()?;

        self.kernels.qkv_norm_rope_split(
            batch,
            qkv_buf,
            layer.q_norm.view(),
            k_norm.view(),
            pos_ids,
            cos_tbl,
            sin_tbl,
            B::reborrow(q_buf),
            B::reborrow(k_dst),
            B::reborrow(v_dst),
            QkvNormRopeSplitParams {
                s: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        if let Some((ck_dst, cv_dst, n_state_rows, source_start)) = cache_kv_dst {
            let width = kv_heads * hd;
            let source = k_dst.subslice(
                source_start as usize * width as usize * 2,
                n_state_rows as usize * width as usize * 2,
            )?;
            let source_v = v_dst.subslice(
                source_start as usize * width as usize * 2,
                n_state_rows as usize * width as usize * 2,
            )?;
            self.kernels
                .scatter_rows(batch, source, ck_dst, n_state_rows, width, 0)?;
            self.kernels
                .scatter_rows(batch, source_v, cv_dst, n_state_rows, width, 0)?;
        }

        self.kernels.prefix_bidir_sdpa(
            batch,
            q_buf,
            k_dst,
            v_dst,
            B::reborrow(attn_out),
            PrefixBidirSdpaParams {
                q_len: seq_len,
                kv_len: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                split,
                scale: 1.0,
                q_position_offset,
                causal: u32::from(causal),
                sliding_window: if layer.attn_type == LayerAttentionType::SlidingAttention {
                    GEMMA4_SLIDING_WINDOW as u32
                } else {
                    0
                },
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, seq_len,
            None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer_incremental(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        qkv_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        k_q_slot: B::View<'_>,
        v_q_slot: B::View<'_>,
        k_q_all: B::View<'_>,
        v_q_all: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        attn_partial: B::View<'_>,
        pos_ids: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        state_len: u32,
        _q_len: u32,
        state_start: u32,
        q_base: u32,
        causal: bool,
        ring_src_k: Option<B::View<'_>>,
        ring_src_v: Option<B::View<'_>>,
        ring_start: usize,
        ring_len: usize,
        ring_width: usize,
        next_input_layernorm: Option<B::View<'_>>,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let eps = tc.rms_norm_eps;
        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let qkv_dim = (n_heads + if *k_eq_v { kv_heads } else { 2 * kv_heads }) * hd;

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            1,
            d,
            eps,
        )?;
        self.profile_gpu_op(batch, "input_layernorm")?;
        batch.barrier()?;
        self.encode_weight_linear(batch, norm_buf, qkv_proj, qkv_buf, 1, qkv_dim, d)?;
        self.profile_gpu_op(batch, "qkv_proj")?;
        batch.barrier()?;
        self.kernels.qkv_norm_rope_split(
            batch,
            qkv_buf,
            layer.q_norm.view(),
            k_norm.view(),
            pos_ids,
            cos_tbl,
            sin_tbl,
            B::reborrow(q_buf),
            k_q_slot,
            v_q_slot,
            QkvNormRopeSplitParams {
                s: 1,
                n_heads,
                kv_heads,
                head_dim: hd,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        self.profile_gpu_op(batch, "qkv_norm_rope_split")?;
        batch.barrier()?;
        let had_ring_scatter = ring_src_k.is_some();
        let (attention_k, attention_v) =
            if let (Some(src_k), Some(src_v)) = (ring_src_k, ring_src_v) {
                let row_bytes = ring_width.saturating_mul(2);
                let first_len = ring_len.min(GEMMA4_SLIDING_WINDOW.saturating_sub(ring_start));
                let first_bytes = first_len.saturating_mul(row_bytes);
                self.kernels.scatter_rows(
                    batch,
                    src_k.subslice(ring_start.saturating_mul(row_bytes), first_bytes.max(64))?,
                    B::reborrow(k_q_all),
                    first_len as u32,
                    ring_width as u32,
                    0,
                )?;
                self.kernels.scatter_rows(
                    batch,
                    src_v.subslice(ring_start.saturating_mul(row_bytes), first_bytes.max(64))?,
                    B::reborrow(v_q_all),
                    first_len as u32,
                    ring_width as u32,
                    0,
                )?;
                if first_len < ring_len {
                    let second_len = ring_len - first_len;
                    let second_bytes = second_len.saturating_mul(row_bytes);
                    self.kernels.scatter_rows(
                        batch,
                        src_k.subslice(0, second_bytes.max(64))?,
                        B::reborrow(k_q_all),
                        second_len as u32,
                        ring_width as u32,
                        first_len as u32,
                    )?;
                    self.kernels.scatter_rows(
                        batch,
                        src_v.subslice(0, second_bytes.max(64))?,
                        B::reborrow(v_q_all),
                        second_len as u32,
                        ring_width as u32,
                        first_len as u32,
                    )?;
                }
                batch.barrier()?;
                (k_q_all, v_q_all)
            } else {
                (k_q_all, v_q_all)
            };
        if had_ring_scatter {
            self.profile_gpu_op(batch, "ring_scatter")?;
        }

        let attention_params = SharedPrefixSdpaParams {
            total_q_tokens: 1,
            state_len,
            n_heads,
            kv_heads,
            head_dim: hd,
            scale: 1.0,
            state_start,
            q_base,
            causal: u32::from(causal),
            sliding_window: if layer.attn_type == LayerAttentionType::SlidingAttention {
                GEMMA4_SLIDING_WINDOW as u32
            } else {
                0
            },
            query_from_owner: 1,
        };
        if !self.kernels.shared_prefix_sdpa_split(
            batch,
            q_buf,
            k_state,
            v_state,
            attention_k,
            attention_v,
            q_owner,
            q_starts,
            q_lens,
            B::reborrow(attn_out),
            attn_partial,
            attention_params,
        )? {
            self.kernels.shared_prefix_sdpa(
                batch,
                q_buf,
                k_state,
                v_state,
                attention_k,
                attention_v,
                q_owner,
                q_starts,
                q_lens,
                B::reborrow(attn_out),
                attention_params,
            )?;
        }
        self.profile_gpu_op(batch, "shared_prefix_sdpa")?;
        batch.barrier()?;
        self.encode_post_attn_ffn_ple(
            batch,
            layer,
            hidden,
            norm_buf,
            attn_out,
            o_out,
            gate_up,
            ff_mid,
            ple_view,
            1,
            next_input_layernorm,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_shared_layer_single(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_src: B::View<'_>,
        v_src: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        last_pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        kv_len: u32,
        causal: bool,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let eps = tc.rms_norm_eps;

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            1,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.encode_weight_linear(
            batch,
            B::reborrow(norm_buf),
            q_proj,
            B::reborrow(q_buf),
            1,
            q_dim,
            d,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(q_buf),
            Some(layer.q_norm.view()),
            B::reborrow(q_buf),
            n_heads,
            hd,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.rope_half(
            batch,
            B::reborrow(q_buf),
            last_pos_ids,
            cos_tbl,
            sin_tbl,
            1,
            n_heads,
            hd,
        )?;
        batch.barrier()?;

        self.kernels.prefix_bidir_sdpa(
            batch,
            q_buf,
            k_src,
            v_src,
            B::reborrow(attn_out),
            PrefixBidirSdpaParams {
                q_len: 1,
                kv_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                split: 0,
                scale: 1.0,
                q_position_offset: kv_len.saturating_sub(1),
                causal: u32::from(causal),
                sliding_window: if layer.attn_type == LayerAttentionType::SlidingAttention {
                    GEMMA4_SLIDING_WINDOW as u32
                } else {
                    0
                },
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, 1, None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_shared_layer_incremental(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        k_q_all: B::View<'_>,
        v_q_all: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        attn_partial: B::View<'_>,
        pos_ids: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        state_len: u32,
        _q_len: u32,
        state_start: u32,
        q_base: u32,
        causal: bool,
        next_input_layernorm: Option<B::View<'_>>,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let eps = tc.rms_norm_eps;
        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };
        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            1,
            d,
            eps,
        )?;
        self.profile_gpu_op(batch, "input_layernorm")?;
        batch.barrier()?;
        self.encode_weight_linear(batch, norm_buf, q_proj, q_buf, 1, q_dim, d)?;
        self.profile_gpu_op(batch, "q_proj")?;
        batch.barrier()?;
        self.kernels.q_norm_rope(
            batch,
            B::reborrow(q_buf),
            layer.q_norm.view(),
            pos_ids,
            cos_tbl,
            sin_tbl,
            1,
            n_heads,
            hd,
            eps,
        )?;
        self.profile_gpu_op(batch, "q_norm_rope")?;
        batch.barrier()?;
        let attention_params = SharedPrefixSdpaParams {
            total_q_tokens: 1,
            state_len,
            n_heads,
            kv_heads,
            head_dim: hd,
            scale: 1.0,
            state_start,
            q_base,
            causal: u32::from(causal),
            sliding_window: if layer.attn_type == LayerAttentionType::SlidingAttention {
                GEMMA4_SLIDING_WINDOW as u32
            } else {
                0
            },
            query_from_owner: 1,
        };
        if !self.kernels.shared_prefix_sdpa_split(
            batch,
            q_buf,
            k_state,
            v_state,
            k_q_all,
            v_q_all,
            q_owner,
            q_starts,
            q_lens,
            B::reborrow(attn_out),
            attn_partial,
            attention_params,
        )? {
            self.kernels.shared_prefix_sdpa(
                batch,
                q_buf,
                k_state,
                v_state,
                k_q_all,
                v_q_all,
                q_owner,
                q_starts,
                q_lens,
                B::reborrow(attn_out),
                attention_params,
            )?;
        }
        self.profile_gpu_op(batch, "shared_prefix_sdpa")?;
        batch.barrier()?;
        self.encode_post_attn_ffn_ple(
            batch,
            layer,
            hidden,
            norm_buf,
            attn_out,
            o_out,
            gate_up,
            ff_mid,
            ple_view,
            1,
            next_input_layernorm,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer_batched(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        qkv_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        kq_dst: B::View<'_>,
        vq_dst: B::View<'_>,
        cache_kv_dst: Option<(B::View<'_>, B::View<'_>, u32, u32)>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        q_pos_ids: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        state_len: u32,
        total_q: u32,
        state_start: u32,
        q_base: u32,
        causal: bool,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let eps = tc.rms_norm_eps;

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let qkv_dim = (n_heads + if *k_eq_v { kv_heads } else { 2 * kv_heads }) * hd;

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            total_q,
            d,
            eps,
        )?;
        batch.barrier()?;

        self.encode_weight_linear(
            batch,
            B::reborrow(norm_buf),
            qkv_proj,
            B::reborrow(qkv_buf),
            total_q,
            qkv_dim,
            d,
        )?;
        batch.barrier()?;

        self.kernels.qkv_norm_rope_split(
            batch,
            qkv_buf,
            layer.q_norm.view(),
            k_norm.view(),
            q_pos_ids,
            cos_tbl,
            sin_tbl,
            B::reborrow(q_buf),
            B::reborrow(kq_dst),
            B::reborrow(vq_dst),
            QkvNormRopeSplitParams {
                s: total_q,
                n_heads,
                kv_heads,
                head_dim: hd,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        if let Some((ck_dst, cv_dst, n_state_rows, source_start)) = cache_kv_dst {
            let width = kv_heads * hd;
            let source = kq_dst.subslice(
                source_start as usize * width as usize * 2,
                n_state_rows as usize * width as usize * 2,
            )?;
            let source_v = vq_dst.subslice(
                source_start as usize * width as usize * 2,
                n_state_rows as usize * width as usize * 2,
            )?;
            self.kernels
                .scatter_rows(batch, source, ck_dst, n_state_rows, width, 0)?;
            self.kernels
                .scatter_rows(batch, source_v, cv_dst, n_state_rows, width, 0)?;
        }

        self.kernels.shared_prefix_sdpa(
            batch,
            q_buf,
            k_state,
            v_state,
            kq_dst,
            vq_dst,
            q_owner,
            q_starts,
            q_lens,
            B::reborrow(attn_out),
            SharedPrefixSdpaParams {
                total_q_tokens: total_q,
                state_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                scale: 1.0,
                state_start,
                q_base,
                causal: u32::from(causal),
                sliding_window: if layer.attn_type == LayerAttentionType::SlidingAttention {
                    GEMMA4_SLIDING_WINDOW as u32
                } else {
                    0
                },
                query_from_owner: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, total_q,
            None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_shared_layer_batched(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        k_q: B::View<'_>,
        v_q: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        last_pos_ids: B::View<'_>,
        last_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        state_len: u32,
        num_q: u32,
        state_start: u32,
        q_base: u32,
        causal: bool,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let eps = tc.rms_norm_eps;

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            num_q,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.encode_weight_linear(
            batch,
            B::reborrow(norm_buf),
            q_proj,
            B::reborrow(q_buf),
            num_q,
            q_dim,
            d,
        )?;
        batch.barrier()?;
        self.kernels.q_norm_rope(
            batch,
            B::reborrow(q_buf),
            layer.q_norm.view(),
            last_pos_ids,
            cos_tbl,
            sin_tbl,
            num_q,
            n_heads,
            hd,
            eps,
        )?;
        batch.barrier()?;

        self.kernels.shared_prefix_sdpa(
            batch,
            q_buf,
            k_state,
            v_state,
            k_q,
            v_q,
            last_owner,
            q_starts,
            q_lens,
            B::reborrow(attn_out),
            SharedPrefixSdpaParams {
                total_q_tokens: num_q,
                state_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                scale: 1.0,
                state_start,
                q_base,
                causal: u32::from(causal),
                sliding_window: if layer.attn_type == LayerAttentionType::SlidingAttention {
                    GEMMA4_SLIDING_WINDOW as u32
                } else {
                    0
                },
                query_from_owner: 1,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, num_q, None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_post_attn_ffn_ple(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
        next_input_layernorm: Option<B::View<'_>>,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let q_dim = (tc.num_attention_heads * layer.head_dim) as u32;
        let inter = layer.inter_dim as u32;
        let ple_dim = tc.hidden_size_per_layer_input as u32;
        let eps = tc.rms_norm_eps;
        // Post-attention projection + both normalizations and the residual update in one pass.
        self.encode_weight_linear(
            batch,
            attn_out,
            &layer.o_proj,
            B::reborrow(o_out),
            seq_len,
            d,
            q_dim,
        )?;
        self.profile_gpu_op(batch, "o_proj")?;
        batch.barrier()?;
        self.kernels.rmsnorm_residual_add_rmsnorm(
            batch,
            B::reborrow(hidden),
            B::reborrow(o_out),
            layer.post_attention_layernorm.view(),
            layer.pre_feedforward_layernorm.view(),
            B::reborrow(norm_buf),
            seq_len,
            d,
            eps,
            1.0,
        )?;
        self.profile_gpu_op(batch, "post_attn_residual_norm")?;
        batch.barrier()?;

        // Fused gate+up projection -> split GeGLU -> down projection -> post_ff_layernorm
        let fused_geglu = self.encode_gate_up_geglu(
            batch,
            norm_buf,
            &layer.gate_up_proj,
            B::reborrow(ff_mid),
            seq_len,
        )?;
        if fused_geglu {
            self.profile_gpu_op(batch, "gate_up_geglu")?;
        }
        if !fused_geglu {
            self.encode_weight_linear(
                batch,
                norm_buf,
                &layer.gate_up_proj,
                B::reborrow(gate_up),
                seq_len,
                inter * 2,
                d,
            )?;
            self.profile_gpu_op(batch, "gate_up_proj")?;
            batch.barrier()?;
            self.kernels
                .geglu_split(batch, gate_up, B::reborrow(ff_mid), seq_len, inter)?;
            self.profile_gpu_op(batch, "geglu_split")?;
        }
        batch.barrier()?;
        self.encode_weight_linear(
            batch,
            ff_mid,
            &layer.down_proj,
            B::reborrow(o_out),
            seq_len,
            d,
            inter,
        )?;
        self.profile_gpu_op(batch, "down_proj")?;
        batch.barrier()?;
        if let (Some(lple), Some((ple_in, ple_gate))) = (&layer.ple, ple_view) {
            self.kernels.rmsnorm_residual_add_scaled(
                batch,
                B::reborrow(hidden),
                B::reborrow(o_out),
                layer.post_feedforward_layernorm.view(),
                seq_len,
                d,
                eps,
                1.0,
            )?;
            self.profile_gpu_op(batch, "post_ffn_residual_norm")?;

            let fused_ple_geglu = self.encode_ple_gate_geglu(
                batch,
                B::reborrow(hidden),
                &lple.input_gate,
                ple_in,
                B::reborrow(ple_gate),
                seq_len,
            )?;
            if fused_ple_geglu {
                self.profile_gpu_op(batch, "ple_input_gate_geglu")?;
            }
            if !fused_ple_geglu {
                self.encode_weight_linear(
                    batch,
                    B::reborrow(hidden),
                    &lple.input_gate,
                    B::reborrow(ple_gate),
                    seq_len,
                    ple_dim,
                    d,
                )?;
                self.profile_gpu_op(batch, "ple_input_gate")?;
                batch.barrier()?;
                self.kernels.geglu_mul(
                    batch,
                    B::reborrow(ple_gate),
                    ple_in,
                    B::reborrow(ple_gate),
                    seq_len * ple_dim,
                )?;
                self.profile_gpu_op(batch, "ple_geglu_mul")?;
            }
            batch.barrier()?;
            self.encode_weight_linear(
                batch,
                ple_gate,
                &lple.projection,
                B::reborrow(o_out),
                seq_len,
                d,
                ple_dim,
            )?;
            self.profile_gpu_op(batch, "ple_projection")?;
            batch.barrier()?;
            if let Some(next_weight) = next_input_layernorm {
                self.kernels.rmsnorm_residual_add_scaled_next_norm(
                    batch,
                    B::reborrow(hidden),
                    B::reborrow(o_out),
                    lple.post_norm.view(),
                    next_weight,
                    B::reborrow(norm_buf),
                    seq_len,
                    d,
                    eps,
                    layer.layer_scalar,
                )?;
            } else {
                self.kernels.rmsnorm_residual_add_scaled(
                    batch,
                    B::reborrow(hidden),
                    B::reborrow(o_out),
                    lple.post_norm.view(),
                    seq_len,
                    d,
                    eps,
                    layer.layer_scalar,
                )?;
            }
            self.profile_gpu_op(batch, "ple_epilogue")?;
        } else {
            if let Some(next_weight) = next_input_layernorm {
                self.kernels.rmsnorm_residual_add_scaled_next_norm(
                    batch,
                    hidden,
                    o_out,
                    layer.post_feedforward_layernorm.view(),
                    next_weight,
                    B::reborrow(norm_buf),
                    seq_len,
                    d,
                    eps,
                    layer.layer_scalar,
                )?;
            } else {
                self.kernels.rmsnorm_residual_add_scaled(
                    batch,
                    hidden,
                    o_out,
                    layer.post_feedforward_layernorm.view(),
                    seq_len,
                    d,
                    eps,
                    layer.layer_scalar,
                )?;
            }
            self.profile_gpu_op(batch, "ffn_epilogue")?;
        }
        batch.barrier()?;
        Ok(())
    }
}

fn load_bf16_buf<B: Backend>(dev: &B, repo: &SafetensorsRepo, name: &str) -> Result<B::Buffer> {
    let meta = repo.meta(name).ok_or_else(|| StrandsDeciderError::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    match meta.dtype {
        StDtype::BF16 => Ok(repo.load_buffer(dev, name)?.1),
        StDtype::F32 | StDtype::U32 => Ok(dev.buffer_from_slice(
            &load_bf16_vec(repo, name)?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        )?),
        other => Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported tensor dtype {other:?} (expected BF16 or F32)"),
        }),
    }
}

fn load_weight_matrix<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
) -> Result<WeightMatrix<B>> {
    let meta = repo.meta(name).ok_or_else(|| StrandsDeciderError::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    if meta.dtype == StDtype::U32 {
        return Ok(WeightMatrix::AffineQuant(load_affine_quant(
            dev, repo, name,
        )?));
    }
    Ok(WeightMatrix::DenseBf16(load_bf16_buf(dev, repo, name)?))
}

fn load_concat_weight_matrix<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    names: &[&str],
) -> Result<WeightMatrix<B>> {
    let all_quant = names.iter().all(|name| {
        repo.meta(name)
            .is_some_and(|meta| meta.dtype == StDtype::U32)
    });
    if all_quant {
        let mut parts = Vec::with_capacity(names.len());
        for &name in names {
            parts.push(load_affine_quant(dev, repo, name)?);
        }
        let compatible = parts.windows(2).all(|pair| {
            let [left, right] = pair else {
                return false;
            };
            left.in_dim == right.in_dim
                && left.bits == right.bits
                && left.group_size == right.group_size
        });
        if compatible {
            let refs: Vec<&QuantWeight<B>> = parts.iter().collect();
            return Ok(WeightMatrix::AffineQuant(QuantWeight::concat_rows(
                dev, &refs,
            )?));
        }
    }
    Ok(WeightMatrix::DenseBf16(load_concat_bf16_buf(
        dev, repo, names,
    )?))
}

fn load_affine_quant<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
) -> Result<QuantWeight<B>> {
    let meta = repo.meta(name).ok_or_else(|| StrandsDeciderError::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    if meta.dtype != StDtype::U32 || meta.shape.len() != 2 {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: "MLX affine weight must be a 2D U32 tensor".to_owned(),
        });
    }
    let rows = meta.shape[0];
    let packed_cols = meta.shape[1];
    let scale_name = name.replace(".weight", ".scales");
    let bias_name = name.replace(".weight", ".biases");
    let scale_meta = repo
        .meta(&scale_name)
        .ok_or_else(|| StrandsDeciderError::Weight {
            name: scale_name.clone(),
            reason: "missing MLX affine scales".to_owned(),
        })?;
    let group_count = scale_meta.shape.get(1).copied().unwrap_or(0);
    let group_size = 64_usize;
    let in_dim =
        group_count
            .checked_mul(group_size)
            .ok_or_else(|| StrandsDeciderError::Weight {
                name: name.to_owned(),
                reason: "MLX affine input dimension overflow".to_owned(),
            })?;
    let bits = packed_cols
        .checked_mul(32)
        .and_then(|v| v.checked_div(in_dim.max(1)))
        .ok_or_else(|| StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: "invalid MLX affine dimensions".to_owned(),
        })?;
    if !matches!(bits, 4 | 5 | 6 | 8)
        || rows
            .checked_mul(packed_cols)
            .is_none_or(|n| n.checked_mul(4) != Some(meta.len_bytes))
        || in_dim == 0
        || !in_dim.is_multiple_of(group_size)
    {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported MLX affine shape or bits={bits}"),
        });
    }
    let (_, raw) = repo.read_vec(name)?;
    // Keep MLX's native bitstream on device. In particular, 5-bit MLP tensors must not be
    // expanded to 8-bit bytes because that adds roughly 60% to their residency and bandwidth.
    let w_q = dev.buffer_from_slice(&raw)?;
    let scales = load_bf16_buf(dev, repo, &scale_name)?;
    let biases = load_bf16_buf(dev, repo, &bias_name)?;
    let expected_groups =
        rows.checked_mul(group_count)
            .ok_or_else(|| StrandsDeciderError::Weight {
                name: name.to_owned(),
                reason: "MLX affine scale shape overflow".to_owned(),
            })?;
    if scales.len_bytes() != expected_groups * 2 || biases.len_bytes() != expected_groups * 2 {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: "MLX affine scales/biases shape mismatch".to_owned(),
        });
    }
    Ok(QuantWeight {
        w_q,
        scales,
        biases,
        out_dim: u32::try_from(rows).map_err(|_| StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: "row count exceeds u32".to_owned(),
        })?,
        in_dim: u32::try_from(in_dim).map_err(|_| StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: "input width exceeds u32".to_owned(),
        })?,
        bits: bits as u32,
        group_size: u32::try_from(group_size).unwrap_or(64),
    })
}

#[cfg(test)]
fn repack_affine_5_to_8(
    raw: &[u8],
    rows: usize,
    packed_cols: usize,
    in_dim: usize,
) -> Result<Vec<u8>> {
    let expected = rows
        .checked_mul(packed_cols)
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| StrandsDeciderError::Weight {
            name: "affine-5".to_owned(),
            reason: "packed weight size overflow".to_owned(),
        })?;
    if raw.len() != expected {
        return Err(StrandsDeciderError::Weight {
            name: "affine-5".to_owned(),
            reason: "packed weight size mismatch".to_owned(),
        });
    }
    let mut out = vec![0_u8; rows * in_dim];
    for row in 0..rows {
        let words = &raw[row * packed_cols * 4..(row + 1) * packed_cols * 4];
        for col in 0..in_dim {
            out[row * in_dim + col] = read_packed_quant(words, packed_cols, col, 5)?;
        }
    }
    Ok(out)
}

#[cfg(test)]
fn read_packed_quant(raw: &[u8], packed_cols: usize, col: usize, bits: usize) -> Result<u8> {
    if !matches!(bits, 4 | 5 | 6 | 8) {
        return Err(StrandsDeciderError::Weight {
            name: "affine".to_owned(),
            reason: format!("unsupported quantization width {bits}"),
        });
    }
    let bit = col
        .checked_mul(bits)
        .ok_or_else(|| StrandsDeciderError::Weight {
            name: "affine".to_owned(),
            reason: "packed bit offset overflow".to_owned(),
        })?;
    let word = bit / 32;
    let shift = bit % 32;
    let word_at = |idx: usize| -> Result<u32> {
        if idx >= packed_cols {
            return Err(StrandsDeciderError::Weight {
                name: "affine".to_owned(),
                reason: "packed word out of bounds".to_owned(),
            });
        }
        let start = idx * 4;
        let bytes = raw
            .get(start..start + 4)
            .ok_or_else(|| StrandsDeciderError::Weight {
                name: "affine".to_owned(),
                reason: "packed word truncated".to_owned(),
            })?;
        Ok(u32::from_le_bytes(bytes.try_into().map_err(|_| {
            StrandsDeciderError::Weight {
                name: "affine".to_owned(),
                reason: "packed word truncated".to_owned(),
            }
        })?))
    };
    let mut value = word_at(word)? >> shift;
    if shift + bits > 32 {
        value |= word_at(word + 1)? << (32 - shift);
    }
    Ok((value & ((1_u32 << bits) - 1)) as u8)
}

/// Concatenates multiple row-major BF16/F32 weight matrices along axis 0 into a single contiguous
/// GPU buffer at load time (zero extra VRAM; enables fused QKV & Gate+Up GEMM dispatches).
fn load_concat_bf16_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    names: &[&str],
) -> Result<B::Buffer> {
    let mut combined = Vec::new();
    for &name in names {
        combined.extend(
            load_bf16_vec(repo, name)?
                .into_iter()
                .flat_map(|v| v.to_bits().to_le_bytes()),
        );
    }
    Ok(dev.buffer_from_slice(&combined)?)
}

fn load_bf16_vec(repo: &SafetensorsRepo, name: &str) -> Result<Vec<bf16>> {
    let (meta, raw) = repo.read_vec(name)?;
    match meta.dtype {
        StDtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect()),
        StDtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| bf16::from_f32(f32::from_le_bytes(b)))
            .collect()),
        StDtype::U32 => decode_affine_bf16(repo, name, meta, &raw),
        other => Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!(
                "unsupported tensor dtype {other:?} (expected BF16, F32, or MLX U32 affine)"
            ),
        }),
    }
}

fn decode_affine_bf16(
    repo: &SafetensorsRepo,
    name: &str,
    meta: &tensa_core::ShardTensorMeta,
    raw: &[u8],
) -> Result<Vec<bf16>> {
    if meta.shape.len() != 2 {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("MLX affine tensor must be 2D, got {:?}", meta.shape),
        });
    }
    let rows = meta.shape[0];
    let packed_cols = meta.shape[1];
    let scale_name = name.replace(".weight", ".scales");
    let bias_name = name.replace(".weight", ".biases");
    let scale_meta = repo
        .meta(&scale_name)
        .ok_or_else(|| StrandsDeciderError::Weight {
            name: scale_name.clone(),
            reason: "missing MLX affine scales".to_owned(),
        })?;
    let group_count = scale_meta.shape.get(1).copied().unwrap_or(0);
    let group_size = 64_usize;
    let in_dim =
        group_count
            .checked_mul(group_size)
            .ok_or_else(|| StrandsDeciderError::Weight {
                name: name.to_owned(),
                reason: "MLX affine input dimension overflow".to_owned(),
            })?;
    let bits = packed_cols
        .checked_mul(32)
        .and_then(|v| v.checked_div(in_dim.max(1)))
        .ok_or_else(|| StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: "invalid MLX affine dimensions".to_owned(),
        })?;
    if !matches!(bits, 4 | 5 | 6 | 8)
        || rows
            .checked_mul(packed_cols)
            .is_none_or(|n| n.checked_mul(4) != Some(raw.len()))
    {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported MLX affine shape or bits={bits}"),
        });
    }
    let scales = load_bf16_vec(repo, &scale_name)?;
    let biases = load_bf16_vec(repo, &bias_name)?;
    if scales.len() != rows * group_count || biases.len() != rows * group_count {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: "MLX affine scales/biases shape mismatch".to_owned(),
        });
    }
    let words = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect::<Vec<_>>();
    let mask = (1_u32 << bits) - 1;
    let worker_count = std::thread::available_parallelism()
        .map_or(1, |count| count.get().min(8))
        .min(rows.max(1));
    let rows_per_worker = rows.div_ceil(worker_count);
    let words_ref = &words;
    let scales_ref = &scales;
    let biases_ref = &biases;
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for start in (0..rows).step_by(rows_per_worker) {
            let end = (start + rows_per_worker).min(rows);
            workers.push(scope.spawn(move || {
                let mut out = Vec::with_capacity((end - start) * in_dim);
                for row in start..end {
                    let row_words = &words_ref[row * packed_cols..(row + 1) * packed_cols];
                    for col in 0..in_dim {
                        let bit = col * bits;
                        let word = bit / 32;
                        let shift = bit % 32;
                        let mut q = row_words[word] >> shift;
                        if shift + bits > 32 {
                            q |= row_words[word + 1] << (32 - shift);
                        }
                        let q = q & mask;
                        let group = col / group_size;
                        let scale = scales_ref[row * group_count + group].to_f32();
                        let bias = biases_ref[row * group_count + group].to_f32();
                        out.push(bf16::from_f32((q as f32).mul_add(scale, bias)));
                    }
                }
                out
            }));
        }
        let mut out = Vec::with_capacity(rows * in_dim);
        for worker in workers {
            out.extend(worker.join().map_err(|_| StrandsDeciderError::Weight {
                name: name.to_owned(),
                reason: "MLX affine decode worker panicked".to_owned(),
            })?);
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::{
        CachedStateKv, StateCacheKey, StateKvCache, read_packed_quant, repack_affine_5_to_8,
        sliding_window_bounds,
    };
    use crate::vision::PreparedImage;

    fn dummy_entry(bytes: usize) -> CachedStateKv<()> {
        CachedStateKv {
            k: Vec::new(),
            v: Vec::new(),
            sl_state_src: 0,
            fl_state_src: 0,
            sl_state_start: 0,
            bytes,
            last_used: 0,
            text_ids: Vec::new(),
        }
    }

    #[test]
    fn test_should_distinguish_state_cache_keys_by_tokens_and_images() {
        let k1 = StateCacheKey::compute(&[1, 2, 3], &[], false);
        let k1_dup = StateCacheKey::compute(&[1, 2, 3], &[], false);
        let k2 = StateCacheKey::compute(&[1, 2, 4], &[], false);
        assert_eq!(k1, k1_dup);
        assert_ne!(k1, k2);

        let img_a = PreparedImage {
            patches_bf16: vec![bf16::from_f32(0.5); 4],
            patch_w: 2,
            patch_h: 2,
            num_soft_tokens: 1,
            span_start: 1,
        };
        let mut img_b = img_a.clone();
        img_b.patches_bf16[3] = bf16::from_f32(-0.5);
        assert_ne!(
            StateCacheKey::compute(&[1, 2, 3], std::slice::from_ref(&img_a), false),
            StateCacheKey::compute(&[1, 2, 3], std::slice::from_ref(&img_b), false)
        );
        assert_ne!(
            StateCacheKey::compute(&[1, 2, 3], std::slice::from_ref(&img_a), false),
            StateCacheKey::compute(&[1, 2, 3], &[], false)
        );
    }

    #[test]
    fn test_should_evict_lru_entries_within_byte_and_count_budgets() {
        let mut cache = StateKvCache::<()>::new(200, 2);
        let ka = StateCacheKey::compute(&[1], &[], false);
        let kb = StateCacheKey::compute(&[2], &[], false);
        let kc = StateCacheKey::compute(&[3], &[], false);
        let k_big = StateCacheKey::compute(&[4], &[], false);

        // Oversized entry is rejected cleanly without disturbing existing entries.
        cache.insert(k_big.clone(), dummy_entry(500));
        assert_eq!(cache.entries.len(), 0);
        assert_eq!(cache.total_bytes, 0);

        cache.insert(ka.clone(), dummy_entry(80));
        cache.insert(kb.clone(), dummy_entry(80));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.total_bytes, 160);

        // Touch `ka` so `kb` becomes the LRU victim.
        assert!(cache.get(&ka).is_some());

        // Inserting `kc` exceeds both byte (160 + 80 > 200) and count (max 2) limits -> evicts
        // `kb`.
        cache.insert(kc.clone(), dummy_entry(80));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.total_bytes, 160);
        assert!(cache.get(&ka).is_some());
        assert!(cache.get(&kb).is_none());
        assert!(cache.get(&kc).is_some());

        cache.clear();
        assert_eq!(cache.entries.len(), 0);
        assert_eq!(cache.total_bytes, 0);
    }

    #[test]
    fn test_should_unpack_mlx_affine_4_5_6_8_bit_rows_without_loss() {
        for bits in [4_usize, 5, 6, 8] {
            let in_dim = 64_usize;
            let packed_cols = in_dim * bits / 32;
            let mut words = vec![0_u32; packed_cols];
            let mut expected = Vec::with_capacity(in_dim);
            for col in 0..in_dim {
                let value = ((col * 13 + 3) & ((1_usize << bits) - 1)) as u8;
                expected.push(value);
                let bit = col * bits;
                for offset in 0..bits {
                    if (value >> offset) & 1 != 0 {
                        words[(bit + offset) / 32] |= 1_u32 << ((bit + offset) % 32);
                    }
                }
            }
            let raw: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            let actual: Vec<u8> = (0..in_dim)
                .map(|col| read_packed_quant(&raw, packed_cols, col, bits).unwrap_or(0))
                .collect();
            assert_eq!(actual, expected, "bits={bits}");
            if bits == 6 {
                let input = (0..in_dim)
                    .map(|index| (index as f32).mul_add(0.03125, -0.5))
                    .collect::<Vec<_>>();
                let scales = 0.125_f32;
                let biases = -0.375_f32;
                let expected_dot = expected
                    .iter()
                    .zip(&input)
                    .map(|(&value, &x)| ((value as f32).mul_add(scales, biases)) * x)
                    .sum::<f32>();
                let actual_dot = actual
                    .iter()
                    .zip(&input)
                    .map(|(&value, &x)| ((value as f32).mul_add(scales, biases)) * x)
                    .sum::<f32>();
                assert!((expected_dot - actual_dot).abs() < f32::EPSILON);
            }
            if bits == 5 {
                assert_eq!(
                    repack_affine_5_to_8(&raw, 1, packed_cols, in_dim).ok(),
                    Some(expected)
                );
            }
        }
    }

    #[test]
    fn test_sliding_window_keeps_exact_trailing_512_positions() {
        assert_eq!(sliding_window_bounds(128, 1, 512), (0, 0, 128, 1));
        assert_eq!(sliding_window_bounds(512, 1, 512), (1, 0, 511, 1));
        assert_eq!(sliding_window_bounds(256, 257, 512), (1, 0, 255, 257));
        assert_eq!(sliding_window_bounds(16, 600, 512), (16, 88, 0, 512));
        let (_, _, state_len, question_len) = sliding_window_bounds(700, 300, 512);
        assert_eq!(state_len + question_len, 512);
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires GEMMA4_MODEL_DIR pointing to a local checkpoint"]
fn cached_turn_matches_cold_prefill() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::var("GEMMA4_MODEL_DIR")?;
    let model = StrandsDeciderModel::load_text_only(
        Arc::new(tensa_metal::MetalContext::new()?),
        Path::new(&dir),
    )?;
    let ids: Vec<u32> = (0..4300).map(|i| 100 + i % 317).collect();
    model.forward_hidden_with_state_prefix(&ids[..4095], &ids[4095..4096])?;
    for end in 4097..4102 {
        model.forward_hidden_with_state_prefix_incremental(&ids[..4095], &ids[4095..end])?;
    }
    let cached = model.forward_hidden_with_state_prefix(&ids[..4299], &ids[4299..])?;
    model.clear_state_kv_cache();
    let cold = model.forward_hidden_with_state_prefix(&ids[..4299], &ids[4299..])?;
    // Single-token split attention/GEMV and batched prefill use different
    // reduction orders. Check their direction and greedy decision separately.
    let dot = |a: &[bf16], b: &[bf16]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.to_f32() * y.to_f32())
            .sum::<f32>()
    };
    let cosine = dot(&cold, &cached) / (dot(&cold, &cold) * dot(&cached, &cached)).sqrt();
    let a = model.greedy_token_from_hidden(&cold)?;
    let b = model.greedy_token_from_hidden(&cached)?;
    model.clear_state_kv_cache();
    model.forward_hidden_with_state_prefix(&ids[..3584], &ids[3584..4096])?;
    let aligned = model.forward_hidden_with_state_prefix(&ids[..4299], &ids[4299..])?;
    // Matching batch shapes must preserve every bit, including shared-layer KV.
    assert_eq!(aligned, cold);
    assert_eq!(a, b);
    assert!(cosine > 0.999, "hidden cosine {cosine}");
    Ok(())
}
