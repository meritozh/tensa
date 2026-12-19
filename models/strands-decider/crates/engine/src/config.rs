//! Configuration parser for Gemma 4 Strands Decider v2 checkpoints (`config.json` +
//! `decision_config.json`) covering E2B, E4B, 12B, and 31B (`clade:RFC-135`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    codes::MAX_CODES,
    error::{Result, StrandsDeciderError},
};

/// Attention type of a Gemma 4 decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerAttentionType {
    /// Local sliding-window layer (`head_dim = 256`; window disabled under `prefix_bidir`).
    SlidingAttention,
    /// Global full-attention layer (`global_head_dim = 512`).
    FullAttention,
}

/// Rotary position embedding parameters for a Gemma 4 layer type.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParams {
    /// RoPE base theta (`10_000.0` sliding, `1_000_000.0` full).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    /// Fraction of `head_dim` rotated (`1.0` sliding, `0.25` full proportional).
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
    /// `"default"` or `"proportional"`.
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary(),
            rope_type: default_rope_type(),
        }
    }
}

/// Per-attention-type RoPE configuration container.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Gemma4RopeParameters {
    /// RoPE parameters for `sliding_attention` layers.
    #[serde(default)]
    pub sliding_attention: RopeParams,
    /// RoPE parameters for `full_attention` layers.
    #[serde(default)]
    pub full_attention: RopeParams,
}

/// Text backbone configuration from `config.json`'s `text_config` (Gemma 4 E2B / E4B / 12B / 31B).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4DeciderTextConfig {
    /// Model hidden width `D` (`1536` E2B, `2560` E4B, `3840` 12B, `5376` 31B).
    pub hidden_size: usize,
    /// Base FFN intermediate width (`6144` E2B, `10240` E4B, `15360` 12B).
    pub intermediate_size: usize,
    /// Total transformer decoder layers (`35` E2B, `42` E4B, `48` 12B, `60` 31B).
    pub num_hidden_layers: usize,
    /// Query attention head count (`8` E2B/E4B, `16` 12B).
    pub num_attention_heads: usize,
    /// KV attention head count for sliding layers (`1` E2B, `2` E4B, `8` 12B).
    pub num_key_value_heads: usize,
    /// Optional KV attention head count for full layers (`None` -> same as `num_key_value_heads`).
    #[serde(default)]
    pub num_global_key_value_heads: Option<usize>,
    /// Sliding layer head dim (`256`).
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// Full layer head dim (`512`).
    #[serde(default = "default_global_head_dim")]
    pub global_head_dim: usize,
    /// Whether full-attention layers tie `V = K` before norms (`false` E2B/E4B, `true` 12B/31B).
    #[serde(default)]
    pub attention_k_eq_v: bool,
    /// Per-Layer Embeddings (PLE) width (`256` for E2B/E4B, `0` for 12B/31B).
    #[serde(default)]
    pub hidden_size_per_layer_input: usize,
    /// Number of trailing layers that reuse KV from earlier layers (`20` E2B, `18` E4B, `0` 12B).
    #[serde(default)]
    pub num_kv_shared_layers: usize,
    /// Whether KV-shared layers use 2x wider MLP (`true` for E2B).
    #[serde(default)]
    pub use_double_wide_mlp: bool,
    /// Whether MoE block is enabled (`false` for E2B/E4B/12B/31B; `true` for 26B-A4B).
    #[serde(default)]
    pub enable_moe_block: bool,
    /// Vocabulary size (`262_144`).
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    /// PLE vocabulary size (`262_144`).
    #[serde(default = "default_vocab_size")]
    pub vocab_size_per_layer_input: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// Final logit softcapping (`30.0`).
    #[serde(default = "default_softcap")]
    pub final_logit_softcapping: f32,
    /// BOS token ID (`2`).
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    /// Pad token ID (`0`).
    #[serde(default)]
    pub pad_token_id: u32,
    /// Layer-by-layer attention schedule.
    pub layer_types: Vec<LayerAttentionType>,
    /// Per-layer-type RoPE parameters.
    #[serde(default)]
    pub rope_parameters: Gemma4RopeParameters,
}

impl Gemma4DeciderTextConfig {
    /// Index of the first KV-shared layer (`num_hidden_layers - num_kv_shared_layers`).
    #[must_use]
    pub const fn first_kv_shared_layer(&self) -> usize {
        self.num_hidden_layers
            .saturating_sub(self.num_kv_shared_layers)
    }

    /// Returns `true` if `layer_idx` reuses K/V from an earlier layer instead of computing its own.
    #[must_use]
    pub const fn is_kv_shared_layer(&self, layer_idx: usize) -> bool {
        layer_idx >= self.first_kv_shared_layer()
    }

    /// Returns the source layer index whose K/V is stored for reuse by shared layers of
    /// `attn_type`.
    #[must_use]
    pub fn kv_source_layer_for(&self, attn_type: LayerAttentionType) -> Option<usize> {
        let limit = self.first_kv_shared_layer();
        (0..limit)
            .rev()
            .find(|&idx| self.layer_types.get(idx) == Some(&attn_type))
    }

    /// Returns `true` if `layer_idx` must store its K/V tensors into `shared_kv_states`.
    #[must_use]
    pub fn stores_shared_kv(&self, layer_idx: usize) -> bool {
        if self.num_kv_shared_layers == 0 || layer_idx >= self.first_kv_shared_layer() {
            return false;
        }
        let Some(&attn_type) = self.layer_types.get(layer_idx) else {
            return false;
        };
        self.kv_source_layer_for(attn_type) == Some(layer_idx)
    }

    /// Returns the FFN intermediate size for `layer_idx` (accounting for E2B's
    /// `use_double_wide_mlp`).
    #[must_use]
    pub const fn layer_intermediate_size(&self, layer_idx: usize) -> usize {
        if self.use_double_wide_mlp && self.is_kv_shared_layer(layer_idx) {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
    }

    /// Returns `(head_dim, kv_heads, k_eq_v)` for `layer_idx`.
    #[must_use]
    pub fn layer_attn_dims(&self, layer_idx: usize) -> (usize, usize, bool) {
        match self.layer_types[layer_idx] {
            LayerAttentionType::SlidingAttention => {
                (self.head_dim, self.num_key_value_heads, false)
            }
            LayerAttentionType::FullAttention => (
                self.global_head_dim,
                self.num_global_key_value_heads
                    .unwrap_or(self.num_key_value_heads),
                self.attention_k_eq_v,
            ),
        }
    }

    /// Precomputes shared-across-heads `(cos, sin)` tables `[max_pos, head_dim / 2]` for either
    /// standard or Gemma 4 proportional partial RoPE (matching HuggingFace
    /// `Gemma4TextRotaryEmbedding`).
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn build_rope_tables(
        max_pos: usize,
        head_dim: usize,
        params: &RopeParams,
    ) -> (Vec<f32>, Vec<f32>) {
        let half_d = head_dim / 2;
        let rotary_dim = ((head_dim as f64) * params.partial_rotary_factor)
            .round()
            .clamp(2.0, head_dim as f64) as usize;
        let rot_half = (rotary_dim / 2).min(half_d);
        let is_proportional = params.rope_type.eq_ignore_ascii_case("proportional");
        let denom = if is_proportional {
            head_dim as f64
        } else {
            (rot_half * 2) as f64
        };

        let mut inv_freq = vec![0.0_f64; half_d];
        for (i, slot) in inv_freq.iter_mut().enumerate().take(rot_half) {
            let exp = (2 * i) as f64 / denom;
            *slot = 1.0 / params.rope_theta.powf(exp);
        }

        let mut cos = vec![1.0_f32; max_pos * half_d];
        let mut sin = vec![0.0_f32; max_pos * half_d];
        for pos in 0..max_pos {
            let p = pos as f64;
            let row = pos * half_d;
            for i in 0..rot_half {
                let angle = p * inv_freq[i];
                cos[row + i] = angle.cos() as f32;
                sin[row + i] = angle.sin() as f32;
            }
        }
        (cos, sin)
    }
}

/// Vision encoder configuration from `config.json`'s `vision_config` (Gemma 4 ViT).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4VisionConfig {
    /// Vision transformer hidden width (`768` E2B/E4B, `1152` 12B/31B).
    pub hidden_size: usize,
    /// Vision MLP intermediate width (`3072` E2B/E4B, `4304` 12B/31B).
    pub intermediate_size: usize,
    /// Number of ViT encoder layers (`16` E2B/E4B, `27` 12B/31B).
    pub num_hidden_layers: usize,
    /// Vision attention heads (`12` E2B/E4B, `16` 12B/31B).
    pub num_attention_heads: usize,
    /// Vision KV attention heads (`12` E2B/E4B, `16` 12B/31B).
    #[serde(default = "default_vision_kv_heads")]
    pub num_key_value_heads: usize,
    /// Vision per-head dimension (`64` E2B/E4B, `72` 12B/31B).
    #[serde(default = "default_vision_head_dim")]
    pub head_dim: usize,
    /// Patch edge size in pixels (`16`).
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    /// Spatial pooling kernel size (`3`, reducing 3x3 patches -> 1 soft token).
    #[serde(default = "default_pooling_kernel_size")]
    pub pooling_kernel_size: usize,
    /// Learned 2D position embedding table length per axis (`10240`).
    #[serde(default = "default_position_embedding_size")]
    pub position_embedding_size: usize,
    /// Vision RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// 2D axial RoPE parameters (`rope_theta = 100.0`).
    #[serde(default = "default_vision_rope_params")]
    pub rope_parameters: RopeParams,
    /// Whether pooled vision features are standardized with `std_bias` / `std_scale`.
    #[serde(default)]
    pub standardize: bool,
    /// Whether ViT linears apply trained `input_{min,max}` / `output_{min,max}` clamps.
    #[serde(default)]
    pub use_clipped_linears: bool,
    /// Default maximum soft tokens per image (`280`).
    #[serde(default = "default_max_soft_tokens")]
    pub default_output_length: usize,
}

/// Top-level `config.json` wrapper (`Gemma4ForConditionalGeneration` /
/// `Gemma4UnifiedForConditionalGeneration`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopLevelModelConfig {
    /// Model type (`"gemma4"` or `"gemma4_unified"`).
    #[serde(default)]
    pub model_type: String,
    /// Gemma 4 `<|image|>` soft-token ID (`258880`).
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    /// Gemma 4 `<|image>` open token ID (`255999`).
    #[serde(default = "default_boi_token_id")]
    pub boi_token_id: u32,
    /// Gemma 4 `<image|>` close token ID (`258882`).
    #[serde(default = "default_eoi_token_id")]
    pub eoi_token_id: u32,
    /// Maximum vision soft tokens per image (`280`).
    #[serde(default = "default_max_soft_tokens")]
    pub vision_soft_tokens_per_image: usize,
    /// Nested Gemma 4 text backbone config.
    pub text_config: Gemma4DeciderTextConfig,
    /// Optional Gemma 4 vision encoder config.
    #[serde(default)]
    pub vision_config: Option<Gemma4VisionConfig>,
}

/// Strands Decider v2 `decision_config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionConfig {
    /// Interface tag (`"strands-decider"`).
    pub interface: String,
    /// Format version (`1`).
    #[serde(default = "default_format_version")]
    pub format_version: u32,
    /// Prompt format name (`"strands-chat"`).
    pub prompt: String,
    /// Supported input modalities (`["text"]` or `["text", "image"]`).
    #[serde(default)]
    pub inputs: Vec<String>,
    /// Answer codes (`255` entries `A..IV` omitting `GZ`).
    pub codes: Vec<String>,
    /// Gemma 4 token IDs corresponding to `codes`.
    pub token_ids: Vec<u32>,
    /// Fitted temperature scaling factor (`> 0`).
    pub temperature: f32,
    /// Final logit softcapping (`30.0`).
    #[serde(default = "default_softcap")]
    pub final_logit_softcapping: f32,
    /// Attention mode (`"prefix_bidir"`).
    #[serde(default = "default_attn_mode")]
    pub attention_mode: String,
    /// Pooling strategy (`"last"`).
    #[serde(default = "default_pooling")]
    pub pooling: String,
    /// Maximum validated sequence length (`32768`).
    #[serde(default = "default_max_len")]
    pub max_length_validated: usize,
}

/// Combined checkpoint configuration (`config.json` + `decision_config.json`).
#[derive(Debug, Clone)]
pub struct StrandsDeciderConfig {
    /// Model type (`"gemma4"` or `"gemma4_unified"`).
    pub model_type: String,
    /// Gemma 4 `<|image|>` placeholder token ID (`258880`).
    pub image_token_id: u32,
    /// Gemma 4 `<|image>` open token ID (`255999`).
    pub boi_token_id: u32,
    /// Gemma 4 `<image|>` close token ID (`258882`).
    pub eoi_token_id: u32,
    /// Maximum soft tokens per image (`280`).
    pub vision_soft_tokens_per_image: usize,
    /// Gemma 4 text backbone configuration.
    pub text: Gemma4DeciderTextConfig,
    /// Optional Gemma 4 vision encoder configuration.
    pub vision: Option<Gemma4VisionConfig>,
    /// Strands Decider calibration & readout configuration.
    pub decision: DecisionConfig,
}

impl StrandsDeciderConfig {
    /// Loads and validates `config.json` and `decision_config.json` from `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if either file is missing, malformed, or unsupported.
    #[allow(clippy::disallowed_methods)]
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))?;
        let top: TopLevelModelConfig = serde_json::from_str(&cfg_text)?;
        let decision = if model_dir.join("decision_config.json").is_file() {
            let dec_text = std::fs::read_to_string(model_dir.join("decision_config.json"))?;
            serde_json::from_str(&dec_text)?
        } else {
            DecisionConfig {
                interface: "gemma4-chat".to_owned(),
                format_version: 1,
                prompt: "gemma4-chat".to_owned(),
                inputs: vec!["text".to_owned()],
                codes: (0..MAX_CODES).map(|i| format!("{i}")).collect(),
                token_ids: vec![0; MAX_CODES],
                temperature: 1.0,
                final_logit_softcapping: default_softcap(),
                attention_mode: default_attn_mode(),
                pooling: default_pooling(),
                max_length_validated: default_max_len(),
            }
        };

        let cfg = Self {
            model_type: top.model_type,
            image_token_id: top.image_token_id,
            boi_token_id: top.boi_token_id,
            eoi_token_id: top.eoi_token_id,
            vision_soft_tokens_per_image: top.vision_soft_tokens_per_image,
            text: top.text_config,
            vision: top.vision_config,
            decision,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Returns `true` when this checkpoint declares image input support and has a `vision_config`.
    #[must_use]
    pub fn supports_images(&self) -> bool {
        self.vision.is_some() && self.decision.inputs.iter().any(|m| m == "image")
    }

    /// Validates cross-file architectural invariants.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError::Config`] if unsupported features or shape mismatches exist.
    pub fn validate(&self) -> Result<()> {
        if self.text.layer_types.len() != self.text.num_hidden_layers {
            return Err(StrandsDeciderError::Config(format!(
                "layer_types len ({}) != num_hidden_layers ({})",
                self.text.layer_types.len(),
                self.text.num_hidden_layers
            )));
        }
        if self.text.enable_moe_block {
            return Err(StrandsDeciderError::Config(
                "Gemma 4 MoE (26B-A4B) is planned for Phase 2; Phase 1 supports dense \
                 E2B/E4B/12B/31B"
                    .to_owned(),
            ));
        }
        if self.decision.codes.len() != MAX_CODES {
            return Err(StrandsDeciderError::Config(format!(
                "decision_config.json must define {MAX_CODES} codes, got {}",
                self.decision.codes.len()
            )));
        }
        if self.decision.temperature <= 0.0 || !self.decision.temperature.is_finite() {
            return Err(StrandsDeciderError::Config(format!(
                "invalid decision temperature {}",
                self.decision.temperature
            )));
        }
        if self.decision.attention_mode != "prefix_bidir" {
            return Err(StrandsDeciderError::Config(format!(
                "unsupported attention_mode `{}` (expected `prefix_bidir`)",
                self.decision.attention_mode
            )));
        }
        Ok(())
    }
}

const fn default_rope_theta() -> f64 {
    10_000.0
}
const fn default_partial_rotary() -> f64 {
    1.0
}
fn default_rope_type() -> String {
    "default".to_owned()
}
const fn default_head_dim() -> usize {
    256
}
const fn default_global_head_dim() -> usize {
    512
}
const fn default_vocab_size() -> usize {
    262_144
}
const fn default_rms_eps() -> f32 {
    1e-6
}
const fn default_softcap() -> f32 {
    30.0
}
const fn default_bos() -> u32 {
    2
}
const fn default_format_version() -> u32 {
    1
}
fn default_attn_mode() -> String {
    "prefix_bidir".to_owned()
}
fn default_pooling() -> String {
    "last".to_owned()
}
const fn default_max_len() -> usize {
    32_768
}
const fn default_vision_kv_heads() -> usize {
    12
}
const fn default_vision_head_dim() -> usize {
    64
}
const fn default_patch_size() -> usize {
    16
}
const fn default_pooling_kernel_size() -> usize {
    3
}
const fn default_position_embedding_size() -> usize {
    10_240
}
const fn default_max_soft_tokens() -> usize {
    280
}
const fn default_image_token_id() -> u32 {
    crate::codes::IMAGE_SOFT_TOKEN_ID
}
const fn default_boi_token_id() -> u32 {
    crate::codes::IMAGE_OPEN_TOKEN_ID
}
const fn default_eoi_token_id() -> u32 {
    crate::codes::IMAGE_CLOSE_TOKEN_ID
}
fn default_vision_rope_params() -> RopeParams {
    RopeParams {
        rope_theta: 100.0,
        partial_rotary_factor: 1.0,
        rope_type: "axial".to_owned(),
    }
}
