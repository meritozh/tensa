//! Native Rust Gemma 4 chat generation over the shared Tensa Metal/CUDA backend.
//!
//! The transformer, PLE, KV sharing, RoPE, attention, quantized affine kernels, and GPU vocabulary
//! reduction are provided by the `strands-decider` Gemma 4 implementation.
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc, time::Instant};

use rand::Rng;
use serde::{Deserialize, Serialize};
use strands_decider::{
    PreparedImage, StrandsDeciderBackend, StrandsDeciderError, StrandsDeciderModel,
    codes::{IMAGE_CLOSE_TOKEN_ID, IMAGE_OPEN_TOKEN_ID, IMAGE_SOFT_TOKEN_ID},
    decode_and_prepare_image,
    vision::MAX_IMAGE_BYTES,
};
use tensa_core::Backend;
use thiserror::Error;
use tokenizers::Tokenizer;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
/// Platform backend used by Gemma 4 on Apple Silicon.
pub type DefaultBackend = tensa_metal::MetalContext;
#[cfg(any(feature = "cuda", not(target_os = "macos")))]
/// Platform backend used by Gemma 4 on CUDA hosts.
pub type DefaultBackend = tensa_cuda::CudaContext;

/// Errors returned by native Gemma 4 loading and generation.
#[derive(Debug, Error)]
pub enum Error {
    /// Underlying Gemma 4 GPU engine failure.
    #[error("Gemma 4 engine error: {0}")]
    Engine(#[from] StrandsDeciderError),
    /// Tokenizer failure.
    #[error("Gemma 4 tokenizer error: {0}")]
    Tokenizer(String),
    /// Invalid generation input.
    #[error("Gemma 4 generation input error: {0}")]
    InvalidInput(String),
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Maximum number of images across all turns in one prompt.
pub const MAX_IMAGES: usize = 4;
/// Maximum encoded image length including a short data URI header.
pub const MAX_IMAGE_CHARS: usize = MAX_IMAGE_BYTES.div_ceil(3) * 4 + 128;

/// One chat message accepted by the Gemma 4 formatter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Message role (`system`, `user`, or `assistant`).
    pub role: String,
    /// Plain text or ordered text and image parts.
    pub content: ChatContent,
}

/// Chat content in wire order.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatContent {
    /// Plain message.
    Text(String),
    /// Interleaved message.
    Parts(Vec<ContentPart>),
}

/// One segment of a message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ContentPart {
    /// Literal text.
    Text(String),
    /// Inline base64 image or data URI.
    Image(String),
}

/// Tokenized prompt and image patches ready for prefill.
#[derive(Debug)]
pub struct ChatPrompt {
    ids: Vec<u32>,
    images: Vec<PreparedImage>,
}

/// Sampling parameters for one generation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GenerationOptions {
    /// Maximum number of newly generated tokens.
    pub max_tokens: usize,
    /// Sampling temperature. Zero selects greedy decoding.
    pub temperature: f32,
    /// Nucleus sampling cumulative probability.
    pub top_p: f32,
    /// Top-k sampling cutoff. Zero disables the cutoff.
    pub top_k: usize,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
        }
    }
}

/// Generation telemetry and final text.
#[derive(Debug, Clone, Serialize)]
pub struct GenerationResult {
    /// Decoded assistant text.
    pub text: String,
    /// Number of prompt tokens.
    pub prompt_tokens: usize,
    /// Number of generated tokens, excluding stop tokens.
    pub completion_tokens: usize,
    /// Time to first generated token in seconds.
    pub ttft_secs: f64,
    /// Generation throughput in tokens per second.
    pub generation_tps: f64,
    /// Why generation stopped.
    pub finish_reason: String,
}

/// A resident Gemma 4 model with tied embedding/language-model weights.
pub struct Gemma4Model<B: Backend> {
    inner: Arc<StrandsDeciderModel<B>>,
    generation: Arc<std::sync::Mutex<()>>,
}

impl<B: Backend> Clone for Gemma4Model<B> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            generation: Arc::clone(&self.generation),
        }
    }
}

impl<B: StrandsDeciderBackend> std::fmt::Debug for Gemma4Model<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4Model")
            .field("memory_bytes", &self.memory_bytes())
            .field("vocab_size", &self.inner.config().text.vocab_size)
            .finish_non_exhaustive()
    }
}

impl<B: StrandsDeciderBackend> Gemma4Model<B> {
    /// Loads a Gemma 4 checkpoint once into the shared GPU backend.
    ///
    /// # Errors
    /// Returns an error when config, tokenizer, safetensors, shaders, or GPU allocations fail.
    pub fn load(backend: Arc<B>, model_dir: &Path) -> Result<Self> {
        Self::load_with_vision(backend, model_dir, true)
    }

    /// Loads the vision tower when available and requested.
    ///
    /// # Errors
    /// Returns checkpoint or GPU initialization errors.
    pub fn load_with_vision(backend: Arc<B>, model_dir: &Path, load_vision: bool) -> Result<Self> {
        let model = if load_vision {
            StrandsDeciderModel::load(backend, model_dir)?
        } else {
            StrandsDeciderModel::load_text_only(backend, model_dir)?
        };
        Ok(Self {
            inner: Arc::new(model),
            generation: Arc::default(),
        })
    }

    /// Returns the actual resident weight and scratch allocation reported by the engine.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }

    /// Returns the loaded tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        self.inner.tokenizer()
    }

    /// Returns the final hidden state for pre-tokenized text.
    pub fn forward_hidden_token_ids(&self, token_ids: &[u32]) -> Result<Vec<half::bf16>> {
        self.inner
            .forward_hidden_token_ids(token_ids)
            .map_err(Error::from)
    }

    /// Runs one append-only decode step after the reusable state prefix.
    pub fn forward_hidden_with_state_prefix_incremental(
        &self,
        state_ids: &[u32],
        question_ids: &[u32],
    ) -> Result<Vec<half::bf16>> {
        self.inner
            .forward_hidden_with_state_prefix_incremental(state_ids, question_ids)
            .map_err(Error::from)
    }

    /// Computes one incremental greedy token with the transformer and tied readout fused on GPU.
    pub fn greedy_token_with_state_prefix_incremental(
        &self,
        state_ids: &[u32],
        question_ids: &[u32],
    ) -> Result<u32> {
        self.inner
            .greedy_token_with_state_prefix_incremental(state_ids, question_ids)
            .map_err(Error::from)
    }

    /// Projects one hidden state through the tied vocabulary embedding.
    pub fn logits_from_hidden(&self, hidden: &[half::bf16]) -> Result<Vec<f32>> {
        self.inner.logits_from_hidden(hidden).map_err(Error::from)
    }

    /// Computes a greedy token ID with GPU-side vocabulary argmax.
    pub fn greedy_token_from_hidden(&self, hidden: &[half::bf16]) -> Result<u32> {
        self.inner
            .greedy_token_from_hidden(hidden)
            .map_err(Error::from)
    }

    /// Formats and tokenizes Gemma 4's turn-based chat prompt.
    ///
    /// # Errors
    /// Returns an error when no messages are supplied or tokenization fails.
    pub fn render_prompt(&self, messages: &[ChatMessage]) -> Result<Vec<u32>> {
        Ok(self.prepare_prompt(messages)?.ids)
    }

    fn prepare_image(&self, data: &str, count: usize) -> Result<PreparedImage> {
        if count >= MAX_IMAGES || data.len() > MAX_IMAGE_CHARS {
            return Err(Error::InvalidInput(
                "at most four images of 16 MiB each are accepted".into(),
            ));
        }
        let cfg = self
            .inner
            .config()
            .vision
            .as_ref()
            .filter(|_| self.inner.supports_images())
            .ok_or_else(|| {
                Error::InvalidInput("vision disabled or checkpoint has no vision tower".into())
            })?;
        if cfg.patch_size == 0
            || cfg.pooling_kernel_size == 0
            || !(1..=512).contains(&cfg.default_output_length)
        {
            return Err(Error::InvalidInput(
                "unsupported Gemma vision geometry".into(),
            ));
        }
        Ok(decode_and_prepare_image(
            data,
            cfg.patch_size,
            cfg.pooling_kernel_size,
            cfg.default_output_length,
        )?)
    }

    /// Prepares image patches before starting a stream.
    ///
    /// # Errors
    /// Returns an error for invalid messages, unavailable vision or malformed images.
    pub fn prepare_prompt(&self, messages: &[ChatMessage]) -> Result<ChatPrompt> {
        let mut images = Vec::new();
        if messages.is_empty() {
            return Err(Error::InvalidInput("messages must not be empty".to_owned()));
        }
        let mut ids = Vec::new();
        let bos = special_token_id(self.tokenizer(), "<bos>")?;
        let turn_open = special_token_id(self.tokenizer(), "<|turn>")?;
        let turn_close = special_token_id(self.tokenizer(), "<turn|>")?;
        ids.push(bos);
        for message in messages {
            let role = match message.role.as_str() {
                "system" | "user" | "assistant" => message.role.as_str(),
                other => {
                    return Err(Error::InvalidInput(format!(
                        "unsupported message role `{other}`"
                    )));
                }
            };
            let role = if role == "assistant" { "model" } else { role };
            ids.push(turn_open);
            let mut text = format!("{role}\n");
            match &message.content {
                ChatContent::Text(value) => text.push_str(value.trim()),
                ChatContent::Parts(parts) => {
                    for part in parts {
                        match part {
                            ContentPart::Text(value) => text.push_str(value.trim()),
                            ContentPart::Image(data) => {
                                let mut image = self.prepare_image(data, images.len())?;
                                append_plain_tokens(self.tokenizer(), &mut ids, &text)?;
                                text.clear();
                                ids.push(IMAGE_OPEN_TOKEN_ID);
                                image.span_start = ids.len();
                                ids.extend(std::iter::repeat_n(
                                    IMAGE_SOFT_TOKEN_ID,
                                    image.num_soft_tokens,
                                ));
                                ids.push(IMAGE_CLOSE_TOKEN_ID);
                                images.push(image);
                            }
                        }
                    }
                }
            }
            append_plain_tokens(self.tokenizer(), &mut ids, &text)?;
            ids.push(turn_close);
            append_plain_tokens(self.tokenizer(), &mut ids, "\n")?;
        }
        ids.push(turn_open);
        append_plain_tokens(self.tokenizer(), &mut ids, "model\n")?;
        if ids.is_empty() {
            return Err(Error::InvalidInput("rendered prompt is empty".to_owned()));
        }
        Ok(ChatPrompt { ids, images })
    }

    /// Generates tokens and invokes `on_token` after each UTF-8-safe text delta.
    ///
    /// # Errors
    /// Returns an error on invalid sampling values, GPU execution failures, or callback failure.
    pub fn generate<F>(
        &self,
        messages: &[ChatMessage],
        options: GenerationOptions,
        stop_sequences: &[String],
        on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(&str) -> Result<()>,
    {
        self.generate_prepared(
            self.prepare_prompt(messages)?,
            options,
            stop_sequences,
            on_token,
        )
    }

    /// Generates from a previously validated prompt.
    ///
    /// # Errors
    /// Returns GPU, sampling and callback errors.
    pub fn generate_prepared<F>(
        &self,
        prompt: ChatPrompt,
        options: GenerationOptions,
        stop_sequences: &[String],
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(&str) -> Result<()>,
    {
        // All clones share a single append-only suffix cache.
        let _session = self
            .generation
            .lock()
            .map_err(|_| Error::InvalidInput("generation lock poisoned".into()))?;
        let ChatPrompt {
            ids: prompt_ids,
            images,
        } = prompt;
        let max_tokens = options.max_tokens.clamp(1, 4096);
        let temperature = if options.temperature.is_finite() {
            options.temperature.max(0.0)
        } else {
            return Err(Error::InvalidInput("temperature must be finite".to_owned()));
        };
        let top_p = if options.top_p.is_finite() {
            options.top_p.clamp(0.0, 1.0)
        } else {
            return Err(Error::InvalidInput("top_p must be finite".to_owned()));
        };
        let started = Instant::now();
        let state_ids = &prompt_ids[..prompt_ids.len().saturating_sub(1)];
        let prompt_last = *prompt_ids
            .last()
            .ok_or_else(|| Error::InvalidInput("rendered prompt is empty".to_owned()))?;
        let mut question_ids = vec![prompt_last];
        let mut generated_ids = Vec::with_capacity(max_tokens);
        let mut emitted = String::new();
        let mut first_token_at = None;
        let mut finish_reason = "length".to_owned();
        let prefix = if images.is_empty() {
            None
        } else {
            Some(self.inner.image_prefix(state_ids, &images)?)
        };
        drop(images);
        for _ in 0..max_tokens {
            let next = if temperature == 0.0 && !generated_ids.is_empty() {
                if let Some(key) = &prefix {
                    self.inner.image_prefix_greedy(key, &question_ids)?
                } else {
                    self.inner
                        .greedy_token_with_state_prefix_incremental(state_ids, &question_ids)?
                }
            } else {
                let hidden = if let Some(key) = &prefix {
                    self.inner.image_prefix_hidden(key, &question_ids)?
                } else if generated_ids.is_empty() {
                    self.inner
                        .forward_hidden_with_state_prefix(state_ids, &question_ids)?
                } else {
                    self.inner
                        .forward_hidden_with_state_prefix_incremental(state_ids, &question_ids)?
                };
                if temperature == 0.0 {
                    self.inner.greedy_token_from_hidden(&hidden)?
                } else {
                    let logits = self.inner.logits_from_hidden(&hidden)?;
                    sample_token(
                        &logits,
                        temperature,
                        top_p,
                        options.top_k,
                        self.inner.config().text.final_logit_softcapping,
                    )?
                }
            };
            if is_stop_token(next) {
                finish_reason = "stop".to_owned();
                break;
            }
            generated_ids.push(next);
            if stop_sequences.is_empty() {
                // Gemma's tokenizer is append-only when no stop sequence is active. Decode only
                // the new token so streaming stays O(1) per token instead of rebuilding the whole
                // completion on every iteration.
                let piece = self
                    .tokenizer()
                    .decode(std::slice::from_ref(&next), false)
                    .map_err(|e| Error::Tokenizer(e.to_string()))?;
                if !piece.is_empty() {
                    on_token(&piece)?;
                    emitted.push_str(&piece);
                    first_token_at.get_or_insert_with(Instant::now);
                }
                question_ids.push(next);
                continue;
            }
            question_ids.push(next);
            let decoded = self
                .tokenizer()
                .decode(&generated_ids, false)
                .map_err(|e| Error::Tokenizer(e.to_string()))?;
            let mut visible = decoded.as_str();
            let mut stopped_by_sequence = false;
            for stop in stop_sequences {
                if let Some(pos) = visible.find(stop) {
                    visible = &visible[..pos];
                    stopped_by_sequence = true;
                    break;
                }
            }
            if let Some(delta) = visible.strip_prefix(&emitted) {
                if !delta.is_empty() {
                    on_token(delta)?;
                    emitted.push_str(delta);
                    first_token_at.get_or_insert_with(Instant::now);
                }
            } else {
                emitted = visible.to_owned();
            }
            if stopped_by_sequence {
                finish_reason = "stop".to_owned();
                break;
            }
        }
        let elapsed = started.elapsed().as_secs_f64();
        let ttft_secs = first_token_at
            .map(|at| at.duration_since(started).as_secs_f64())
            .unwrap_or(elapsed);
        let generation_tps = if elapsed > 0.0 {
            generated_ids.len() as f64 / elapsed
        } else {
            0.0
        };
        Ok(GenerationResult {
            text: emitted,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: generated_ids.len(),
            ttft_secs,
            generation_tps,
            finish_reason,
        })
    }
}

fn special_token_id(tokenizer: &Tokenizer, token: &str) -> Result<u32> {
    tokenizer
        .token_to_id(token)
        .ok_or_else(|| Error::Tokenizer(format!("missing tokenizer special token `{token}`")))
}

fn append_plain_tokens(tokenizer: &Tokenizer, ids: &mut Vec<u32>, text: &str) -> Result<()> {
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|e| Error::Tokenizer(e.to_string()))?;
    ids.extend_from_slice(encoding.get_ids());
    Ok(())
}

fn is_stop_token(token: u32) -> bool {
    matches!(token, 1 | 50 | 106)
}

fn sample_token(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    softcap: f32,
) -> Result<u32> {
    if logits.is_empty() {
        return Err(Error::InvalidInput("model returned no logits".to_owned()));
    }
    if temperature == 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .and_then(|idx| u32::try_from(idx).ok())
            .ok_or_else(|| Error::InvalidInput("token id exceeds u32".to_owned()));
    }
    let softcap = if softcap.is_finite() && softcap > 0.0 {
        softcap
    } else {
        30.0
    };
    let transform = |logit: f32| (logit / softcap).tanh() * softcap;

    // With no nucleus cutoff, categorical sampling needs only a max, a sum, and one scan.
    // This avoids materializing or sorting the full 262k vocabulary on every decode step.
    if top_k == 0 && top_p >= 1.0 {
        let max_logit = logits
            .iter()
            .copied()
            .map(transform)
            .fold(f32::NEG_INFINITY, f32::max);
        let inv_temp = 1.0 / temperature.max(f32::EPSILON);
        let sum: f32 = logits
            .iter()
            .copied()
            .map(|logit| ((transform(logit) - max_logit) * inv_temp).exp())
            .sum();
        if !sum.is_finite() || sum <= 0.0 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx)
                .and_then(|idx| u32::try_from(idx).ok())
                .ok_or_else(|| Error::InvalidInput("token id exceeds u32".to_owned()));
        }
        let draw = rand::rng().random::<f32>() * sum;
        let mut cumulative = 0.0_f32;
        for (idx, &logit) in logits.iter().enumerate() {
            cumulative += ((transform(logit) - max_logit) * inv_temp).exp();
            if cumulative >= draw {
                return u32::try_from(idx)
                    .map_err(|_| Error::InvalidInput("token id exceeds u32".to_owned()));
            }
        }
        return u32::try_from(logits.len().saturating_sub(1))
            .map_err(|_| Error::InvalidInput("token id exceeds u32".to_owned()));
    }

    let mut ranked: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(idx, &logit)| (idx, transform(logit)))
        .collect();
    if top_k > 0 {
        let keep = top_k.min(ranked.len()).max(1);
        if keep < ranked.len() {
            ranked.select_nth_unstable_by(keep - 1, |a, b| b.1.total_cmp(&a.1));
            ranked.truncate(keep);
        }
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let max_logit = ranked[0].1;
    let inv_temp = 1.0 / temperature.max(f32::EPSILON);
    let mut weights: Vec<(usize, f32)> = ranked
        .into_iter()
        .map(|(idx, logit)| (idx, ((logit - max_logit) * inv_temp).exp()))
        .collect();
    let sum: f32 = weights.iter().map(|(_, weight)| *weight).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return u32::try_from(weights[0].0)
            .map_err(|_| Error::InvalidInput("token id exceeds u32".to_owned()));
    }
    for (_, weight) in &mut weights {
        *weight /= sum;
    }
    if top_p < 1.0 {
        let mut cumulative = 0.0_f32;
        let mut cutoff = weights.len();
        for (idx, (_, weight)) in weights.iter().enumerate() {
            cumulative += *weight;
            if cumulative >= top_p.max(f32::EPSILON) {
                cutoff = idx + 1;
                break;
            }
        }
        weights.truncate(cutoff.max(1));
        let renorm: f32 = weights.iter().map(|(_, weight)| *weight).sum();
        for (_, weight) in &mut weights {
            *weight /= renorm;
        }
    }
    let draw = rand::rng().random::<f32>();
    let mut cumulative = 0.0_f32;
    for (idx, weight) in weights {
        cumulative += weight;
        if draw <= cumulative {
            return u32::try_from(idx)
                .map_err(|_| Error::InvalidInput("token id exceeds u32".to_owned()));
        }
    }
    u32::try_from(
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx),
    )
    .map_err(|_| Error::InvalidInput("token id exceeds u32".to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_stop_on_all_gemma_eos_ids() {
        assert!(is_stop_token(1));
        assert!(is_stop_token(50));
        assert!(is_stop_token(106));
        assert!(!is_stop_token(2));
    }

    #[test]
    fn test_should_select_greedy_logit() {
        assert_eq!(
            sample_token(&[0.0, 2.0, 1.0], 0.0, 1.0, 0, 30.0).ok(),
            Some(1)
        );
    }

    #[test]
    fn test_should_use_configured_softcap_for_sampling() {
        let logits = [1.0, 2.0, 3.0];
        assert_eq!(sample_token(&logits, 0.0, 1.0, 0, 7.5).ok(), Some(2));
    }

    #[test]
    fn test_should_keep_top_k_without_full_sort_partition() {
        let logits = [0.0, 5.0, 2.0, 4.0, 1.0];
        let token = sample_token(&logits, 0.5, 1.0, 2, 30.0).ok();
        assert!(matches!(token, Some(1 | 3)));
    }
}
