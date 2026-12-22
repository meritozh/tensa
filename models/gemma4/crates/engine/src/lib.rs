//! Native Rust Gemma 4 chat generation over the shared Tensa Metal/CUDA backend.
//!
//! The transformer, PLE, KV sharing, RoPE, attention, quantized affine kernels, and GPU vocabulary
//! reduction are provided by the `strands-decider` Gemma 4 implementation.
#![forbid(unsafe_code)]

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use strands_decider::{
    PreparedImage, StrandsDeciderBackend, StrandsDeciderError, StrandsDeciderModel,
    codes::{IMAGE_CLOSE_TOKEN_ID, IMAGE_OPEN_TOKEN_ID, IMAGE_SOFT_TOKEN_ID},
    decode_and_prepare_image,
    model::Sampling,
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
    /// The caller cancelled generation.
    #[error("generation cancelled")]
    Cancelled,
    /// Tokenizer failure.
    #[error("Gemma 4 tokenizer error: {0}")]
    Tokenizer(String),
    /// Invalid generation input.
    #[error("Gemma 4 generation input error: {0}")]
    InvalidInput(String),
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Conservative context budget shared by the native engine and HTTP routes.
pub const MAX_CONTEXT_TOKENS: usize = 131_072;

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
    /// Literal text (encoded without matching special control tokens).
    Text(String),
    /// Inline base64 image or data URI.
    Image(String),
    /// Exact Gemma 4 special control token (e.g. `<|tool>`, `<tool|>`, `<|"|>`, `<|think|>`).
    Control(String),
}

/// Tokenized prompt and image patches ready for prefill.
#[derive(Debug)]
pub struct ChatPrompt {
    ids: Vec<u32>,
    images: Vec<PreparedImage>,
    cancel: Arc<AtomicBool>,
    seed: Option<u64>,
}

impl ChatPrompt {
    /// Token count including image placeholders and template controls.
    #[must_use]
    pub fn token_count(&self) -> usize {
        self.ids.len()
    }

    /// Set per-request cancellation and an optional deterministic sampling seed.
    #[must_use]
    pub fn with_controls(mut self, cancel: Arc<AtomicBool>, seed: Option<u64>) -> Self {
        self.cancel = cancel;
        self.seed = seed;
        self
    }

    fn new(ids: Vec<u32>, images: Vec<PreparedImage>) -> Self {
        Self {
            ids,
            images,
            cancel: Arc::default(),
            seed: None,
        }
    }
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
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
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
    /// Decode duration after the first token in seconds.
    pub decode_secs: f64,
    /// Generation throughput in tokens per second.
    pub generation_tps: f64,
    /// Why generation stopped.
    pub finish_reason: String,
}

/// Live per-token generation progress emitted during decoding.
#[derive(Debug, Clone, Copy)]
pub struct GenerationProgress {
    /// Total prompt tokens for this request.
    pub prompt_tokens: usize,
    /// Number of generated tokens decoded so far (at least 1).
    pub completion_tokens: usize,
    /// Time to first generated token in seconds.
    pub ttft_secs: f64,
    /// Decode duration after the first token in seconds.
    pub decode_secs: f64,
    /// Current rolling decode throughput in tokens per second.
    pub live_decode_tps: f64,
    /// Prefill throughput in tokens per second (`prompt_tokens / ttft_secs`).
    pub prefill_tps: f64,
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

    /// Tokenize a raw completion prefix without applying the chat template.
    ///
    /// # Errors
    /// Returns an error if the tokenizer lacks BOS or cannot encode the prefix.
    pub fn prepare_completion(&self, text: &str) -> Result<ChatPrompt> {
        let mut ids = vec![special_token_id(self.tokenizer(), "<bos>")?];
        append_plain_tokens(self.tokenizer(), &mut ids, text)?;
        Ok(ChatPrompt::new(ids, Vec::new()))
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
        for (index, message) in messages.iter().enumerate() {
            let role = match message.role.as_str() {
                "system" | "user" | "assistant" | "tool" => message.role.as_str(),
                other => {
                    return Err(Error::InvalidInput(format!(
                        "unsupported message role `{other}`"
                    )));
                }
            };
            let role = if role == "assistant" { "model" } else { role };
            let continuation = index
                .checked_sub(1)
                .and_then(|i| messages.get(i))
                .is_some_and(|prev| prev.role == "tool" && role == "model");
            let mut text = if role == "tool" || continuation {
                String::new()
            } else {
                ids.push(turn_open);
                format!("{role}\n")
            };
            match &message.content {
                ChatContent::Text(value) => text.push_str(value.trim()),
                ChatContent::Parts(parts) => {
                    for part in parts {
                        match part {
                            ContentPart::Text(value) => text.push_str(value),
                            ContentPart::Control(token) => {
                                if !text.is_empty() {
                                    append_plain_tokens(self.tokenizer(), &mut ids, &text)?;
                                    text.clear();
                                }
                                ids.push(special_token_id(self.tokenizer(), token)?);
                            }
                            ContentPart::Image(data) => {
                                let mut image = self.prepare_image(data, images.len())?;
                                if !text.is_empty() {
                                    append_plain_tokens(self.tokenizer(), &mut ids, &text)?;
                                    text.clear();
                                }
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
            if !text.is_empty() {
                append_plain_tokens(self.tokenizer(), &mut ids, &text)?;
            }
            let next = messages.get(index + 1);
            if (role == "model" && next.is_some_and(|m| m.role == "tool"))
                || (role == "tool"
                    && next.is_none_or(|m| matches!(m.role.as_str(), "assistant" | "tool")))
            {
                continue;
            }
            ids.push(turn_close);
            append_plain_tokens(self.tokenizer(), &mut ids, "\n")?;
        }
        if !messages.last().is_some_and(|m| m.role == "tool") {
            ids.push(turn_open);
            append_plain_tokens(self.tokenizer(), &mut ids, "model\n")?;
        }
        if ids.is_empty() {
            return Err(Error::InvalidInput("rendered prompt is empty".to_owned()));
        }
        Ok(ChatPrompt::new(ids, images))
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
        on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(&str) -> Result<()>,
    {
        self.generate_prepared_with_progress(prompt, options, stop_sequences, on_token, |_| {})
    }

    /// Generates from a previously validated prompt while reporting per-token live progress.
    ///
    /// # Errors
    /// Returns GPU, sampling and callback errors.
    pub fn generate_prepared_with_progress<F, P>(
        &self,
        prompt: ChatPrompt,
        options: GenerationOptions,
        stop_sequences: &[String],
        on_token: F,
        on_progress: P,
    ) -> Result<GenerationResult>
    where
        F: FnMut(&str) -> Result<()>,
        P: FnMut(GenerationProgress),
    {
        self.generate_with_stop(prompt, options, stop_sequences, on_token, on_progress)
            .map(|(generation, _)| generation)
    }

    /// Generate while reporting the exact user stop sequence that matched, if any.
    ///
    /// # Errors
    /// Returns cancellation, sampling, GPU and callback errors.
    pub fn generate_with_stop<F, P>(
        &self,
        prompt: ChatPrompt,
        options: GenerationOptions,
        stop_sequences: &[String],
        mut on_token: F,
        mut on_progress: P,
    ) -> Result<(GenerationResult, Option<String>)>
    where
        F: FnMut(&str) -> Result<()>,
        P: FnMut(GenerationProgress),
    {
        check_cancelled(&prompt.cancel)?;
        // All clones share a single append-only suffix cache.
        let _session = self
            .generation
            .lock()
            .map_err(|_| Error::InvalidInput("generation lock poisoned".into()))?;
        let ChatPrompt {
            ids: prompt_ids,
            images,
            cancel,
            seed,
        } = prompt;
        check_cancelled(&cancel)?;
        let mut rng = seed.map_or_else(StdRng::from_os_rng, StdRng::seed_from_u64);
        let max_tokens = options.max_tokens;
        if max_tokens == 0 || prompt_ids.len().saturating_add(max_tokens) > MAX_CONTEXT_TOKENS {
            return Err(Error::InvalidInput(
                "expected positive max_tokens within 131072 token context".into(),
            ));
        }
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
        let mut last_token_at = started;
        let mut recent_tokens = [started; 16];
        let mut pending = String::new();
        let mut decoder = self.tokenizer().decode_stream(false);
        let mut stopped = false;
        let mut incomplete = false;
        for _ in 0..max_tokens {
            check_cancelled(&cancel)?;
            let sampling = Sampling {
                temperature,
                top_p,
                top_k: options.top_k,
                draw: if temperature > 0.0 { rng.random() } else { 0.0 },
            };
            let next = if let Some(key) = &prefix {
                self.inner
                    .image_prefix_token(key, &question_ids, sampling)?
            } else if generated_ids.is_empty() {
                let hidden = self
                    .inner
                    .forward_hidden_with_state_prefix(state_ids, &question_ids)?;
                self.inner.token_from_hidden(&hidden, sampling)?
            } else {
                self.inner.token_with_state_prefix_incremental(
                    state_ids,
                    &question_ids,
                    sampling,
                )?
            };
            check_cancelled(&cancel)?;
            if is_stop_token(next) {
                finish_reason = "stop".to_owned();
                break;
            }
            last_token_at = Instant::now();
            let first = *first_token_at.get_or_insert(last_token_at);
            let token_idx = generated_ids.len();
            recent_tokens[token_idx % recent_tokens.len()] = last_token_at;
            generated_ids.push(next);
            question_ids.push(next);
            let ttft_secs = first.duration_since(started).as_secs_f64();
            let decode_secs = last_token_at.duration_since(first).as_secs_f64();
            let prefill_tps = if ttft_secs > 0.0 {
                prompt_ids.len() as f64 / ttft_secs
            } else {
                0.0
            };
            let live_decode_tps = if token_idx > 0 {
                let window_span = token_idx.min(recent_tokens.len() - 1);
                let oldest_idx = token_idx - window_span;
                let window_secs = last_token_at
                    .duration_since(recent_tokens[oldest_idx % recent_tokens.len()])
                    .as_secs_f64();
                if window_secs > 0.0 {
                    window_span as f64 / window_secs
                } else {
                    0.0
                }
            } else {
                0.0
            };
            on_progress(GenerationProgress {
                prompt_tokens: prompt_ids.len(),
                completion_tokens: generated_ids.len(),
                ttft_secs,
                decode_secs,
                live_decode_tps,
                prefill_tps,
            });
            let piece = decoder
                .step(next)
                .map_err(|e| Error::Tokenizer(e.to_string()))?;
            incomplete = piece.is_none();
            if let Some(piece) = piece {
                pending.push_str(&piece);
                stopped = flush_visible(
                    &mut pending,
                    stop_sequences,
                    false,
                    &mut emitted,
                    &mut on_token,
                )?;
                if stopped {
                    finish_reason = "stop".to_owned();
                    break;
                }
            }
        }
        if !stopped {
            // DecodeStream withholds incomplete UTF-8 at EOS.
            if incomplete {
                let full = self
                    .tokenizer()
                    .decode(&generated_ids, false)
                    .map_err(|e| Error::Tokenizer(e.to_string()))?;
                if let Some(tail) = full.strip_prefix(&emitted) {
                    pending = tail.to_owned();
                }
            }
            if flush_visible(
                &mut pending,
                stop_sequences,
                true,
                &mut emitted,
                &mut on_token,
            )? {
                finish_reason = "stop".to_owned();
            }
        }
        let ttft_secs = first_token_at
            .unwrap_or_else(Instant::now)
            .duration_since(started)
            .as_secs_f64();
        let elapsed = last_token_at
            .duration_since(first_token_at.unwrap_or(last_token_at))
            .as_secs_f64();
        let generation_tps = if elapsed > 0.0 {
            generated_ids.len().saturating_sub(1) as f64 / elapsed
        } else {
            0.0
        };
        let matched = stop_sequences
            .iter()
            .find(|stop| pending.starts_with(stop.as_str()))
            .cloned();
        Ok((
            GenerationResult {
                text: emitted,
                prompt_tokens: prompt_ids.len(),
                completion_tokens: generated_ids.len(),
                ttft_secs,
                decode_secs: elapsed,
                generation_tps,
                finish_reason,
            },
            matched,
        ))
    }
}

fn check_cancelled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err(Error::Cancelled)
    } else {
        Ok(())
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

// Keep only a suffix that could still become a stop string on the next step.
fn flush_visible(
    pending: &mut String,
    stops: &[String],
    end: bool,
    emitted: &mut String,
    on_token: &mut impl FnMut(&str) -> Result<()>,
) -> Result<bool> {
    let hit = stops.iter().filter_map(|stop| pending.find(stop)).min();
    let visible = hit.unwrap_or_else(|| {
        if end || stops.is_empty() {
            return pending.len();
        }
        pending
            .char_indices()
            .find(|(i, _)| stops.iter().any(|stop| stop.starts_with(&pending[*i..])))
            .map_or(pending.len(), |(i, _)| i)
    });
    if visible > 0 {
        on_token(&pending[..visible])?;
        emitted.push_str(&pending[..visible]);
        pending.drain(..visible);
    }
    Ok(hit.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_observe_prompt_cancellation_before_decoding() -> Result<()> {
        let cancel = Arc::new(AtomicBool::new(false));
        let prompt = ChatPrompt::new(vec![2, 105], vec![]).with_controls(cancel.clone(), Some(42));
        assert_eq!(prompt.token_count(), 2);
        check_cancelled(&prompt.cancel)?;
        cancel.store(true, Ordering::Release);
        assert!(matches!(
            check_cancelled(&prompt.cancel),
            Err(Error::Cancelled)
        ));
        Ok(())
    }

    #[test]
    fn test_should_stop_on_all_gemma_eos_ids() {
        assert!(is_stop_token(1));
        assert!(is_stop_token(50));
        assert!(is_stop_token(106));
        assert!(!is_stop_token(2));
    }

    #[test]
    fn test_should_emit_exact_special_token_ids_for_control_parts() -> Result<()> {
        let tok_json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<|tool>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 4, "content": "<tool|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "<|\"|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "ok": 1
                },
                "unk_token": "<unk>"
            }
        }"#;
        let mut tokenizer = Tokenizer::from_bytes(tok_json.as_bytes())
            .map_err(|e| Error::Tokenizer(e.to_string()))?;
        // Mirror StrandsDeciderModel::load, which prevents untrusted text from forging control tokens.
        tokenizer.set_encode_special_tokens(true);

        let tool_open = special_token_id(&tokenizer, "<|tool>")?;
        let tool_close = special_token_id(&tokenizer, "<tool|>")?;
        let quote = special_token_id(&tokenizer, r#"<|"|>"#)?;
        assert_eq!((tool_open, tool_close, quote), (3, 4, 5));

        // Plain text must never forge control tokens when encode_special_tokens is enabled.
        let mut plain_ids = Vec::new();
        append_plain_tokens(&tokenizer, &mut plain_ids, "<|tool> ok <tool|>")?;
        assert!(!plain_ids.contains(&tool_open));
        assert!(!plain_ids.contains(&tool_close));
        Ok(())
    }

    #[test]
    fn stops_withhold_partial_matches_and_flush_unfinished_text() -> Result<()> {
        let stops = ["你好".to_owned(), "END".to_owned()];
        for (pieces, expected) in [
            (vec!["a你", "好b"], "a"),
            (vec!["aE", "N", "D!"], "a"),
            (vec!["aE", "xEN"], "aExEN"),
        ] {
            let mut pending = String::new();
            let mut emitted = String::new();
            let mut streamed = String::new();
            let mut cb = |piece: &str| {
                streamed.push_str(piece);
                Ok(())
            };
            for piece in pieces {
                pending.push_str(piece);
                if flush_visible(&mut pending, &stops, false, &mut emitted, &mut cb)? {
                    break;
                }
            }
            flush_visible(&mut pending, &stops, true, &mut emitted, &mut cb)?;
            assert_eq!(emitted, expected);
            assert_eq!(streamed, expected);
        }
        Ok(())
    }
}
