//! Native Rust Gemma 4 chat generation over the shared Tensa Metal/CUDA backend.
//!
//! The transformer, PLE, KV sharing, RoPE, and attention kernels are provided by the
//! `strands-decider` Gemma 4 implementation. MLX affine tensors are decoded to BF16 in Rust at
//! load time, including the 4, 5, 6, and 8 bit formats used by Gemma 4 checkpoints.
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc, time::Instant};

use rand::Rng;
use serde::{Deserialize, Serialize};
use strands_decider::{StrandsDeciderBackend, StrandsDeciderError, StrandsDeciderModel};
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

/// One chat message accepted by the Gemma 4 formatter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Message role (`system`, `user`, or `assistant`).
    pub role: String,
    /// Message text.
    pub content: String,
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
}

impl<B: Backend> Clone for Gemma4Model<B> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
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
        Ok(Self {
            inner: Arc::new(StrandsDeciderModel::load(backend, model_dir)?),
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

    /// Formats and tokenizes Gemma 4's turn-based chat prompt.
    ///
    /// # Errors
    /// Returns an error when no messages are supplied or tokenization fails.
    pub fn render_prompt(&self, messages: &[ChatMessage]) -> Result<Vec<u32>> {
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
            append_plain_tokens(
                self.tokenizer(),
                &mut ids,
                &format!("{role}\n{}", message.content),
            )?;
            ids.push(turn_close);
            append_plain_tokens(self.tokenizer(), &mut ids, "\n")?;
        }
        ids.push(turn_open);
        append_plain_tokens(self.tokenizer(), &mut ids, "model\n")?;
        if ids.is_empty() {
            return Err(Error::InvalidInput("rendered prompt is empty".to_owned()));
        }
        Ok(ids)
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
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(&str) -> Result<()>,
    {
        let prompt_ids = self.render_prompt(messages)?;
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
        for _ in 0..max_tokens {
            let hidden = self
                .inner
                .forward_hidden_with_state_prefix(state_ids, &question_ids)?;
            let logits = self.inner.logits_from_hidden(&hidden)?;
            let next = sample_token(&logits, temperature, top_p, options.top_k)?;
            if is_stop_token(next) {
                finish_reason = "stop".to_owned();
                break;
            }
            generated_ids.push(next);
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

fn sample_token(logits: &[f32], temperature: f32, top_p: f32, top_k: usize) -> Result<u32> {
    if logits.is_empty() {
        return Err(Error::InvalidInput("model returned no logits".to_owned()));
    }
    let mut ranked: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(idx, &logit)| (idx, (logit / 30.0).tanh() * 30.0))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let keep = if temperature == 0.0 {
        1
    } else if top_k == 0 {
        ranked.len()
    } else {
        top_k.min(ranked.len()).max(1)
    };
    ranked.truncate(keep);
    if temperature == 0.0 {
        return u32::try_from(ranked[0].0)
            .map_err(|_| Error::InvalidInput("token id exceeds u32".to_owned()));
    }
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
    u32::try_from(ranked_last_index(logits))
        .map_err(|_| Error::InvalidInput("token id exceeds u32".to_owned()))
}

fn ranked_last_index(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| idx)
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
        assert_eq!(sample_token(&[0.0, 2.0, 1.0], 0.0, 1.0, 0).ok(), Some(1));
    }
}
