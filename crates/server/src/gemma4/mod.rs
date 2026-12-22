//! Native Gemma 4 chat routes and lifecycle integration.
//!
//! Model weights are loaded once through the shared [`tensa_runtime::ModelManager`]. Generation is
//! performed by the Rust + Metal/CUDA `gemma4-rs` engine and streaming routes forward each decoded
//! text delta as it is produced.
#![forbid(unsafe_code)]

use std::{
    any::Any,
    fmt::Write as _,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    body::Body,
    extract::State,
    response::{IntoResponse, Response},
    routing::post,
};
use futures_util::stream;
use gemma4_rs::{
    ChatContent, ChatMessage, ChatPrompt, ContentPart, Gemma4Model, GenerationOptions,
    GenerationProgress, GenerationResult,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLease, ModelLoader,
    ModelManager, RuntimeError,
};
use tokio::sync::mpsc;

/// HTTP and generation limits for one Gemma 4 server instance.
#[derive(Debug, Clone)]
pub struct Config {
    /// Public model identifier.
    pub model_id: String,
    /// Local Gemma 4 checkpoint directory.
    pub model_dir: PathBuf,
    /// Maximum accepted request body size.
    pub max_body_bytes: usize,
    /// Skip the vision tower and reject image input.
    pub no_vision: bool,
}

/// Lock-free Prometheus metrics registry for native Gemma 4 routes.
#[derive(Debug)]
pub struct Gemma4Metrics {
    created_at: Instant,
    requests_total: AtomicU64,
    requests_failed: AtomicU64,
    requests_cancelled: AtomicU64,
    in_flight_requests: AtomicUsize,
    prompt_tokens_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    ttft_micros_total: AtomicU64,
    decode_micros_total: AtomicU64,
    live_decode_tps_milli: AtomicU64,
    last_decode_tps_milli: AtomicU64,
    last_prefill_tps_milli: AtomicU64,
    last_ttft_micros: AtomicU64,
    last_token_ms: AtomicU64,
    active_gpu_bytes: AtomicU64,
}

impl Default for Gemma4Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Gemma4Metrics {
    /// Creates a zeroed Gemma 4 metrics registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            created_at: Instant::now(),
            requests_total: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            in_flight_requests: AtomicUsize::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            generated_tokens_total: AtomicU64::new(0),
            ttft_micros_total: AtomicU64::new(0),
            decode_micros_total: AtomicU64::new(0),
            live_decode_tps_milli: AtomicU64::new(0),
            last_decode_tps_milli: AtomicU64::new(0),
            last_prefill_tps_milli: AtomicU64::new(0),
            last_ttft_micros: AtomicU64::new(0),
            last_token_ms: AtomicU64::new(0),
            active_gpu_bytes: AtomicU64::new(0),
        }
    }

    fn start_request(self: &Arc<Self>) -> InFlightGuard {
        self.in_flight_requests.fetch_add(1, Ordering::Relaxed);
        InFlightGuard {
            metrics: Arc::clone(self),
        }
    }

    /// Updates live per-token telemetry during an active generation.
    pub fn record_progress(&self, progress: GenerationProgress) {
        self.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
        let now_ms = u64::try_from(self.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_token_ms.store(now_ms, Ordering::Relaxed);
        if progress.ttft_secs.is_finite() && progress.ttft_secs > 0.0 {
            self.last_ttft_micros
                .store(secs_to_micros(progress.ttft_secs), Ordering::Relaxed);
        }
        if progress.prefill_tps.is_finite() && progress.prefill_tps > 0.0 {
            self.last_prefill_tps_milli
                .store(rate_to_milli(progress.prefill_tps), Ordering::Relaxed);
        }
        if progress.live_decode_tps.is_finite() && progress.live_decode_tps > 0.0 {
            self.live_decode_tps_milli
                .store(rate_to_milli(progress.live_decode_tps), Ordering::Relaxed);
        }
    }

    /// Records final telemetry for a completed generation request.
    pub fn record_generation(&self, generation: &GenerationResult) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens_total
            .fetch_add(generation.prompt_tokens as u64, Ordering::Relaxed);
        let ttft_us = secs_to_micros(generation.ttft_secs);
        let decode_us = secs_to_micros(generation.decode_secs);
        self.ttft_micros_total.fetch_add(ttft_us, Ordering::Relaxed);
        self.decode_micros_total
            .fetch_add(decode_us, Ordering::Relaxed);
        if ttft_us > 0 {
            self.last_ttft_micros.store(ttft_us, Ordering::Relaxed);
        }
        if generation.ttft_secs.is_finite()
            && generation.ttft_secs > 0.0
            && generation.prompt_tokens > 0
        {
            let prefill_tps = generation.prompt_tokens as f64 / generation.ttft_secs;
            self.last_prefill_tps_milli
                .store(rate_to_milli(prefill_tps), Ordering::Relaxed);
        }
        if generation.generation_tps.is_finite() && generation.generation_tps > 0.0 {
            self.last_decode_tps_milli
                .store(rate_to_milli(generation.generation_tps), Ordering::Relaxed);
        }
    }

    /// Records a failed generation request.
    pub fn record_failure(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_failed.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a client-cancelled streaming request.
    pub fn record_cancelled(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_cancelled.fetch_add(1, Ordering::Relaxed);
    }

    /// Updates the resident GPU memory gauge for the loaded Gemma 4 model.
    pub fn set_active_gpu_bytes(&self, bytes: u64) {
        self.active_gpu_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Renders all Gemma 4 metrics in standard Prometheus text exposition format (`0.0.4`).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let reqs = self.requests_total.load(Ordering::Relaxed);
        let failed = self.requests_failed.load(Ordering::Relaxed);
        let cancelled = self.requests_cancelled.load(Ordering::Relaxed);
        let in_flight = self.in_flight_requests.load(Ordering::Relaxed);
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let gen_toks = self.generated_tokens_total.load(Ordering::Relaxed);
        let ttft_secs = self.ttft_micros_total.load(Ordering::Relaxed) as f64 / 1e6;
        let decode_secs = self.decode_micros_total.load(Ordering::Relaxed) as f64 / 1e6;
        let avg_decode_tps = if decode_secs > 0.0 {
            gen_toks as f64 / decode_secs
        } else {
            0.0
        };
        let now_ms = u64::try_from(self.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let last_tok_ms = self.last_token_ms.load(Ordering::Relaxed);
        let live_decode_tps = if in_flight > 0 && now_ms.saturating_sub(last_tok_ms) <= 2_500 {
            self.live_decode_tps_milli.load(Ordering::Relaxed) as f64 / 1_000.0
        } else {
            0.0
        };
        let last_decode_tps = self.last_decode_tps_milli.load(Ordering::Relaxed) as f64 / 1_000.0;
        let prefill_tps = self.last_prefill_tps_milli.load(Ordering::Relaxed) as f64 / 1_000.0;
        let last_ttft_secs = self.last_ttft_micros.load(Ordering::Relaxed) as f64 / 1e6;
        let active_gpu_bytes = self.active_gpu_bytes.load(Ordering::Relaxed);

        let mut out = String::with_capacity(1024);
        let _ = writeln!(out, "# TYPE gemma4_requests_total counter");
        let _ = writeln!(out, "gemma4_requests_total {reqs}");
        let _ = writeln!(out, "# TYPE gemma4_requests_failed_total counter");
        let _ = writeln!(out, "gemma4_requests_failed_total {failed}");
        let _ = writeln!(out, "# TYPE gemma4_requests_cancelled_total counter");
        let _ = writeln!(out, "gemma4_requests_cancelled_total {cancelled}");
        let _ = writeln!(out, "# TYPE gemma4_in_flight_requests gauge");
        let _ = writeln!(out, "gemma4_in_flight_requests {in_flight}");
        let _ = writeln!(out, "# TYPE gemma4_prompt_tokens_total counter");
        let _ = writeln!(out, "gemma4_prompt_tokens_total {prompt_toks}");
        let _ = writeln!(out, "# TYPE gemma4_tokens_generated_total counter");
        let _ = writeln!(out, "gemma4_tokens_generated_total {gen_toks}");
        let _ = writeln!(out, "# TYPE gemma4_ttft_seconds_total counter");
        let _ = writeln!(out, "gemma4_ttft_seconds_total {ttft_secs:.6}");
        let _ = writeln!(out, "# TYPE gemma4_decode_seconds_total counter");
        let _ = writeln!(out, "gemma4_decode_seconds_total {decode_secs:.6}");
        let _ = writeln!(out, "# TYPE gemma4_decode_tok_per_sec gauge");
        let _ = writeln!(out, "gemma4_decode_tok_per_sec {avg_decode_tps:.2}");
        let _ = writeln!(out, "# TYPE gemma4_live_decode_tok_per_sec gauge");
        let _ = writeln!(out, "gemma4_live_decode_tok_per_sec {live_decode_tps:.2}");
        let _ = writeln!(out, "# TYPE gemma4_last_decode_tok_per_sec gauge");
        let _ = writeln!(out, "gemma4_last_decode_tok_per_sec {last_decode_tps:.2}");
        let _ = writeln!(out, "# TYPE gemma4_prefill_tok_per_sec gauge");
        let _ = writeln!(out, "gemma4_prefill_tok_per_sec {prefill_tps:.2}");
        let _ = writeln!(out, "# TYPE gemma4_last_ttft_seconds gauge");
        let _ = writeln!(out, "gemma4_last_ttft_seconds {last_ttft_secs:.6}");
        let _ = writeln!(out, "# TYPE gemma4_active_gpu_bytes gauge");
        let _ = writeln!(out, "gemma4_active_gpu_bytes {active_gpu_bytes}");
        out
    }
}

#[derive(Debug)]
struct InFlightGuard {
    metrics: Arc<Gemma4Metrics>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.metrics
            .in_flight_requests
            .fetch_sub(1, Ordering::Relaxed);
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn secs_to_micros(secs: f64) -> u64 {
    if secs.is_finite() && secs > 0.0 {
        (secs * 1e6) as u64
    } else {
        0
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn rate_to_milli(rate: f64) -> u64 {
    if rate.is_finite() && rate > 0.0 {
        (rate * 1_000.0) as u64
    } else {
        0
    }
}

/// Shared Gemma 4 capability state.
#[derive(Debug, Clone)]
pub struct AppState {
    /// Runtime lifecycle manager.
    pub manager: ModelManager,
    /// Registered model identifier.
    pub model_id: String,
    /// Static server configuration.
    pub config: Arc<Config>,
    /// Lock-free Prometheus telemetry registry.
    pub metrics: Arc<Gemma4Metrics>,
}

impl AppState {
    /// Registers a Gemma 4 model with the shared runtime manager.
    pub fn register(
        manager: ModelManager,
        config: Config,
        backend: Arc<tensa::DefaultBackend>,
    ) -> Self {
        let model_id = config.model_id.clone();
        let estimated_bytes = estimate_resident_bytes(&config.model_dir);
        let loader = Arc::new(Gemma4EngineLoader {
            model_dir: config.model_dir.clone(),
            no_vision: config.no_vision,
            backend,
        });
        manager.register_model(
            ModelDescriptor {
                id: model_id.clone(),
                family: "gemma4".to_owned(),
                capabilities: vec![ModelCapability::Chat],
                estimated_bytes,
                source_path: Some(config.model_dir.clone()),
                default_keep_alive_s: None,
            },
            loader,
        );
        Self {
            manager,
            model_id,
            config: Arc::new(config),
            metrics: Arc::new(Gemma4Metrics::new()),
        }
    }

    async fn acquire(&self) -> Result<(Arc<Gemma4Engine>, ModelLease), ApiError> {
        let lease = self
            .manager
            .acquire(&self.model_id, AcquireOptions::default())
            .await
            .map_err(ApiError::runtime)?;
        let engine = lease
            .downcast_ref::<Gemma4Engine>()
            .ok_or_else(|| ApiError::internal("loaded model is not a native Gemma4 engine"))?;
        self.metrics.set_active_gpu_bytes(engine.memory_bytes());
        Ok((Arc::new(engine.clone()), lease))
    }
}

#[derive(Debug, Clone)]
struct Gemma4Engine {
    model: Gemma4Model<tensa::DefaultBackend>,
}

impl LoadedModel for Gemma4Engine {
    fn memory_bytes(&self) -> u64 {
        self.model.memory_bytes() as u64
    }

    fn capabilities(&self) -> &[ModelCapability] {
        static CAPABILITIES: [ModelCapability; 1] = [ModelCapability::Chat];
        &CAPABILITIES
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug, Clone)]
struct Gemma4EngineLoader {
    no_vision: bool,
    model_dir: PathBuf,
    backend: Arc<tensa::DefaultBackend>,
}

impl ModelLoader for Gemma4EngineLoader {
    fn load(&self, desc: &ModelDescriptor) -> tensa_runtime::Result<Box<dyn LoadedModel>> {
        if !self.model_dir.join("config.json").is_file() {
            return Err(RuntimeError::LoadFailed {
                id: desc.id.clone(),
                reason: format!(
                    "Gemma4 config.json is missing in {}",
                    self.model_dir.display()
                ),
            });
        }
        let model = Gemma4Model::load_with_vision(
            Arc::clone(&self.backend),
            &self.model_dir,
            !self.no_vision,
        )
        .map_err(|e| RuntimeError::LoadFailed {
            id: desc.id.clone(),
            reason: e.to_string(),
        })?;
        Ok(Box::new(Gemma4Engine { model }))
    }
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop: Vec<String>,
    #[serde(default)]
    stream: bool,
}

#[derive(Debug, Deserialize)]
struct AnthropicRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<Value>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    stream: bool,
}

const fn default_max_tokens() -> usize {
    256
}

#[derive(Debug, Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

impl From<&GenerationResult> for Usage {
    fn from(result: &GenerationResult) -> Self {
        Self {
            prompt_tokens: result.prompt_tokens,
            completion_tokens: result.completion_tokens,
            total_tokens: result
                .prompt_tokens
                .saturating_add(result.completion_tokens),
        }
    }
}

#[derive(Debug)]
enum StreamMessage {
    Token(String),
    Done(GenerationResult),
    Error(String),
}

/// Builds the Gemma 4 OpenAI and Anthropic-compatible routes.
pub fn build_chat_v1_router(state: AppState) -> Router {
    Router::new()
        .route("/chat/completions", post(chat_completions))
        .route("/messages", post(anthropic_messages))
        .with_state(state)
}

/// Prometheus-compatible Gemma 4 counters and live gauges.
pub async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        state.metrics.render_prometheus(),
    )
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(request): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    let messages = parse_messages(&request.messages, state.config.no_vision)?;
    let max_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or(256)
        .clamp(1, 4096);
    let options = GenerationOptions {
        max_tokens,
        temperature: request.temperature.unwrap_or(0.0),
        top_p: request.top_p.unwrap_or(1.0),
        top_k: request.top_k.unwrap_or(0),
    };
    let model_name = request.model.unwrap_or_else(|| state.model_id.clone());
    let (engine, lease) = state.acquire().await?;
    let messages = prepare_prompt(engine.clone(), messages).await?;
    if request.stream {
        let stream = stream_generation(
            engine,
            lease,
            messages,
            options,
            request.stop,
            model_name,
            Arc::clone(&state.metrics),
        );
        return Ok(stream.into_response());
    }
    let _lease = lease;
    let generation = run_generation(
        engine,
        messages,
        options,
        request.stop,
        Arc::clone(&state.metrics),
    )
    .await?;
    let usage = Usage::from(&generation);
    Ok(Json(json!({
        "id": format!("chatcmpl-gemma4-{}", unix_timestamp()),
        "object": "chat.completion",
        "created": unix_timestamp(),
        "model": model_name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": generation.text}, "finish_reason": generation.finish_reason}],
        "usage": usage,
        "x_tensa_generation_tps": generation.generation_tps,
        "x_tensa_ttft_secs": generation.ttft_secs,
    }))
    .into_response())
}

async fn anthropic_messages(
    State(state): State<AppState>,
    Json(request): Json<AnthropicRequest>,
) -> Result<Response, ApiError> {
    let mut values = Vec::with_capacity(request.messages.len().saturating_add(1));
    if let Some(system) = request.system {
        values.push(json!({"role": "system", "content": system}));
    }
    values.extend(request.messages);
    let messages = parse_messages(&values, state.config.no_vision)?;
    let options = GenerationOptions {
        max_tokens: request.max_tokens.clamp(1, 4096),
        temperature: request.temperature.unwrap_or(0.0),
        top_p: request.top_p.unwrap_or(1.0),
        top_k: 0,
    };
    let model_name = request.model.unwrap_or_else(|| state.model_id.clone());
    let (engine, lease) = state.acquire().await?;
    let messages = prepare_prompt(engine.clone(), messages).await?;
    if request.stream {
        let stream = anthropic_stream_generation(
            engine,
            lease,
            messages,
            options,
            request.stop_sequences,
            model_name,
            Arc::clone(&state.metrics),
        );
        return Ok(stream.into_response());
    }
    let _lease = lease;
    let generation = run_generation(
        engine,
        messages,
        options,
        request.stop_sequences,
        Arc::clone(&state.metrics),
    )
    .await?;
    Ok(Json(json!({
        "id": format!("msg_gemma4_{}", unix_timestamp()),
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": [{"type": "text", "text": generation.text}],
        "stop_reason": if generation.finish_reason == "stop" { "end_turn" } else { "max_tokens" },
        "stop_sequence": Value::Null,
        "usage": {"input_tokens": generation.prompt_tokens, "output_tokens": generation.completion_tokens},
    }))
    .into_response())
}

async fn run_generation(
    engine: Arc<Gemma4Engine>,
    messages: ChatPrompt,
    options: GenerationOptions,
    stops: Vec<String>,
    metrics: Arc<Gemma4Metrics>,
) -> Result<GenerationResult, ApiError> {
    let metrics_task = Arc::clone(&metrics);
    let join_res = tokio::task::spawn_blocking(move || {
        let _in_flight = metrics_task.start_request();
        let result = engine.model.generate_prepared_with_progress(
            messages,
            options,
            &stops,
            |_| Ok(()),
            |progress| metrics_task.record_progress(progress),
        );
        match result {
            Ok(generation) => {
                metrics_task.record_generation(&generation);
                Ok(generation)
            }
            Err(error) => {
                metrics_task.record_failure();
                Err(ApiError::internal(error.to_string()))
            }
        }
    })
    .await;
    match join_res {
        Ok(res) => res,
        Err(error) => {
            metrics.record_failure();
            Err(ApiError::internal(format!(
                "Gemma4 generation task failed: {error}"
            )))
        }
    }
}

fn stream_generation(
    engine: Arc<Gemma4Engine>,
    lease: ModelLease,
    messages: ChatPrompt,
    options: GenerationOptions,
    stops: Vec<String>,
    model: String,
    metrics: Arc<Gemma4Metrics>,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::task::spawn_blocking(move || {
        let _in_flight = metrics.start_request();
        let result = engine.model.generate_prepared_with_progress(
            messages,
            options,
            &stops,
            |delta| {
                tx.send(StreamMessage::Token(delta.to_owned()))
                    .map_err(|_| {
                        gemma4_rs::Error::InvalidInput("stream receiver closed".to_owned())
                    })
            },
            |progress| metrics.record_progress(progress),
        );
        match result {
            Ok(generation) => {
                metrics.record_generation(&generation);
                let _ = tx.send(StreamMessage::Done(generation));
            }
            Err(error) => {
                if tx.is_closed() {
                    metrics.record_cancelled();
                } else {
                    metrics.record_failure();
                    let _ = tx.send(StreamMessage::Error(error.to_string()));
                }
            }
        }
        drop(lease);
    });
    let id = format!("chatcmpl-gemma4-{}", unix_timestamp());
    let body_stream = stream::unfold((rx, id, model), |(mut rx, id, model)| async move {
        let message = rx.recv().await?;
        match message {
            StreamMessage::Token(delta) => {
                let chunk = json!({"id": id, "object": "chat.completion.chunk", "model": model, "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": Value::Null}]});
                Some((
                    Ok::<_, std::convert::Infallible>(format!("data: {chunk}\n\n")),
                    (rx, id, model),
                ))
            }
            StreamMessage::Done(generation) => {
                let chunk = json!({"id": id, "object": "chat.completion.chunk", "model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": generation.finish_reason}], "usage": Usage::from(&generation)});
                Some((
                    Ok(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
                    (rx, id, model),
                ))
            }
            StreamMessage::Error(error) => {
                let chunk = json!({"error": {"message": error, "type": "gemma4_error"}});
                Some((
                    Ok(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
                    (rx, id, model),
                ))
            }
        }
    });
    let mut response = Response::new(Body::from_stream(body_stream));
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("text/event-stream"),
    );
    response
}

fn anthropic_stream_generation(
    engine: Arc<Gemma4Engine>,
    lease: ModelLease,
    messages: ChatPrompt,
    options: GenerationOptions,
    stops: Vec<String>,
    model: String,
    metrics: Arc<Gemma4Metrics>,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel();
    let message_id = format!("msg_gemma4_{}", unix_timestamp());
    let start = json!({"type":"message_start","message":{"id":message_id,"type":"message","role":"assistant","model":model,"content":[],"stop_reason":Value::Null,"stop_sequence":Value::Null,"usage":{"input_tokens":0,"output_tokens":0}}});
    tokio::task::spawn_blocking(move || {
        let _in_flight = metrics.start_request();
        let result = engine.model.generate_prepared_with_progress(
            messages,
            options,
            &stops,
            |delta| {
                tx.send(StreamMessage::Token(delta.to_owned()))
                    .map_err(|_| {
                        gemma4_rs::Error::InvalidInput("stream receiver closed".to_owned())
                    })
            },
            |progress| metrics.record_progress(progress),
        );
        match result {
            Ok(generation) => {
                metrics.record_generation(&generation);
                let _ = tx.send(StreamMessage::Done(generation));
            }
            Err(error) => {
                if tx.is_closed() {
                    metrics.record_cancelled();
                } else {
                    metrics.record_failure();
                    let _ = tx.send(StreamMessage::Error(error.to_string()));
                }
            }
        }
        drop(lease);
    });
    let body_stream = stream::unfold(
        (rx, message_id, model, true, start),
        |(mut rx, id, model, first, start)| async move {
            if first {
                let event = format!("event: message_start\ndata: {start}\n\n");
                return Some((
                    Ok::<_, std::convert::Infallible>(event),
                    (rx, id, model, false, start),
                ));
            }
            let message = rx.recv().await?;
            match message {
                StreamMessage::Token(delta) => {
                    let event = json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":delta}});
                    Some((
                        Ok(format!("event: content_block_delta\ndata: {event}\n\n")),
                        (rx, id, model, false, start),
                    ))
                }
                StreamMessage::Done(generation) => {
                    let event = json!({"type":"message_delta","delta":{"stop_reason":if generation.finish_reason == "stop" { "end_turn" } else { "max_tokens" },"stop_sequence":Value::Null},"usage":{"output_tokens":generation.completion_tokens}});
                    let stop = json!({"type":"message_stop"});
                    Some((
                        Ok(format!(
                            "event: message_delta\ndata: {event}\n\nevent: message_stop\ndata: {stop}\n\n"
                        )),
                        (rx, id, model, false, start),
                    ))
                }
                StreamMessage::Error(error) => {
                    let event =
                        json!({"type":"error","error":{"type":"internal_error","message":error}});
                    Some((
                        Ok(format!("event: error\ndata: {event}\n\n")),
                        (rx, id, model, false, start),
                    ))
                }
            }
        },
    );
    let mut response = Response::new(Body::from_stream(body_stream));
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("text/event-stream"),
    );
    response
}

async fn prepare_prompt(
    engine: Arc<Gemma4Engine>,
    messages: Vec<ChatMessage>,
) -> Result<ChatPrompt, ApiError> {
    tokio::task::spawn_blocking(move || engine.model.prepare_prompt(&messages))
        .await
        .map_err(|e| ApiError::internal(e.to_string()))?
        .map_err(|e| ApiError::bad_request(e.to_string()))
}

fn parse_part(part: &Value, no_vision: bool, count: &mut usize) -> Result<ContentPart, ApiError> {
    if let Some(text) = part.as_str() {
        return Ok(ContentPart::Text(text.to_owned()));
    }
    let kind = part["type"].as_str();
    if kind == Some("text") || (kind.is_none() && part.get("text").is_some()) {
        return part["text"]
            .as_str()
            .map(|s| ContentPart::Text(s.to_owned()))
            .ok_or_else(|| ApiError::bad_request("text part requires a string"));
    }
    if !matches!(kind, Some("image_url" | "image")) {
        return Err(ApiError::bad_request("unsupported message part"));
    }
    if no_vision {
        return Err(ApiError::bad_request("vision disabled by --no-vision"));
    }
    *count += 1;
    if *count > gemma4_rs::MAX_IMAGES {
        return Err(ApiError::bad_request("at most four images per request"));
    }
    let data = if kind == Some("image_url") {
        let url = &part["image_url"];
        url.as_str().or_else(|| url["url"].as_str())
            .filter(|s| s.starts_with("data:image/") && s.contains(";base64,"))
            .ok_or_else(|| ApiError::bad_request("image_url requires an inline data:image/...;base64 URI; remote URLs are unsupported"))?
    } else {
        let source = &part["source"];
        if source["type"] != "base64"
            || !source["media_type"]
                .as_str()
                .is_some_and(|m| m.starts_with("image/") && m.len() > 6)
        {
            return Err(ApiError::bad_request(
                "image requires a base64 source with image media_type",
            ));
        }
        source["data"]
            .as_str()
            .filter(|s| !s.contains(','))
            .ok_or_else(|| ApiError::bad_request("image source requires base64 data"))?
    };
    if data.len() > gemma4_rs::MAX_IMAGE_CHARS {
        return Err(ApiError::bad_request("image exceeds 16 MiB limit"));
    }
    Ok(ContentPart::Image(data.to_owned()))
}

fn parse_messages(values: &[Value], no_vision: bool) -> Result<Vec<ChatMessage>, ApiError> {
    if values.is_empty() || values.len() > 256 {
        return Err(ApiError::bad_request(
            "messages must contain between 1 and 256 entries",
        ));
    }
    let mut count = 0;
    values
        .iter()
        .map(|value| {
            let object = value
                .as_object()
                .ok_or_else(|| ApiError::bad_request("every message must be an object"))?;
            let role = object
                .get("role")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::bad_request("message role must be a string"))?;
            let content = object
                .get("content")
                .ok_or_else(|| ApiError::bad_request("message content is required"))?;
            let content = match content {
                Value::String(text) => ChatContent::Text(text.clone()),
                Value::Array(parts) => ChatContent::Parts(
                    parts
                        .iter()
                        .map(|p| parse_part(p, no_vision, &mut count))
                        .collect::<Result<_, _>>()?,
                ),
                _ => return Err(ApiError::bad_request("content must be text or an array")),
            };
            Ok(ChatMessage {
                role: role.to_owned(),
                content,
            })
        })
        .collect()
}

#[allow(clippy::disallowed_methods)]
fn estimate_resident_bytes(model_dir: &Path) -> u64 {
    let total = std::fs::read_dir(model_dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(std::result::Result::ok)
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|value| value.to_str()) == Some("safetensors") {
                entry.metadata().ok().map(|metadata| metadata.len())
            } else {
                None
            }
        })
        .sum::<u64>();
    total.saturating_mul(4).max(1)
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

#[derive(Debug)]
struct ApiError {
    status: axum::http::StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: axum::http::StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }

    fn runtime(error: RuntimeError) -> Self {
        Self::internal(error.to_string())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        (
            self.status,
            Json(json!({"error": {"message": self.message, "type": "gemma4_error"}})),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_interleaved_image_formats() -> Result<(), ApiError> {
        let uri = "data:image/png;base64,YQ==";
        let messages = parse_messages(
            &[json!({"role":"user","content":[
                {"type":"text","text":"before"},
                {"type":"image_url","image_url":{"url":uri}},
                {"type":"text","text":"between"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"Yg=="}},
                {"type":"image_url","image_url":uri}
            ]})],
            false,
        )?;
        assert!(
            matches!(messages.first().map(|m| &m.content), Some(ChatContent::Parts(parts))
            if matches!(parts.as_slice(), [ContentPart::Text(a),ContentPart::Image(b),ContentPart::Text(c),ContentPart::Image(d),ContentPart::Image(e)]
                if a == "before" && b == uri && c == "between" && d == "Yg==" && e == uri))
        );
        Ok(())
    }

    #[test]
    fn rejects_remote_disabled_and_excess_images_before_loading() {
        let image = json!({"type":"image_url","image_url":"data:image/png;base64,YQ=="});
        let remote = json!({"type":"image_url","image_url":{"url":"https://example.org/a.png"}});
        for (parts, disabled) in [
            (vec![remote], false),
            (vec![image.clone()], true),
            (vec![image; 5], false),
        ] {
            let result = parse_messages(&[json!({"role":"user","content":parts})], disabled);
            assert!(
                matches!(result, Err(error) if error.status == axum::http::StatusCode::BAD_REQUEST)
            );
        }
    }

    #[test]
    fn test_should_render_live_and_completed_gemma4_metrics() {
        let metrics = Arc::new(Gemma4Metrics::new());
        metrics.set_active_gpu_bytes(4_294_967_296);

        let guard = metrics.start_request();
        metrics.record_progress(GenerationProgress {
            prompt_tokens: 120,
            completion_tokens: 1,
            ttft_secs: 0.25,
            decode_secs: 0.0,
            live_decode_tps: 0.0,
            prefill_tps: 480.0,
        });
        metrics.record_progress(GenerationProgress {
            prompt_tokens: 120,
            completion_tokens: 2,
            ttft_secs: 0.25,
            decode_secs: 0.02,
            live_decode_tps: 52.5,
            prefill_tps: 480.0,
        });

        let live_text = metrics.render_prometheus();
        assert!(live_text.contains("gemma4_in_flight_requests 1\n"));
        assert!(live_text.contains("gemma4_tokens_generated_total 2\n"));
        assert!(live_text.contains("gemma4_live_decode_tok_per_sec 52.50\n"));
        assert!(live_text.contains("gemma4_prefill_tok_per_sec 480.00\n"));
        assert!(live_text.contains("gemma4_last_ttft_seconds 0.250000\n"));
        assert!(live_text.contains("gemma4_active_gpu_bytes 4294967296\n"));

        metrics.record_generation(&GenerationResult {
            text: "ok".to_owned(),
            prompt_tokens: 120,
            completion_tokens: 2,
            ttft_secs: 0.25,
            decode_secs: 0.04,
            generation_tps: 50.0,
            finish_reason: "stop".to_owned(),
        });
        drop(guard);

        let idle_text = metrics.render_prometheus();
        assert!(idle_text.contains("gemma4_in_flight_requests 0\n"));
        assert!(idle_text.contains("gemma4_requests_total 1\n"));
        assert!(idle_text.contains("gemma4_prompt_tokens_total 120\n"));
        assert!(idle_text.contains("gemma4_live_decode_tok_per_sec 0.00\n"));
        assert!(idle_text.contains("gemma4_last_decode_tok_per_sec 50.00\n"));
        assert!(idle_text.contains("gemma4_decode_tok_per_sec 50.00\n"));
    }
}
