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
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Extension, Json, Router,
    body::Body,
    extract::State,
    response::{IntoResponse, Response},
    routing::post,
};
#[cfg(feature = "qwen4")]
use axum::{RequestExt, extract::FromRequest};
use futures_util::stream;
use gemma4_rs::{
    ContentPart, Gemma4Model, GenerationOptions, GenerationProgress, GenerationResult,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLease, ModelLoader,
    ModelManager, RuntimeError,
};
use tokio::sync::{Semaphore, mpsc};

mod decode;
mod output;
mod prompt;

use decode::{Decoder, Delta};
use output::Output;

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
        self.live_decode_tps_milli.store(0, Ordering::Relaxed);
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
        if generation.generation_tps.is_finite() {
            self.last_decode_tps_milli
                .store(rate_to_milli(generation.generation_tps), Ordering::Relaxed);
        }
    }

    /// Records a failed generation request.
    pub fn record_failure(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_failed.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a client-cancelled generation request.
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
    slot: Arc<Semaphore>,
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
        Ok(Box::new(Gemma4Engine {
            model,
            slot: Arc::new(Semaphore::new(1)),
        }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Api {
    Chat,
    Completion,
    Messages,
    Count,
    Responses,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct Request {
    model: Option<String>,
    messages: Vec<Value>,
    prompt: Value,
    input: Value,
    previous_response_id: Option<String>,
    system: Option<Value>,
    instructions: Option<Value>,
    tools: Vec<Value>,
    tool_choice: Value,
    response_format: Option<Value>,
    text: Value,
    output_config: Value,
    thinking: Value,
    enable_thinking: Option<bool>,
    reasoning: Value,
    reasoning_effort: Option<String>,
    stream: bool,
    stream_options: Value,
    stop: Value,
    stop_sequences: Vec<String>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    max_output_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    seed: Option<u64>,
    n: Option<usize>,
    echo: bool,
}

impl Request {
    fn completion_prefix(&self) -> Result<String, ApiError> {
        let prefix = match &self.prompt {
            Value::Array(a) if a.len() == 1 => a.first().and_then(Value::as_str),
            value => value.as_str(),
        };
        prefix
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| ApiError::bad_request("expected one nonempty prompt"))
    }

    fn stops(&self) -> Result<Vec<String>, ApiError> {
        let stops = match &self.stop {
            Value::Null => self.stop_sequences.clone(),
            Value::String(s) => vec![s.clone()],
            other => serde_json::from_value(other.clone())
                .map_err(|_| ApiError::bad_request("expected stop string or string array"))?,
        };
        if stops.len() > 64 || stops.iter().any(|s| s.is_empty() || s.len() > 4096) {
            return Err(ApiError::bad_request(
                "expected at most 64 nonempty stop strings of up to 4096 bytes",
            ));
        }
        Ok(stops)
    }

    fn options(&self) -> Result<GenerationOptions, ApiError> {
        let defaults = GenerationOptions::default();
        let options = GenerationOptions {
            max_tokens: self
                .max_completion_tokens
                .or(self.max_output_tokens)
                .or(self.max_tokens)
                .unwrap_or(defaults.max_tokens),
            temperature: self.temperature.unwrap_or(defaults.temperature),
            top_p: self.top_p.unwrap_or(defaults.top_p),
            top_k: self.top_k.unwrap_or(defaults.top_k),
        };
        if self.n.is_some_and(|n| n != 1)
            || options.max_tokens == 0
            || !(0.0..=2.0).contains(&options.temperature)
            || !(0.0..=1.0).contains(&options.top_p)
        {
            return Err(ApiError::bad_request("invalid sampling options or n != 1"));
        }
        Ok(options)
    }
}

/// Builds the Gemma 4 OpenAI and Anthropic-compatible routes.
pub fn build_chat_v1_router(state: AppState) -> Router {
    Router::new()
        .route(
            "/chat/completions",
            post(handle).layer(Extension(Api::Chat)),
        )
        .route(
            "/completions",
            post(handle).layer(Extension(Api::Completion)),
        )
        .route("/messages", post(handle).layer(Extension(Api::Messages)))
        .route(
            "/messages/count_tokens",
            post(handle).layer(Extension(Api::Count)),
        )
        .route("/responses", post(handle).layer(Extension(Api::Responses)))
        .layer(axum::extract::DefaultBodyLimit::max(
            state.config.max_body_bytes,
        ))
        .with_state(state)
}

#[cfg(feature = "qwen4")]
pub(crate) async fn dispatch(
    State(state): State<AppState>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if request.method() != axum::http::Method::POST {
        return next.run(request).await;
    }
    #[derive(Deserialize)]
    struct Target {
        model: Option<String>,
    }
    // Preserve the outer router's body limit while peeking at the model. Replay the
    // original bytes to Qwen so its extractors retain their normal validation.
    let (parts, body) = request.with_limited_body().into_parts();
    let bytes = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(bytes) => bytes,
        Err(_) => return axum::http::StatusCode::PAYLOAD_TOO_LARGE.into_response(),
    };
    let gemma = serde_json::from_slice::<Target>(&bytes)
        .is_ok_and(|t| t.model.as_ref() == Some(&state.model_id));
    if gemma && bytes.len() > state.config.max_body_bytes {
        return axum::http::StatusCode::PAYLOAD_TOO_LARGE.into_response();
    }
    let request = axum::extract::Request::from_parts(parts, Body::from(bytes));
    if !gemma {
        return next.run(request).await;
    }
    let api = match request.uri().path() {
        "/chat/completions" => Api::Chat,
        "/completions" => Api::Completion,
        "/messages" => Api::Messages,
        "/messages/count_tokens" => Api::Count,
        "/responses" => Api::Responses,
        _ => return axum::http::StatusCode::NOT_FOUND.into_response(),
    };
    match Json::<Request>::from_request(request, &()).await {
        Ok(json) => handle(State(state), Extension(api), json)
            .await
            .into_response(),
        Err(error) => error.into_response(),
    }
}

struct RequestGuard(Arc<AtomicBool>);
impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

async fn handle(
    State(state): State<AppState>,
    Extension(api): Extension<Api>,
    Json(req): Json<Request>,
) -> Result<Response, ApiError> {
    if api == Api::Responses && req.previous_response_id.is_some() {
        return Err(ApiError::bad_request(
            "Gemma requires the complete history in input",
        ));
    }
    let stops = req.stops()?;
    let options = req.options()?;
    let raw = if api == Api::Completion {
        Some(req.completion_prefix()?)
    } else {
        None
    };
    let messages = if raw.is_none() {
        prompt::messages(&req, api, state.config.no_vision)?
    } else {
        vec![]
    };
    let (engine, lease) = state.acquire().await?;
    // Queue asynchronously before entering the engine with its single suffix cache.
    let permit = engine
        .slot
        .clone()
        .acquire_owned()
        .await
        .map_err(|e| ApiError::internal(e.to_string()))?;
    let echo = raw.as_ref().filter(|_| req.echo).cloned();
    let model = engine.model.clone();
    let prompt = tokio::task::spawn_blocking(move || match raw {
        Some(prefix) => model.prepare_completion(&prefix),
        None => model.prepare_prompt(&messages),
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))?
    .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let input = prompt.token_count();
    if api == Api::Count {
        return Ok(Json(json!({"input_tokens":input})).into_response());
    }
    if input.saturating_add(options.max_tokens) > gemma4_rs::MAX_CONTEXT_TOKENS {
        return Err(ApiError::bad_request(
            "prompt and output exceed Gemma context",
        ));
    }
    let guard = RequestGuard(Arc::default());
    let prompt = prompt.with_controls(guard.0.clone(), req.seed);
    let streaming = req.stream;
    let mut output = Output::new(
        api,
        req.model.unwrap_or(state.model_id),
        input,
        req.stream_options["include_usage"] == true,
        streaming,
    );
    if let Some(text) = &echo {
        output.push(Delta::Text(text.clone()));
    }
    // The worker owns the lease until GPU work ends. The HTTP future (or response
    // stream) owns the guard, so dropping either cancels even during silent tokens.
    let (tx, rx) = mpsc::channel::<String>(32);
    let metrics = state.metrics;
    let worker = metrics.clone();
    let task = tokio::task::spawn_blocking(move || {
        let _resources = (permit, lease, worker.start_request());
        let mut decoder = Decoder::default();
        let send = |output: &mut Output| {
            let events = output.take();
            if !events.is_empty() {
                tx.blocking_send(events)
                    .map_err(|_| gemma4_rs::Error::Cancelled)?;
            }
            Ok::<_, gemma4_rs::Error>(())
        };
        let result = send(&mut output).and_then(|()| {
            engine.model.generate_with_stop(
                prompt,
                options,
                &stops,
                |piece| {
                    if api == Api::Completion {
                        output.push(Delta::Text(piece.to_owned()));
                    } else {
                        for delta in decoder.push(piece, false) {
                            output.push(delta);
                        }
                    }
                    send(&mut output)
                },
                |progress| worker.record_progress(progress),
            )
        });
        match result {
            Ok((mut generation, stop)) => {
                for delta in decoder.push("", true) {
                    output.push(delta);
                }
                if let Some(prefix) = echo {
                    generation.text.insert_str(0, &prefix);
                }
                let json = output.finish(&generation, stop.as_deref());
                if send(&mut output).is_err() {
                    worker.record_cancelled();
                    return Err(ApiError::internal("client disconnected"));
                }
                worker.record_generation(&generation);
                Ok(json)
            }
            Err(e) => {
                if matches!(e, gemma4_rs::Error::Cancelled) {
                    worker.record_cancelled();
                } else {
                    worker.record_failure();
                }
                Err(ApiError::internal(e.to_string()))
            }
        }
    });
    let finish = async move {
        task.await.map_err(|e| {
            metrics.record_failure();
            ApiError::internal(e.to_string())
        })?
    };
    if !streaming {
        let value = finish.await?;
        drop(guard);
        return Ok(Json(value).into_response());
    }
    let body = stream::unfold(Some((rx, guard, finish)), |state| async move {
        let (mut rx, guard, finish) = state?;
        if let Some(chunk) = rx.recv().await {
            return Some((
                Ok::<_, std::convert::Infallible>(chunk),
                Some((rx, guard, finish)),
            ));
        }
        finish.await.err().map(|error| {
            let body = json!({"type":"error","error":{"type":"api_error","message":error.message}});
            (Ok(format!("event: error\ndata: {body}\n\n")), None)
        })
    });
    Ok((
        [
            (axum::http::header::CONTENT_TYPE, "text/event-stream"),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
        ],
        Body::from_stream(body),
    )
        .into_response())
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

fn parse_part(part: &Value, no_vision: bool, count: &mut usize) -> Result<ContentPart, ApiError> {
    if let Some(text) = part.as_str() {
        return Ok(ContentPart::Text(text.to_owned()));
    }
    let kind = part["type"].as_str();
    if matches!(kind, Some("text" | "input_text" | "output_text"))
        || (kind.is_none() && part.get("text").is_some())
    {
        return part["text"]
            .as_str()
            .map(|s| ContentPart::Text(s.to_owned()))
            .ok_or_else(|| ApiError::bad_request("text part requires a string"));
    }
    if !matches!(kind, Some("image_url" | "image" | "input_image")) {
        return Err(ApiError::bad_request("unsupported message part"));
    }
    if no_vision {
        return Err(ApiError::bad_request("vision disabled by --no-vision"));
    }
    *count += 1;
    if *count > gemma4_rs::MAX_IMAGES {
        return Err(ApiError::bad_request("at most four images per request"));
    }
    let data = if matches!(kind, Some("image_url" | "input_image")) {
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
mod tests;
