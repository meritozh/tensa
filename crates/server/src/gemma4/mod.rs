//! Native Gemma 4 chat routes and lifecycle integration.
//!
//! Model weights are loaded once through the shared [`tensa_runtime::ModelManager`]. Generation is
//! performed by the Rust + Metal/CUDA `gemma4-rs` engine and streaming routes forward each decoded
//! text delta as it is produced.
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    body::Body,
    extract::State,
    response::{IntoResponse, Response},
    routing::post,
};
use futures_util::stream;
use gemma4_rs::{ChatMessage, Gemma4Model, GenerationOptions, GenerationResult};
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
    requests: Arc<AtomicU64>,
    generated_tokens: Arc<AtomicU64>,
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
            requests: Arc::new(AtomicU64::new(0)),
            generated_tokens: Arc::new(AtomicU64::new(0)),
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
        let model = Gemma4Model::load(Arc::clone(&self.backend), &self.model_dir).map_err(|e| {
            RuntimeError::LoadFailed {
                id: desc.id.clone(),
                reason: e.to_string(),
            }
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

/// Prometheus-compatible Gemma 4 counters.
pub async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    let requests = state.requests.load(Ordering::Relaxed);
    let tokens = state.generated_tokens.load(Ordering::Relaxed);
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        format!("gemma4_requests_total {requests}\ngemma4_tokens_generated_total {tokens}\n"),
    )
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(request): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    let messages = parse_messages(&request.messages)?;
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
    state.requests.fetch_add(1, Ordering::Relaxed);
    if request.stream {
        let stream = stream_generation(
            engine,
            lease,
            messages,
            options,
            request.stop,
            model_name,
            state.generated_tokens.clone(),
        );
        return Ok(stream.into_response());
    }
    let generation = run_generation(engine, messages, options, request.stop).await?;
    state
        .generated_tokens
        .fetch_add(generation.completion_tokens as u64, Ordering::Relaxed);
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
    let messages = parse_messages(&values)?;
    let options = GenerationOptions {
        max_tokens: request.max_tokens.clamp(1, 4096),
        temperature: request.temperature.unwrap_or(0.0),
        top_p: request.top_p.unwrap_or(1.0),
        top_k: 0,
    };
    let model_name = request.model.unwrap_or_else(|| state.model_id.clone());
    let (engine, lease) = state.acquire().await?;
    state.requests.fetch_add(1, Ordering::Relaxed);
    if request.stream {
        let stream = anthropic_stream_generation(
            engine,
            lease,
            messages,
            options,
            request.stop_sequences,
            model_name,
            state.generated_tokens.clone(),
        );
        return Ok(stream.into_response());
    }
    let generation = run_generation(engine, messages, options, request.stop_sequences).await?;
    state
        .generated_tokens
        .fetch_add(generation.completion_tokens as u64, Ordering::Relaxed);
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
    messages: Vec<ChatMessage>,
    options: GenerationOptions,
    stops: Vec<String>,
) -> Result<GenerationResult, ApiError> {
    tokio::task::spawn_blocking(move || {
        engine
            .model
            .generate(&messages, options, &stops, |_| Ok(()))
            .map_err(|e| ApiError::internal(e.to_string()))
    })
    .await
    .map_err(|e| ApiError::internal(format!("Gemma4 generation task failed: {e}")))?
}

fn stream_generation(
    engine: Arc<Gemma4Engine>,
    lease: ModelLease,
    messages: Vec<ChatMessage>,
    options: GenerationOptions,
    stops: Vec<String>,
    model: String,
    counter: Arc<AtomicU64>,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::task::spawn_blocking(move || {
        let result = engine.model.generate(&messages, options, &stops, |delta| {
            tx.send(StreamMessage::Token(delta.to_owned()))
                .map_err(|_| gemma4_rs::Error::InvalidInput("stream receiver closed".to_owned()))
        });
        match result {
            Ok(generation) => {
                counter.fetch_add(generation.completion_tokens as u64, Ordering::Relaxed);
                let _ = tx.send(StreamMessage::Done(generation));
            }
            Err(error) => {
                let _ = tx.send(StreamMessage::Error(error.to_string()));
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
    messages: Vec<ChatMessage>,
    options: GenerationOptions,
    stops: Vec<String>,
    model: String,
    counter: Arc<AtomicU64>,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel();
    let message_id = format!("msg_gemma4_{}", unix_timestamp());
    let start = json!({"type":"message_start","message":{"id":message_id,"type":"message","role":"assistant","model":model,"content":[],"stop_reason":Value::Null,"stop_sequence":Value::Null,"usage":{"input_tokens":0,"output_tokens":0}}});
    tokio::task::spawn_blocking(move || {
        let result = engine.model.generate(&messages, options, &stops, |delta| {
            tx.send(StreamMessage::Token(delta.to_owned()))
                .map_err(|_| gemma4_rs::Error::InvalidInput("stream receiver closed".to_owned()))
        });
        match result {
            Ok(generation) => {
                counter.fetch_add(generation.completion_tokens as u64, Ordering::Relaxed);
                let _ = tx.send(StreamMessage::Done(generation));
            }
            Err(error) => {
                let _ = tx.send(StreamMessage::Error(error.to_string()));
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

fn parse_messages(values: &[Value]) -> Result<Vec<ChatMessage>, ApiError> {
    if values.is_empty() || values.len() > 256 {
        return Err(ApiError::bad_request(
            "messages must contain between 1 and 256 entries",
        ));
    }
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
                Value::String(text) => text.clone(),
                Value::Array(parts) => parts
                    .iter()
                    .filter_map(|part| {
                        part.get("text")
                            .and_then(Value::as_str)
                            .or_else(|| part.as_str())
                    })
                    .collect::<Vec<_>>()
                    .join(""),
                other => other.to_string(),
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
