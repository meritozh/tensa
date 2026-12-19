//! Gemma 4 chat routes and lifecycle integration.
//!
//! The capability is deliberately isolated from the Qwen4 route tree.  A Gemma4 model is
//! registered with the same [`tensa_runtime::ModelManager`] used by other model families, so
//! `/v1/runtime/status`, idle TTL unloading, memory accounting, and model discovery remain
//! consistent.  The runner delegates the actual MLX checkpoint execution to the locally selected
//! `python` executable.  This keeps the HTTP and runtime contracts native to tensa while allowing
//! the Gemma4 MLX implementation to evolve independently of the Qwen4 engine.
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    extract::State,
    response::{IntoResponse, Response},
    routing::post,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLease, ModelLoader,
    ModelManager, RuntimeError,
};
use tokio::{io::AsyncWriteExt, process::Command};

const RUNNER: &str = r#"
import json, sys
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

req = json.load(sys.stdin)
model, tokenizer = load(req["model"])
messages = req["messages"]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
sampler = make_sampler(
    temp=float(req.get("temperature", 0.0)),
    top_p=float(req.get("top_p", 1.0)),
    top_k=int(req.get("top_k", 0)),
)
for response in stream_generate(
    model,
    tokenizer,
    prompt,
    max_tokens=int(req.get("max_tokens", 256)),
    sampler=sampler,
):
    print(json.dumps({
        "text": response.text,
        "prompt_tokens": response.prompt_tokens,
        "generation_tokens": response.generation_tokens,
        "generation_tps": response.generation_tps,
        "finish_reason": response.finish_reason,
    }, ensure_ascii=False), flush=True)
"#;

/// HTTP and generation limits for one Gemma4 server instance.
#[derive(Debug, Clone)]
pub struct Config {
    /// Public model identifier.
    pub model_id: String,
    /// Local MLX checkpoint directory.
    pub model_dir: PathBuf,
    /// Python executable containing `mlx` and `mlx-lm`.
    pub python: PathBuf,
    /// Maximum accepted request body size.
    pub max_body_bytes: usize,
}

/// Shared Gemma4 capability state.
#[derive(Debug, Clone)]
pub struct AppState {
    /// Runtime lifecycle manager.
    pub manager: ModelManager,
    /// Registered model identifier.
    pub model_id: String,
    /// Static runner configuration.
    pub config: Arc<Config>,
    requests: Arc<AtomicU64>,
    generated_tokens: Arc<AtomicU64>,
}

impl AppState {
    /// Registers a Gemma4 model and returns the route state.
    pub fn register(manager: ModelManager, config: Config) -> Self {
        let model_id = config.model_id.clone();
        let loader = Arc::new(Gemma4EngineLoader {
            model_dir: config.model_dir.clone(),
            python: config.python.clone(),
        });
        manager.register_model(
            ModelDescriptor {
                id: model_id.clone(),
                family: "gemma4".to_owned(),
                capabilities: vec![ModelCapability::Chat],
                estimated_bytes: 8 * 1024 * 1024 * 1024,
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
            .ok_or_else(|| ApiError::internal("loaded model is not a Gemma4 runner"))?;
        Ok((Arc::new(engine.clone()), lease))
    }
}

#[derive(Debug, Clone)]
struct Gemma4Engine {
    model_dir: PathBuf,
    python: PathBuf,
}

impl LoadedModel for Gemma4Engine {
    fn memory_bytes(&self) -> u64 {
        8 * 1024 * 1024 * 1024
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
    python: PathBuf,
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
        Ok(Box::new(Gemma4Engine {
            model_dir: self.model_dir.clone(),
            python: self.python.clone(),
        }))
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
    stream: bool,
}

const fn default_max_tokens() -> usize {
    256
}

#[derive(Debug, Serialize)]
struct Usage {
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
}

#[derive(Debug)]
struct Generation {
    text: String,
    prompt_tokens: u64,
    completion_tokens: u64,
    generation_tps: f64,
}

impl Gemma4Engine {
    async fn generate(&self, req: &Value) -> Result<Generation, ApiError> {
        let mut child = Command::new(&self.python)
            .arg("-c")
            .arg(RUNNER)
            .current_dir(&self.model_dir)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| ApiError::internal(format!("failed to start Gemma4 runner: {e}")))?;
        let payload = serde_json::to_vec(req)
            .map_err(|e| ApiError::bad_request(format!("invalid generation request: {e}")))?;
        let Some(mut stdin) = child.stdin.take() else {
            return Err(ApiError::internal("Gemma4 runner stdin was unavailable"));
        };
        stdin.write_all(&payload).await.map_err(|e| {
            ApiError::internal(format!("failed to send request to Gemma4 runner: {e}"))
        })?;
        drop(stdin);
        let output = child
            .wait_with_output()
            .await
            .map_err(|e| ApiError::internal(format!("Gemma4 runner failed: {e}")))?;
        if !output.status.success() {
            let detail = String::from_utf8_lossy(&output.stderr);
            return Err(ApiError::internal(format!(
                "Gemma4 runner exited with {}: {}",
                output.status,
                detail.trim()
            )));
        }
        let mut text = String::new();
        let mut prompt_tokens = 0_u64;
        let mut completion_tokens = 0_u64;
        let mut generation_tps = 0.0_f64;
        for line in String::from_utf8_lossy(&output.stdout).lines() {
            let event: Value = serde_json::from_str(line).map_err(|e| {
                ApiError::internal(format!("Gemma4 runner emitted invalid JSON: {e}"))
            })?;
            text.push_str(
                event
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            );
            prompt_tokens = event
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(prompt_tokens);
            completion_tokens = event
                .get("generation_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(completion_tokens);
            generation_tps = event
                .get("generation_tps")
                .and_then(Value::as_f64)
                .unwrap_or(generation_tps);
        }
        if text.is_empty() {
            return Err(ApiError::internal(
                "Gemma4 runner returned no generated text",
            ));
        }
        Ok(Generation {
            text,
            prompt_tokens,
            completion_tokens,
            generation_tps,
        })
    }
}

/// Builds the Gemma4 OpenAI and Anthropic-compatible routes.
pub fn build_chat_v1_router(state: AppState) -> Router {
    Router::new()
        .route("/chat/completions", post(chat_completions))
        .route("/messages", post(anthropic_messages))
        .with_state(state)
}

/// Prometheus-compatible Gemma4 counters.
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
    validate_messages(&request.messages)?;
    let (engine, _lease) = state.acquire().await?;
    let max_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or(256)
        .clamp(1, 4096);
    let payload = json!({
        "model": state.config.model_dir,
        "messages": request.messages,
        "max_tokens": max_tokens,
        "temperature": request.temperature.unwrap_or(0.0),
        "top_p": request.top_p.unwrap_or(1.0),
        "top_k": request.top_k.unwrap_or(0),
    });
    let generation = engine.generate(&payload).await?;
    state.requests.fetch_add(1, Ordering::Relaxed);
    state
        .generated_tokens
        .fetch_add(generation.completion_tokens, Ordering::Relaxed);
    let model = request.model.unwrap_or_else(|| state.model_id.clone());
    let id = format!("chatcmpl-gemma4-{}", unix_timestamp());
    let usage = Usage {
        prompt_tokens: generation.prompt_tokens,
        completion_tokens: generation.completion_tokens,
        total_tokens: generation
            .prompt_tokens
            .saturating_add(generation.completion_tokens),
    };
    if request.stream {
        let chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": generation.text}, "finish_reason": "stop"}],
            "usage": usage,
        });
        let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
        return Ok((
            [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
            body,
        )
            .into_response());
    }
    Ok(Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": unix_timestamp(),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": generation.text}, "finish_reason": "stop"}],
        "usage": usage,
        "x_tensa_generation_tps": generation.generation_tps,
    }))
    .into_response())
}

async fn anthropic_messages(
    State(state): State<AppState>,
    Json(request): Json<AnthropicRequest>,
) -> Result<Response, ApiError> {
    validate_messages(&request.messages)?;
    let mut messages = Vec::with_capacity(request.messages.len().saturating_add(1));
    if let Some(system) = request.system {
        messages.push(json!({"role": "system", "content": system}));
    }
    messages.extend(request.messages);
    let (engine, _lease) = state.acquire().await?;
    let payload = json!({
        "model": state.config.model_dir,
        "messages": messages,
        "max_tokens": request.max_tokens.clamp(1, 4096),
        "temperature": request.temperature.unwrap_or(0.0),
        "top_p": request.top_p.unwrap_or(1.0),
    });
    let generation = engine.generate(&payload).await?;
    state.requests.fetch_add(1, Ordering::Relaxed);
    state
        .generated_tokens
        .fetch_add(generation.completion_tokens, Ordering::Relaxed);
    let model = request.model.unwrap_or_else(|| state.model_id.clone());
    if request.stream {
        let start = json!({"type":"message_start","message":{"id":format!("msg_gemma4_{}",unix_timestamp()),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":Value::Null,"stop_sequence":Value::Null,"usage":{"input_tokens":generation.prompt_tokens,"output_tokens":0}}});
        let delta = json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":generation.text}});
        let stop = json!({"type":"message_stop"});
        let body = format!(
            "event: message_start\ndata: {start}\n\nevent: content_block_delta\ndata: {delta}\n\nevent: message_stop\ndata: {stop}\n\n"
        );
        return Ok((
            [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
            body,
        )
            .into_response());
    }
    Ok(Json(json!({
        "id": format!("msg_gemma4_{}", unix_timestamp()),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": generation.text}],
        "stop_reason": "end_turn",
        "stop_sequence": Value::Null,
        "usage": {"input_tokens": generation.prompt_tokens, "output_tokens": generation.completion_tokens},
    }))
    .into_response())
}

fn validate_messages(messages: &[Value]) -> Result<(), ApiError> {
    if messages.is_empty() || messages.len() > 256 {
        return Err(ApiError::bad_request(
            "messages must contain between 1 and 256 entries",
        ));
    }
    for message in messages {
        if !message.is_object() {
            return Err(ApiError::bad_request("every message must be an object"));
        }
    }
    Ok(())
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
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
