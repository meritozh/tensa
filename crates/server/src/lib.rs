//! Unified HTTP/SSE/UDS platform server for `tensa` (`clade:RFC-109`).
//!
//! Exposes the three-tier API architecture in one server:
//! 1. Ecosystem-compatible endpoints (`/v1/models`, OpenAI `/v1/chat/completions`,
//!    `/v1/completions`, `/v1/responses`, Anthropic `/v1/messages`, plus future TTS/ASR routes).
//! 2. Unified multimodal async jobs, media artifacts, and private hybrid-state endpoints
//!    (`/v1/jobs/*`, `/v1/artifacts/*`, `/v1/history`, `/v1/state/*`, `/v1/conversations*`).
//! 3. Live runtime & GPU memory control plane (`/v1/runtime/status`, `/v1/runtime/events`,
//!    `/v1/runtime/models`, `/v1/runtime/models/{load,unload}`).
#![forbid(unsafe_code)]

#[cfg(feature = "asr")]
pub mod asr;
#[cfg(feature = "decide")]
pub mod decide;
#[cfg(feature = "gemma4")]
pub mod gemma4;
#[cfg(feature = "image")]
pub mod image;
#[cfg(feature = "indextts")]
pub mod indextts;
#[cfg(feature = "music")]
pub mod music;
pub mod plugin;
#[cfg(feature = "qwen4")]
pub mod qwen4;
#[cfg(feature = "realtime")]
pub mod realtime;
pub mod registry;
pub mod routes;
#[cfg(feature = "svg")]
pub mod svg;
#[cfg(feature = "tts")]
pub mod tts;
#[cfg(feature = "video")]
pub mod video;

use std::{net::SocketAddr, path::PathBuf, time::Duration};

use axum::{
    Router,
    extract::DefaultBodyLimit,
    routing::{get, post},
};
pub use plugin::{
    AppliedPlugins, CapabilityPlugin, PluginContext, PluginRegistration, PluginRegistry,
    RouterExtensions,
};
pub use registry::{EndpointRecord, EndpointRegistryGuard};
use tensa_runtime::{ArtifactStore, JobManager, ModelManager};
use tokio::{
    net::{TcpListener, UnixListener},
    sync::watch,
};
use tower_http::trace::TraceLayer;

/// Default HTTP body limit (128 MiB to accommodate audio/image uploads while bounding DoS).
const DEFAULT_MAX_BODY_BYTES: usize = 128 * 1024 * 1024;

/// Maximum time to wait for in-flight HTTP connections to drain after a shutdown signal.
const GRACEFUL_DRAIN_TIMEOUT: Duration = Duration::from_secs(3);

/// Broadcast shutdown signal shared between `serve*` and long-lived SSE endpoints.
///
/// Triggering this signal notifies every active SSE stream (`/v1/runtime/events`,
/// `/v1/jobs/{id}/events`, etc.) to terminate cleanly so Axum's graceful drain completes
/// immediately instead of hanging while browser tabs keep EventSource connections open.
#[derive(Debug, Clone)]
pub struct ShutdownSignal {
    tx: watch::Sender<bool>,
}

impl Default for ShutdownSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl ShutdownSignal {
    /// Creates a new untriggered shutdown signal.
    #[must_use]
    pub fn new() -> Self {
        let (tx, _rx) = watch::channel(false);
        Self { tx }
    }

    /// Signals all subscribers that the server is shutting down.
    pub fn trigger(&self) {
        let _ = self.tx.send(true);
    }

    /// Returns `true` once shutdown has been triggered.
    #[must_use]
    pub fn is_triggered(&self) -> bool {
        *self.tx.borrow()
    }

    /// Subscribes a receiver that observes shutdown transitions.
    #[must_use]
    pub fn subscribe(&self) -> watch::Receiver<bool> {
        self.tx.subscribe()
    }

    /// Resolves once shutdown has been triggered (or immediately if already triggered).
    pub async fn wait(&self) {
        let mut rx = self.subscribe();
        wait_shutdown_rx(&mut rx).await;
    }
}

/// Awaits until `rx` observes `true` (or its sender is dropped).
pub(crate) async fn wait_shutdown_rx(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

/// Shared state injected into all `tensa-server` control-plane, job, and artifact handlers.
#[derive(Debug, Clone)]
pub struct TensaServerState {
    /// On-demand model lifecycle manager.
    pub models: ModelManager,
    /// Unified async job state machine and SSE progress channels.
    pub jobs: JobManager,
    /// Unified SQLite + disk artifact & history store.
    pub artifacts: ArtifactStore,
    /// Package version reported in `/health`.
    pub version: &'static str,
    /// Broadcast shutdown signal used to cleanly close SSE streams during server drain.
    pub shutdown: ShutdownSignal,
    /// Optional Qwen4 chat/state/conversation capability state backed by `models`.
    #[cfg(feature = "qwen4")]
    pub chat: Option<qwen4::AppState>,
    /// Optional Gemma 4 chat capability state.
    #[cfg(feature = "gemma4")]
    pub gemma_chat: Option<gemma4::AppState>,
}

impl TensaServerState {
    /// Creates a new platform server state bundle (without chat routes attached).
    #[must_use]
    pub fn new(
        models: ModelManager,
        jobs: JobManager,
        artifacts: ArtifactStore,
        version: &'static str,
    ) -> Self {
        Self {
            models,
            jobs,
            artifacts,
            version,
            shutdown: ShutdownSignal::new(),
            #[cfg(feature = "qwen4")]
            chat: None,
            #[cfg(feature = "gemma4")]
            gemma_chat: None,
        }
    }

    /// Attaches Qwen4 chat / responses / Anthropic / state / conversation capability state.
    #[cfg(feature = "qwen4")]
    #[must_use]
    pub fn with_chat(mut self, chat: qwen4::AppState) -> Self {
        self.chat = Some(chat);
        self
    }

    /// Attaches Gemma 4 chat capability state.
    #[cfg(feature = "gemma4")]
    #[must_use]
    pub fn with_gemma_chat(mut self, chat: gemma4::AppState) -> Self {
        self.gemma_chat = Some(chat);
        self
    }

    /// Returns a cloned handle to the server's broadcast shutdown signal.
    #[must_use]
    pub fn shutdown_signal(&self) -> ShutdownSignal {
        self.shutdown.clone()
    }
}

/// Builds the platform router exposing `/health`, `/v1/models`, `/v1/runtime/*`, `/v1/jobs/*`,
/// `/v1/artifacts/*`, and `/v1/history` (plus Qwen4 chat/state routes when `state.chat` is set).
pub fn build_platform_router(state: TensaServerState) -> Router {
    build_unified_router(state, None)
}

/// Builds the unified `tensa` Axum router combining all platform control-plane APIs, attached
/// model capability routes (such as Qwen4 OpenAI/Anthropic/State APIs), and the optional Studio
/// SPA fallback router.
pub fn build_unified_router(state: TensaServerState, studio_fallback: Option<Router>) -> Router {
    build_unified_router_with_extensions(state, RouterExtensions::default(), studio_fallback)
}

/// Builds the unified `tensa` Axum router with additional [`RouterExtensions`] contributed by
/// [`CapabilityPlugin`]s (Open-Closed extension point for new model families).
pub fn build_unified_router_with_extensions(
    state: TensaServerState,
    extensions: RouterExtensions,
    studio_fallback: Option<Router>,
) -> Router {
    let mut v1 = Router::new()
        .route("/models", get(routes::list_models))
        .route("/models/{id}", get(routes::get_model))
        .route("/runtime/status", get(routes::runtime_status))
        .route("/runtime/events", get(routes::runtime_events))
        .route("/runtime/models", get(routes::runtime_models))
        .route("/runtime/models/load", post(routes::runtime_load_model))
        .route("/runtime/models/unload", post(routes::runtime_unload_model))
        .route("/jobs", get(routes::list_jobs))
        .route("/jobs/{id}", get(routes::get_job))
        .route("/jobs/{id}/events", get(routes::job_events))
        .route("/jobs/{id}/cancel", post(routes::cancel_job))
        .route(
            "/artifacts/{id}",
            get(routes::get_artifact).delete(routes::delete_artifact),
        )
        .route("/artifacts/{id}/meta", get(routes::get_artifact_meta))
        .route("/history", get(routes::list_history))
        .with_state(state.clone());

    #[cfg_attr(not(any(feature = "qwen4", feature = "gemma4")), allow(unused_mut))]
    let mut max_body_bytes = extensions
        .max_body_bytes
        .map_or(DEFAULT_MAX_BODY_BYTES, |limit| {
            DEFAULT_MAX_BODY_BYTES.max(limit)
        });

    #[cfg(feature = "qwen4")]
    let chat_for_metrics = state.chat.clone();

    #[cfg(feature = "gemma4")]
    let gemma_for_metrics = state.gemma_chat.clone();

    #[cfg(feature = "qwen4")]
    if let Some(ref chat_state) = state.chat {
        max_body_bytes = max_body_bytes.max(chat_state.config.load().max_body_bytes);
        #[cfg(feature = "gemma4")]
        if let Some(gemma) = state.gemma_chat.clone() {
            max_body_bytes = max_body_bytes.max(gemma.config.max_body_bytes);
            v1 = v1.merge(qwen4::chat_routes(chat_state.clone(), |routes| {
                routes.route_layer(axum::middleware::from_fn_with_state(
                    gemma,
                    gemma4::dispatch,
                ))
            }));
        } else {
            v1 = v1.merge(qwen4::build_chat_v1_router(chat_state.clone()));
        }
        #[cfg(not(feature = "gemma4"))]
        {
            v1 = v1.merge(qwen4::build_chat_v1_router(chat_state.clone()));
        }
    }

    #[cfg(feature = "gemma4")]
    let gemma_only = state.gemma_chat.as_ref();
    #[cfg(all(feature = "qwen4", feature = "gemma4"))]
    let gemma_only = gemma_only.filter(|_| state.chat.is_none());
    #[cfg(feature = "gemma4")]
    if let Some(chat_state) = gemma_only {
        max_body_bytes = max_body_bytes.max(chat_state.config.max_body_bytes);
        v1 = v1.merge(gemma4::build_chat_v1_router(chat_state.clone()));
    }

    #[cfg(feature = "asr")]
    {
        v1 = v1.merge(asr::build_asr_v1_router(state.clone()));
    }

    #[cfg(feature = "tts")]
    {
        v1 = v1.merge(tts::build_tts_v1_router(state.clone()));
    }

    #[cfg(feature = "music")]
    {
        v1 = v1.merge(music::build_music_v1_router(state.clone()));
    }

    #[cfg(feature = "video")]
    {
        v1 = v1.merge(video::build_video_v1_router(state.clone()));
    }

    #[cfg(feature = "image")]
    {
        v1 = v1.merge(image::build_image_v1_router(state.clone()));
    }

    #[cfg(feature = "svg")]
    {
        v1 = v1.merge(svg::build_svg_v1_router(state.clone()));
    }

    for extra_v1 in extensions.v1_routers {
        v1 = v1.merge(extra_v1);
    }

    let mut router = Router::new()
        .route("/health", get(routes::health))
        .with_state(state)
        .nest("/v1", v1);

    #[cfg(all(feature = "qwen4", feature = "gemma4"))]
    match (chat_for_metrics, gemma_for_metrics) {
        (Some(chat_state), Some(gemma_state)) => {
            let combined = (chat_state, gemma_state);
            router = router.merge(
                Router::new()
                    .route(
                        "/metrics",
                        get(
                            |axum::extract::State((qwen, gemma)): axum::extract::State<(
                                qwen4::AppState,
                                gemma4::AppState,
                            )>| async move {
                                let mut body = qwen.metrics.render_prometheus();
                                body.push_str(&gemma.metrics.render_prometheus());
                                (
                                    [(
                                        axum::http::header::CONTENT_TYPE,
                                        "text/plain; version=0.0.4; charset=utf-8",
                                    )],
                                    body,
                                )
                            },
                        ),
                    )
                    .with_state(combined),
            );
        }
        (Some(chat_state), None) => {
            router = router.merge(
                Router::new()
                    .route("/metrics", get(qwen4::routes::metrics))
                    .with_state(chat_state),
            );
        }
        (None, Some(gemma_state)) => {
            router = router.merge(
                Router::new()
                    .route("/metrics", get(gemma4::metrics))
                    .with_state(gemma_state),
            );
        }
        (None, None) => {}
    }

    #[cfg(all(feature = "qwen4", not(feature = "gemma4")))]
    if let Some(chat_state) = chat_for_metrics {
        router = router.merge(
            Router::new()
                .route("/metrics", get(qwen4::routes::metrics))
                .with_state(chat_state),
        );
    }

    #[cfg(all(feature = "gemma4", not(feature = "qwen4")))]
    if let Some(gemma_state) = gemma_for_metrics {
        router = router.merge(
            Router::new()
                .route("/metrics", get(gemma4::metrics))
                .with_state(gemma_state),
        );
    }

    for extra_root in extensions.root_routers {
        router = router.merge(extra_root);
    }

    if let Some(studio) = studio_fallback {
        router = router.merge(studio);
    }

    router
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(TraceLayer::new_for_http())
}

/// Waits for an OS termination signal (`SIGINT` / Ctrl+C, or `SIGTERM` on Unix).
async fn wait_os_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Serves `router` over TCP (and optionally a Unix Domain Socket for zero-port local CLI access),
/// atomically registering the bound endpoint in `local-ai/endpoints` until graceful shutdown.
///
/// # Errors
///
/// Returns an I/O error if binding TCP or Unix listeners fails.
pub async fn serve(
    router: Router,
    addr: SocketAddr,
    uds_path: Option<PathBuf>,
    capabilities: Vec<String>,
    model_summary: String,
) -> std::io::Result<()> {
    serve_with_shutdown(
        router,
        addr,
        uds_path,
        capabilities,
        model_summary,
        ShutdownSignal::new(),
    )
    .await
}

/// Serves `router` over TCP (and optionally a UDS listener) using a shared [`ShutdownSignal`].
///
/// On the first `SIGINT`/`SIGTERM`, `shutdown.trigger()` immediately closes all active SSE streams
/// so graceful connection draining finishes promptly. If active connections do not drain within
/// [`GRACEFUL_DRAIN_TIMEOUT`] or a second signal arrives, draining is aborted so the process
/// never hangs on Ctrl+C.
///
/// # Errors
///
/// Returns an I/O error if binding TCP or Unix listeners fails.
pub async fn serve_with_shutdown(
    router: Router,
    addr: SocketAddr,
    uds_path: Option<PathBuf>,
    capabilities: Vec<String>,
    model_summary: String,
    shutdown: ShutdownSignal,
) -> std::io::Result<()> {
    let tcp_listener = TcpListener::bind(addr).await?;
    serve_listener_with_shutdown(
        tcp_listener,
        router,
        uds_path,
        capabilities,
        model_summary,
        shutdown,
    )
    .await
}

/// Serves `router` on a pre-bound [`TcpListener`] with graceful shutdown support.
///
/// # Errors
///
/// Returns an I/O error if querying the bound address, binding the UDS socket, or serving fails.
pub async fn serve_listener_with_shutdown(
    tcp_listener: TcpListener,
    router: Router,
    uds_path: Option<PathBuf>,
    capabilities: Vec<String>,
    model_summary: String,
    shutdown: ShutdownSignal,
) -> std::io::Result<()> {
    let local_addr = tcp_listener.local_addr()?;
    tracing::info!(addr = %local_addr, "tensa HTTP server listening");

    let _registry = EndpointRegistryGuard::register(
        "tensa",
        local_addr,
        &model_summary,
        "native",
        capabilities,
    )
    .await;

    let uds_task = if let Some(path) = uds_path {
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let _ = tokio::fs::remove_file(&path).await;
        let uds_listener = UnixListener::bind(&path)?;
        tracing::info!(socket = %path.display(), "tensa UDS listener ready");
        let uds_router = router.clone();
        let uds_shutdown = shutdown.clone();
        let path_cleanup = path.clone();
        Some((
            tokio::spawn(async move {
                let _ = axum::serve(uds_listener, uds_router)
                    .with_graceful_shutdown(async move {
                        uds_shutdown.wait().await;
                    })
                    .await;
            }),
            path_cleanup,
        ))
    } else {
        None
    };

    let signal_shutdown = shutdown.clone();
    let signal_task = tokio::spawn(async move {
        wait_os_signal().await;
        tracing::info!(
            "received shutdown signal, draining tensa server (press Ctrl+C again to force exit)"
        );
        signal_shutdown.trigger();
    });

    let tcp_shutdown = shutdown.clone();
    let mut tcp_handle = tokio::spawn(async move {
        axum::serve(tcp_listener, router)
            .with_graceful_shutdown(async move {
                tcp_shutdown.wait().await;
            })
            .await
    });

    let mut forced_exit = false;
    let res = tokio::select! {
        joined = &mut tcp_handle => match joined {
            Ok(res) => res,
            Err(err) => Err(std::io::Error::other(format!("server task panicked: {err}"))),
        },
        () = shutdown.wait() => {
            // Shutdown was triggered (via OS signal or programmatically): wait briefly for
            // graceful drain, but abort immediately on a second Ctrl+C or timeout.
            tokio::select! {
                joined = &mut tcp_handle => match joined {
                    Ok(res) => res,
                    Err(err) => Err(std::io::Error::other(format!("server task panicked: {err}"))),
                },
                () = wait_os_signal() => {
                    tracing::warn!("received second shutdown signal, forcing immediate server stop");
                    tcp_handle.abort();
                    forced_exit = true;
                    Ok(())
                }
                () = tokio::time::sleep(GRACEFUL_DRAIN_TIMEOUT) => {
                    tracing::warn!(
                        timeout_s = GRACEFUL_DRAIN_TIMEOUT.as_secs(),
                        "graceful drain timed out with active connections, forcing server stop"
                    );
                    tcp_handle.abort();
                    Ok(())
                }
            }
        }
    };

    signal_task.abort();

    if let Some((handle, path)) = uds_task {
        let mut handle = handle;
        if tokio::time::timeout(Duration::from_secs(1), &mut handle)
            .await
            .is_err()
        {
            handle.abort();
        }
        let _ = tokio::fs::remove_file(&path).await;
    }

    drop(_registry);
    if forced_exit {
        std::process::exit(130);
    }

    res
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_runtime::{ArtifactStore, JobManager, MemoryDriver, ModelManager, RuntimeConfig};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    #[derive(Debug)]
    struct DummyDriver;

    impl MemoryDriver for DummyDriver {
        fn device_name(&self) -> String {
            "test-gpu".to_owned()
        }

        fn device_kind(&self) -> tensa_core::DeviceKind {
            tensa_core::DeviceKind::Metal
        }

        fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
            None
        }

        fn recommended_max_working_set_bytes(&self) -> u64 {
            16 * 1024 * 1024 * 1024
        }

        fn current_allocated_bytes(&self) -> u64 {
            0
        }

        fn reclaim(&self, drop_handle: Box<dyn FnOnce() + Send + 'static>) {
            drop_handle();
        }
    }

    #[tokio::test]
    async fn test_should_drain_gracefully_with_open_runtime_events_sse_connection() {
        let dir = tempfile::tempdir().expect("tempdir");
        let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
        let jobs = JobManager::new();
        let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
        let state = TensaServerState::new(models, jobs, artifacts, "0.0.0-test");
        let shutdown = state.shutdown_signal();
        let router = build_platform_router(state);

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");

        let server_shutdown = shutdown.clone();
        let server_task = tokio::spawn(async move {
            serve_listener_with_shutdown(
                listener,
                router,
                None,
                Vec::new(),
                "test".to_owned(),
                server_shutdown,
            )
            .await
        });

        let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
        stream
            .write_all(
                b"GET /v1/runtime/events HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\n\r\n",
            )
            .await
            .expect("write request");

        let mut buf = vec![0_u8; 4096];
        let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf))
            .await
            .expect("snapshot read timed out")
            .expect("read");
        let head = String::from_utf8_lossy(&buf[..n]);
        assert!(
            head.contains("200 OK"),
            "expected 200 OK SSE header, got: {head}"
        );

        // Trigger shutdown while the SSE client connection is still open.
        shutdown.trigger();

        let res = tokio::time::timeout(Duration::from_secs(2), server_task)
            .await
            .expect("server hung while draining open SSE connection")
            .expect("server task panicked");
        assert!(res.is_ok(), "server returned error: {res:?}");
    }
    #[cfg(feature = "gemma4")]
    mod gemma_routes {
        use axum::{
            body::{Body, to_bytes},
            http::{Request, StatusCode},
        };
        use serde_json::{Value, json};
        use tower::ServiceExt;

        use super::*;

        fn config() -> gemma4::Config {
            gemma4::Config {
                model_id: "gemma-test".into(),
                model_dir: Default::default(),
                max_body_bytes: 1 << 20,
                no_vision: true,
            }
        }

        fn post(path: &str, body: &Value) -> anyhow::Result<Request<Body>> {
            Ok(Request::post(format!("/v1/{path}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))?)
        }

        #[cfg(feature = "qwen4")]
        #[tokio::test]
        async fn test_should_dispatch_all_shared_routes_by_model() -> anyhow::Result<()> {
            use arc_swap::ArcSwap;
            use qwen4_rs_core::ServerConfig;
            use qwen4_rs_tokenizer::Qwen4Tokenizer;
            use tokenizers::{Tokenizer, models::wordlevel::WordLevel};
            use tokio::sync::Semaphore;
            let dir = tempfile::tempdir()?;
            let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
            let qwen = qwen4::AppState {
                config: Arc::new(ArcSwap::from_pointee(ServerConfig::default())),
                backend: qwen4::ChatBackend::OnDemand {
                    manager: models.clone(),
                    model_id: "qwen".into(),
                },
                tokenizer: Qwen4Tokenizer::from_parts(
                    Tokenizer::new(WordLevel::default()),
                    "{{ messages }}",
                )?,
                guidance: None,
                metrics: Arc::new(qwen4::metrics::ServerMetrics::new()),
                concurrency: Arc::new(Semaphore::new(1)),
                rate_limiter: Arc::new(ArcSwap::from_pointee(None)),
                store: None,
            };
            let gemma = gemma4::AppState {
                manager: models.clone(),
                model_id: config().model_id,
                config: Arc::new(config()),
                metrics: Arc::default(),
            };
            let state = TensaServerState::new(
                models,
                JobManager::new(),
                ArtifactStore::open(dir.path())?,
                "test",
            )
            .with_chat(qwen)
            .with_gemma_chat(gemma);
            let app = build_unified_router(state, None);
            for route in [
                "chat/completions",
                "completions",
                "messages",
                "messages/count_tokens",
                "responses",
            ] {
                for model in ["gemma-test", "qwen4-instant"] {
                    let response = app
                        .clone()
                        .oneshot(post(route, &json!({"model":model}))?)
                        .await?;
                    assert!(response.status().is_client_error());
                    let body =
                        String::from_utf8(to_bytes(response.into_body(), 1 << 20).await?.to_vec())?;
                    assert_eq!(
                        body.contains("gemma4_error"),
                        model == "gemma-test",
                        "{route} {model} {body}"
                    );
                }
            }
            Ok(())
        }

        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        #[tokio::test]
        #[ignore = "requires Metal and GEMMA4_MODEL_DIR"]
        async fn test_should_count_generate_and_cancel_on_metal() -> anyhow::Result<()> {
            let dir = tempfile::tempdir()?;
            let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
            let mut cfg = config();
            cfg.model_dir = std::env::var("GEMMA4_MODEL_DIR")?.into();
            let gemma = gemma4::AppState::register(
                models.clone(),
                cfg,
                Arc::new(tensa::DefaultBackend::new()?),
            );
            let metrics = gemma.metrics.clone();
            let state = TensaServerState::new(
                models,
                JobManager::new(),
                ArtifactStore::open(dir.path())?,
                "test",
            )
            .with_gemma_chat(gemma);
            let app = build_unified_router(state, None);
            let mut body = json!({"model":"gemma-test","messages":[{"role":"user","content":"Count from 1 to 1000."}],"system":[{"type":"text","text":"Be precise."}],"max_tokens":4});
            let mut count = Value::Null;
            for path in [
                "messages/count_tokens",
                "messages",
                "chat/completions",
                "completions",
                "responses",
            ] {
                body["prompt"] = json!("One two");
                body["input"] = json!("Count to 10");
                let response = app.clone().oneshot(post(path, &body)?).await?;
                let status = response.status();
                let result: Value =
                    serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await?)?;
                assert_eq!(status, StatusCode::OK, "{path} {result}");
                match path {
                    "messages/count_tokens" => {
                        count = result["input_tokens"].clone();
                        assert!(count.as_u64().is_some_and(|n| n > 0));
                    }
                    "messages" => assert_eq!(result["usage"]["input_tokens"], count),
                    "responses" => assert_eq!(result["object"], "response"),
                    _ => assert!(result["choices"].is_array()),
                }
            }
            assert!(
                metrics
                    .render_prometheus()
                    .contains("gemma4_requests_total 4\n")
            );
            let tool = json!({"model":"gemma-test","messages":[{"role":"user","content":"Use lookup to find the weather in Paris."}],"tools":[{"type":"function","function":{"name":"lookup","description":"Check weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"required","max_tokens":64});
            let response = app
                .clone()
                .oneshot(post("chat/completions", &tool)?)
                .await?;
            let result: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await?)?;
            assert_eq!(
                result["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup",
                "{result}"
            );
            let mut streamed_tool = tool.clone();
            streamed_tool["stream"] = true.into();
            streamed_tool["tools"] = json!([{"name":"lookup","description":"Check weather","input_schema":tool["tools"][0]["function"]["parameters"]}]);
            streamed_tool["tool_choice"] = json!({"type":"any"});
            let response = app
                .clone()
                .oneshot(post("messages", &streamed_tool)?)
                .await?;
            let events =
                String::from_utf8(to_bytes(response.into_body(), 1 << 20).await?.to_vec())?;
            assert!(
                events.contains("input_json_delta") && events.contains("message_stop"),
                "{events}"
            );
            body["stream"] = true.into();
            body["max_tokens"] = 1000.into();
            let response = app.clone().oneshot(post("messages", &body)?).await?;
            assert_eq!(response.status(), StatusCode::OK);
            drop(response);
            tokio::time::timeout(Duration::from_secs(15), async {
                while !metrics
                    .render_prometheus()
                    .contains("gemma4_requests_cancelled_total 1\n")
                {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await?;
            body["stream"] = false.into();
            let task = tokio::spawn(app.oneshot(post("chat/completions", &body)?));
            tokio::time::timeout(Duration::from_secs(15), async {
                while !metrics
                    .render_prometheus()
                    .contains("gemma4_in_flight_requests 1\n")
                {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await?;
            task.abort();
            assert!(task.await.is_err());
            tokio::time::timeout(Duration::from_secs(15), async {
                while !metrics
                    .render_prometheus()
                    .contains("gemma4_requests_cancelled_total 2\n")
                {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await?;
            Ok(())
        }
    }
}
