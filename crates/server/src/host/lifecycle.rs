//! Runtime control, listener draining and watchdog ownership.

use std::time::Duration;

use axum::{
    Router,
    body::Body,
    extract::{Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use tensa_runtime::{ModelManager, WatchdogHandle};
use tokio::{
    net::TcpListener,
    sync::{broadcast, watch},
    time::timeout,
};

use super::{
    AcquireOptions, HostBuilder, HostError, ModelSnapshot, RuntimeEvent, RuntimeStatus,
    ShutdownSignal,
};
use crate::GRACEFUL_DRAIN_TIMEOUT;

/// A cloneable handle to one host's runtime. Snapshots remain readable after shutdown.
#[derive(Debug, Clone)]
pub struct HostControl {
    models: ModelManager,
    signal: ShutdownSignal,
    // Receiver lifetimes track listeners and operations independently of handle clones.
    active: watch::Sender<()>,
}

impl HostControl {
    /// Returns current device, memory and model usage.
    #[must_use]
    pub fn status(&self) -> RuntimeStatus {
        self.models.status()
    }

    /// Returns a point-in-time snapshot of all managed checkpoints.
    #[must_use]
    pub fn models(&self) -> Vec<ModelSnapshot> {
        self.models.list_models()
    }

    /// Subscribes to future runtime events.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<RuntimeEvent> {
        self.models.subscribe_events()
    }

    fn begin(&self) -> Result<watch::Receiver<()>, HostError> {
        let guard = self.active.subscribe();
        if self.signal.is_triggered() {
            return Err(HostError::ShuttingDown);
        }
        Ok(guard)
    }

    /// Loads a managed checkpoint and releases its lease.
    ///
    /// # Errors
    /// Returns shutdown, lookup, memory admission or loader errors.
    pub async fn preload(
        &self,
        id: &str,
        options: AcquireOptions,
    ) -> Result<ModelSnapshot, HostError> {
        let _guard = self.begin()?;
        Ok(self.models.preload(id, options).await?)
    }

    /// Unloads an idle checkpoint, returning false if already unloaded.
    ///
    /// # Errors
    /// Returns shutdown, unknown-model or busy errors.
    pub async fn unload(&self, id: &str) -> Result<bool, HostError> {
        let _guard = self.begin()?;
        Ok(self.models.unload(id).await?)
    }

    /// Initiates listener and stream shutdown. Finish cleanup with [`TensaHost::shutdown`].
    pub fn request_shutdown(&self) {
        self.signal.trigger();
    }
}

// Upgraded WebSockets outlive their HTTP request and Axum's graceful drain.
#[cfg(feature = "realtime")]
#[derive(Debug, Clone)]
pub(crate) struct UpgradeGuard {
    pub(crate) signal: ShutdownSignal,
    _active: watch::Receiver<()>,
}

async fn guard_request(State(control): State<HostControl>, req: Request, next: Next) -> Response {
    let Ok(_guard) = control.begin() else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    #[cfg(feature = "realtime")]
    let req = {
        let mut req = req;
        if req.headers().contains_key(header::UPGRADE)
            || req.method() == axum::http::Method::CONNECT
        {
            req.extensions_mut().insert(UpgradeGuard {
                signal: control.signal.clone(),
                _active: _guard.clone(),
            });
        }
        req
    };
    let response = next.run(req).await;
    // Some protocols (including third-party SSE routes) don't consume
    // the platform shutdown signal themselves.
    if response
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|value| value.as_bytes().starts_with(b"text/event-stream"))
    {
        return response.map(|body| {
            Body::from_stream(body.into_data_stream().take_until(async move {
                control.signal.wait().await;
            }))
        });
    }
    response
}

/// Owns the shared runtime, router and idle watchdog. Drop requests cancellation
/// without blocking. Use [`Self::shutdown`] to wait for cleanup.
#[derive(Debug)]
pub struct TensaHost {
    router: Router,
    control: HostControl,
    capabilities: Vec<String>,
    watchdog: Option<WatchdogHandle>,
}

impl TensaHost {
    /// Starts configuring a local host.
    pub fn builder() -> HostBuilder {
        HostBuilder::default()
    }

    pub(super) fn new(
        router: Router,
        models: ModelManager,
        signal: ShutdownSignal,
        capabilities: Vec<String>,
    ) -> Self {
        let control = HostControl {
            models,
            signal,
            active: watch::channel(()).0,
        };
        let router = router.layer(middleware::from_fn_with_state(
            control.clone(),
            guard_request,
        ));
        let watchdog = Some(control.models.spawn_watchdog());
        Self {
            router,
            control,
            capabilities,
            watchdog,
        }
    }

    /// Returns a mountable router. Applications drain their own external listeners.
    pub fn router(&self) -> Router {
        self.router.clone()
    }

    /// Returns a handle sharing this host's model manager.
    #[must_use]
    pub fn control(&self) -> HostControl {
        self.control.clone()
    }

    /// Capability slugs in registration order, without duplicates.
    #[must_use]
    pub fn capabilities(&self) -> &[String] {
        &self.capabilities
    }

    /// Returns the shared cancellation signal used by listeners and streams.
    #[must_use]
    pub fn shutdown_signal(&self) -> ShutdownSignal {
        self.control.signal.clone()
    }

    /// Serves a bound TCP socket until shutdown. The returned future can be spawned directly.
    ///
    /// # Errors
    /// Returns listener errors to the caller.
    pub fn serve_tcp(
        &self,
        listener: TcpListener,
    ) -> impl Future<Output = Result<(), HostError>> + Send + 'static {
        self.serve(listener)
    }

    /// Serves a bound Unix socket until shutdown. Its path remains caller-owned.
    ///
    /// # Errors
    /// Returns listener errors to the caller.
    #[cfg(unix)]
    pub fn serve_uds(
        &self,
        listener: tokio::net::UnixListener,
    ) -> impl Future<Output = Result<(), HostError>> + Send + 'static {
        self.serve(listener)
    }

    fn serve<L: axum::serve::Listener>(
        &self,
        listener: L,
    ) -> impl Future<Output = Result<(), HostError>> + Send + 'static
    where
        L::Addr: std::fmt::Debug,
    {
        let control = self.control();
        let router = self.router();
        async move {
            let Ok(_guard) = control.begin() else {
                return Ok(());
            };
            axum::serve(listener, router)
                .with_graceful_shutdown(async move { control.signal.wait().await })
                .await?;
            Ok(())
        }
    }

    /// Signals shutdown, drains embedded listeners and operations (three seconds),
    /// stops the watchdog (two seconds) and unloads idle models (three seconds).
    /// External listener owners must drain their own connections and response bodies.
    ///
    /// # Errors
    /// Returns the first timeout or task failure after attempting every cleanup phase.
    pub async fn shutdown(mut self) -> Result<(), HostError> {
        self.control.request_shutdown();
        let drain = timeout(GRACEFUL_DRAIN_TIMEOUT, self.control.active.closed())
            .await
            .map_err(|_| HostError::ShutdownTimeout("active connections and requests"));
        let stop = if let Some(watchdog) = self.watchdog.take() {
            timeout(Duration::from_secs(2), watchdog.try_stop())
                .await
                .map_err(|_| HostError::ShutdownTimeout("watchdog"))
                .and_then(|result| result.map_err(HostError::from))
        } else {
            Ok(())
        };
        // Let reclamation finish even on timeout. Cancelling an unload mid-drop
        // would leave the slot marked Unloading.
        let models = self.control.models.clone();
        let unload = timeout(
            Duration::from_secs(3),
            tokio::spawn(async move {
                models.unload_all_idle().await;
            }),
        )
        .await
        .map_err(|_| HostError::ShutdownTimeout("idle models"))
        .and_then(|result| result.map_err(HostError::from));
        drain.and(stop).and(unload)
    }
}

impl Drop for TensaHost {
    fn drop(&mut self) {
        self.control.request_shutdown();
    }
}

#[cfg(all(test, feature = "realtime", target_os = "macos"))]
mod tests {
    use std::sync::Arc;

    use axum::{Extension, extract::WebSocketUpgrade, routing::get};
    use tensa::{Backend as _, BackendError, DefaultBackend};
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpStream,
        sync::Notify,
    };

    use super::*;

    #[tokio::test]
    async fn shutdown_waits_for_upgraded_session() -> anyhow::Result<()> {
        let device = match DefaultBackend::open() {
            Err(BackendError::NoDevice) => return Ok(()),
            result => result?,
        };
        let dir = tempfile::tempdir()?;
        let upgraded = Arc::new(Notify::new());
        let ready = upgraded.clone();
        let ws = get(
            move |ws: WebSocketUpgrade, Extension(guard): Extension<UpgradeGuard>| async move {
                ws.on_upgrade(move |socket| async move {
                    ready.notify_one();
                    guard.signal.wait().await;
                    drop(socket);
                    drop(guard);
                })
            },
        );
        let host = TensaHost::builder()
            .backend(Arc::new(device).into())
            .data_dir(dir.path())
            .fallback(Router::new().route("/ws", ws))
            .build()
            .await?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let task = tokio::spawn(host.serve_tcp(listener));
        let mut client = TcpStream::connect(addr).await?;
        client
            .write_all(
                concat!(
                    "GET /ws HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\n",
                    "Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n",
                    "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
        timeout(GRACEFUL_DRAIN_TIMEOUT, upgraded.notified()).await?;
        host.shutdown().await?;
        timeout(GRACEFUL_DRAIN_TIMEOUT, task).await???;
        let mut response = String::new();
        timeout(GRACEFUL_DRAIN_TIMEOUT, client.read_to_string(&mut response)).await??;
        assert!(response.starts_with("HTTP/1.1 101"));
        Ok(())
    }
}
