//! Embeddable inference runtime and local checkpoint registration.
//!
//! Build a [`TensaHost`] to share one runtime across a mountable router and
//! [`HostControl`]. No listener, discovery, signal handler or global subscriber is
//! installed by default. Call [`TensaHost::shutdown`] for deterministic cleanup.
//! The low-level [`ModelSpec::register`] interface remains available for applications
//! that already own the runtime. Use the builder for multiple checkpoints per family.
//! The first embedding and decider registrations provide defaults for their shared routes.
//!
//! ```
//! # #[cfg(feature = "gemma4")]
//! # {
//! use tensa_server::host::{Gemma4, GemmaQuant, ModelSpec};
//! let spec: ModelSpec = Gemma4::new("small", "./weights")
//!     .vision(false).quant(GemmaQuant::Q4 { group_size: 64 }).into();
//! assert_eq!(spec.id(), Some("small"));
//! # }
//! ```

mod builder;
mod config;
mod error;
mod lifecycle;
#[doc(hidden)]
pub mod serve;

pub use builder::{Conversations, HostBuilder, Preload};
pub(crate) use config::RouteGroup;
pub use config::{Backend, KeepAlive, ModelSpec};
pub use error::HostError;
#[cfg(feature = "realtime")]
pub(crate) use lifecycle::UpgradeGuard;
pub use lifecycle::{HostControl, TensaHost};
pub use tensa_runtime::{
    AcquireOptions, ArtifactStore, JobManager, LoadedModel, ModelCapability, ModelDescriptor,
    ModelLoader, ModelSnapshot, ModelState, RuntimeConfig, RuntimeError, RuntimeEvent,
    RuntimeStatus,
};

pub use crate::{
    CapabilityPlugin, PluginContext, PluginRegistration, RouterExtensions, ShutdownSignal,
};

#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "decide",
    feature = "embed",
    feature = "train"
))]
mod builtin;
#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "decide",
    feature = "embed",
    feature = "train"
))]
pub use builtin::*;
#[cfg(any(feature = "decide", feature = "embed"))]
pub(crate) use config::RegistrationMode;
