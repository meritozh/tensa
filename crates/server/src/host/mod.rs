//! Typed, local checkpoint registration for the unified server.
//!
//! Convert a family configuration into a [`ModelSpec`] and call [`ModelSpec::register`]
//! with the application's shared backend and plugin context. Discovery is a caller policy.
//! Registration keeps the existing single chat state per family. Aliases are metadata
//! for routing, not additional runtime slots.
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

mod config;
mod error;

pub use config::{Backend, KeepAlive, ModelSpec};
pub use error::HostError;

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
