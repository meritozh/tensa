//! Unified multi-model runtime for `tensa` (`clade:RFC-109`):
//! - [`ModelManager`]: on-demand model loading with singleflight coalescing, RAII [`ModelLease`]
//!   eviction protection, GPU memory-budget LRU eviction, idle TTL auto-unloading, and explicit
//!   backend memory reclamation (`with_autoreleasepool`).
//! - [`JobManager`]: unified async job state machine (`queued -> loading_model -> running ->
//!   completed | failed | cancelled`) with per-job SSE progress streams and cooperative cancel.
//! - [`ArtifactStore`]: unified SQLite + filesystem media artifact & history index.
#![forbid(unsafe_code)]

pub mod artifacts;
pub mod error;
#[cfg(feature = "hub")]
pub mod hub;
pub mod jobs;
pub mod manager;
pub mod model;

pub use artifacts::{ArtifactMeta, ArtifactStore, HistoryEntry};
pub use error::{Result, RuntimeError};
pub use jobs::{JobEvent, JobManager, JobRecord, JobState};
pub use manager::{
    AcquireOptions, BackendMemoryDriver, MemoryDriver, ModelLease, ModelManager, RuntimeConfig,
    RuntimeEvent, RuntimeStatus, WatchdogHandle,
};
pub use model::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelSnapshot, ModelState,
};
