//! Failures at the host boundary.

use std::{io, path::PathBuf};

use thiserror::Error;

/// A configuration or registration error.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HostError {
    /// A runtime slot already owns this ID.
    #[error("duplicate model ID '{0}'")]
    DuplicateModelId(String),
    /// A declared alias conflicts with another name.
    #[error("conflicting model alias '{0}'")]
    AliasConflict(String),
    /// A required model reference could not be resolved.
    #[error("unknown model '{0}'")]
    UnknownModel(String),
    /// The local checkpoint is missing or invalid.
    #[error("invalid checkpoint for '{model}' at {}: {reason}", path.display())]
    InvalidCheckpoint {
        /// Canonical model ID.
        model: String,
        /// Supplied local path.
        path: PathBuf,
        /// Diagnostic from the adapter.
        reason: String,
    },
    /// A family option or combination of options is invalid.
    #[error("{0}")]
    InvalidConfiguration(String),
    /// A capability plugin failed to initialize.
    #[error("plugin '{name}' failed: {reason}")]
    Plugin {
        /// Plugin name.
        name: String,
        /// Initialization diagnostic.
        reason: String,
    },
    /// The platform backend could not be initialized.
    #[error("backend initialization failed: {0}")]
    Backend(String),
    /// A local file operation failed.
    #[error(transparent)]
    Io(#[from] io::Error),
}
