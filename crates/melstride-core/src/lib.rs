//! Shared types, configuration, routing and runner protocol.

pub mod capability;
pub mod config;
mod error;
pub mod runner;
pub mod secrets;
pub mod timing;
mod types;

pub use config::{MelstrideConfig, config_dir, config_file_path};
pub use error::MelstrideError;
pub use timing::StageTimings;
pub use types::{
    AudioBuffer, LanguageCode, Transcription, TranscriptionResult, TranscriptionSegment,
};
