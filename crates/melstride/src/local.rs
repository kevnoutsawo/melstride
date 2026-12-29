//! Local, reusable transcription session. No HTTP listener or cloud fallback.
use crate::runner::{RunnerSpawnOptions, RunnerTranscriber};
use melstride_core::capability::{
    BoxFuture, Provider, ProviderDescriptor, Transcribe, TranscribeSession,
};
use melstride_core::runner::RunnerInfo;
use melstride_core::{AudioBuffer, MelstrideConfig, MelstrideError, Transcription};
use melstride_models::{DownloadManager, HardwareProfiler, ModelRegistry, ModelRuntime};
use std::path::Path;

/// Holds one loaded model. Reuse across clips to avoid repeated startup.
///
/// An explicit `[daemon] runner_dir` takes precedence. Otherwise lookup checks
/// managed runners, then the host executable directory. Models are installed explicitly
/// with `melstride pull`. Requires a Tokio runtime with I/O and time enabled.
///
/// ```no_run
/// # async fn example() -> Result<(), melstride::MelstrideError> {
/// let session = melstride::LocalTranscriber::load("whisper:tiny").await?;
/// let result = session.transcribe_wav("speech.wav").await?;
/// println!("{}", result.text);
/// # Ok(()) }
/// ```
pub struct LocalTranscriber(RunnerTranscriber);

impl LocalTranscriber {
    /// Load a local model by registry id or name:tag. Does not download weights.
    pub async fn load(model: &str) -> Result<Self, MelstrideError> {
        let model = model.to_owned();
        let (info, path, language, opts) = tokio::task::spawn_blocking(move || {
            let registry = ModelRegistry::with_default_models();
            let info = registry.resolve(&model).map_err(MelstrideError::Model)?;
            if info.runtime != ModelRuntime::TranscribeCpp {
                return Err(MelstrideError::InvalidInput(format!(
                    "{} is not a local transcription model",
                    info.reference
                )));
            }
            let dm = DownloadManager::with_default_dir()
                .map_err(|e| MelstrideError::Model(e.to_string()))?;
            if !dm.is_downloaded(info) {
                return Err(MelstrideError::Model(format!(
                    "model not installed. Run melstride pull {}",
                    info.reference
                )));
            }
            let config = MelstrideConfig::load()?;
            let mut opts: RunnerSpawnOptions =
                crate::serve::runner_spawn_options(&config, &HardwareProfiler::detect())
                    .map_err(MelstrideError::Config)?;
            let language = match config.general.language.as_str() {
                "" | "auto" => None,
                tag => Some(tag.to_owned()),
            };
            let path = dm.model_path(info);
            crate::thread_profile::apply(&mut opts, &path, config.daemon.runner_threads == 0);
            Ok((info.clone(), path, language, opts))
        })
        .await
        .map_err(|e| MelstrideError::Model(e.to_string()))??;
        Ok(Self(
            RunnerTranscriber::spawn(&info, &path, language, &opts).await?,
        ))
    }

    /// Transcribe an owned buffer of normalized mono audio at 16 kHz.
    pub async fn transcribe(&self, audio: AudioBuffer) -> Result<Transcription, MelstrideError> {
        if audio.is_empty() {
            return Err(MelstrideError::InvalidInput("audio has no samples".into()));
        }
        self.0.transcribe(audio, None).await
    }

    /// Decode and resample a WAV file off the async executor, then transcribe.
    pub async fn transcribe_wav(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<Transcription, MelstrideError> {
        let path = path.as_ref().to_owned();
        let audio = tokio::task::spawn_blocking(move || melstride_audio::load_wav(&path))
            .await
            .map_err(|e| MelstrideError::Audio(e.to_string()))??;
        self.transcribe(audio).await
    }

    /// Whether the loaded model supports native incremental streaming.
    ///
    /// When `false`, [`Self::start_session`] still works by buffering audio and
    /// running offline transcription once input ends.
    pub fn supports_streaming(&self) -> bool {
        self.0.descriptor().streaming
    }

    /// Open a streaming transcription session using the loaded model.
    ///
    /// Push 16 kHz mono `f32` chunks into `session.audio` and drop it to signal
    /// end of input; read [`melstride_core::capability::TranscriptEvent::Partial`]
    /// and [`melstride_core::capability::TranscriptEvent::Final`] from
    /// `session.events` until `None`. Dropping `session.events` cancels the
    /// active session on the runner.
    pub fn start_session(&self) -> TranscribeSession {
        self.0.start_session()
    }

    /// Open a streaming transcription session with an optional language override.
    pub fn start_session_with_language(&self, language: Option<String>) -> TranscribeSession {
        self.0.start_session_with_language(language)
    }

    /// Wrap an already-spawned [`RunnerTranscriber`] in a [`LocalTranscriber`].
    pub fn from_runner(runner: RunnerTranscriber) -> Self {
        Self(runner)
    }
}

impl Provider for LocalTranscriber {
    fn descriptor(&self) -> &ProviderDescriptor {
        self.0.descriptor()
    }

    fn healthy(&self) -> bool {
        self.0.healthy()
    }

    fn runner_info(&self) -> Option<RunnerInfo> {
        self.0.runner_info()
    }
}

impl Transcribe for LocalTranscriber {
    fn transcribe(
        &self,
        audio: AudioBuffer,
        language: Option<String>,
    ) -> BoxFuture<'_, Result<Transcription, MelstrideError>> {
        self.0.transcribe(audio, language)
    }

    fn start_session(&self) -> TranscribeSession {
        self.0.start_session()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn rejects_unknown_and_non_speech_models_before_spawn() {
        for name in ["missing:unknown", "qwen2.5:0.5b"] {
            assert!(matches!(
                LocalTranscriber::load(name).await,
                Err(MelstrideError::Model(_) | MelstrideError::InvalidInput(_))
            ));
        }
    }
}
