//! Remote ASR adapters. Local inference lives in a separate runner.
mod cloud;
mod streaming;
pub use cloud::CloudAsrBackend;
use melstride_core::{AudioBuffer, LanguageCode, MelstrideError, Transcription};
pub use streaming::AsrTranscriber;
/// Trait that all ASR backends must implement.
pub trait AsrBackend: Send + Sync {
    /// Transcribe the given audio buffer into text.
    fn transcribe(&self, audio: &AudioBuffer) -> Result<Transcription, MelstrideError>;

    /// Transcribe forcing `language` (BCP 47 code, or "auto" to detect);
    /// `None` = the backend's configured language. Backends that cannot
    /// force a language refuse an override rather than silently ignore it.
    fn transcribe_with_language(
        &self,
        audio: &AudioBuffer,
        language: Option<&str>,
    ) -> Result<Transcription, MelstrideError> {
        match language {
            None => self.transcribe(audio),
            Some(l) => Err(MelstrideError::Asr(format!(
                "backend '{}' cannot force language '{l}'",
                self.name()
            ))),
        }
    }

    /// Human-readable name of this backend (e.g., "whisper-small").
    fn name(&self) -> &str;

    /// Languages supported by this backend.
    fn supported_languages(&self) -> Vec<LanguageCode>;

    /// Whether this backend supports streaming (partial results).
    fn is_streaming(&self) -> bool;
}
