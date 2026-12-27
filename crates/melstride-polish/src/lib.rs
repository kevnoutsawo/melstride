//! # melstride-polish
//!
//! LLM text cleanup and formatting for Melstride dictation mode.
//!
//! Provides a trait-based backend abstraction so that any LLM
//! (llama-cpp, Ollama, LM Studio, cloud APIs) can be used for
//! cleaning up raw transcriptions.
//!
//! ## Backends
//!
//! - [`PassthroughBackend`] — returns text unchanged (always available)
//! - [`OllamaBackend`] — connects to a running Ollama instance via HTTP
//! - [`CloudPolishBackend`] — connects to any OpenAI-compatible API
//! - `LlamaCppBackend` — local GGUF model inference (requires `llama-cpp` feature)

use melstride_core::MelstrideError;

// ── Modules ──────────────────────────────────────────────────────────

pub mod prompt;

mod chat;
pub use chat::PolishChat;

pub mod select;

/// Hard cap on a polish HTTP round-trip. Polish is optional: past this the
/// pipeline injects the raw transcription instead of making the user wait.
// ponytail: fixed cap; make it a config key if slow CPU-only users need longer.
const HTTP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(4);

/// HTTP agent for `url`. Loopback requests ignore the environment proxy, and
/// don't follow redirects, which would otherwise leave the machine unproxied.
fn http_agent(url: &str, timeout: std::time::Duration) -> ureq::Agent {
    let mut config = ureq::Agent::config_builder().timeout_global(Some(timeout));
    if is_loopback_url(url) {
        config = config.proxy(None).max_redirects(0);
    }
    config.build().into()
}

/// POST request with the polish timeout applied.
fn http_post(url: &str) -> ureq::RequestBuilder<ureq::typestate::WithBody> {
    http_agent(url, HTTP_TIMEOUT).post(url)
}

mod passthrough;
pub use passthrough::PassthroughBackend;

mod ollama;
pub use ollama::OllamaBackend;

mod cloud;
pub use cloud::CloudPolishBackend;

mod lmstudio;
pub use lmstudio::LmStudioBackend;

#[cfg(feature = "llama-cpp")]
mod llamacpp;
#[cfg(feature = "llama-cpp")]
pub use llamacpp::LlamaCppBackend;

// ── Core types ───────────────────────────────────────────────────────

/// Context provided to the polish backend for tone/style adaptation.
#[derive(Debug, Clone, Default)]
pub struct PolishContext {
    /// Name of the currently focused application (if detectable).
    pub target_app: Option<String>,
    /// Language of the transcription.
    pub language: String,
    /// User style preferences (e.g., "formal", "casual").
    pub style: Option<String>,
    /// Custom dictionary words to preserve.
    pub custom_words: Vec<String>,
}

/// Trait that all polish (LLM) backends must implement.
pub trait PolishBackend: Send + Sync {
    /// Polish the raw transcription text, removing filler words,
    /// fixing grammar, and adapting tone to context.
    fn polish(&self, raw_text: &str, context: &PolishContext) -> Result<String, MelstrideError>;

    /// Human-readable name of this backend.
    fn name(&self) -> &str;
}

// ── Backend selection ────────────────────────────────────────────────

/// Which polish backend to use.
#[derive(Debug, Clone)]
pub enum PolishBackendKind {
    /// No LLM processing — return raw text.
    Passthrough,

    /// Local llama.cpp inference from a GGUF model file.
    /// Fields: (model_path, n_gpu_layers)
    #[cfg(feature = "llama-cpp")]
    LlamaCpp {
        model_path: String,
        n_gpu_layers: u32,
    },

    /// Ollama HTTP backend.
    /// Fields: (host, model)
    Ollama { host: String, model: String },

    /// OpenAI-compatible cloud API.
    /// Fields: (endpoint, api_key, model)
    Cloud {
        endpoint: String,
        api_key: String,
        model: String,
    },

    /// LM Studio local backend.
    /// Fields: (endpoint, model)
    LmStudio { endpoint: String, model: String },
}

impl PolishBackendKind {
    /// Whether text stays on this machine: no cloud API, a loopback host,
    /// and not an Ollama cloud-proxied model (`*:cloud`, `*-cloud`).
    // ponytail: name heuristic for Ollama remote models; use /api/show's
    // remote_host if Ollama adds other remote naming schemes.
    pub fn is_local(&self) -> bool {
        match self {
            Self::Passthrough => true,
            #[cfg(feature = "llama-cpp")]
            Self::LlamaCpp { .. } => true,
            Self::Ollama { host, model } => is_loopback_url(host) && !model.ends_with("cloud"),
            Self::LmStudio { endpoint, .. } => is_loopback_url(endpoint),
            Self::Cloud { .. } => false,
        }
    }
}

/// `http(s)://localhost|127.x.y.z|[::1][:port][/...]`.
pub fn is_loopback_url(url: &str) -> bool {
    // Same parser as ureq, so `http://localhost:1@remote` is judged by `remote`.
    let Ok(uri) = url.parse::<ureq::http::Uri>() else {
        return false;
    };
    let host = uri.host().unwrap_or_default();
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Factory function: create a boxed [`PolishBackend`] from a [`PolishBackendKind`].
pub fn create_polish_backend(
    kind: PolishBackendKind,
) -> Result<Box<dyn PolishBackend>, MelstrideError> {
    match kind {
        PolishBackendKind::Passthrough => {
            tracing::info!("using passthrough polish backend (no LLM)");
            Ok(Box::new(PassthroughBackend::new()))
        }

        #[cfg(feature = "llama-cpp")]
        PolishBackendKind::LlamaCpp {
            model_path,
            n_gpu_layers,
        } => {
            tracing::info!(
                "using llama-cpp polish backend: model={}, gpu_layers={}",
                model_path,
                n_gpu_layers
            );
            let backend = LlamaCppBackend::new(&model_path, n_gpu_layers)?;
            Ok(Box::new(backend))
        }

        PolishBackendKind::Ollama { host, model } => {
            tracing::info!(
                "using ollama polish backend: host={}, model={}",
                host,
                model
            );
            let backend = OllamaBackend::with_config(host, model);
            Ok(Box::new(backend))
        }

        PolishBackendKind::Cloud {
            endpoint,
            api_key,
            model,
        } => {
            tracing::info!(
                "using cloud polish backend: endpoint={}, model={}",
                endpoint,
                model
            );
            let backend = CloudPolishBackend::with_config(endpoint, api_key, model);
            Ok(Box::new(backend))
        }

        PolishBackendKind::LmStudio { endpoint, model } => {
            tracing::info!(
                "using lm-studio polish backend: endpoint={}, model={}",
                endpoint,
                model
            );
            let backend = LmStudioBackend::with_config(endpoint, model);
            Ok(Box::new(backend))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factory_creates_passthrough() {
        let backend = create_polish_backend(PolishBackendKind::Passthrough).unwrap();
        assert_eq!(backend.name(), "passthrough");
        let ctx = PolishContext::default();
        let result = backend.polish("hello world", &ctx).unwrap();
        assert_eq!(result, "hello world");
    }

    #[test]
    fn factory_creates_ollama() {
        let backend = create_polish_backend(PolishBackendKind::Ollama {
            host: "http://localhost:11434".to_string(),
            model: "phi3:mini".to_string(),
        })
        .unwrap();
        assert_eq!(backend.name(), "ollama");
    }

    #[test]
    fn factory_creates_cloud() {
        let backend = create_polish_backend(PolishBackendKind::Cloud {
            endpoint: "https://api.openai.com".to_string(),
            api_key: "sk-test".to_string(),
            model: "gpt-4o-mini".to_string(),
        })
        .unwrap();
        assert_eq!(backend.name(), "cloud");
    }

    #[test]
    fn factory_creates_lmstudio() {
        let backend = create_polish_backend(PolishBackendKind::LmStudio {
            endpoint: "http://localhost:1234".to_string(),
            model: "phi3".to_string(),
        })
        .unwrap();
        assert_eq!(backend.name(), "lm-studio");
    }

    #[test]
    fn locality() {
        let ollama = |host: &str, model: &str| PolishBackendKind::Ollama {
            host: host.into(),
            model: model.into(),
        };
        assert!(ollama("http://localhost:11434", "phi3:mini").is_local());
        assert!(ollama("http://[::1]:11434", "phi3:mini").is_local());
        assert!(!ollama("http://localhost:11434", "glm-4.7:cloud").is_local());
        assert!(!ollama("http://gpu-box:11434", "phi3:mini").is_local());
        assert!(!ollama("http://127.0.0.1.evil.com", "phi3").is_local());
        assert!(!ollama("http://localhost:1@evil.com", "phi3").is_local());
        assert!(PolishBackendKind::Passthrough.is_local());
        assert!(
            !PolishBackendKind::Cloud {
                endpoint: "https://api.openai.com".into(),
                api_key: String::new(),
                model: String::new()
            }
            .is_local()
        );
    }

    /// Re-runs itself in a child process with a dead proxy in the environment,
    /// so the variables can't leak into tests running in parallel.
    #[test]
    fn loopback_requests_ignore_env_proxy() {
        use std::io::{BufRead, BufReader, Read, Write};

        const URL: &str = "MELSTRIDE_PROXY_TEST_URL";
        if let Ok(url) = std::env::var(URL) {
            assert!(select::ollama_reachable(&url));
            assert_eq!(select::list_ollama_model_names(&url), ["m"]);
            let chat = OllamaBackend::with_config(url, "m");
            let reply = chat.polish("hi", &PolishContext::default()).unwrap();
            assert_eq!(reply, "ok");
            return;
        }

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut reader = BufReader::new(stream.unwrap());
                let (mut line, mut length) = (String::new(), 0);
                while reader.read_line(&mut line).unwrap() > 2 {
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                    line.clear();
                }
                reader.read_exact(&mut vec![0; length]).unwrap();
                let body = r#"{"models":[{"name":"m"}],"response":"ok"}"#;
                write!(
                    reader.get_mut(),
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        });

        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::loopback_requests_ignore_env_proxy"])
            .env(URL, url)
            .env("ALL_PROXY", "http://127.0.0.1:9")
            .env_remove("NO_PROXY")
            .env_remove("no_proxy")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}"
        );
    }

    #[test]
    fn polish_context_default_has_empty_language() {
        let ctx = PolishContext::default();
        assert_eq!(ctx.language, "");
        assert!(ctx.target_app.is_none());
        assert!(ctx.style.is_none());
        assert!(ctx.custom_words.is_empty());
    }

    #[test]
    fn polish_backend_trait_is_object_safe() {
        // Verify we can create a trait object — this is a compile-time check.
        fn _accepts_dyn(_b: &dyn PolishBackend) {}
    }
}
