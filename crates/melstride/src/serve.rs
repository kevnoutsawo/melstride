//! Daemon startup: profiles, providers, listeners, graceful shutdown.

#[cfg(unix)]
use std::future::IntoFuture;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use melstride_asr::AsrTranscriber;
use melstride_core::MelstrideConfig;
use melstride_core::capability::{Chat, CostHint, RoutePolicy, Transcribe};
use melstride_models::{
    DownloadManager, HardwareProfile, HardwareProfiler, ModelInfo, ModelKind, ModelRegistry,
    ModelRuntime,
};
use melstride_polish::{PolishBackendKind, PolishChat, PolishContext};
use tokio::net::TcpListener;
use tokio::sync::watch;

use crate::runner::{RunnerChat, RunnerSpawnOptions, RunnerTranscriber};
use crate::scheduler::{LoadedProvider, Loader, Priority, Scheduler, parse_keep_alive};
use crate::security::Security;
use crate::{AppState, POLISH_MODEL, Profile, router};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Loads local models onto the shared [`Scheduler`], dispatching on the manifest
/// `runtime` field (`transcribe.cpp` via `melstride-runner-transcribe`, `llama.cpp`
/// via `melstride-runner-llama`; legacy `whisper.cpp` fails explicitly).
pub fn model_loader(language: Option<String>, runner_opts: RunnerSpawnOptions) -> Loader {
    supervised_loader(language, runner_opts, None, false)
}

async fn during_startup<T>(
    stop: Option<watch::Receiver<bool>>,
    load: impl Future<Output = Result<T, melstride_core::MelstrideError>>,
) -> Result<T, melstride_core::MelstrideError> {
    let Some(mut rx) = stop else {
        return load.await;
    };
    tokio::select! {
        biased;
        _ = rx.wait_for(|s| *s) => Err(melstride_core::MelstrideError::Model("server stopping during runner startup".into())),
        result = load => result,
    }
}

fn supervised_loader(
    language: Option<String>,
    runner_opts: RunnerSpawnOptions,
    stop: Option<watch::Receiver<bool>>,
    automatic: bool,
) -> Loader {
    let chat_opts = runner_opts;
    Arc::new(move |info: &ModelInfo, path: &Path| match info.runtime {
        ModelRuntime::TranscribeCpp => {
            let mut transcribe_opts = chat_opts.clone();
            crate::thread_profile::apply(&mut transcribe_opts, path, automatic);
            // The scheduler runs `Loader` on Tokio's blocking pool, so we drive
            // the async runner spawn + handshake on the current runtime handle
            // without changing the synchronous `Loader` trait shape.
            let runner = tokio::runtime::Handle::current().block_on(during_startup(
                stop.clone(),
                RunnerTranscriber::spawn(info, path, language.clone(), &transcribe_opts),
            ))?;
            Ok(LoadedProvider::transcribe(runner))
        }
        ModelRuntime::LlamaCpp => {
            let runner = tokio::runtime::Handle::current().block_on(during_startup(
                stop.clone(),
                RunnerChat::spawn(info, path, &chat_opts),
            ))?;
            Ok(LoadedProvider::chat(runner))
        }
        ModelRuntime::WhisperCpp => Err(melstride_core::MelstrideError::Model(format!(
            "'{}' declares legacy runtime {} (not supported by melstride; use transcribe.cpp)",
            info.reference, info.runtime
        ))),
    })
}

fn cpu_threads(hw: &HardwareProfile, manual: u32, available: u32) -> (u32, Option<u32>) {
    if manual > 0 {
        return (manual, None);
    }
    let physical = if hw.physical_cores > 0 {
        hw.physical_cores
    } else {
        hw.cpu_cores / 2
    };
    let threads = physical.min(available).max(1);
    // docs/VALIDATION.md measures this hybrid topology. Avoid applying the
    // Whisper Tiny result to different processors or larger models.
    let tiny =
        (hw.p_cores == Some(2) && hw.e_cores == Some(8) && hw.cpu_cores == 12 && threads > 6)
            .then_some(6);
    (threads, tiny)
}

/// Check the optional chat binary on first demand only. A missing runner
/// may be installed later, so only successful probes are cached.
pub enum ChatAvailability {
    Fixed(bool),
    Probe {
        dir: Option<PathBuf>,
        ready: tokio::sync::OnceCell<()>,
    },
}

impl ChatAvailability {
    pub(crate) async fn available(&self) -> bool {
        match self {
            Self::Fixed(enabled) => *enabled,
            Self::Probe { dir, ready } => ready
                .get_or_try_init(|| async {
                    let dir = dir.clone();
                    tokio::task::spawn_blocking(move || has_local_chat(dir.as_deref()))
                        .await
                        .unwrap_or(false)
                        .then_some(())
                        .ok_or(())
                })
                .await
                .is_ok(),
        }
    }
}

// Bound probe time even if a configured runner is stale or broken.
fn has_local_chat(dir: Option<&Path>) -> bool {
    use std::process::{Command, Stdio};
    let Ok(bin) = crate::runner_process::runner_binary_path(dir, crate::runner::LLAMA_RUNNER_BIN)
    else {
        return false;
    };
    let mut cmd = Command::new(bin);
    cmd.env_clear()
        .arg("--probe-chat")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for (k, v) in std::env::vars_os() {
        if k.to_str()
            .is_some_and(|key| crate::runner_process::allowed_env_key(key, &[]))
        {
            cmd.env(k, v);
        }
    }
    let Ok(mut child) = cmd.spawn() else {
        return false;
    };
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) if start.elapsed() < Duration::from_secs(2) => {
                std::thread::sleep(Duration::from_millis(5))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// Build [`RunnerSpawnOptions`] from `[daemon]` config and detected hardware.
pub fn runner_spawn_options(
    config: &MelstrideConfig,
    hw: &HardwareProfile,
) -> Result<RunnerSpawnOptions, String> {
    let dc = &config.daemon;
    let available =
        std::thread::available_parallelism().map_or(hw.cpu_cores.max(1), |n| n.get() as u32);
    let (threads, tiny_threads) = cpu_threads(hw, dc.runner_threads, available);
    let backend = parse_runner_backend(&dc.runner_backend)?;
    crate::runner::resolve_transcribe_runner(&backend)?;
    let runner_dir = {
        let d = dc.runner_dir.trim();
        (!d.is_empty()).then(|| PathBuf::from(d))
    };
    Ok(RunnerSpawnOptions {
        runner_dir,
        threads,
        tiny_threads,
        backend,
        ..Default::default()
    })
}

/// Validate `[daemon] runner_backend` (`auto | cpu | vulkan`).
fn parse_runner_backend(raw: &str) -> Result<String, String> {
    let backend = raw.trim().to_ascii_lowercase();
    if matches!(backend.as_str(), "auto" | "cpu" | "vulkan") {
        Ok(backend)
    } else {
        Err(format!(
            "invalid [daemon] runner_backend '{raw}' (expected auto, cpu, or vulkan)"
        ))
    }
}

/// Build the daemon state from config + hardware. Blocking: probes GPUs and
/// may query Ollama for installed models.
pub fn build_state(
    config: &MelstrideConfig,
    profile: Profile,
    extra_hosts: Vec<String>,
) -> Result<Arc<AppState>, BoxError> {
    build_state_with_stop(config, profile, extra_hosts, None)
}

fn build_state_with_stop(
    config: &MelstrideConfig,
    profile: Profile,
    extra_hosts: Vec<String>,
    stop: Option<watch::Receiver<bool>>,
) -> Result<Arc<AppState>, BoxError> {
    let dc = &config.daemon;
    // Validate before probing hardware, loading providers or binding a listener.
    let security = match profile {
        Profile::Desktop => Security::new(&extra_hosts, &dc.cors_origins),
        Profile::Server => Security::for_server(
            &extra_hosts,
            &dc.cors_origins,
            std::env::var("MELSTRIDE_API_KEY").ok().as_deref(),
        )?,
    };
    let hw = HardwareProfiler::detect();
    let language = match config.general.language.as_str() {
        "" | "auto" => None,
        l => Some(l.to_string()),
    };
    let runner_opts = runner_spawn_options(config, &hw)?;
    let local_chat_available =
        if dc.routing.chat == RoutePolicy::Cloud || runner_opts.backend == "vulkan" {
            ChatAvailability::Fixed(false)
        } else {
            ChatAvailability::Probe {
                dir: runner_opts.runner_dir.clone(),
                ready: tokio::sync::OnceCell::new(),
            }
        };
    let scheduler = Scheduler::new(
        supervised_loader(language, runner_opts, stop, dc.runner_threads == 0),
        Arc::new(HardwareProfiler::available_ram_mb),
        dc.memory_reserve_mb,
        parse_keep_alive(&dc.keep_alive)?,
        dc.parallel,
    );

    // Cloud transcription exists only if the policy could ever pick it, so a
    // local_only daemon never even reads the cloud provider's API key.
    let cloud_asr = if dc.routing.transcribe == RoutePolicy::LocalOnly {
        None
    } else {
        let key = melstride_core::secrets::ASR_CLOUD.resolve(&config.asr.cloud.api_key);
        let model = match config.asr.model.as_str() {
            m if config.asr.backend == "cloud" && !m.is_empty() => m.to_string(),
            _ => "whisper-1".to_string(),
        };
        if key.is_empty() {
            tracing::warn!("transcribe routing allows cloud, but no ASR API key is set");
            None
        } else {
            let backend = melstride_asr::CloudAsrBackend::openai(&key, &model);
            Some(Arc::new(AsrTranscriber::new(
                Arc::new(backend),
                false,
                CostHint::Metered,
            )) as Arc<dyn Transcribe>)
        }
    };

    let kind = melstride_polish::select::polish_backend_kind(config);
    let chat = match kind {
        PolishBackendKind::Passthrough => None,
        kind => {
            let local = kind.is_local();
            let backend = melstride_polish::create_polish_backend(kind)?;
            let context = PolishContext {
                language: config.general.language.clone(),
                custom_words: config.dictionary.custom_words.clone(),
                ..Default::default()
            };
            let cost = if local {
                CostHint::Free
            } else {
                CostHint::Metered
            };
            Some(Arc::new(
                PolishChat::new(Arc::from(backend), context, local, cost).with_id(POLISH_MODEL),
            ) as Arc<dyn Chat>)
        }
    };

    Ok(Arc::new(AppState {
        profile,
        registry: ModelRegistry::with_default_models(),
        downloads: DownloadManager::with_default_dir()?,
        hw,
        scheduler,
        routing: dc.routing.clone(),
        local_chat_available,
        preferred_asr: config.asr.model.clone(),
        cloud_asr,
        chat,
        pulls: Default::default(),
        max_upload_bytes: dc.max_upload_mb * 1024 * 1024,
        security,
    }))
}

/// Preload `state.preferred_asr` in the background only when explicitly enabled
/// (`preload = true`, for both desktop and server profiles) and it resolves to
/// a pulled runner model. Failures are logged, never fatal.
pub fn spawn_preload(
    state: Arc<AppState>,
    preload_cfg: Option<bool>,
) -> Option<tokio::task::JoinHandle<()>> {
    if preload_cfg != Some(true) || !state.routing.transcribe.allows(true) {
        return None;
    }
    let info = state.registry.resolve(&state.preferred_asr).ok()?;
    if info.kind != ModelKind::Asr || info.runtime != ModelRuntime::TranscribeCpp {
        return None;
    }
    if !state.downloads.is_downloaded(info) {
        tracing::debug!(
            model = %info.reference,
            "skipping preload: preferred ASR runner model is not pulled"
        );
        return None;
    }
    let info = info.clone();
    let path = state.downloads.model_path(&info);
    let scheduler = state.scheduler.clone();
    Some(tokio::spawn(async move {
        tracing::info!(model = %info.reference, "preloading transcription runner");
        match scheduler
            .acquire(&info, path, None, Priority::Dictation)
            .await
        {
            Ok(lease) => {
                drop(lease);
                tracing::info!(model = %info.reference, "preloaded transcription runner ready");
            }
            Err(e) => {
                tracing::warn!(model = %info.reference, "runner preload failed: {e}");
            }
        }
    }))
}

/// Run the daemon until SIGINT/SIGTERM.
pub async fn run(profile: Profile, bind: Option<SocketAddr>) -> Result<(), BoxError> {
    let config = tokio::task::spawn_blocking(MelstrideConfig::load).await??;
    let preload_cfg = config.daemon.preload;
    let mut extra_hosts = config.daemon.allowed_hosts.clone();
    let addr = match profile {
        Profile::Desktop => {
            let addr = bind.unwrap_or(SocketAddr::new(
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                config.daemon.port,
            ));
            if !addr.ip().is_loopback() {
                return Err(format!(
                    "desktop profile only binds loopback (got {addr}); use --profile server"
                )
                .into());
            }
            addr
        }
        Profile::Server => {
            let addr = bind
                .ok_or("server profile needs an explicit --bind (e.g. --bind 192.168.1.10:7342)")?;
            if !addr.ip().is_unspecified() {
                extra_hosts.push(addr.ip().to_string());
            }
            addr
        }
    };

    let (stop_tx, stop_rx) = watch::channel(false);
    let load_stop = stop_rx.clone();
    let state = tokio::task::spawn_blocking(move || {
        build_state_with_stop(&config, profile, extra_hosts, Some(load_stop))
    })
    .await??;
    tracing::info!(
        tier = %state.hw.tier(),
        fingerprint = %state.hw.fingerprint(),
        chat = state.chat.as_ref().map(|c| c.descriptor().id.clone()).unwrap_or_default(),
        "melstride {} ({profile:?} profile)",
        env!("CARGO_PKG_VERSION"),
    );

    let scheduler = Arc::downgrade(&state.scheduler);
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(1));
        loop {
            tick.tick().await;
            let Some(scheduler) = scheduler.upgrade() else {
                break;
            };
            scheduler.reap();
        }
    });

    let app = router(state.clone());
    tokio::spawn(async move {
        shutdown_signal().await;
        let _ = stop_tx.send(true);
    });
    let stopped = |mut rx: watch::Receiver<bool>| async move {
        let _ = rx.wait_for(|s| *s).await;
    };

    let tcp = TcpListener::bind(addr)
        .await
        .map_err(|e| format!("cannot bind {addr}: {e} (is another melstride running?)"))?;
    tracing::info!("listening on http://{addr}");
    spawn_preload(state, preload_cfg);
    let tcp_server = axum::serve(tcp, app.clone()).with_graceful_shutdown(stopped(stop_rx.clone()));

    #[cfg(unix)]
    if profile == Profile::Desktop
        && let Some(path) = unix::socket_path()
    {
        let listener = unix::bind(&path)?;
        tracing::info!("listening on unix:{}", path.display());
        let unix_server = axum::serve(listener, app).with_graceful_shutdown(stopped(stop_rx));
        let result = tokio::try_join!(tcp_server.into_future(), unix_server.into_future());
        let _ = std::fs::remove_file(&path);
        result?;
        return Ok(());
    }
    tcp_server.await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("install SIGTERM handler");
        tokio::select! {
            _ = ctrl_c => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    let _ = ctrl_c.await;
    tracing::info!("shutting down");
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn shutdown_interrupts_pending_runner_load() {
        let (tx, rx) = watch::channel(false);
        let task = tokio::spawn(during_startup::<()>(Some(rx), std::future::pending()));
        tokio::task::yield_now().await;
        tx.send(true).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_secs(1), task)
                .await
                .unwrap()
                .unwrap()
                .is_err()
        );
    }
    #[test]
    fn topology_limits_only_automatic_tiny_threads() {
        let mut hw = super::HardwareProfile {
            physical_cores: 10,
            cpu_cores: 12,
            p_cores: Some(2),
            e_cores: Some(8),
            ..Default::default()
        };
        assert_eq!(super::cpu_threads(&hw, 0, 12), (10, Some(6)));
        assert_eq!(super::cpu_threads(&hw, 9, 12), (9, None));
        assert_eq!(super::cpu_threads(&hw, 0, 3), (3, None));
        hw.p_cores = None;
        assert_eq!(super::cpu_threads(&hw, 0, 12), (10, None));
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn chat_probe_is_lazy_retries_after_install_and_caches_success() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("melstride-lazy-chat-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let probe = ChatAvailability::Probe {
            dir: Some(dir.clone()),
            ready: tokio::sync::OnceCell::new(),
        };
        assert!(!probe.available().await);
        let bin = dir.join(crate::runner::LLAMA_RUNNER_BIN);
        std::fs::write(
            &bin,
            r#"#!/bin/sh
test "$1" = "--probe-chat"
"#,
        )
        .unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(probe.available().await);
        std::fs::remove_dir_all(dir).unwrap();
        assert!(probe.available().await);
    }

    #[test]
    fn unavailable_chat_runner_is_not_advertised() {
        assert!(!super::has_local_chat(Some(std::path::Path::new(
            "/missing-melstride-dir"
        ))));
    }
    use super::*;

    #[test]
    fn runner_backend_validation() {
        assert_eq!(parse_runner_backend("auto").unwrap(), "auto");
        assert_eq!(parse_runner_backend(" CPU ").unwrap(), "cpu");
        assert_eq!(parse_runner_backend("Vulkan").unwrap(), "vulkan");
        assert!(parse_runner_backend("cuda").is_err());
        assert!(parse_runner_backend("").is_err());
    }

    #[tokio::test]
    async fn model_loader_rejects_legacy_whisper_and_dispatches_llama_runner() {
        let empty_dir =
            std::env::temp_dir().join(format!("melstride-loader-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&empty_dir);
        std::fs::create_dir_all(&empty_dir).unwrap();
        let loader = model_loader(
            None,
            RunnerSpawnOptions {
                runner_dir: Some(empty_dir.clone()),
                ..Default::default()
            },
        );
        let reg = ModelRegistry::with_default_models();

        let mut legacy = reg.resolve("whisper:tiny").unwrap().clone();
        legacy.runtime = ModelRuntime::WhisperCpp;
        let err = loader(&legacy, Path::new("/dev/null"))
            .err()
            .expect("legacy whisper.cpp runtime should be rejected");
        let msg = err.to_string();
        assert!(msg.contains("whisper.cpp"), "{msg}");
        assert!(msg.contains("transcribe.cpp"), "{msg}");

        let chat = reg.resolve("llama3.2:1b").unwrap().clone();
        let err = tokio::task::spawn_blocking(move || loader(&chat, Path::new("/dev/null")))
            .await
            .unwrap()
            .err()
            .expect("missing melstride-runner-llama binary in empty dir should fail");
        let _ = std::fs::remove_dir_all(&empty_dir);
        let msg = err.to_string();
        assert!(msg.contains("melstride-runner-llama"), "{msg}");
    }
}

#[cfg(unix)]
pub mod unix {
    use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};
    use std::path::{Path, PathBuf};

    /// `$XDG_RUNTIME_DIR/melstride/melstride.sock`; `None` without a runtime dir
    /// (a per-user, tmpfs, 0700 directory is what makes the socket private).
    pub fn socket_path() -> Option<PathBuf> {
        let dir = std::env::var_os("XDG_RUNTIME_DIR").filter(|d| !d.is_empty());
        if dir.is_none() {
            tracing::warn!("XDG_RUNTIME_DIR unset: unix socket disabled, TCP only");
        }
        Some(PathBuf::from(dir?).join("melstride").join("melstride.sock"))
    }

    /// Bind the socket with mode 0600 inside a 0700 directory, replacing a
    /// stale socket file but never a live daemon or a non-socket file.
    pub fn bind(path: &Path) -> Result<tokio::net::UnixListener, String> {
        let dir = path.parent().ok_or("socket path has no parent")?;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| format!("create {}: {e}", dir.display()))?;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("chmod {}: {e}", dir.display()))?;
        if let Ok(meta) = std::fs::symlink_metadata(path) {
            if std::os::unix::net::UnixStream::connect(path).is_ok() {
                return Err(format!(
                    "another melstride is listening on {}",
                    path.display()
                ));
            }
            if !meta.file_type().is_socket() {
                return Err(format!("{} exists and is not a socket", path.display()));
            }
            std::fs::remove_file(path).map_err(|e| format!("remove stale socket: {e}"))?;
        }
        let listener = tokio::net::UnixListener::bind(path)
            .map_err(|e| format!("bind {}: {e}", path.display()))?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("chmod {}: {e}", path.display()))?;
        Ok(listener)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[tokio::test]
        async fn socket_is_private_and_single_instance() {
            let dir = std::env::temp_dir().join(format!("melstride-sock-{}", std::process::id()));
            let path = dir.join("melstride").join("melstride.sock");
            let listener = bind(&path).unwrap();
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&path), 0o600);
            assert_eq!(mode(path.parent().unwrap()), 0o700);
            assert!(bind(&path).unwrap_err().contains("another melstride"));
            drop(listener); // stale socket file left behind is replaced
            bind(&path).unwrap();
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}
