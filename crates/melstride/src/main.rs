//! `melstride` CLI: `serve | pull | ls | ps | rm | run | vad | bench`.
//!
//! `pull` and `rm` go through a running daemon when there is one (so it can
//! track the pull and unload the model), and work offline otherwise.

mod backend;

use std::io::{BufRead, BufReader, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use melstride::Profile;
use melstride_core::MelstrideConfig;
use melstride_core::timing::percentile;
use melstride_models::{
    DownloadManager, DownloadStatus, HardwareProfiler, ModelRegistry, RecommendationTier,
};
use serde_json::Value;

type Res = Result<(), Box<dyn std::error::Error + Send + Sync>>;

#[derive(Parser)]
#[command(
    name = "melstride",
    version,
    about = "Melstride engine daemon and model manager"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Manage optional native runners
    Backend {
        #[command(subcommand)]
        command: backend::Command,
    },
    /// Run the daemon (default)
    Serve {
        #[arg(long, value_enum, default_value = "desktop")]
        profile: Profile,
        /// Listen address. Desktop: loopback only. Server: required.
        #[arg(long)]
        bind: Option<SocketAddr>,
    },
    /// Download a model (name:tag) and verify its SHA-256
    Pull { model: String },
    /// List registry models with size, licence and install status
    Ls,
    /// Show models loaded in the running daemon
    Ps,
    /// Delete a pulled model
    Rm { model: String },
    /// Transcribe a WAV file with a pulled model (no daemon)
    #[cfg_attr(
        feature = "formats",
        command(about = "Transcribe WAV, MP3 or FLAC with a pulled model (no daemon)")
    )]
    Run { model: String, file: PathBuf },
    /// Print per-frame speech probabilities for a WAV file (Silero VAD, CPU, no daemon)
    Vad {
        /// Silero VAD v6 ONNX model file
        #[arg(long)]
        model: PathBuf,
        /// ONNX Runtime library (omit to use the managed runtime)
        #[arg(long)]
        runtime: Option<PathBuf>,
        /// WAV file (8–192 kHz, mono or multichannel; resampled to 16 kHz mono)
        #[arg(long)]
        wav: PathBuf,
    },
    /// Time /v1/audio/transcriptions on a running daemon (p50/p90/p95)
    Bench {
        /// WAV file to upload (8–192 kHz, mono or multichannel; resampled to 16 kHz mono)
        #[arg(long)]
        wav: PathBuf,
        /// Timed requests after one warm-up request
        #[arg(short = 'n', long, default_value_t = 10)]
        runs: usize,
        /// Model reference (default: the daemon's routing default)
        #[arg(long, default_value = "")]
        model: String,
    },
}

fn main() {
    let cli = Cli::parse();
    let serving = matches!(cli.cmd, None | Some(Cmd::Serve { .. }));
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                if serving {
                    "info".into()
                } else {
                    "warn".into()
                }
            }),
        )
        .with_writer(std::io::stderr)
        .init();

    let result = match cli.cmd.unwrap_or(Cmd::Serve {
        profile: Profile::Desktop,
        bind: None,
    }) {
        Cmd::Serve { profile, bind } => tokio::runtime::Runtime::new()
            .map_err(Into::into)
            .and_then(|rt| rt.block_on(melstride::serve::run(profile, bind))),
        Cmd::Backend { command } => backend::command(command),
        Cmd::Pull { model } => pull(&model),
        Cmd::Ls => ls(),
        Cmd::Ps => ps(),
        Cmd::Rm { model } => rm(&model),
        Cmd::Run { model, file } => run(&model, &file),
        Cmd::Vad {
            model,
            runtime,
            wav,
        } => vad(&model, runtime.as_deref(), &wav),
        Cmd::Bench { wav, runs, model } => bench(&wav, runs, &model),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn base_url() -> String {
    format!(
        "http://127.0.0.1:{}",
        MelstrideConfig::load_or_default().daemon.port
    )
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .build()
        .into()
}

/// `true` if a daemon answers on the configured port.
fn daemon_up() -> bool {
    agent()
        .get(format!("{}/healthz", base_url()))
        .config()
        .timeout_global(Some(std::time::Duration::from_millis(300)))
        .build()
        .call()
        .is_ok_and(|r| r.status() == 200)
}

fn error_of(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.get("error").map(|e| e.to_string()))
        .unwrap_or_else(|| body.to_string())
}

fn pull(model: &str) -> Res {
    let registry = ModelRegistry::with_default_models();
    let info = registry.resolve(model)?;
    backend::for_model(info.runtime)?;
    if daemon_up() {
        let resp = agent()
            .post(format!("{}/api/pull", base_url()))
            .send_json(serde_json::json!({ "model": info.reference }))?;
        let ok = resp.status() == 200;
        let mut failed = None;
        for line in BufReader::new(resp.into_body().into_reader()).lines() {
            let line = line?;
            if !ok {
                return Err(error_of(&line).into());
            }
            let v: Value = serde_json::from_str(&line)?;
            if let Some(e) = v.get("error").and_then(Value::as_str) {
                failed = Some(e.to_string());
            } else if let (Some(done), Some(total)) = (v["completed"].as_u64(), v["total"].as_u64())
            {
                progress(done, total);
            } else if let Some(s) = v["status"].as_str() {
                eprintln!("\r{s:<60}");
            }
        }
        return failed.map_or(Ok(()), |e| Err(e.into()));
    }
    let dm = DownloadManager::with_default_dir()?;
    if dm.is_downloaded(info) {
        eprintln!("verifying sha256 digest");
        if dm.verify(info).is_ok() {
            eprintln!("{} is up to date", info.reference);
            return Ok(());
        }
        dm.delete(info)?;
    }
    eprintln!(
        "pulling {} ({}, {})",
        info.reference,
        mb(info.size_bytes),
        info.license
    );
    let last = std::sync::Mutex::new(Instant::now());
    dm.download(
        info,
        Some(Box::new(move |done, total| {
            let mut last = last.lock().unwrap();
            if last.elapsed().as_millis() >= 200 {
                *last = Instant::now();
                progress(done, total.unwrap_or(0));
            }
        })),
    )?;
    eprintln!("\rsuccess: {} verified{:<30}", info.reference, "");
    Ok(())
}

fn progress(done: u64, total: u64) {
    let pct = (u128::from(done) * 100)
        .checked_div(u128::from(total))
        .unwrap_or_default();
    eprint!("\r{pct:>3}%  {} / {}   ", mb(done), mb(total));
    let _ = std::io::stderr().flush();
}

fn mb(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{} MB", bytes / 1_000_000)
    }
}

/// `ls | head` closes the pipe early: that is a normal stop, not an error.
/// Any other failure still propagates.
fn ls() -> Res {
    let mut out = std::io::stdout().lock();
    match list_models(&mut out).and_then(|()| out.flush().map_err(Into::into)) {
        Err(e)
            if e.downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe) =>
        {
            Ok(())
        }
        r => r,
    }
}

fn list_models(out: &mut impl Write) -> Res {
    let registry = ModelRegistry::with_default_models();
    let dm = DownloadManager::with_default_dir()?;
    let hw = HardwareProfiler::detect();
    let cores = match (hw.p_cores, hw.e_cores) {
        (Some(p), Some(e)) => format!("{p}P+{e}E cores"),
        _ => format!("{} cores", hw.physical_cores),
    };
    writeln!(
        out,
        "hardware: {} ({cores}, {}), {} GB RAM, GPU: {} — tier {} (fingerprint {})",
        hw.cpu_model,
        hw.isa.join(" "),
        (hw.total_ram_mb + 512) / 1024,
        if hw.gpus.is_empty() {
            "none".to_string()
        } else {
            hw.gpus
                .iter()
                .map(|g| g.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        },
        hw.tier(),
        hw.fingerprint(),
    )?;
    writeln!(
        out,
        "\n{:<24} {:<11} {:>9}  {:<5} {:<9} {:<28} STATUS",
        "MODEL", "CAPABILITY", "SIZE", "TIER", "FIT", "LICENCE"
    )?;
    for m in registry.all() {
        let status = match dm.status(m) {
            DownloadStatus::Completed => "pulled".to_string(),
            DownloadStatus::InProgress { downloaded, .. } => {
                format!("partial {}%", downloaded * 100 / m.size_bytes.max(1))
            }
            _ => String::new(),
        };
        let status = if registry.is_experimental(m) {
            format!("experimental {status}").trim_end().to_string()
        } else {
            status
        };
        let fit = match registry.recommend(m, &hw) {
            RecommendationTier::Recommended => "good",
            RecommendationTier::Possible if registry.is_experimental(m) => "opt-in",
            RecommendationTier::Possible => "slow",
            RecommendationTier::CloudOnly => "too big",
        };
        writeln!(
            out,
            "{:<24} {:<11} {:>9}  {:<5} {:<9} {:<28} {status}",
            m.reference,
            serde_json::to_value(m.kind)?.as_str().unwrap_or_default(),
            mb(m.size_bytes),
            m.min_tier,
            fit,
            m.license,
        )?;
    }
    Ok(())
}

fn ps() -> Res {
    let resp = agent()
        .get(format!("{}/api/ps", base_url()))
        .call()
        .map_err(|e| format!("melstride is not running ({e}); start it with `melstride serve`"))?;
    let v: Value = serde_json::from_str(&resp.into_body().read_to_string()?)?;
    println!(
        "{:<24} {:>9} {:<8} {:>7} {:<7} EXPIRES",
        "MODEL", "SIZE", "BACKEND", "PID", "IN USE"
    );
    for m in v["models"].as_array().into_iter().flatten() {
        let backend = m["backend"].as_str().unwrap_or("in-proc");
        let pid = m["pid"]
            .as_u64()
            .map_or_else(|| "-".to_string(), |p| p.to_string());
        println!(
            "{:<24} {:>9} {:<8} {:>7} {:<7} {}",
            m["name"].as_str().unwrap_or_default(),
            mb(m["size"].as_u64().unwrap_or(0)),
            backend,
            pid,
            m["in_use"].as_bool().unwrap_or(false),
            m["expires_at"].as_str().unwrap_or("never"),
        );
    }
    Ok(())
}

fn rm(model: &str) -> Res {
    let registry = ModelRegistry::with_default_models();
    let info = registry.resolve(model)?;
    if daemon_up() {
        let resp = agent()
            .delete(format!("{}/api/delete", base_url()))
            .force_send_body()
            .send_json(serde_json::json!({ "model": info.reference }))?;
        if resp.status() != 200 {
            return Err(error_of(&resp.into_body().read_to_string()?).into());
        }
    } else {
        let dm = DownloadManager::with_default_dir()?;
        if dm.status(info) == DownloadStatus::Pending {
            return Err(format!("{} is not pulled", info.reference).into());
        }
        dm.delete(info)?;
    }
    println!("deleted {}", info.reference);
    Ok(())
}

/// Reject unusable audio before any runner is provisioned.
fn require_audio(audio: &melstride_core::AudioBuffer) -> Res {
    if audio.is_empty() {
        return Err("audio file has no samples".into());
    }
    if !audio.samples.iter().all(|s| s.is_finite()) {
        return Err("audio file contains non-finite samples".into());
    }
    Ok(())
}

/// Reject a missing or non-regular file before any runner is provisioned.
fn require_file(path: &Path, what: &str) -> Res {
    let meta = std::fs::metadata(path).map_err(|e| format!("{what} {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{what} {} is not a regular file", path.display()).into());
    }
    Ok(())
}

/// Reject an unknown, non-transcription or uninstalled model before any runner is provisioned.
fn require_local_model(model: &str) -> Res {
    let registry = ModelRegistry::with_default_models();
    let info = registry.resolve(model)?;
    if info.runtime != melstride_models::ModelRuntime::TranscribeCpp {
        return Err(format!("{} is not a local transcription model", info.reference).into());
    }
    let dm = DownloadManager::with_default_dir().map_err(|e| e.to_string())?;
    if !dm.is_downloaded(info) {
        return Err(format!("model not installed. Run melstride pull {}", info.reference).into());
    }
    Ok(())
}

fn load_input(
    file: &std::path::Path,
) -> Result<melstride_core::AudioBuffer, Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(feature = "formats")]
    if file
        .extension()
        .and_then(|x| x.to_str())
        .is_some_and(|x| x.eq_ignore_ascii_case("mp3") || x.eq_ignore_ascii_case("flac"))
    {
        use std::io::Read;
        const LIMIT: u64 = 128 * 1024 * 1024;
        let mut bytes = Vec::new();
        std::fs::File::open(file)?
            .take(LIMIT + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > LIMIT {
            return Err("compressed file exceeds 128 MiB".into());
        }
        return Ok(melstride_audio::decode_compressed(bytes)?);
    }
    Ok(melstride_audio::load_wav(file)?)
}

fn run(model: &str, file: &std::path::Path) -> Res {
    require_local_model(model)?;
    let audio = load_input(file)?;
    require_audio(&audio)?;
    let transcribe_backend = backend::active_transcribe_backend()?;
    backend::ensure(transcribe_backend, backend::Mode::Inference)?;
    let audio_secs = audio.duration_secs();
    let rt = tokio::runtime::Runtime::new()?;
    let ms = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64() * 1000.0;
    let t0 = Instant::now();
    let (load_ms, transcribe_ms, t) = rt.block_on(async {
        let runner = melstride::LocalTranscriber::load(model).await?;
        let t1 = Instant::now();
        let t = runner.transcribe(audio).await?;
        let t2 = Instant::now();
        drop(runner);
        Ok::<_, melstride_core::MelstrideError>((ms(t0, t1), ms(t1, t2), t))
    })?;
    println!("{}", t.text.trim());
    if let Some(rt) = t.timings {
        eprintln!(
            "load {:.0} ms, transcribe {:.0} ms (mel {:.1}, encode {:.1}, decode {:.1} ms; {:.1}s audio)",
            load_ms, transcribe_ms, rt.mel_ms, rt.encode_ms, rt.decode_ms, audio_secs
        );
    } else {
        eprintln!(
            "load {:.0} ms, transcribe {:.0} ms ({:.1}s audio)",
            load_ms, transcribe_ms, audio_secs
        );
    }
    Ok(())
}

fn vad(model: &Path, runtime: Option<&Path>, wav: &Path) -> Res {
    require_file(model, "VAD model")?;
    if let Some(path) = runtime {
        require_file(path, "ONNX Runtime library")?;
    }
    let audio = melstride_audio::load_wav(wav)?;
    require_audio(&audio)?;
    // Same limit as `LocalVad::analyze`, checked here before provisioning.
    if audio.samples.len() > 600 * audio.sample_rate as usize {
        return Err("audio too long for VAD (maximum is 600 seconds)".into());
    }
    backend::ensure(backend::Backend::Onnx, backend::Mode::Inference)?;
    let managed;
    let runtime = match runtime {
        Some(path) => path,
        None => {
            managed = backend::onnx_runtime()?;
            &managed
        }
    };
    let duration_samples = audio.samples.len();
    let probabilities = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async {
            melstride::LocalVad::load(model, runtime)
                .await?
                .analyze(audio)
                .await
        })?;
    let mut out = std::io::stdout().lock();
    serde_json::to_writer(
        &mut out,
        &VadReport {
            frame_ms: 32,
            duration_samples,
            probabilities,
        },
    )?;
    writeln!(out)?;
    Ok(())
}

#[derive(serde::Serialize)]
struct VadReport {
    frame_ms: u32,
    duration_samples: usize,
    probabilities: Vec<f32>,
}

struct BenchSample {
    load: f64,
    queue: f64,
    ipc: Option<f64>,
    prep: Option<f64>,
    mel: Option<f64>,
    encode: Option<f64>,
    decode: Option<f64>,
    asr: f64,
    round_trip: f64,
}

impl BenchSample {
    fn from_timing(server_timing: &str, round_trip: f64) -> Self {
        let stage = |name: &str| -> Option<f64> {
            server_timing
                .split(',')
                .find_map(|p| p.trim().strip_prefix(name)?.strip_prefix(";dur="))
                .and_then(|d| d.parse().ok())
        };
        Self {
            load: stage("load").unwrap_or(f64::NAN),
            queue: stage("queue").unwrap_or(f64::NAN),
            ipc: stage("ipc"),
            prep: stage("prep"),
            mel: stage("mel"),
            encode: stage("encode"),
            decode: stage("decode"),
            asr: stage("asr").unwrap_or(f64::NAN),
            round_trip,
        }
    }

    fn has_runner_stages(&self) -> bool {
        self.ipc.is_some() && self.mel.is_some() && self.encode.is_some() && self.decode.is_some()
    }

    /// `round trip - (prep + mel + encode + decode)` when runner timings are present.
    fn engine_overhead(&self) -> Option<f64> {
        let compute = self.prep.unwrap_or(0.0) + self.mel? + self.encode? + self.decode?;
        Some((self.round_trip - compute).max(0.0))
    }
}

fn bench(wav: &std::path::Path, runs: usize, model: &str) -> Res {
    let bytes = std::fs::read(wav)?;
    let secs = melstride_audio::load_wav(wav)?.duration_secs();
    let boundary = "melstride-bench-7f3a9c";
    let mut body = Vec::new();
    write!(
        body,
        "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
         --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\
         Content-Type: audio/wav\r\n\r\n"
    )?;
    body.extend_from_slice(&bytes);
    write!(body, "\r\n--{boundary}--\r\n")?;

    let url = format!("{}/v1/audio/transcriptions", base_url());
    let call = || -> Result<(BenchSample, String), Box<dyn std::error::Error + Send + Sync>> {
        let t0 = Instant::now();
        let resp = agent()
            .post(&url)
            .header(
                "Content-Type",
                &format!("multipart/form-data; boundary={boundary}"),
            )
            .send(&body[..])
            .map_err(|e| format!("{e} — is `melstride serve` running?"))?;
        let status = resp.status();
        let timing = resp
            .headers()
            .get("server-timing")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_string();
        let text = resp.into_body().read_to_string()?;
        if status != 200 {
            return Err(error_of(&text).into());
        }
        let rt = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((BenchSample::from_timing(&timing, rt), text))
    };

    let (cold, text) = call()?; // warm-up: loads the model unless already resident
    println!(
        "bench: {} ({secs:.1}s audio), {runs} runs + 1 warm-up",
        wav.display()
    );
    let text: Value = serde_json::from_str(&text)?;
    println!(
        "warm-up: {} words",
        text["text"]
            .as_str()
            .unwrap_or_default()
            .split_whitespace()
            .count()
    );
    if cold.has_runner_stages() {
        let prep_part = cold
            .prep
            .map(|p| format!("prep {p:.2} ms, "))
            .unwrap_or_default();
        println!(
            "first request: load {:.1} ms, ipc {:.2} ms, {prep_part}mel {:.2} ms, encode {:.1} ms, \
             decode {:.1} ms, asr {:.1} ms, round trip {:.1} ms",
            cold.load,
            cold.ipc.unwrap_or(f64::NAN),
            cold.mel.unwrap_or(f64::NAN),
            cold.encode.unwrap_or(f64::NAN),
            cold.decode.unwrap_or(f64::NAN),
            cold.asr,
            cold.round_trip
        );
    } else {
        println!(
            "first request: load {:.1} ms, asr {:.1} ms, round trip {:.1} ms",
            cold.load, cold.asr, cold.round_trip
        );
    }

    let mut samples = Vec::with_capacity(runs.max(1));
    for _ in 0..runs.max(1) {
        let (s, _) = call()?;
        samples.push(s);
    }
    let has_runner = samples.iter().all(BenchSample::has_runner_stages);
    let has_prep = samples.iter().all(|s| s.prep.is_some());

    println!(
        "\n{:<24} {:>9} {:>9} {:>9} {:>10}",
        "stage", "p50 ms", "p90 ms", "p95 ms", "budget ms"
    );

    enum Budget {
        None,
        P50(f64),
        P95(f64),
    }

    let print_row = |name: &str, mut vals: Vec<f64>, budget: Budget| {
        vals.sort_by(f64::total_cmp);
        let p50 = percentile(&vals, 50.0);
        let p90 = percentile(&vals, 90.0);
        let p95 = percentile(&vals, 95.0);
        let budget_str = match budget {
            Budget::None => "-".to_string(),
            Budget::P50(b) => format!("{b:.0}{}", if p50 > b { " OVER" } else { "" }),
            Budget::P95(b) => format!("{b:.0}{}", if p95 > b { " OVER" } else { "" }),
        };
        println!(
            "{name:<24} {:>9.2} {:>9.2} {:>9.2} {budget_str:>10}",
            p50, p90, p95
        );
    };

    print_row(
        "load (resident)",
        samples.iter().map(|s| s.load).collect(),
        Budget::None,
    );
    print_row(
        "queue",
        samples.iter().map(|s| s.queue).collect(),
        Budget::None,
    );
    if has_runner {
        print_row(
            "ipc",
            samples.iter().filter_map(|s| s.ipc).collect(),
            Budget::P50(1.0),
        );
        if has_prep {
            print_row(
                "prep (graph setup)",
                samples.iter().filter_map(|s| s.prep).collect(),
                Budget::None,
            );
        }
        print_row(
            "mel",
            samples.iter().filter_map(|s| s.mel).collect(),
            Budget::None,
        );
        print_row(
            "encode",
            samples.iter().filter_map(|s| s.encode).collect(),
            Budget::None,
        );
        print_row(
            "decode",
            samples.iter().filter_map(|s| s.decode).collect(),
            Budget::None,
        );
    }
    print_row(
        "asr",
        samples.iter().map(|s| s.asr).collect(),
        Budget::P95(150.0),
    );
    print_row(
        "http round trip",
        samples.iter().map(|s| s.round_trip).collect(),
        Budget::None,
    );

    if has_runner {
        let mut overhead: Vec<f64> = samples
            .iter()
            .filter_map(BenchSample::engine_overhead)
            .collect();
        overhead.sort_by(f64::total_cmp);
        let p50 = percentile(&overhead, 50.0);
        let p90 = percentile(&overhead, 90.0);
        let status = if p50 > 5.0 { " OVER" } else { " OK" };
        let formula = if has_prep {
            "round trip - (prep + mel + encode + decode)"
        } else {
            "round trip - (mel + encode + decode)"
        };
        println!(
            "\nengine overhead = {formula}: \
             p50 {p50:.2} ms, p90 {p90:.2} ms (budget: p50 <= 5 ms{status})"
        );
    } else {
        let mut overhead: Vec<f64> = samples
            .iter()
            .map(|s| (s.round_trip - s.asr).max(0.0))
            .collect();
        overhead.sort_by(f64::total_cmp);
        let p50 = percentile(&overhead, 50.0);
        let p90 = percentile(&overhead, 90.0);
        let status = if p50 > 5.0 { " OVER" } else { " OK" };
        println!(
            "\nengine overhead = round trip - asr: \
             p50 {p50:.2} ms, p90 {p90:.2} ms (budget: p50 <= 5 ms{status})"
        );
    }

    println!(
        "\nbudget: docs/RUNNER.md (engine overhead p50 <= 5 ms, ipc p50 <= 1 ms); \
         docs/ROADMAP.md (release->text <= 150 ms needs Phase 6 chunked ASR)."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vad_command_parses_required_paths() {
        let cli = Cli::try_parse_from([
            "melstride",
            "vad",
            "--model",
            "silero_vad.onnx",
            "--runtime",
            "/opt/ort/libonnxruntime.so",
            "--wav",
            "speech.wav",
        ])
        .unwrap();
        match cli.cmd {
            Some(Cmd::Vad {
                model,
                runtime,
                wav,
            }) => {
                assert_eq!(model, PathBuf::from("silero_vad.onnx"));
                assert_eq!(runtime, Some(PathBuf::from("/opt/ort/libonnxruntime.so")));
                assert_eq!(wav, PathBuf::from("speech.wav"));
            }
            _ => panic!("expected vad subcommand"),
        }

        assert!(
            Cli::try_parse_from(["melstride", "vad", "--model", "vad.onnx", "--wav", "a.wav"])
                .is_ok()
        );
        for missing in ["--model", "--wav"] {
            let mut args = vec!["melstride", "vad"];
            for flag in ["--model", "--runtime", "--wav"] {
                if flag != missing {
                    args.extend([flag, "x"]);
                }
            }
            assert!(
                Cli::try_parse_from(args).is_err(),
                "{missing} must be required"
            );
        }
        assert!(Cli::try_parse_from(["melstride", "vad", "x.wav"]).is_err());
    }

    #[test]
    fn vad_report_is_compact_json() {
        let out = serde_json::to_string(&VadReport {
            frame_ms: 32,
            duration_samples: 1000,
            probabilities: vec![0.25, 0.5],
        })
        .unwrap();
        assert!(!out.contains(char::is_whitespace), "{out}");
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(
            v,
            serde_json::json!({"frame_ms": 32, "duration_samples": 1000, "probabilities": [0.25, 0.5]})
        );
    }

    #[test]
    fn bench_sample_parses_runner_and_whisper_headers() {
        let s = BenchSample::from_timing(
            "load;dur=0.00, queue;dur=0.01, ipc;dur=0.45, prep;dur=5.20, mel;dur=2.10, encode;dur=640.30, decode;dur=71.00, asr;dur=719.05",
            720.40,
        );
        assert!(s.has_runner_stages());
        assert!((s.ipc.unwrap() - 0.45).abs() < 1e-6);
        assert!((s.prep.unwrap() - 5.20).abs() < 1e-6);
        assert!((s.mel.unwrap() - 2.10).abs() < 1e-6);
        assert!((s.encode.unwrap() - 640.30).abs() < 1e-6);
        assert!((s.decode.unwrap() - 71.00).abs() < 1e-6);
        // 720.40 - (5.20 + 2.10 + 640.30 + 71.00) = 1.80
        assert!((s.engine_overhead().unwrap() - 1.80).abs() < 1e-6);

        let w = BenchSample::from_timing("load;dur=0.0, queue;dur=0.0, asr;dur=1250.0", 1251.5);
        assert!(!w.has_runner_stages());
        assert!(w.engine_overhead().is_none());
    }

    #[test]
    fn backend_install_parses_transcribe_and_transcribe_vulkan() {
        for (arg, expected) in [
            ("transcribe", backend::Backend::Transcribe),
            ("transcribe-vulkan", backend::Backend::TranscribeVulkan),
            ("llama", backend::Backend::Llama),
            ("onnx", backend::Backend::Onnx),
            ("onnxruntime", backend::Backend::OnnxRuntime),
        ] {
            let cli = Cli::try_parse_from(["melstride", "backend", "install", arg]).unwrap();
            match cli.cmd {
                Some(Cmd::Backend {
                    command: backend::Command::Install { backend },
                }) => assert_eq!(backend, expected),
                _ => panic!("expected backend install {arg}"),
            }
        }
    }
}
