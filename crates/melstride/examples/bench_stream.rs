//! Offline reference vs. paced 80 ms streaming on one `RunnerTranscriber`. Never prints transcript text.
//!
//! ```sh
//! cargo run --release -p melstride --example bench_stream -- whisper:tiny speech.wav
//! ```
//! Needs the model installed (`melstride pull <model>`) and `melstride-runner-transcribe` built.

use std::error::Error;
use std::path::Path;
use std::time::Duration;

use melstride::runner::{RunnerTranscriber, resolve_transcribe_runner, runner_binary_path};
use melstride_core::MelstrideConfig;
use melstride_core::capability::{Transcribe, TranscribeSession, TranscriptEvent};
use melstride_models::{DownloadManager, HardwareProfiler, ModelRegistry, ModelRuntime};
use tokio::time::{Instant, sleep_until, timeout};

const CHUNK_MS: usize = 80;

#[tokio::main]
async fn main() -> std::process::ExitCode {
    match run().await {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(model), Some(wav), None) = (args.next(), args.next(), args.next()) else {
        return Err("usage: bench_stream <model-ref> <file.wav>".into());
    };
    let audio = melstride_audio::load_wav(Path::new(&wav))?;
    if audio.is_empty() {
        return Err("WAV has no samples".into());
    }
    let secs = audio.samples.len() as f64 / f64::from(audio.sample_rate.max(1));
    let limit = Duration::from_secs_f64(secs * 2.0 + 60.0);

    let info = ModelRegistry::with_default_models()
        .resolve(&model)?
        .clone();
    if info.runtime != ModelRuntime::TranscribeCpp {
        return Err(format!("{} is not a local transcription model", info.reference).into());
    }
    let dm = DownloadManager::with_default_dir()?;
    if !dm.is_downloaded(&info) {
        return Err(format!(
            "model not installed; run `melstride pull {}`",
            info.reference
        )
        .into());
    }
    let cfg = MelstrideConfig::load()?;
    let mut opts = melstride::serve::runner_spawn_options(&cfg, &HardwareProfiler::detect())?;
    let active_bin = resolve_transcribe_runner(&opts.backend)?.bin_name();
    if opts.runner_dir.is_none() && runner_binary_path(None, active_bin).is_err() {
        // `cargo run --example` puts this exe in target/<profile>/examples/, the runner one level up.
        opts.runner_dir = std::env::current_exe()?
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf);
    }
    let language = match cfg.general.language.as_str() {
        "" | "auto" => None,
        tag => Some(tag.to_owned()),
    };
    let t = RunnerTranscriber::spawn(&info, &dm.model_path(&info), language, &opts).await?;

    // Offline reference on the same runner.
    let t0 = Instant::now();
    let offline = timeout(limit, t.transcribe(audio.clone(), None)).await??;
    let inference = t0.elapsed();

    // Paced streaming: each chunk is sent when its audio has "played" (the short last chunk too).
    let TranscribeSession {
        audio: tx,
        mut events,
    } = t.start_session();
    let rate = f64::from(audio.sample_rate.max(1));
    let n = (audio.sample_rate as usize * CHUNK_MS / 1000).max(1);
    let samples = &audio.samples;
    let start = Instant::now();
    let send = async move {
        let mut end = 0;
        for c in samples.chunks(n) {
            end += c.len();
            sleep_until(start + Duration::from_secs_f64(end as f64 / rate)).await;
            tx.send(c.to_vec())
                .await
                .map_err(|_| "session closed its audio input early")?;
        }
        Ok::<_, Box<dyn Error>>(Instant::now()) // tx drops here: end of input
    };
    let recv = async {
        let (mut partials, mut first, mut text, mut done) = (0usize, None, String::new(), None);
        while let Some(ev) = events.recv().await {
            match ev? {
                TranscriptEvent::Partial(p) => {
                    partials += 1;
                    if first.is_none() && !p.trim().is_empty() {
                        first = Some(start.elapsed());
                    }
                }
                TranscriptEvent::Final(seg) => {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(seg.text.trim());
                    done = Some(Instant::now());
                }
            }
        }
        Ok::<_, Box<dyn Error>>((partials, first, text, done))
    };
    let (last_send, (partials, first, text, done)) =
        timeout(limit, async { tokio::try_join!(send, recv) }).await??;

    let done = done
        .filter(|_| !text.is_empty())
        .ok_or("streaming produced no nonempty final")?;
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    println!("audio_s: {secs:.2}");
    println!("offline_inference_ms: {:.0}", ms(inference));
    match first {
        Some(d) => println!("first_nonempty_partial_ms: {:.0}", ms(d)),
        None => println!("first_nonempty_partial_ms: none"),
    }
    println!("partials: {partials}");
    println!(
        "last_send_to_final_ms: {:.0}",
        ms(done.saturating_duration_since(last_send))
    );
    println!("final_nonempty: true");
    println!("equals_offline: {}", text.trim() == offline.text.trim());
    Ok(())
}
