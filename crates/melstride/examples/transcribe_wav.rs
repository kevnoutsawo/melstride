//! Transcribe one or more local WAV files with [`melstride::LocalTranscriber`].
//!
//! Prerequisites:
//! 1. Pull a model (for example `melstride pull whisper:tiny`).
//! 2. Make `melstride-runner-transcribe` available in `[daemon] runner_dir`,
//!    the managed runner directory, or alongside this executable.
//!
//! Usage:
//! ```sh
//! cargo run --example transcribe_wav -- [--model whisper:tiny] speech.wav [more.wav ...]
//! ```

use std::path::PathBuf;
use std::process::ExitCode;

#[tokio::main]
async fn main() -> ExitCode {
    if let Err(err) = run().await {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut model = String::from("whisper:tiny");
    let mut files = Vec::new();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => {
                model = args.next().ok_or("missing model reference after --model")?;
            }
            "-h" | "--help" => {
                eprintln!("Usage: transcribe_wav [--model <name:tag>] <file.wav> [more.wav ...]");
                return Ok(());
            }
            _ => files.push(PathBuf::from(arg)),
        }
    }

    if files.is_empty() {
        return Err(
            "expected at least one WAV file (usage: transcribe_wav [--model <name:tag>] <file.wav> ...)"
                .into(),
        );
    }

    // Load once and reuse the handle across clips to keep the model warm.
    let transcriber = melstride::LocalTranscriber::load(&model).await?;

    for path in &files {
        let transcript = transcriber.transcribe_wav(path).await?;
        if files.len() > 1 {
            println!("{}: {}", path.display(), transcript.text);
        } else {
            println!("{}", transcript.text);
        }
    }

    Ok(())
}
