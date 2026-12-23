use std::process::ExitCode;

#[cfg(any(debug_assertions, feature = "llama-cpp"))]
mod engine;

#[cfg(any(debug_assertions, feature = "llama-cpp"))]
fn main() -> ExitCode {
    engine::run()
}

#[cfg(not(any(debug_assertions, feature = "llama-cpp")))]
fn main() -> ExitCode {
    eprintln!("Build melstride-runner-llama with --features llama-cpp to enable local chat.");
    ExitCode::FAILURE
}
