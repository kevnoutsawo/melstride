//! CLI-only provisioning. The daemon and library never fetch executable code.
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;

use melstride::runner_process::{managed_runner_dir, runner_binary_path};
use melstride_core::MelstrideConfig;
use melstride_models::{ModelRuntime, compute_sha256};
use serde::Deserialize;

use super::Res;

#[derive(clap::Subcommand)]
pub enum Command {
    /// Show runner locations and executable sizes for this engine version.
    List,
    /// Install a pinned runner from the embedded or configured catalog.
    Install { backend: Backend },
}

#[derive(Clone, Copy, clap::ValueEnum)]
pub enum Backend {
    Transcribe,
    Llama,
    Onnx,
}

impl Backend {
    fn key(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Llama => "llama",
            Self::Onnx => "onnx",
        }
    }
    fn binary(self) -> String {
        format!("melstride-runner-{}", self.key())
    }
    fn override_dir(self) -> io::Result<Option<PathBuf>> {
        if matches!(self, Self::Onnx) {
            // LocalVad accepts explicit paths and does not read daemon config.
            return Ok(None);
        }
        let cfg = MelstrideConfig::load()?;
        let dir = cfg.daemon.runner_dir.trim();
        Ok((!dir.is_empty()).then(|| PathBuf::from(dir)))
    }
}

pub fn command(cmd: Command) -> Res {
    match cmd {
        Command::List => {
            println!(
                "Melstride {} ({}/{})",
                env!("CARGO_PKG_VERSION"),
                std::env::consts::OS,
                std::env::consts::ARCH
            );
            for b in [Backend::Transcribe, Backend::Llama, Backend::Onnx] {
                match runner_binary_path(b.override_dir()?.as_deref(), &b.binary()) {
                    Ok(path) => println!(
                        "{}  {} bytes  {}",
                        b.key(),
                        path.metadata()?.len(),
                        path.display()
                    ),
                    Err(_) => println!("{}  missing", b.key()),
                }
            }
            let lib = runtime_path()?;
            if lib.is_file() {
                println!(
                    "onnxruntime  {} bytes  {}",
                    lib.metadata()?.len(),
                    lib.display()
                );
            }
            Ok(())
        }
        Command::Install { backend } => ensure(backend, true),
    }
}

pub fn for_model(runtime: ModelRuntime) -> Res {
    match runtime {
        ModelRuntime::TranscribeCpp => ensure(Backend::Transcribe, false),
        ModelRuntime::LlamaCpp => ensure(Backend::Llama, false),
        ModelRuntime::WhisperCpp => Err("legacy whisper.cpp is unsupported".into()),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    engine: String,
    os: String,
    arch: String,
    runners: BTreeMap<String, Package>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Package {
    source: String,
    sha256: String,
    bytes: u64,
}

// Release builds pin reviewed HTTPS sources and digests in the executable.
// No remotely fetched metadata is needed to authorize a download.
const BUILTIN: &str = include_str!("../backends.json");

impl Catalog {
    fn matches_host(&self) -> bool {
        self.engine == env!("CARGO_PKG_VERSION")
            && self.os == std::env::consts::OS
            && self.arch == std::env::consts::ARCH
    }
}

fn catalog() -> Result<Option<Catalog>, Box<dyn std::error::Error + Send + Sync>> {
    if let Some(path) = std::env::var_os("MELSTRIDE_BACKEND_CATALOG") {
        let path = PathBuf::from(path);
        if !path.is_absolute() {
            return Err("backend catalog path must be absolute".into());
        }
        let local: Catalog = serde_json::from_reader(File::open(path)?)?;
        if !local.matches_host() {
            return Err(
                "backend catalog does not match this engine version, OS and architecture".into(),
            );
        }
        return Ok(Some(local));
    }
    Ok(bundled_catalog(BUILTIN)?)
}

fn bundled_catalog(json: &str) -> serde_json::Result<Option<Catalog>> {
    let releases: Vec<Catalog> = serde_json::from_str(json)?;
    Ok(releases.into_iter().find(Catalog::matches_host))
}

pub fn ensure(backend: Backend, explicit: bool) -> Res {
    if !explicit
        && std::env::var_os("MELSTRIDE_BACKEND_CATALOG").is_none()
        && bundled_catalog(BUILTIN)?.is_none()
    {
        return Ok(());
    }
    let dir = backend.override_dir()?;
    let name = backend.binary();
    let found = runner_binary_path(dir.as_deref(), &name);
    if dir.is_some() {
        found?;
        return Ok(());
    }
    if !explicit && found.is_ok() {
        return Ok(());
    }
    let target = managed_runner_dir()?.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    provision(backend.key(), &target, explicit)
}

fn runtime_path() -> Result<PathBuf, melstride::MelstrideError> {
    use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
    Ok(managed_runner_dir()?.join(format!("{DLL_PREFIX}onnxruntime{DLL_SUFFIX}")))
}

pub fn onnx_runtime() -> Result<PathBuf, Box<dyn std::error::Error + Send + Sync>> {
    let path = runtime_path()?;
    if !path.is_file() {
        provision("onnxruntime", &path, true)?;
    }
    Ok(path)
}

fn provision(key: &str, target: &Path, required: bool) -> Res {
    let Some(catalog) = catalog()? else {
        if required {
            return Err(format!("no bundled {key} package for this platform; build from source or set MELSTRIDE_BACKEND_CATALOG").into());
        }
        // Allow weights-only pulls on hosts without released packages.
        return Ok(());
    };
    let package = catalog
        .runners
        .get(key)
        .ok_or_else(|| format!("missing {key} package in backend catalog"))?;
    install(package, target)?;
    eprintln!("verified {}", target.display());
    Ok(())
}

fn source(location: &str) -> Result<Box<dyn Read>, Box<dyn std::error::Error + Send + Sync>> {
    if Path::new(location).is_absolute() {
        return Ok(Box::new(File::open(location)?));
    }
    if !location.starts_with("https://") {
        return Err("expected absolute local path or HTTPS URL".into());
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(300)))
        .max_redirects(0)
        .build()
        .into();
    let response = agent.get(location).call()?;
    if response.status() != 200 {
        return Err(format!("runner download returned HTTP {}", response.status()).into());
    }
    Ok(Box::new(response.into_body().into_reader()))
}

fn install(pkg: &Package, target: &Path) -> Res {
    if !(1..=1024 * 1024 * 1024).contains(&pkg.bytes)
        || pkg.sha256.len() != 64
        || !pkg.sha256.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err("invalid runner size or SHA-256".into());
    }
    let dir = target.parent().ok_or("runner directory missing")?;
    fs::create_dir_all(dir)?;
    let lock = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(target.with_extension("lock"))?;
    lock.lock()?;
    if target.try_exists()? {
        if target.metadata()?.len() == pkg.bytes
            && compute_sha256(target)?.eq_ignore_ascii_case(&pkg.sha256)
        {
            return Ok(());
        }
        return Err("installed runner differs from catalog; preserving existing executable".into());
    }
    let temp = target.with_extension("partial");
    if temp.try_exists()? {
        fs::remove_file(&temp)?;
    }
    let mut file = File::create_new(&temp)?;
    let result = (|| -> Res {
        let n = io::copy(&mut source(&pkg.source)?.take(pkg.bytes + 1), &mut file)?;
        file.sync_all()?;
        drop(file);
        if n != pkg.bytes || !compute_sha256(&temp)?.eq_ignore_ascii_case(&pkg.sha256) {
            return Err("runner size or SHA-256 mismatch".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&temp, fs::Permissions::from_mode(0o700))?;
        }
        fs::rename(&temp, target)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    struct Fixture {
        root: PathBuf,
        pkg: Package,
        target: PathBuf,
    }
    impl Fixture {
        fn new(label: &str) -> Self {
            let root = std::env::temp_dir()
                .join(format!("melstride-backend-{label}-{}", std::process::id()));
            fs::create_dir(&root).unwrap();
            let path = root.join("source");
            fs::write(&path, b"test runner").unwrap();
            let pkg = Package {
                source: path.to_str().unwrap().to_owned(),
                sha256: compute_sha256(&path).unwrap(),
                bytes: path.metadata().unwrap().len(),
            };
            let target = root.join("bin/runner");
            Self { root, pkg, target }
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
    #[test]
    fn bundled_catalog_selects_the_current_engine_and_host() {
        let mut entry = serde_json::json!({
            "engine": env!("CARGO_PKG_VERSION"), "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH, "runners": {}
        });
        let host = entry.clone();
        for field in ["engine", "os", "arch"] {
            entry = host.clone();
            entry[field] = "different".into();
            assert!(bundled_catalog(&format!("[{entry}]")).unwrap().is_none());
            assert!(
                bundled_catalog(&format!("[{entry},{host}]"))
                    .unwrap()
                    .is_some()
            );
        }
    }

    #[test]
    fn bundled_packages_use_pinned_https_sources() {
        let releases: Vec<Catalog> = serde_json::from_str(BUILTIN).unwrap();
        for release in releases {
            assert_eq!(release.engine, env!("CARGO_PKG_VERSION"));
            for pkg in release.runners.values() {
                assert!(pkg.source.starts_with("https://"));
                assert!(pkg.bytes > 0);
                assert_eq!(pkg.sha256.len(), 64);
                assert!(pkg.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
    }

    #[test]
    fn concurrent_install_and_offline_reuse() {
        let f = Fixture::new("race");
        let start = Barrier::new(4);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    start.wait();
                    install(&f.pkg, &f.target).unwrap();
                });
            }
        });
        fs::remove_file(&f.pkg.source).unwrap();
        install(&f.pkg, &f.target).unwrap();
        assert_eq!(fs::read(&f.target).unwrap(), b"test runner");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                f.target.metadata().unwrap().permissions().mode() & 0o777,
                0o700
            );
        }
    }
    #[test]
    fn reject_bad_download_and_preserve_prior_install() {
        let mut f = Fixture::new("reject");
        f.pkg.bytes -= 1;
        assert!(install(&f.pkg, &f.target).is_err());
        f.pkg.bytes += 1;
        f.pkg.sha256 = "0".repeat(64);
        assert!(install(&f.pkg, &f.target).is_err());
        assert!(!f.target.exists() && !f.target.with_extension("partial").exists());
        fs::write(&f.target, b"known-good").unwrap();
        assert!(install(&f.pkg, &f.target).is_err());
        assert_eq!(fs::read(&f.target).unwrap(), b"known-good");
    }
    #[test]
    fn forbid_relative_and_plain_http_sources() {
        assert!(source("runner").is_err());
        assert!(source("http://localhost/runner").is_err());
    }
}
