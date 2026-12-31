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

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Backend {
    Transcribe,
    #[value(name = "transcribe-vulkan")]
    TranscribeVulkan,
    Llama,
    Onnx,
    #[value(name = "onnxruntime")]
    OnnxRuntime,
}

impl Backend {
    fn key(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::TranscribeVulkan => "transcribe-vulkan",
            Self::Llama => "llama",
            Self::Onnx => "onnx",
            Self::OnnxRuntime => "onnxruntime",
        }
    }
    fn binary(self) -> String {
        format!("melstride-runner-{}", self.key())
    }
    fn override_dir(self) -> io::Result<Option<PathBuf>> {
        if matches!(self, Self::Onnx | Self::OnnxRuntime) {
            // LocalVad accepts explicit paths and does not read daemon config.
            return Ok(None);
        }
        let cfg = MelstrideConfig::load()?;
        let dir = cfg.daemon.runner_dir.trim();
        Ok((!dir.is_empty()).then(|| PathBuf::from(dir)))
    }
}

fn check_backend_platform(backend: Backend, os: &str) -> Res {
    if backend == Backend::TranscribeVulkan && os == "macos" {
        return Err("transcribe-vulkan is not supported on macOS (CPU-only); \
             supported platforms: linux/windows x86_64"
            .into());
    }
    Ok(())
}

pub fn active_transcribe_backend() -> Result<Backend, Box<dyn std::error::Error + Send + Sync>> {
    let cfg = MelstrideConfig::load()?;
    match melstride::runner::resolve_transcribe_runner(&cfg.daemon.runner_backend)? {
        melstride::runner::TranscribeRunnerSelection::Cpu => Ok(Backend::Transcribe),
        melstride::runner::TranscribeRunnerSelection::Vulkan { .. } => {
            Ok(Backend::TranscribeVulkan)
        }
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
            let mut backends = vec![Backend::Transcribe];
            if cfg!(not(target_os = "macos")) {
                backends.push(Backend::TranscribeVulkan);
            }
            backends.extend([Backend::Llama, Backend::Onnx]);
            for b in backends {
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
        Command::Install { backend } => ensure(backend, Mode::Install),
    }
}

pub fn for_model(runtime: ModelRuntime) -> Res {
    match runtime {
        ModelRuntime::TranscribeCpp => ensure(active_transcribe_backend()?, Mode::Pull),
        ModelRuntime::LlamaCpp => ensure(Backend::Llama, Mode::Pull),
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
    fn matches(&self, engine: &str, os: &str, arch: &str) -> bool {
        self.engine == engine && self.os == os && self.arch == arch
    }
}

// Keep single-platform catalogs compatible with the original local format.
#[derive(Deserialize)]
#[serde(untagged)]
enum CatalogFile {
    One(Catalog),
    Many(Vec<Catalog>),
}

fn select_catalog_for(
    json: &[u8],
    engine: &str,
    os: &str,
    arch: &str,
) -> serde_json::Result<Option<Catalog>> {
    Ok(match serde_json::from_slice(json)? {
        CatalogFile::One(c) => Some(c).filter(|c| c.matches(engine, os, arch)),
        CatalogFile::Many(entries) => entries.into_iter().find(|c| c.matches(engine, os, arch)),
    })
}

fn select_catalog(json: &[u8]) -> serde_json::Result<Option<Catalog>> {
    select_catalog_for(
        json,
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

fn catalog() -> Result<Option<Catalog>, Box<dyn std::error::Error + Send + Sync>> {
    let Some(path) = std::env::var_os("MELSTRIDE_BACKEND_CATALOG").filter(|v| !v.is_empty()) else {
        return Ok(select_catalog(BUILTIN.as_bytes())?);
    };
    let path = PathBuf::from(path);
    if !path.is_absolute() {
        return Err("backend catalog path must be absolute".into());
    }
    let host = select_catalog(&fs::read(path)?)?;
    if host.is_none() {
        return Err(
            "backend catalog does not match this engine version, OS and architecture".into(),
        );
    }
    Ok(host)
}

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    /// Explicitly install or verify the managed package.
    Install,
    /// Weights can be pulled for use on another machine.
    Pull,
    /// Inference requires a usable runner.
    Inference,
}

pub fn ensure(backend: Backend, mode: Mode) -> Res {
    check_backend_platform(backend, std::env::consts::OS)?;
    if matches!(backend, Backend::OnnxRuntime) {
        let target = runtime_path()?;
        if mode != Mode::Install && target.is_file() {
            return Ok(());
        }
        return provision(backend.key(), &target, mode);
    }
    if let Some(dir) = backend.override_dir()? {
        return match mode {
            Mode::Install => Err(format!(
                "runner_dir overrides managed {} installs. Place the runner in {} or clear [daemon] runner_dir.",
                backend.key(),
                dir.display()
            ).into()),
            Mode::Pull => Ok(()),
            Mode::Inference => {
                runner_binary_path(Some(&dir), &backend.binary())?;
                Ok(())
            }
        };
    }
    let name = backend.binary();
    if mode != Mode::Install && runner_binary_path(None, &name).is_ok() {
        return Ok(());
    }
    let target = managed_runner_dir()?.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    provision(backend.key(), &target, mode)
}

fn runtime_path() -> Result<PathBuf, melstride::MelstrideError> {
    use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
    Ok(managed_runner_dir()?.join(format!("{DLL_PREFIX}onnxruntime{DLL_SUFFIX}")))
}

pub fn onnx_runtime() -> Result<PathBuf, Box<dyn std::error::Error + Send + Sync>> {
    ensure(Backend::OnnxRuntime, Mode::Inference)?;
    Ok(runtime_path()?)
}

fn provision(key: &str, target: &Path, mode: Mode) -> Res {
    install_from_catalog(catalog()?.as_ref(), key, target, mode)
}

/// Highest optimized x86-64 psABI level usable here (4 or 3), or 0 for none.
///
/// std's AVX and AVX-512 checks include OSXSAVE and the XCR0 state enabled by the OS.
/// LAHF/SAHF has no stable detection name, but every AVX2 CPU provides it.
#[cfg(target_arch = "x86_64")]
fn x86_64_level() -> u8 {
    let v3 = is_x86_feature_detected!("sse3")
        && is_x86_feature_detected!("ssse3")
        && is_x86_feature_detected!("sse4.1")
        && is_x86_feature_detected!("sse4.2")
        && is_x86_feature_detected!("popcnt")
        && is_x86_feature_detected!("cmpxchg16b")
        && is_x86_feature_detected!("avx")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("lzcnt")
        && is_x86_feature_detected!("movbe");
    let v4 = v3
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512cd")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl");
    match (v4, v3) {
        (true, _) => 4,
        (_, true) => 3,
        _ => 0,
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn x86_64_level() -> u8 {
    0
}

/// Prefer the best optimized transcribe package the CPU supports, then the plain key.
fn select_package<'a>(
    runners: &'a BTreeMap<String, Package>,
    key: &str,
    level: u8,
) -> Option<&'a Package> {
    [(4, "transcribe-x86-64-v4"), (3, "transcribe-x86-64-v3")]
        .into_iter()
        .filter(|&(required, _)| key == "transcribe" && level >= required)
        .find_map(|(_, variant)| runners.get(variant))
        .or_else(|| runners.get(key))
}

fn install_from_catalog(catalog: Option<&Catalog>, key: &str, target: &Path, mode: Mode) -> Res {
    let Some(package) = catalog.and_then(|c| select_package(&c.runners, key, x86_64_level()))
    else {
        if mode == Mode::Pull {
            return Ok(());
        }
        if key == "transcribe-vulkan" {
            return Err(
                "no transcribe-vulkan package for this platform; build from source, \
                 set MELSTRIDE_BACKEND_CATALOG, or unset MELSTRIDE_VULKAN_DEVICE to use CPU"
                    .into(),
            );
        }
        return Err(format!(
            "no {key} package for this platform; build from source or set MELSTRIDE_BACKEND_CATALOG"
        )
        .into());
    };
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
        .https_only(true)
        .max_redirects(5)
        .build()
        .into();
    let response = agent.get(location).call()?;
    if response.status() != 200 {
        return Err(format!("runner download returned HTTP {}", response.status()).into());
    }
    Ok(Box::new(response.into_body().into_reader()))
}

fn adjacent(target: &Path, suffix: &str) -> PathBuf {
    let mut name = target.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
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
        .open(adjacent(target, ".lock"))?;
    lock.lock()?;
    if target.is_symlink() {
        return Err("managed install destination is a symlink".into());
    }
    if target.try_exists()? {
        if target.is_file()
            && target.metadata()?.len() == pkg.bytes
            && compute_sha256(target)?.eq_ignore_ascii_case(&pkg.sha256)
        {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if target.metadata()?.permissions().mode() & 0o100 == 0 {
                    fs::set_permissions(target, fs::Permissions::from_mode(0o700))?;
                }
            }
            return Ok(());
        }
        return Err("installed runner differs from catalog; preserving existing executable".into());
    }
    let temp = adjacent(target, ".partial");
    if let Err(e) = fs::remove_file(&temp)
        && e.kind() != io::ErrorKind::NotFound
    {
        return Err(e.into());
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
        assert!(
            select_catalog(host.to_string().as_bytes())
                .unwrap()
                .is_some()
        );
        for field in ["engine", "os", "arch"] {
            entry = host.clone();
            entry[field] = "different".into();
            assert!(
                select_catalog(format!("[{entry}]").as_bytes())
                    .unwrap()
                    .is_none()
            );
            assert!(
                select_catalog(format!("[{entry},{host}]").as_bytes())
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
    fn absent_package_allows_only_weights_pull() {
        let f = Fixture::new("partial");
        let mut runners = BTreeMap::new();
        runners.insert(
            "transcribe".to_owned(),
            Package {
                source: f.pkg.source.clone(),
                sha256: f.pkg.sha256.clone(),
                bytes: f.pkg.bytes,
            },
        );
        let partial = Catalog {
            engine: env!("CARGO_PKG_VERSION").into(),
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
            runners,
        };
        for catalog in [None, Some(&partial)] {
            install_from_catalog(catalog, "llama", &f.target, Mode::Pull).unwrap();
            for mode in [Mode::Install, Mode::Inference] {
                assert!(install_from_catalog(catalog, "llama", &f.target, mode).is_err());
            }
        }
        assert!(!f.target.exists());
    }

    #[test]
    fn package_selection_prefers_best_supported_cpu_variant() {
        const BASE: &str = "transcribe";
        const V3: &str = "transcribe-x86-64-v3";
        const V4: &str = "transcribe-x86-64-v4";
        const VK: &str = "transcribe-vulkan";
        let pick = |keys: &[&str], key: &str, level: u8| {
            let runners: BTreeMap<String, Package> = keys
                .iter()
                .map(|&k| {
                    let pkg = Package {
                        source: k.to_owned(),
                        sha256: String::new(),
                        bytes: 1,
                    };
                    (k.to_owned(), pkg)
                })
                .collect();
            select_package(&runners, key, level).map(|p| p.source.clone())
        };
        let all = [BASE, V3, V4, VK, "llama"];
        let cases: [(&[&str], &str, u8, Option<&str>); 16] = [
            (&all, BASE, 4, Some(V4)),
            (&all, BASE, 3, Some(V3)),
            (&all, BASE, 0, Some(BASE)),
            (&[BASE, V3], BASE, 4, Some(V3)),
            (&[BASE, V4], BASE, 3, Some(BASE)),
            (&[BASE], BASE, 4, Some(BASE)),
            (&[V3, V4], BASE, 0, None),
            (&[V4], BASE, 3, None),
            (&[VK], BASE, 4, None),
            (&[VK], BASE, 0, None),
            (&all, VK, 4, Some(VK)),
            (&all, VK, 3, Some(VK)),
            (&all, VK, 0, Some(VK)),
            (&[BASE, V3, V4], VK, 4, None),
            (&all, "llama", 4, Some("llama")),
            (&[BASE, V3, V4], "llama", 4, None),
        ];
        for (keys, key, level, expected) in cases {
            assert_eq!(
                pick(keys, key, level).as_deref(),
                expected,
                "{keys:?} {key} level {level}"
            );
        }
    }

    #[test]
    fn catalog_matches_linux_and_windows_x86_64_vulkan_and_rejects_macos() {
        let ver = env!("CARGO_PKG_VERSION");
        let sha = "a".repeat(64);
        let multi = serde_json::json!([
            {
                "engine": ver,
                "os": "linux",
                "arch": "x86_64",
                "runners": {
                    "transcribe": {
                        "source": "https://example.com/linux/melstride-runner-transcribe",
                        "sha256": sha,
                        "bytes": 100
                    },
                    "transcribe-vulkan": {
                        "source": "https://example.com/linux/melstride-runner-transcribe-vulkan",
                        "sha256": sha,
                        "bytes": 200
                    }
                }
            },
            {
                "engine": ver,
                "os": "windows",
                "arch": "x86_64",
                "runners": {
                    "transcribe-vulkan": {
                        "source": "https://example.com/windows/melstride-runner-transcribe-vulkan.exe",
                        "sha256": sha,
                        "bytes": 300
                    }
                }
            }
        ]);
        let bytes = multi.to_string().into_bytes();

        let linux = select_catalog_for(&bytes, ver, "linux", "x86_64")
            .unwrap()
            .expect("linux x86_64 catalog");
        assert_eq!(
            select_package(&linux.runners, "transcribe-vulkan", 4)
                .unwrap()
                .bytes,
            200
        );
        assert_eq!(
            select_package(&linux.runners, "transcribe", 4)
                .unwrap()
                .bytes,
            100
        );

        let windows = select_catalog_for(&bytes, ver, "windows", "x86_64")
            .unwrap()
            .expect("windows x86_64 catalog");
        assert_eq!(
            select_package(&windows.runners, "transcribe-vulkan", 4)
                .unwrap()
                .source,
            "https://example.com/windows/melstride-runner-transcribe-vulkan.exe"
        );
        assert!(select_package(&windows.runners, "transcribe", 4).is_none());

        assert!(
            select_catalog_for(&bytes, ver, "macos", "aarch64")
                .unwrap()
                .is_none()
        );
        assert!(
            select_catalog_for(&bytes, ver, "linux", "aarch64")
                .unwrap()
                .is_none()
        );

        // Platform guard preserves CPU-only macOS while allowing Linux and Windows Vulkan installs.
        assert!(check_backend_platform(Backend::TranscribeVulkan, "linux").is_ok());
        assert!(check_backend_platform(Backend::TranscribeVulkan, "windows").is_ok());
        let mac_err = check_backend_platform(Backend::TranscribeVulkan, "macos").unwrap_err();
        assert!(
            mac_err.to_string().contains("macOS") && mac_err.to_string().contains("CPU-only"),
            "{mac_err}"
        );
        assert!(check_backend_platform(Backend::Transcribe, "macos").is_ok());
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
        assert!(!f.target.exists() && !adjacent(&f.target, ".partial").exists());
        fs::write(&f.target, b"known-good").unwrap();
        assert!(install(&f.pkg, &f.target).is_err());
        assert_eq!(fs::read(&f.target).unwrap(), b"known-good");
    }
    #[test]
    fn forbid_relative_and_plain_http_sources() {
        assert!(source("runner").is_err());
        assert!(source("http://localhost/runner").is_err());
    }

    #[test]
    fn replace_stale_partial_and_repair_permissions_offline() {
        let f = Fixture::new("repair");
        let partial = adjacent(&f.target, ".partial");
        fs::create_dir_all(f.target.parent().unwrap()).unwrap();
        fs::write(&partial, b"interrupted download").unwrap();
        install(&f.pkg, &f.target).unwrap();
        assert!(!partial.exists());
        assert_eq!(fs::read(&f.target).unwrap(), b"test runner");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir = f.target.parent();
            fs::remove_file(&f.pkg.source).unwrap();
            fs::set_permissions(&f.target, fs::Permissions::from_mode(0o600)).unwrap();
            assert!(runner_binary_path(dir, "runner").is_err());
            install(&f.pkg, &f.target).unwrap();
            assert_eq!(runner_binary_path(dir, "runner").unwrap(), f.target);
        }
    }
}
