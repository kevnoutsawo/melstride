//! Model registry: the built-in manifest (`manifest.toml`), `name:tag`
//! resolution, and hardware-based recommendation.

use std::collections::HashSet;

use serde::Deserialize;

use crate::types::{HardwareProfile, ModelInfo, ModelKind, RecommendationTier};

/// The manifest compiled into the binary.
const BUILTIN_MANIFEST: &str = include_str!("../manifest.toml");

/// Manifest schema this build understands.
const SCHEMA: u32 = 2;

#[derive(Deserialize)]
struct Manifest {
    schema: u32,
    #[serde(default)]
    model: Vec<ModelInfo>,
}

/// The experimental ASR models (opt-in only: pullable and runnable by name,
/// never auto-recommended). Kept in sync with `provenance.toml` by a test.
const EXPERIMENTAL_IDS: [&str; 18] = [
    "moonshine-tiny",
    "moonshine-base",
    "moonshine-streaming-tiny",
    "moonshine-streaming-small",
    "moonshine-streaming-medium",
    "gigaam-v4-e2e-rnnt-q4",
    "gigaam-v4-e2e-rnnt",
    "gigaam-multilingual-v2-e2e-rnnt",
    "cohere-transcribe-2.0-nano-q4",
    "cohere-transcribe-2.0-nano",
    "cohere-transcribe-2.0-q4",
    "cohere-transcribe-2.0",
    "nemotron-labs-unified-asr-0.6b-q4",
    "nemotron-labs-unified-asr-0.6b",
    "nemotron-3.5-asr-streaming-0.6b-q4",
    "nemotron-3.5-asr-streaming-0.6b",
    "voxtral-mini-4b-realtime-q4",
    "voxtral-mini-4b-realtime",
];

/// Registry of all known models with filtering and recommendation logic.
#[derive(Debug, Clone, Default)]
pub struct ModelRegistry {
    models: Vec<ModelInfo>,
}

/// Split a `name[:tag]` reference. Names and tags are lowercase ASCII
/// letters, digits, `.`, `-`, `_` (what Ollama-style refs allow, minus
/// namespaces, which Melstride has no use for yet).
pub fn parse_reference(r: &str) -> Result<(&str, Option<&str>), String> {
    let (name, tag) = match r.split_once(':') {
        Some((n, t)) => (n, Some(t)),
        None => (r, None),
    };
    let valid = |s: &str| {
        !s.is_empty()
            && s.len() <= 64
            && s.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_')
            })
    };
    if !valid(name) || tag.is_some_and(|t| !valid(t)) {
        return Err(format!(
            "invalid model reference '{r}' (expected name[:tag], lowercase a-z 0-9 . - _)"
        ));
    }
    Ok((name, tag))
}

impl ModelRegistry {
    /// Create a new empty registry.
    pub fn new() -> Self {
        Self { models: Vec::new() }
    }

    /// The registry built from the manifest compiled into this binary.
    pub fn with_default_models() -> Self {
        Self::from_manifest(BUILTIN_MANIFEST).expect("built-in manifest is valid (unit-tested)")
    }

    /// Parse and validate a manifest: schema version, reference syntax,
    /// unique ids/references, a SHA-256 per entry, at most one default per name.
    pub fn from_manifest(toml_src: &str) -> Result<Self, String> {
        let manifest: Manifest =
            toml::from_str(toml_src).map_err(|e| format!("invalid manifest: {e}"))?;
        if manifest.schema != SCHEMA {
            return Err(format!(
                "manifest schema {} not supported (expected {SCHEMA})",
                manifest.schema
            ));
        }
        let (mut ids, mut refs, mut defaults) = (HashSet::new(), HashSet::new(), HashSet::new());
        for m in &manifest.model {
            let (name, tag) = parse_reference(&m.reference)?;
            if tag.is_none() {
                return Err(format!("'{}': manifest references need a tag", m.reference));
            }
            if !ids.insert(m.id.as_str()) || !refs.insert(m.reference.as_str()) {
                return Err(format!("duplicate model '{}' / '{}'", m.id, m.reference));
            }
            if m.default && !defaults.insert(name) {
                return Err(format!("more than one default for '{name}'"));
            }
            let sha_ok = m.sha256.as_deref().is_some_and(|h| {
                h.len() == 64
                    && h.bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            });
            if !sha_ok {
                return Err(format!(
                    "'{}': sha256 must be 64 lowercase hex chars",
                    m.reference
                ));
            }
            if m.size_bytes == 0 || m.license.is_empty() || !m.download_url.starts_with("https://")
            {
                return Err(format!(
                    "'{}': needs size_bytes, license and an https download_url",
                    m.reference
                ));
            }
        }
        Ok(Self {
            models: manifest.model,
        })
    }

    /// Add a model to the registry.
    pub fn add(&mut self, model: ModelInfo) {
        self.models.push(model);
    }

    /// Get all registered models.
    pub fn all(&self) -> &[ModelInfo] {
        &self.models
    }

    /// Filter models by kind (ASR or Polish).
    pub fn by_kind(&self, kind: ModelKind) -> Vec<&ModelInfo> {
        self.models.iter().filter(|m| m.kind == kind).collect()
    }

    /// Find a model by its legacy identifier (e.g. "whisper-small").
    pub fn by_id(&self, id: &str) -> Option<&ModelInfo> {
        self.models.iter().find(|m| m.id == id)
    }

    /// Resolve a user-supplied reference: exact `name:tag`, a legacy id, or a
    /// bare `name` (the entry marked `default`, or the only entry of that name).
    pub fn resolve(&self, reference: &str) -> Result<&ModelInfo, String> {
        if let Some(m) = self
            .models
            .iter()
            .find(|m| m.reference == reference || m.id == reference)
        {
            return Ok(m);
        }
        let (name, tag) = parse_reference(reference)?;
        let unknown = || format!("model '{reference}' not found — run `melstride ls`");
        if tag.is_some() {
            return Err(unknown());
        }
        let candidates: Vec<&ModelInfo> = self
            .models
            .iter()
            .filter(|m| m.reference.split(':').next() == Some(name))
            .collect();
        match candidates.as_slice() {
            [] => Err(unknown()),
            [only] => Ok(only),
            many => many.iter().copied().find(|m| m.default).ok_or_else(|| {
                let tags: Vec<&str> = many.iter().map(|m| m.reference.as_str()).collect();
                format!("'{name}' is ambiguous; pick one of: {}", tags.join(", "))
            }),
        }
    }

    /// Whether a model is an opt-in experimental ASR model.
    pub fn is_experimental(&self, model: &ModelInfo) -> bool {
        EXPERIMENTAL_IDS.contains(&model.id.as_str())
    }

    /// Classify a model into a recommendation tier given the hardware profile.
    pub fn recommend(&self, model: &ModelInfo, hw: &HardwareProfile) -> RecommendationTier {
        // Check VRAM requirement
        if let Some(required_vram) = model.min_vram_mb {
            match hw.gpu_vram_mb {
                Some(available_vram) if available_vram >= required_vram => {}
                _ => {
                    // No GPU or insufficient VRAM — check if model can fall back to CPU
                    if model.min_ram_mb > hw.available_ram_mb {
                        return RecommendationTier::CloudOnly;
                    }
                    return RecommendationTier::Possible;
                }
            }
        }

        // Check RAM requirement
        if model.min_ram_mb > hw.available_ram_mb {
            return RecommendationTier::CloudOnly;
        }

        // Fits in memory, but below its tier it is too slow to recommend.
        if hw.tier() < model.min_tier {
            return RecommendationTier::Possible;
        }

        // Experimental models are opt-in: never Recommended, whatever the hardware.
        if self.is_experimental(model) {
            return RecommendationTier::Possible;
        }

        RecommendationTier::Recommended
    }

    /// Return all models sorted by recommendation tier (best first) for the given hardware.
    pub fn recommended_models(
        &self,
        hw: &HardwareProfile,
    ) -> Vec<(&ModelInfo, RecommendationTier)> {
        let mut results: Vec<_> = self
            .models
            .iter()
            .map(|m| (m, self.recommend(m, hw)))
            .collect();

        results.sort_by_key(|(_, tier)| match tier {
            RecommendationTier::Recommended => 0,
            RecommendationTier::Possible => 1,
            RecommendationTier::CloudOnly => 2,
        });

        results
    }

    /// Return the best default model of a given kind for the given hardware.
    ///
    /// Picks the highest-accuracy Recommended-tier model. Returns `None` if
    /// no models are recommended for this hardware.
    pub fn best_default(&self, kind: ModelKind, hw: &HardwareProfile) -> Option<&ModelInfo> {
        self.models
            .iter()
            .filter(|m| m.kind == kind && !self.is_experimental(m))
            .filter(|m| self.recommend(m, hw) == RecommendationTier::Recommended)
            .max_by_key(|m| m.accuracy_tier)
    }
}

/// Determine the ASR backend name from a model ID (for config generation).
/// Whisper is the only local ASR engine compiled in (ONNX ASR returns with
/// the ORT runner, Phase 4).
pub fn asr_backend_for_model(model_id: &str) -> &'static str {
    if model_id.starts_with("whisper-") {
        "whisper"
    } else {
        "cloud"
    }
}

/// Determine the polish backend name from a model ID (for config generation).
pub fn polish_backend_for_model(model_id: &str) -> &'static str {
    // All local polish models use llama-cpp
    if model_id.is_empty() || model_id == "none" {
        "none"
    } else {
        "llama-cpp"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{HardwareTier, ModelRuntime};

    fn hw(available_ram_mb: u64, gpu_vram_mb: Option<u64>) -> HardwareProfile {
        HardwareProfile {
            total_ram_mb: available_ram_mb * 2,
            available_ram_mb,
            gpu_name: gpu_vram_mb.map(|_| "GPU".into()),
            gpu_vram_mb,
            cpu_model: "CPU".into(),
            cpu_cores: 16,
            physical_cores: 8,
            cpu_arch: "x86_64".into(),
            isa: vec!["avx2".into()],
            ..Default::default()
        }
    }

    #[test]
    fn builtin_manifest_parses_and_is_pinned() {
        let registry = ModelRegistry::with_default_models();
        assert!(!registry.all().is_empty());
        for m in registry.all() {
            // Pinned to a 40-hex commit, so the sha256 cannot drift under us.
            let rev = m
                .download_url
                .strip_prefix("https://huggingface.co/")
                .and_then(|r| r.split("/resolve/").nth(1))
                .and_then(|r| r.split('/').next())
                .unwrap_or_default();
            assert_eq!(rev.len(), 40, "{} not pinned to a commit", m.reference);
            assert!(!m.languages.is_empty() && !m.quantizations.is_empty());
            assert!(m.license_url.starts_with("https://"), "{}", m.reference);
        }
    }

    #[test]
    fn builtin_manifest_licences_and_runnable_engines() {
        let r = ModelRegistry::with_default_models();
        // Research-only and restricted/unvetted licences: must never be offered.
        for excluded_id in [
            "qwen2.5-3b-q4",
            "multitalker-parakeet-streaming-0.6b-v1",
            "nemotron-speech-streaming-en-0.6b",
            "moonshine-tiny-ja",
            "moonshine-tiny-ar",
            "moonshine-tiny-ko",
            "moonshine-tiny-uk",
            "moonshine-tiny-vi",
            "moonshine-tiny-zh",
            "moonshine-base-ja",
            "moonshine-base-ar",
            "moonshine-base-ko",
            "moonshine-base-uk",
            "moonshine-base-vi",
            "moonshine-base-zh",
        ] {
            assert!(
                r.by_id(excluded_id).is_none(),
                "excluded model '{excluded_id}' must not be in manifest"
            );
        }
        assert_eq!(
            r.resolve("gemma2:2b").unwrap().license,
            "Gemma Terms of Use"
        );
        assert_eq!(
            r.resolve("llama3.2:1b").unwrap().license,
            "Llama 3.2 Community License"
        );
        // Every ASR model uses transcribe.cpp with a vetted permissive licence.
        const VETTED_ASR_LICENSES: &[&str] = &["MIT", "Apache-2.0", "CC-BY-4.0", "OpenMDW-1.1"];
        for m in r.by_kind(ModelKind::Asr) {
            assert_eq!(m.runtime, ModelRuntime::TranscribeCpp, "{}", m.reference);
            assert!(
                VETTED_ASR_LICENSES.contains(&m.license.as_str()),
                "{} has unvetted ASR licence '{}'",
                m.reference,
                m.license
            );
            if m.id.starts_with("whisper-")
                || m.id.starts_with("moonshine-")
                || m.id.starts_with("gigaam-")
            {
                assert_eq!(m.license, "MIT", "{}", m.reference);
            } else if m.id.starts_with("parakeet-") {
                assert_eq!(m.license, "CC-BY-4.0", "{}", m.reference);
            } else if m.id.starts_with("cohere-transcribe-")
                || m.id.starts_with("voxtral-mini-4b-realtime")
            {
                assert_eq!(m.license, "Apache-2.0", "{}", m.reference);
            } else if m.id.starts_with("nemotron-") {
                assert_eq!(m.license, "OpenMDW-1.1", "{}", m.reference);
            } else {
                panic!("unexpected ASR model family {}", m.reference);
            }
            // Language codes must be "*" or 2-3 lowercase ASCII ISO 639 codes
            // (matching melstride's HTTP API language parser).
            for lang in &m.languages {
                let valid = lang == "*"
                    || ((2..=3).contains(&lang.len())
                        && lang.bytes().all(|b| b.is_ascii_lowercase()));
                assert!(valid, "{}: invalid language code '{lang}'", m.reference);
            }
        }
        // Every chat entry declares llama.cpp runtime.
        for m in r.by_kind(ModelKind::Polish) {
            assert_eq!(m.runtime, ModelRuntime::LlamaCpp, "{}", m.reference);
        }
    }

    #[test]
    fn resolve_reference_forms() {
        let r = ModelRegistry::with_default_models();
        assert_eq!(r.resolve("whisper:tiny").unwrap().id, "whisper-tiny");
        assert_eq!(
            r.resolve("whisper:tiny").unwrap().runtime,
            ModelRuntime::TranscribeCpp
        );
        assert_eq!(r.resolve("whisper-tiny").unwrap().reference, "whisper:tiny"); // legacy id
        assert_eq!(r.resolve("whisper").unwrap().reference, "whisper:small"); // default
        assert_eq!(r.resolve("parakeet").unwrap().reference, "parakeet:0.6b-v3"); // Q8_0 default
        assert_eq!(
            r.resolve("parakeet:0.6b-v3").unwrap().runtime,
            ModelRuntime::TranscribeCpp
        );
        assert_eq!(
            r.resolve("parakeet:0.6b-v3-q4").unwrap().min_tier,
            HardwareTier::T0
        );
        // Expanded transcribe.cpp v0.6.0 GGUF families (tiny defaults prioritized)
        assert_eq!(r.resolve("moonshine").unwrap().reference, "moonshine:tiny");
        assert_eq!(
            r.resolve("moonshine:tiny").unwrap().min_tier,
            HardwareTier::T0
        );
        assert_eq!(r.resolve("moonshine:base").unwrap().id, "moonshine-base");
        assert_eq!(
            r.resolve("moonshine-streaming").unwrap().reference,
            "moonshine-streaming:tiny"
        );
        assert_eq!(
            r.resolve("moonshine-streaming:small").unwrap().min_tier,
            HardwareTier::T1
        );
        assert_eq!(
            r.resolve("moonshine-streaming:medium").unwrap().min_tier,
            HardwareTier::T2
        );
        assert_eq!(r.resolve("gigaam").unwrap().reference, "gigaam:v4");
        assert_eq!(
            r.resolve("gigaam:v4-q4").unwrap().min_tier,
            HardwareTier::T0
        );
        assert_eq!(
            r.resolve("gigaam:multilingual-v2").unwrap().languages.len(),
            21
        );
        assert_eq!(r.resolve("cohere").unwrap().reference, "cohere:2.0-nano");
        assert_eq!(
            r.resolve("cohere:2.0-nano-q4").unwrap().min_tier,
            HardwareTier::T0
        );
        assert_eq!(r.resolve("cohere:2.0").unwrap().languages.len(), 14);
        assert_eq!(
            r.resolve("nemotron").unwrap().reference,
            "nemotron:unified-0.6b"
        );
        assert_eq!(
            r.resolve("nemotron:unified-0.6b-q4").unwrap().min_tier,
            HardwareTier::T0
        );
        assert_eq!(r.resolve("nemotron:3.5-0.6b").unwrap().languages.len(), 28);
        assert_eq!(
            r.resolve("voxtral-realtime").unwrap().reference,
            "voxtral-realtime:4b-q4"
        );
        assert_eq!(
            r.resolve("voxtral-realtime:4b").unwrap().min_tier,
            HardwareTier::T3
        );
        assert_eq!(r.resolve("qwen2.5").unwrap().reference, "qwen2.5:0.5b"); // only entry
        assert!(r.resolve("whisper:huge").is_err());
        assert!(r.resolve("nope").is_err());
        assert!(r.resolve("Whisper:Tiny").unwrap_err().contains("invalid"));
    }

    #[test]
    fn expanded_catalog_matches_provenance() {
        #[derive(Deserialize)]
        struct Provenance {
            schema: u32,
            transcribe_cpp_tag: String,
            transcribe_cpp_commit: String,
            entry: Vec<ProvenanceEntry>,
            excluded: Vec<ExcludedEntry>,
        }
        #[derive(Deserialize)]
        struct ProvenanceEntry {
            id: String,
            reference: String,
            gguf_repo: String,
            gguf_commit: String,
            gguf_file: String,
            hf_api_url: String,
            transcribe_doc_url: String,
            size_bytes: u64,
            sha256: String,
            license: String,
            license_url: String,
            gated: bool,
            languages: Vec<String>,
            one_shot_compatible: bool,
        }
        #[derive(Deserialize)]
        struct ExcludedEntry {
            id: String,
            repo: String,
            reason: String,
        }

        let prov: Provenance =
            toml::from_str(include_str!("../provenance.toml")).expect("provenance.toml must parse");
        assert_eq!(prov.schema, 1);
        assert_eq!(prov.transcribe_cpp_tag, "v0.6.0");
        assert_eq!(prov.transcribe_cpp_commit.len(), 40);
        assert_eq!(prov.entry.len(), 18);
        assert!(!prov.excluded.is_empty());

        let r = ModelRegistry::with_default_models();
        for e in &prov.entry {
            assert!(!e.gated, "{} must not be gated", e.id);
            assert!(
                e.one_shot_compatible,
                "{} must be one-shot compatible",
                e.id
            );
            assert_eq!(e.gguf_commit.len(), 40, "{} commit length", e.id);
            assert!(
                e.hf_api_url
                    .starts_with("https://huggingface.co/api/models/")
            );
            assert!(e.transcribe_doc_url.starts_with(
                "https://raw.githubusercontent.com/handy-computer/transcribe.cpp/v0.6.0/docs/"
            ));

            let m = r
                .by_id(&e.id)
                .unwrap_or_else(|| panic!("provenance entry '{}' missing from manifest", e.id));
            assert_eq!(m.reference, e.reference);
            assert_eq!(m.runtime, ModelRuntime::TranscribeCpp);
            assert_eq!(m.size_bytes, e.size_bytes, "{}", e.id);
            assert_eq!(m.sha256.as_deref(), Some(e.sha256.as_str()), "{}", e.id);
            assert_eq!(m.license, e.license, "{}", e.id);
            assert_eq!(m.license_url, e.license_url, "{}", e.id);
            assert_eq!(m.languages, e.languages, "{}", e.id);
            let expected_url = format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                e.gguf_repo, e.gguf_commit, e.gguf_file
            );
            assert_eq!(m.download_url, expected_url, "{}", e.id);
        }

        for ex in &prov.excluded {
            assert!(!ex.reason.is_empty(), "excluded {} needs reason", ex.id);
            assert!(
                r.by_id(&ex.id).is_none(),
                "excluded id '{}' found in manifest",
                ex.id
            );
            assert!(
                !r.all()
                    .iter()
                    .any(|m| m.download_url.contains(&format!("/{}/", ex.repo))),
                "excluded repo '{}' referenced by manifest",
                ex.repo
            );
        }
    }

    #[test]
    fn experimental_models_are_opt_in() {
        #[derive(Deserialize)]
        struct Prov {
            entry: Vec<ProvId>,
        }
        #[derive(Deserialize)]
        struct ProvId {
            id: String,
        }
        let prov: Prov = toml::from_str(include_str!("../provenance.toml")).unwrap();
        let r = ModelRegistry::with_default_models();
        let experimental: Vec<&str> = r
            .all()
            .iter()
            .filter(|m| r.is_experimental(m))
            .map(|m| m.id.as_str())
            .collect();
        assert_eq!(experimental.len(), 18);
        for e in &prov.entry {
            assert!(experimental.contains(&e.id.as_str()), "{}", e.id);
        }
        // Even on a big GPU box, experimental models are never picked or ranked Recommended.
        let big = hw(65536, Some(49152));
        let best = r.best_default(ModelKind::Asr, &big).unwrap();
        assert!(!r.is_experimental(best), "{}", best.id);
        assert!(
            r.recommended_models(&big)
                .iter()
                .all(|(m, t)| !(r.is_experimental(m) && *t == RecommendationTier::Recommended))
        );
        // Direct recommend() agrees: experimental fits are Possible, never Recommended.
        for m in r.all().iter().filter(|m| r.is_experimental(m)) {
            assert_ne!(
                r.recommend(m, &big),
                RecommendationTier::Recommended,
                "{}",
                m.id
            );
        }
        assert!(!r.is_experimental(r.by_id("whisper-tiny").unwrap()));
    }

    #[test]
    fn parse_reference_rules() {
        assert_eq!(parse_reference("a:b").unwrap(), ("a", Some("b")));
        assert_eq!(parse_reference("llama3.2").unwrap(), ("llama3.2", None));
        for bad in ["", ":t", "n:", "a/b", "a:b:c", "../x", "a b"] {
            assert!(parse_reference(bad).is_err(), "{bad:?} accepted");
        }
    }

    const ENTRY: &str = r#"
[[model]]
id = "x-1"
reference = "x:1"
name = "X"
capability = "transcribe"
runtime = "whisper.cpp"
size_bytes = 10
min_ram_mb = 1
min_tier = "T0"
accuracy_tier = "low"
speed_tier = "fast"
languages = ["en"]
license = "MIT"
license_url = "https://example.com/l"
download_url = "https://example.com/x.bin"
sha256 = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
quantizations = ["f16"]
"#;

    #[test]
    fn manifest_validation() {
        let ok = format!("schema = 2\n{ENTRY}");
        assert_eq!(ModelRegistry::from_manifest(&ok).unwrap().all().len(), 1);

        let cases = [
            format!("schema = 1\n{ENTRY}"),                           // schema
            format!("schema = 2\n{ENTRY}{ENTRY}"),                    // duplicate
            format!("schema = 2\n{}", ENTRY.replace("x:1", "x")),     // no tag
            format!("schema = 2\n{}", ENTRY.replace("b94d", "B94D")), // bad sha
            format!(
                "schema = 2\n{}",
                ENTRY.replace("https://example.com/x", "http://e/x")
            ), // http
            format!(
                "schema = 2\n{}",
                ENTRY.replace("capability = \"transcribe\"", "capability = \"vision\"")
            ),
            format!(
                "schema = 2\n{}",
                ENTRY.replace("runtime = \"whisper.cpp\"\n", "")
            ), // missing runtime
            format!(
                "schema = 2\n{}",
                ENTRY.replace("runtime = \"whisper.cpp\"", "runtime = \"onnx\"")
            ), // unknown runtime
        ];
        for c in &cases {
            assert!(ModelRegistry::from_manifest(c).is_err(), "accepted:\n{c}");
        }
    }

    #[test]
    fn recommend_respects_memory_and_tier() {
        let r = ModelRegistry::with_default_models();
        let tiny = r.by_id("whisper-tiny").unwrap();
        let large = r.by_id("whisper-large-v3").unwrap();
        let phi3 = r.by_id("phi-3-mini-q4").unwrap();

        assert_eq!(
            r.recommend(tiny, &hw(2048, None)),
            RecommendationTier::Recommended
        );
        assert_eq!(
            r.recommend(large, &hw(1024, None)),
            RecommendationTier::CloudOnly
        );
        // Needs VRAM, enough RAM for CPU fallback.
        assert_eq!(
            r.recommend(phi3, &hw(16384, None)),
            RecommendationTier::Possible
        );
        let big_gpu = hw(16384, Some(24576));
        assert_eq!(big_gpu.tier(), HardwareTier::T4);
        assert_eq!(r.recommend(phi3, &big_gpu), RecommendationTier::Recommended);
        // Fits in RAM but below min tier (T1 laptop, T2 model).
        let medium = r.by_id("whisper-medium").unwrap();
        assert_eq!(
            r.recommend(medium, &hw(8192, None)),
            RecommendationTier::Possible
        );
        // Tiny T0 models are experimental (opt-in): they fit minimal 512 MB CPU
        // hardware but are Possible, never Recommended.
        for tiny_ref in ["moonshine:tiny", "moonshine-streaming:tiny", "gigaam:v4-q4"] {
            let m = r.resolve(tiny_ref).unwrap();
            assert!(r.is_experimental(m), "{tiny_ref} should be experimental");
            assert_eq!(
                r.recommend(m, &hw(512, None)),
                RecommendationTier::Possible,
                "{tiny_ref} should be Possible on T0/512 MB"
            );
        }
        // Voxtral Realtime Q4 is experimental: Possible on CPU, and still
        // Possible (not Recommended) even with the 4 GB VRAM it needs.
        let voxtral = r.resolve("voxtral-realtime:4b-q4").unwrap();
        assert!(r.is_experimental(voxtral));
        assert_eq!(
            r.recommend(voxtral, &hw(8192, None)),
            RecommendationTier::Possible
        );
        assert_eq!(
            r.recommend(voxtral, &hw(8192, Some(4096))),
            RecommendationTier::Possible
        );
    }

    #[test]
    fn recommended_models_sorted_best_first() {
        let r = ModelRegistry::with_default_models();
        let rank = |t: &RecommendationTier| match t {
            RecommendationTier::Recommended => 0,
            RecommendationTier::Possible => 1,
            RecommendationTier::CloudOnly => 2,
        };
        let results = r.recommended_models(&hw(4096, None));
        assert!(results.windows(2).all(|w| rank(&w[0].1) <= rank(&w[1].1)));
    }
}
