//! Daemon model discovery, CLI overrides, and legacy cache migration.
//! Resolved checkpoints use the server's shared built-in adapters.
#![forbid(unsafe_code)]

use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use tensa_server::PluginRegistry;
#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "asr",
    feature = "tts",
    feature = "indextts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg"
))]
use tensa_server::{
    CapabilityPlugin, PluginContext, PluginRegistration,
    host::{self, ModelSpec},
};

#[cfg(feature = "qwen4")]
use crate::hub::{HubOptions, resolve_or_download_model};

/// Model discovery and override arguments parsed by `tensa serve`.
#[derive(Debug)]
#[cfg_attr(
    not(all(
        feature = "qwen4",
        feature = "gemma4",
        feature = "asr",
        feature = "tts",
        feature = "indextts",
        feature = "music",
        feature = "video",
        feature = "image",
        feature = "svg"
    )),
    allow(dead_code)
)]
pub struct ModelServeOptions {
    pub bind: SocketAddr,
    pub config: Option<PathBuf>,
    pub qwen4_model_dir: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub qwen4_model_id: String,
    pub dense_bits: Option<String>,
    pub qwen4_paged_kv: Option<String>,
    pub qwen4_paged_kv_threshold: Option<u32>,
    pub qwen4_kv_hot_tokens: Option<u32>,
    pub qwen4_kv_spill_dir: Option<PathBuf>,
    pub qwen4_kv_snapshot_dir: Option<PathBuf>,
    pub dflash2_dir: Option<PathBuf>,
    pub dflash2_format: Option<String>,
    pub ple_disk: bool,
    pub gemma4_model_dir: Option<PathBuf>,
    pub gemma4_model_id: String,
    pub gemma4_quant: String,
    pub gemma4_no_vision: bool,
    pub asr_model_dir: Option<PathBuf>,
    pub asr_model_id: String,
    pub asr_lora: Option<PathBuf>,
    pub tts_model: Option<String>,
    pub tts_model_id: String,
    pub tts_lora: Option<PathBuf>,
    pub indextts_model_dir: Option<PathBuf>,
    pub indextts_model_id: String,
    pub music_model_dir: Option<PathBuf>,
    pub music_model_id: String,
    pub video_model_dir: Option<PathBuf>,
    pub video_model_id: String,
    pub wan_model_dir: Option<PathBuf>,
    pub wan_model_id: String,
    pub image_model_dir: Option<PathBuf>,
    pub image_model_id: String,
    pub svg_model_dir: Option<PathBuf>,
    pub svg_model_id: String,
    pub svg_precision: String,
    pub fish_atd_model_dir: Option<PathBuf>,
    pub fish_thinker_model_dir: Option<PathBuf>,
    pub decider_model_dir: Option<PathBuf>,
    pub decider_model_id: String,
    pub decider_adapters: Vec<String>,
    pub embed_model_dir: Option<PathBuf>,
    pub embed_model_id: String,
    pub embed_no_vision: bool,
}

/// Builds the default [`PluginRegistry`] containing every model family enabled at compile time.
#[allow(unused_variables)]
pub async fn build_default_registry(
    backend: Arc<tensa::DefaultBackend>,
    opts: ModelServeOptions,
) -> PluginRegistry {
    #[allow(unused_mut)]
    let mut registry = PluginRegistry::new();

    #[cfg(feature = "qwen4")]
    {
        let resolved = resolve_qwen4_paths(opts.qwen4_model_dir, opts.tokenizer).await;
        registry.push(Box::new(Qwen4Plugin {
            backend: host::Backend::from(backend.clone()),
            bind: opts.bind,
            config_path: opts.config,
            model_id: opts.qwen4_model_id,
            dense_bits: opts.dense_bits,
            qwen4_paged_kv: opts.qwen4_paged_kv,
            qwen4_paged_kv_threshold: opts.qwen4_paged_kv_threshold,
            qwen4_kv_hot_tokens: opts.qwen4_kv_hot_tokens,
            qwen4_kv_spill_dir: opts.qwen4_kv_spill_dir,
            qwen4_kv_snapshot_dir: opts.qwen4_kv_snapshot_dir,
            dflash2_dir: opts.dflash2_dir,
            dflash2_format: opts.dflash2_format,
            ple_disk: opts.ple_disk,
            resolved,
        }));
    }

    #[cfg(feature = "gemma4")]
    {
        registry.push(Box::new(Gemma4Plugin {
            backend: host::Backend::from(backend.clone()),
            model_dir: opts.gemma4_model_dir,
            model_id: opts.gemma4_model_id,
            quant: opts.gemma4_quant,
            no_vision: opts.gemma4_no_vision,
        }));
    }

    #[cfg(feature = "asr")]
    {
        registry.push(Box::new(CohereAsrPlugin {
            backend: host::Backend::from(backend.clone()),
            model_dir: opts.asr_model_dir,
            model_id: opts.asr_model_id,
            lora: opts.asr_lora,
        }));
    }

    #[cfg(feature = "tts")]
    {
        registry.push(Box::new(VoxCpmPlugin {
            backend: host::Backend::from(backend.clone()),
            model_spec: opts.tts_model,
            model_id: opts.tts_model_id.clone(),
            lora: opts.tts_lora,
        }));
    }

    #[cfg(feature = "indextts")]
    {
        registry.push(Box::new(IndexTtsPlugin {
            backend: host::Backend::from(backend.clone()),
            model_dir: opts.indextts_model_dir,
            model_id: opts.indextts_model_id,
        }));
    }

    #[cfg(feature = "music")]
    {
        registry.push(Box::new(AceMusicPlugin {
            backend: host::Backend::from(backend.clone()),
            model_dir: opts.music_model_dir,
            model_id: opts.music_model_id,
        }));
    }

    #[cfg(feature = "video")]
    {
        registry.push(Box::new(LtxPlugin {
            backend: host::Backend::from(backend.clone()),
            model_dir: opts.video_model_dir,
            model_id: opts.video_model_id,
        }));
        registry.push(Box::new(WanPlugin {
            backend: host::Backend::from(backend.clone()),
            model_dir: opts.wan_model_dir,
            model_id: opts.wan_model_id,
        }));
    }

    #[cfg(feature = "image")]
    {
        registry.push(Box::new(FluxPlugin {
            backend: host::Backend::from(backend.clone()),
            model_dir: opts.image_model_dir,
            model_id: opts.image_model_id,
        }));
    }

    #[cfg(feature = "svg")]
    {
        registry.push(Box::new(UnlimitedSvgPlugin {
            backend: host::Backend::from(backend.clone()),
            model_dir: opts.svg_model_dir,
            model_id: opts.svg_model_id,
            precision: opts.svg_precision,
        }));
    }

    #[cfg(feature = "realtime")]
    {
        registry.push(Box::new(tensa_server::realtime::FishRealtimePlugin::new(
            Arc::clone(&backend),
            opts.fish_atd_model_dir,
            opts.fish_thinker_model_dir,
            opts.tts_model_id,
        )));
    }

    #[cfg(feature = "decide")]
    {
        let mut parsed_adapters = Vec::with_capacity(opts.decider_adapters.len());
        for raw in &opts.decider_adapters {
            match tensa_server::decide::parse_decider_adapter_spec(raw) {
                Ok(spec) => parsed_adapters.push(spec),
                Err(err) => {
                    tracing::error!(spec = %raw, error = %err, "ignoring invalid --decider-adapter");
                }
            }
        }
        registry.push(Box::new(
            tensa_server::decide::StrandsDeciderPlugin::new(
                Arc::clone(&backend),
                opts.decider_model_dir,
                opts.decider_model_id,
            )
            .with_adapters(parsed_adapters),
        ));
    }

    #[cfg(feature = "embed")]
    {
        registry.push(Box::new(tensa_server::embed::EmbeddingGemma2Plugin::new(
            backend,
            opts.embed_model_dir,
            opts.embed_model_id,
            !opts.embed_no_vision,
        )));
    }

    registry
}

// ---------------------------------------------------------------------------
// 1. Qwen4 Chat / Reasoning / Anthropic / OpenAI Responses plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "qwen4")]
#[derive(Debug)]
struct Qwen4Plugin {
    backend: host::Backend,
    bind: SocketAddr,
    config_path: Option<PathBuf>,
    model_id: String,
    dense_bits: Option<String>,
    qwen4_paged_kv: Option<String>,
    qwen4_paged_kv_threshold: Option<u32>,
    qwen4_kv_hot_tokens: Option<u32>,
    qwen4_kv_spill_dir: Option<PathBuf>,
    qwen4_kv_snapshot_dir: Option<PathBuf>,
    dflash2_dir: Option<PathBuf>,
    dflash2_format: Option<String>,
    ple_disk: bool,
    resolved: Option<(PathBuf, PathBuf, Option<PathBuf>)>,
}

#[cfg(feature = "qwen4")]
impl CapabilityPlugin for Qwen4Plugin {
    fn name(&self) -> &'static str {
        "qwen4"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some((model_dir, tok_path, chat_tmpl)) = self.resolved.clone() else {
            return Ok(None);
        };

        let mut spec = host::Qwen4::new(&self.model_id, model_dir)
            .tokenizer(tok_path)
            .bind(self.bind);
        if let Some(path) = chat_tmpl {
            spec = spec.chat_template(path);
        }
        if let Some(value) = &self.config_path {
            spec = spec.config(value);
        }
        if let Some(value) = &self.dense_bits {
            spec = spec.dense_bits(value.parse()?);
        }
        if let Some(value) = &self.qwen4_paged_kv {
            spec = spec.paged_kv(value.parse()?);
        }
        if let Some(value) = self.qwen4_paged_kv_threshold {
            spec = spec.paged_kv_threshold(value);
        }
        if let Some(value) = self.qwen4_kv_hot_tokens {
            spec = spec.kv_hot_tokens(value);
        }
        if let Some(value) = &self.qwen4_kv_spill_dir {
            spec = spec.kv_spill_dir(value);
        }
        if let Some(value) = &self.qwen4_kv_snapshot_dir {
            spec = spec.kv_snapshot_dir(value);
        }
        if let Some(value) = &self.dflash2_dir {
            spec = spec.dflash2_dir(value);
        }
        if let Some(value) = &self.dflash2_format {
            spec = spec.dflash2_format(value);
        }
        if self.ple_disk {
            spec = spec.ple_disk(true);
        }
        ModelSpec::from(spec).register_for_serve(&self.backend, ctx)
    }
}

#[cfg(feature = "qwen4")]
async fn resolve_qwen4_paths(
    explicit_dir: Option<PathBuf>,
    explicit_tok: Option<PathBuf>,
) -> Option<(PathBuf, PathBuf, Option<PathBuf>)> {
    if let Some(dir) = explicit_dir {
        let tok = explicit_tok.unwrap_or_else(|| dir.join("tokenizer.json"));
        let tmpl = dir.join("chat_template.jinja");
        let tmpl_opt = tokio::fs::try_exists(&tmpl)
            .await
            .unwrap_or(false)
            .then_some(tmpl);
        return Some((dir, tok, tmpl_opt));
    }
    let hub_opts = HubOptions::from_env(None, true);
    // Offline: try every Qwen4 preset in turn, so a machine that pulled the
    // compact `4bit` checkpoint (and not the default `oq4e-mtp`) is found too.
    for preset in QWEN4_PRESET_ORDER {
        if let Ok(resolved) =
            resolve_or_download_model(preset, explicit_tok.as_deref(), None, &hub_opts).await
            && resolved.from_cache
        {
            return Some((
                resolved.model_dir,
                resolved.tokenizer_path?,
                resolved.chat_template_path,
            ));
        }
    }
    None
}

/// The Qwen4 presets `serve` looks for offline, smallest first.
#[cfg(any(feature = "qwen4", test))]
const QWEN4_PRESET_ORDER: [&str; 3] = ["4bit", "oq4e-mtp", "oq6e-mtp"];

// ---------------------------------------------------------------------------
// 1b. Gemma 4 Dense (E2B / E4B / 12B / 31B) Chat & Multimodal plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "gemma4")]
const GEMMA4_DISCOVERY_REPOS: &[&str] = &[
    "mlx-community/gemma-4-e4b-it-4bit",
    "mlx-community/gemma-4-e4b-it-8bit",
    "mlx-community/gemma-4-e2b-it-4bit",
    "mlx-community/gemma-4-e2b-it-8bit",
    "mlx-community/gemma-4-12b-it-4bit",
    "mlx-community/gemma-4-12b-it-8bit",
    "mlx-community/gemma-4-31b-it-4bit",
    "mlx-community/gemma-4-31b-it-8bit",
    "google/gemma-4-E4B-it",
    "google/gemma-4-E2B-it",
    "google/gemma-4-12B-it",
    "google/gemma-4-31B-it",
];

#[cfg(feature = "gemma4")]
#[derive(Debug)]
struct Gemma4Plugin {
    backend: host::Backend,
    model_dir: Option<PathBuf>,
    model_id: String,
    quant: String,
    no_vision: bool,
}

#[cfg(feature = "gemma4")]
impl CapabilityPlugin for Gemma4Plugin {
    fn name(&self) -> &'static str {
        "gemma4"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            GEMMA4_DISCOVERY_REPOS
                .iter()
                .find_map(|repo| crate::hub::find_cached_hf_snapshot(repo))
        }) else {
            return Ok(None);
        };

        ModelSpec::from(
            host::Gemma4::new(&self.model_id, dir)
                .quant(self.quant.parse()?)
                .vision(!self.no_vision),
        )
        .register_for_serve(&self.backend, ctx)
    }
}

// ---------------------------------------------------------------------------
// 2. Cohere Transcribe 2 ASR plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "asr")]
#[derive(Debug)]
struct CohereAsrPlugin {
    backend: host::Backend,
    model_dir: Option<PathBuf>,
    model_id: String,
    lora: Option<PathBuf>,
}

#[cfg(feature = "asr")]
impl CapabilityPlugin for CohereAsrPlugin {
    fn name(&self) -> &'static str {
        "cohere-asr"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self
            .model_dir
            .clone()
            .or_else(|| crate::hub::find_cached_hf_snapshot(cohere_transcribe::NANO_MODEL))
            .or_else(|| crate::hub::find_cached_hf_snapshot(cohere_transcribe::FULL_MODEL))
        else {
            return Ok(None);
        };
        let mut spec = host::CohereAsr::new(&self.model_id, dir);
        if let Some(path) = &self.lora {
            spec = spec.lora(path);
        }
        ModelSpec::from(spec).register_for_serve(&self.backend, ctx)
    }
}

// ---------------------------------------------------------------------------
// 3. VoxCPM2 48 kHz TTS + Voice Cloning plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "tts")]
#[derive(Debug)]
struct VoxCpmPlugin {
    backend: host::Backend,
    model_spec: Option<String>,
    model_id: String,
    lora: Option<PathBuf>,
}

#[cfg(feature = "tts")]
impl CapabilityPlugin for VoxCpmPlugin {
    fn name(&self) -> &'static str {
        "voxcpm"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let (source, cached) = if let Some(spec) = &self.model_spec {
            let expanded = voxcpm_rs_core::expand_model_shorthand(spec);
            let path = PathBuf::from(&expanded);
            let cached = if path.is_dir() {
                Some(path)
            } else {
                crate::hub::find_cached_hf_snapshot(&expanded)
            };
            (expanded, cached)
        } else {
            let Some(found) = [
                "mlx-community/VoxCPM2-8bit",
                "mlx-community/VoxCPM2-4bit",
                "mlx-community/VoxCPM2-bf16",
            ]
            .into_iter()
            .find_map(|repo| {
                crate::hub::find_cached_hf_snapshot(repo).map(|dir| (repo.to_owned(), Some(dir)))
            }) else {
                return Ok(None);
            };
            found
        };
        let mut spec = host::VoxCpm::for_serve(&self.model_id, source, cached);
        if let Some(path) = &self.lora {
            spec = spec.lora(path);
        }
        ModelSpec::from(spec).register_for_serve(&self.backend, ctx)
    }
}

// ---------------------------------------------------------------------------
// 4. IndexTTS-2.5 Expressive Emotion + Director TTS plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "indextts")]
#[derive(Debug)]
struct IndexTtsPlugin {
    backend: host::Backend,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(feature = "indextts")]
impl CapabilityPlugin for IndexTtsPlugin {
    fn name(&self) -> &'static str {
        "index-tts"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            index_tts_rs_core::models::resolve_model_dir(
                None,
                index_tts_rs_core::config::DEFAULT_MODEL_REPO,
            )
            .ok()
        }) else {
            return Ok(None);
        };
        ModelSpec::from(host::IndexTts::new(&self.model_id, dir))
            .register_for_serve(&self.backend, ctx)
    }
}

// ---------------------------------------------------------------------------
// 5. ACE-Music-V1-Flash Music Generation plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "music")]
#[derive(Debug)]
struct AceMusicPlugin {
    backend: host::Backend,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(feature = "music")]
impl CapabilityPlugin for AceMusicPlugin {
    fn name(&self) -> &'static str {
        "ace-music"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            if let Some(env_dir) = std::env::var_os("ACEMUSIC_MODELS_DIR").filter(|v| !v.is_empty())
            {
                let path = PathBuf::from(env_dir);
                if path.join("config.json").is_file() {
                    return Some(path);
                }
            }
            if let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
                ace_music_rs_core::DEFAULT_MODEL_REPO,
                crate::hub::ACE_MUSIC_REQUIRED_FILES,
            ) {
                return Some(hf_dir);
            }
            let mut legacy_candidates = vec![ace_music_rs_core::default_models_dir()];
            if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
                legacy_candidates.push(home.join(".acemusic/models/ACE-Music-V1-Flash"));
                legacy_candidates
                    .push(home.join("Library/Caches/ace-music/models/ace-music-v1-flash"));
                legacy_candidates.push(home.join(".cache/ace-music/models/ace-music-v1-flash"));
                legacy_candidates.push(home.join("models/ACE-Music-V1-Flash"));
            }
            for legacy in &legacy_candidates {
                if let Some(migrated) = crate::hub::migrate_legacy_model_dir_to_hf_cache(
                    legacy,
                    ace_music_rs_core::DEFAULT_MODEL_REPO,
                    crate::hub::ACE_MUSIC_REQUIRED_FILES,
                ) {
                    return Some(migrated);
                }
            }
            legacy_candidates
                .into_iter()
                .find(|p| p.join("config.json").is_file())
        }) else {
            return Ok(None);
        };
        ModelSpec::from(host::AceMusic::new(&self.model_id, dir))
            .register_for_serve(&self.backend, ctx)
    }
}

// ---------------------------------------------------------------------------
// 6. LTX-2.5 Audio-Video Generation plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "video")]
#[derive(Debug)]
struct LtxPlugin {
    backend: host::Backend,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(feature = "video")]
impl CapabilityPlugin for LtxPlugin {
    fn name(&self) -> &'static str {
        "ltx"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let ltx_min_files = [
            ltx_pipeline::models::GEMMA_REL,
            ltx_pipeline::models::DIT_DISTILLED_REL,
            ltx_pipeline::models::VIDEO_VAE_CONV_REL,
        ];
        let Some(dir) = self.model_dir.clone().or_else(|| {
            if let Some(env_dir) = std::env::var_os("LTX_MODELS_DIR").filter(|v| !v.is_empty()) {
                let path = PathBuf::from(env_dir);
                if path.join(ltx_pipeline::models::DIT_DISTILLED_REL).is_file() {
                    return Some(path);
                }
            }
            if let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
                ltx_pipeline::models::HF_REPO_ID,
                &ltx_min_files,
            ) {
                return Some(hf_dir);
            }
            let legacy = ltx_pipeline::default_models_dir();
            if let Some(migrated) = crate::hub::migrate_legacy_model_dir_to_hf_cache(
                &legacy,
                ltx_pipeline::models::HF_REPO_ID,
                &ltx_min_files,
            ) {
                return Some(migrated);
            }
            if legacy
                .join(ltx_pipeline::models::DIT_DISTILLED_REL)
                .is_file()
            {
                Some(legacy)
            } else {
                None
            }
        }) else {
            return Ok(None);
        };
        ModelSpec::from(host::Ltx::new(&self.model_id, dir)).register_for_serve(&self.backend, ctx)
    }
}

// ---------------------------------------------------------------------------
// 6b. Wan 2.2 FP8 / TI2V-5B Video Generation plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "video")]
#[derive(Debug)]
struct WanPlugin {
    backend: host::Backend,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(feature = "video")]
impl CapabilityPlugin for WanPlugin {
    fn name(&self) -> &'static str {
        "wan"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let tok_fallback = crate::hub::find_cached_hf_snapshot_with_files(
            crate::hub::WAN_UMT5_TOKENIZER_REPO,
            &["tokenizer.json"],
        )
        .map(|d| d.join("tokenizer.json"));

        let mut registered = Vec::new();
        let resolve =
            |id: &str, dir: PathBuf, variant: host::WanVariant, ctx: &mut PluginContext<'_>| {
                let mut spec = host::Wan::new(id, dir).variant(variant);
                if let Some(path) = &tok_fallback {
                    spec = spec.tokenizer_fallback(path);
                }
                ModelSpec::from(spec).register_for_serve(&self.backend, ctx)
            };

        // 1. Explicit `--wan-model-dir` or `WAN_MODELS_DIR` override.
        if let Some(dir) = self.model_dir.clone().or_else(|| {
            std::env::var_os("WAN_MODELS_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        }) {
            // An incomplete override has always fallen through to the cached variants.
            if let Ok(Some(reg)) = resolve(&self.model_id, dir, host::WanVariant::Auto, ctx) {
                registered.extend(reg.registered_models);
            }
        }

        // 2. Auto-discover cached `wan-2.2-fp8` (I2V-A14B FP8) from Hugging Face Hub cache.
        if !registered.iter().any(|id| id == "wan-2.2-fp8") {
            let min_a14b = [
                "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "split_files/vae/wan_2.1_vae.safetensors",
            ];
            if let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
                crate::hub::WAN_22_HF_REPO,
                &min_a14b,
            ) && (hf_dir.join("tokenizer.json").is_file() || tok_fallback.is_some())
            {
                resolve("wan-2.2-fp8", hf_dir, host::WanVariant::I2vA14b, ctx)?;
                registered.push("wan-2.2-fp8".to_owned());
            }
        }

        // 3. Auto-discover cached `wan-2.2-5b` (TI2V-5B) from Hugging Face Hub cache.
        if !registered.iter().any(|id| id == "wan-2.2-5b")
            && let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
                crate::hub::WAN_22_HF_REPO,
                crate::hub::WAN_22_5B_REQUIRED_FILES,
            )
            && (hf_dir.join("tokenizer.json").is_file() || tok_fallback.is_some())
        {
            resolve("wan-2.2-5b", hf_dir, host::WanVariant::Ti2v5b, ctx)?;
            registered.push("wan-2.2-5b".to_owned());
        }

        if registered.is_empty() {
            return Ok(None);
        }
        Ok(Some(PluginRegistration {
            registered_models: registered,
            advertised_capabilities: vec!["video".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 7. Unlimited-SVG Image-to-SVG Vectorization plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "svg")]
#[derive(Debug)]
struct UnlimitedSvgPlugin {
    backend: host::Backend,
    model_dir: Option<PathBuf>,
    model_id: String,
    precision: String,
}

#[cfg(feature = "svg")]
impl CapabilityPlugin for UnlimitedSvgPlugin {
    fn name(&self) -> &'static str {
        "unlimited-svg"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            crate::hub::find_cached_hf_snapshot(unlimited_svg_core::DEFAULT_MODEL_REPO)
        }) else {
            return Ok(None);
        };
        let precision = match self.precision.trim().to_ascii_lowercase().as_str() {
            "bf16" => host::SvgPrecision::Bf16,
            "q4" => host::SvgPrecision::Q4,
            _ => host::SvgPrecision::Q8,
        };
        ModelSpec::from(host::UnlimitedSvg::new(&self.model_id, dir).precision(precision))
            .register_for_serve(&self.backend, ctx)
    }
}

// ---------------------------------------------------------------------------
// 8. FLUX.1-schnell Text-to-Image + Runtime LoRA plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "image")]
#[derive(Debug)]
struct FluxPlugin {
    backend: host::Backend,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(feature = "image")]
impl CapabilityPlugin for FluxPlugin {
    fn name(&self) -> &'static str {
        "flux-schnell"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            crate::hub::find_cached_hf_snapshot_with_files(
                flux_schnell_core::DEFAULT_MODEL_REPO,
                &["flux1-schnell.safetensors"],
            )
        }) else {
            return Ok(None);
        };
        ModelSpec::from(host::FluxSchnell::new(&self.model_id, dir))
            .register_for_serve(&self.backend, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::QWEN4_PRESET_ORDER;
    use crate::hub::{DEFAULT_MODEL_PRESET, find_preset};

    #[test]
    fn test_should_look_for_every_qwen4_preset_offline() {
        assert!(QWEN4_PRESET_ORDER.contains(&DEFAULT_MODEL_PRESET));
        for preset in QWEN4_PRESET_ORDER {
            let found = find_preset(preset).expect("a built-in preset");
            assert!(found.repo_id.starts_with("mlx-community/Qwen4-"));
        }
    }
}
