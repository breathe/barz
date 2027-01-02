//! An assistant: a model as an [`Agent`], opened from a configuration, that tells everything
//! it does as events ([`crate::record`]). The model is a LiteRT-LM bundle, a file, which
//! LiteRT runs; or a folder of a model as Hugging Face holds it, its weights in safetensors,
//! which MLX runs, on a Mac's GPU. Its family is what its tokenizer shows it to be ([`Family`]):
//! Gemma 4 or Qwen4, with its vision models if it has them.
//!
//! It is what an application opens, whatever it is written in: in Rust it registers its
//! tools on [`Assistant::agent`] and tells events of its own through [`Assistant::events`];
//! through C (`barz-ffi`) it does the same with callbacks. The assistant has no tools of
//! its own.

use crate::gemma4::Gemma4;
use crate::qwen4::Qwen4;
use crate::record::{Events, Recorder, SCHEMA};
use crate::{Agent, AgentOptions, Audio, Format, Image, Media, Video};
use barz_gen::bundle::VisionOptions;
use barz_gen::bundle::{BundleLm, Device, Options};
use barz_gen::causal_lm::CausalLm;
use barz_gen::chat::Effort;
use barz_gen::models::gemma4::audio::{AudioEncoder, MEL_MIN_SAMPLES};
use barz_gen::models::gemma4::image::Vision;
use barz_gen::models::gemma4::litert::audio::{self as gemma4_litert_audio, AudioOptions, Gemma4Audio};
use barz_gen::models::gemma4::litert::vision::Gemma4Vision;
use barz_gen::models::qwen4::vision::{self as qwen4_vision, Qwen4Vision};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{Accelerators, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// How an assistant is opened.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The model: a LiteRT-LM bundle, which LiteRT runs, or a folder as Hugging Face holds
    /// the model (`config.json`, its tokenizer, its safetensors), which MLX runs.
    pub model: PathBuf,
    /// The bits MLX rounds a folder's matrices to as it loads them, 4 or 8, in groups of 64;
    /// none for the weights as the folder holds them. A folder converted to fewer bits holds
    /// them rounded already, and is refused with this.
    pub bits: Option<i32>,
    /// Where each model runs.
    pub device: Device,
    pub vision_on_gpu: bool,
    /// The threads the decoder runs on, on the CPU; none for barz's own count, one, with
    /// which Gemma 4's outputs are exact everywhere. A model the size of Qwen4 wants more.
    pub threads: Option<u32>,
    /// The context length.
    pub max_positions: usize,
    /// The soft tokens a photo is given: one of the model's budgets.
    pub image_tokens: usize,
    /// The most tokens one round of an answer may take.
    pub max_tokens: usize,
    /// Whether the model thinks before it answers or calls a tool (`Agent::thinking`): slower,
    /// and what lets it take a request in steps.
    pub thinking: bool,
    /// The most tokens it may think before each answer or call (`Gemma4::thinking_tokens`,
    /// `Qwen4::thinking_tokens`), or no bound.
    pub thinking_tokens: Option<usize>,
    /// How hard it thinks, when it thinks, for a family with degrees of it (Qwen4: `low`,
    /// `high`, `xhigh`).
    pub effort: Effort,
    /// A file every event is appended to.
    pub events: Option<PathBuf>,
    /// A file for the CPU's packed weights (`CpuOptions::xnnpack_weight_cache`).
    pub xnnpack_weight_cache: Option<PathBuf>,
    /// A folder the application owns, where the GPU's delegate keeps the programs it
    /// compiles for the decoder (`GpuOptions::serialization_dir`), under a name made of the
    /// bundle's path, size and time of change. With it a second opening is quicker: on an
    /// M5, Gemma 4 in 0.5 s for 1.6, Qwen4 in 4.8 s for 11.3.
    pub gpu_cache: Option<PathBuf>,
}

impl Config {
    /// From JSON: `model` (required), `bits` (4 or 8, for MLX; the weights as they are),
    /// `device` and `vision_device` (`"gpu"` or `"cpu"`; the
    /// second defaults to the first), `threads` (the CPU's, 1), `max_positions` (4096),
    /// `image_tokens` (280),
    /// `max_tokens` (768), `thinking` (false for none, true for as much as the model likes,
    /// or the most tokens before each answer or call; false), `events`,
    /// `effort` (`"low"`, `"high"` or `"xhigh"`, for a family with degrees of thinking;
    /// high), `xnnpack_weight_cache`, `gpu_cache`. A key it does not know is refused: a
    /// misspelt setting is not left to act as its default.
    pub fn from_json(text: &str) -> Result<Config, String> {
        let value: Value = serde_json::from_str(text).map_err(|e| format!("the configuration: {e}"))?;
        Config::from_object(value.as_object().ok_or("the configuration is not a JSON object")?)
    }

    /// As [`Config::from_json`], from the object itself: an application with settings of its
    /// own takes them out first.
    pub fn from_object(object: &Map<String, Value>) -> Result<Config, String> {
        const KEYS: [&str; 13] = [
            "bits",
            "effort",
            "thinking",
            "model",
            "device",
            "vision_device",
            "threads",
            "max_positions",
            "image_tokens",
            "max_tokens",
            "events",
            "xnnpack_weight_cache",
            "gpu_cache",
        ];
        if let Some(unknown) = object.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(format!("the configuration has no setting {unknown:?}"));
        }
        let number = |key: &str, default: usize| match object.get(key) {
            None | Some(Value::Null) => Ok(default),
            Some(n) => n
                .as_u64()
                .map(|n| n as usize)
                .ok_or(format!("{key} is a whole number, not {n}")),
        };
        let on_gpu = on_gpu(object, "device", true)?;
        let (thinking, thinking_tokens) = match object.get("thinking") {
            // Off unless asked for. A bound on it is not the default either: a thought closed
            // for the model went on as its answer, in a session on a phone.
            None | Some(Value::Null) => (false, None),
            Some(Value::Bool(on)) => (*on, None),
            Some(n) => match n.as_u64() {
                Some(tokens) if tokens > 0 => (true, Some(tokens as usize)),
                _ => return Err(format!("thinking is true, false or a number of tokens, not {n}")),
            },
        };
        Ok(Config {
            model: path(object, "model")?.ok_or("the configuration names no model")?,
            bits: match object.get("bits") {
                None | Some(Value::Null) => None,
                Some(n) => match n.as_i64() {
                    Some(bits @ (4 | 8)) => Some(bits as i32),
                    _ => return Err(format!("bits is 4 or 8, not {n}")),
                },
            },
            device: if on_gpu { Device::Gpu } else { Device::Cpu },
            vision_on_gpu: self::on_gpu(object, "vision_device", on_gpu)?,
            threads: match number("threads", 0)? {
                0 => None,
                threads => Some(threads as u32),
            },
            max_positions: number("max_positions", 4096)?,
            image_tokens: number("image_tokens", 280)?,
            max_tokens: number("max_tokens", 768)?,
            thinking,
            thinking_tokens,
            effort: match object.get("effort") {
                None | Some(Value::Null) => Effort::default(),
                Some(given) => given
                    .as_str()
                    .and_then(Effort::named)
                    .ok_or(format!("effort is \"low\", \"high\" or \"xhigh\", not {given}"))?,
            },
            events: path(object, "events")?,
            xnnpack_weight_cache: path(object, "xnnpack_weight_cache")?,
            gpu_cache: path(object, "gpu_cache")?,
        })
    }
}

/// A configuration's `key` as a path, if it is set.
pub fn path(object: &Map<String, Value>, key: &str) -> Result<Option<PathBuf>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(PathBuf::from(s))),
        Some(other) => Err(format!("{key} is a path, not {other}")),
    }
}

/// Whether a configuration's `key` names the GPU (`"gpu"`, or `"cpu"`), or `default` unset.
pub fn on_gpu(object: &Map<String, Value>, key: &str, default: bool) -> Result<bool, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) if s == "gpu" => Ok(true),
        Some(Value::String(s)) if s == "cpu" => Ok(false),
        Some(other) => Err(format!("{key} is \"gpu\" or \"cpu\", not {other}")),
    }
}

/// A model family an assistant can be opened on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Gemma4,
    Qwen4,
}

impl Family {
    /// The family whose tokens `tokenizer` has: a family's format is written in its own
    /// marks, and no other family's tokenizer has them.
    pub fn of(tokenizer: &Tokenizer) -> Result<Family, String> {
        let has = |piece: &str| tokenizer.piece_to_id(piece).is_some();
        if has("<|turn>") && has("<|tool_call>") {
            Ok(Family::Gemma4)
        } else if has("<|im_start|>") && has("<tool_call>") && has("<think>") {
            Ok(Family::Qwen4)
        } else {
            Err("the model's tokenizer is neither Gemma 4's nor Qwen4's: barz has no format for this model".into())
        }
    }

    /// Its name, as the `session` event tells it.
    pub fn name(self) -> &'static str {
        match self {
            Family::Gemma4 => "gemma4",
            Family::Qwen4 => "qwen4",
        }
    }
}

/// The assistant's agent: a model on either runtime, and its family's format.
pub type AssistantAgent = Agent<Box<dyn CausalLm>, Box<dyn Format>>;

/// The model a configuration names, by what is there: a file is a LiteRT-LM bundle, a folder
/// is MLX's to run.
enum Source {
    Bundle(Bundle),
    Folder,
}

impl Source {
    fn open(config: &Config) -> Result<(Source, Tokenizer), String> {
        let model = &config.model;
        let at = |path: &Path, e: String| format!("{}: {e}", path.display());
        if !model.is_dir() {
            if config.bits.is_some() {
                return Err("bits is MLX's, and this model is a bundle, which LiteRT runs as it is".into());
            }
            let bundle = Bundle::open(model).map_err(|e| at(model, e.to_string()))?;
            let tokenizer = Tokenizer::from_bundle(&bundle).map_err(|e| e.to_string())?;
            return Ok((Source::Bundle(bundle), tokenizer));
        }
        if !cfg!(all(
            feature = "mlx",
            any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
        )) {
            return Err(at(
                model,
                "a folder is a model for MLX, which this barz does not have (macOS only)".into(),
            ));
        }
        // What only LiteRT has is refused, not left to do nothing.
        for (setting, given) in [
            ("threads", config.threads.is_some()),
            ("xnnpack_weight_cache", config.xnnpack_weight_cache.is_some()),
            ("gpu_cache", config.gpu_cache.is_some()),
        ] {
            if given {
                return Err(format!("{setting} is LiteRT's, and this model runs on MLX"));
            }
        }
        // MLX's CPU has no kernels of its own for 16-bit floats: minutes an answer.
        if config.device == Device::Cpu || !config.vision_on_gpu {
            return Err("MLX runs a model on the GPU alone; on the CPU, LiteRT runs its bundle".into());
        }
        // Qwen4 is published with a tokenizer of another kind at the top, and this one below.
        let path = ["tokenizer.json", "tokenizer-compat/tokenizer.json"].map(|name| model.join(name));
        let path = path.iter().find(|path| path.is_file()).unwrap_or(&path[0]);
        let bytes = std::fs::read(path).map_err(|e| at(path, e.to_string()))?;
        let tokenizer = Tokenizer::from_hf_json(&bytes).map_err(|e| at(path, e.to_string()))?;
        Ok((Source::Folder, tokenizer))
    }

    fn runtime(&self) -> &'static str {
        match self {
            Source::Bundle(_) => "litert",
            Source::Folder => "mlx",
        }
    }
}

/// `vision`, if it takes a photo of as many tokens as `config` gives one.
fn takes(config: &Config, vision: impl Vision + 'static) -> Result<Box<dyn Vision>, String> {
    let budgets = vision.budgets();
    if !budgets.contains(&config.image_tokens) {
        return Err(format!(
            "a photo of {} tokens; the model takes {budgets:?}",
            config.image_tokens
        ));
    }
    Ok(Box::new(vision))
}

/// The name of a device, as events tell it.
fn device(gpu: bool) -> &'static str {
    if gpu { "gpu" } else { "cpu" }
}

/// What an assistant's agent is made of, loaded.
type Loaded = (Box<dyn CausalLm>, Box<dyn Format>);

/// Loads a Gemma 4 [`AudioEncoder`] on the first valid audio clip, telling `events`
/// (`loading` / `loaded`) once it succeeds. A failed load leaves the slot empty so a later
/// clip retries, while `Agent::send_with` rolls back the failed turn so later text or audio
/// turns continue cleanly.
struct LazyAudio {
    events: Events,
    device: &'static str,
    min_samples: usize,
    load: Box<dyn FnMut() -> Result<Box<dyn AudioEncoder>, String>>,
    loaded: Option<Box<dyn AudioEncoder>>,
}

impl LazyAudio {
    fn new(
        events: Events,
        device: &'static str,
        min_samples: usize,
        load: impl FnMut() -> Result<Box<dyn AudioEncoder>, String> + 'static,
    ) -> Self {
        Self {
            events,
            device,
            min_samples,
            load: Box::new(load),
            loaded: None,
        }
    }

    fn get_or_load(&mut self) -> barz_gen::causal_lm::Result<&mut dyn AudioEncoder> {
        if self.loaded.is_none() {
            let load = &mut self.load;
            let encoder = self
                .events
                .loading("audio", self.device, load)
                .map_err(|e| barz_gen::causal_lm::Error::Runtime(e.into()))?;
            self.loaded = Some(encoder);
        }
        Ok(self.loaded.as_deref_mut().expect("just loaded"))
    }
}

impl AudioEncoder for LazyAudio {
    fn embed(
        &mut self,
        frames: &barz_gen::models::gemma4::audio::Frames,
    ) -> barz_gen::causal_lm::Result<Vec<std::sync::Arc<[f32]>>> {
        self.get_or_load()?.embed(frames)
    }

    fn embed_samples(&mut self, samples: &[f32]) -> barz_gen::causal_lm::Result<Vec<std::sync::Arc<[f32]>>> {
        use barz_gen::models::gemma4::audio::{MAX_SAMPLES, SAMPLE_RATE};
        // Reject malformed or too-short clips before loading weights or emitting a `loading` event.
        if samples.is_empty() {
            return Err(barz_gen::causal_lm::Error::Invalid(
                "Gemma 4 audio: audio clip is empty (0 samples)".into(),
            ));
        }
        if samples.len() < self.min_samples {
            return Err(barz_gen::causal_lm::Error::Invalid(format!(
                "Gemma 4 audio: audio clip has {} samples, shorter than the {} samples needed for one frame",
                samples.len(),
                self.min_samples,
            )));
        }
        if samples.len() > MAX_SAMPLES {
            return Err(barz_gen::causal_lm::Error::Invalid(format!(
                "Gemma 4 audio: audio clip has {} samples ({:.2} s), exceeding the 30 s limit of {MAX_SAMPLES} samples",
                samples.len(),
                samples.len() as f64 / SAMPLE_RATE as f64,
            )));
        }
        if let Some((idx, &val)) = samples.iter().enumerate().find(|&(_, &v)| !v.is_finite()) {
            return Err(barz_gen::causal_lm::Error::Invalid(format!(
                "Gemma 4 audio: audio sample at index {idx} is not finite ({val})"
            )));
        }
        self.get_or_load()?.embed_samples(samples)
    }
}

/// The assistant: one conversation, told as events.
#[derive(Debug)]
pub struct Assistant {
    events: Events,
    agent: AssistantAgent,
}

impl Assistant {
    /// Loads the models `config` names, telling `sink` every event from the first, a failure
    /// among them: whatever goes wrong here is told as an `error` event before it is returned.
    pub fn open(config: &Config, sink: impl FnMut(&str) + 'static) -> Result<Assistant, String> {
        let recorder = Recorder::new(sink, config.events.as_deref())?;
        let events = Events::new(recorder);
        match Self::load(config, &events) {
            Ok(agent) => Ok(Assistant { events, agent }),
            Err(message) => events.fail(message),
        }
    }

    fn load(config: &Config, events: &Events) -> Result<AssistantAgent, String> {
        // The model is opened before anything is told, so the session says its family; one
        // that cannot be opened is told by the error alone.
        let opened = Source::open(config).and_then(|(source, tokenizer)| {
            let family = Family::of(&tokenizer)?;
            Ok((source, tokenizer, family))
        });
        events.emit(
            "session",
            json!({
                "schema": SCHEMA,
                "barz": env!("CARGO_PKG_VERSION"),
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "model": config.model.file_name().map(|n| n.to_string_lossy()),
                "runtime": opened.as_ref().ok().map(|(source, _, _)| source.runtime()),
                "family": opened.as_ref().ok().map(|(_, _, family)| family.name()),
                "max_positions": config.max_positions,
                "image_tokens": config.image_tokens,
                "max_tokens": config.max_tokens,
                "thinking": config.thinking,
                "thinking_tokens": config.thinking_tokens,
                "effort": config.effort.name(),
            }),
        );
        let (source, tokenizer, family) = opened?;
        let (lm, format) = match source {
            Source::Bundle(bundle) => Self::on_litert(config, events, &bundle, tokenizer, family)?,
            Source::Folder => Self::on_mlx(config, events, tokenizer, family)?,
        };
        let mut agent = Agent::new(
            lm,
            format,
            AgentOptions {
                max_tokens: config.max_tokens,
                ..AgentOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;
        agent.thinking(config.thinking);
        agent.effort(config.effort);
        Ok(agent)
    }

    /// The model in the folder `config` names, on MLX: Gemma 4, with its vision models if they
    /// are there, or Qwen4 with its own, likewise.
    #[cfg(all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    ))]
    fn on_mlx(config: &Config, events: &Events, tokenizer: Tokenizer, family: Family) -> Result<Loaded, String> {
        use barz_gen::models::gemma4::mlx::audio::{self as gemma4_audio, Gemma4MlxAudio};
        use barz_gen::models::gemma4::mlx::vision::{self, Gemma4MlxVision};
        use barz_gen::models::gemma4::mlx::{self as gemma4, Gemma4Mlx};
        use barz_gen::models::qwen4::mlx::vision::{self as qwen4_vision, Qwen4MlxVision};
        use barz_gen::models::qwen4::mlx::{self as qwen4, Qwen4Mlx};
        const GROUP: i32 = 64;
        let at = |e: barz_gen::causal_lm::Error| format!("{}: {e}", config.model.display());
        match family {
            Family::Gemma4 => {
                let lm = events.loading("decoder", device(true), || {
                    let options = gemma4::Options {
                        device: gemma4::Device::Gpu,
                        weights: config
                            .bits
                            .map_or(gemma4::Weights::Stored, |bits| gemma4::Weights::Quantized {
                                bits,
                                group_size: GROUP,
                            }),
                        max_positions: config.max_positions,
                    };
                    Gemma4Mlx::load(&config.model, options).map_err(at)
                })?;
                let mut vision: Option<Box<dyn Vision>> = None;
                if vision::present(&config.model).map_err(at)? {
                    let loaded = events.loading("vision", device(true), || {
                        Gemma4MlxVision::load(&config.model, gemma4::Device::Gpu, gemma4::Weights::Stored).map_err(at)
                    })?;
                    vision = Some(takes(config, loaded)?);
                }
                let mut audio: Option<Box<dyn AudioEncoder>> = None;
                if let Some(spec) = gemma4_audio::spec(&config.model).map_err(at)? {
                    let dir = config.model.clone();
                    let events = events.clone();
                    let dev = device(spec.device == gemma4::Device::Gpu);
                    audio = Some(Box::new(LazyAudio::new(events, dev, spec.min_samples, move || {
                        Gemma4MlxAudio::load(&dir)
                            .map(|loaded| Box::new(loaded) as Box<dyn AudioEncoder>)
                            .map_err(|e| format!("{}: {e}", dir.display()))
                    })));
                }
                let render_options = barz_gen::models::gemma4::RenderOptions::from_dir(&config.model)
                    .map_err(|e| format!("{}: {e}", config.model.display()))?;
                let mut format = Gemma4::new(tokenizer, vision, config.image_tokens)
                    .render_options(render_options)
                    .thinking_tokens(config.thinking_tokens);
                if let Some(audio) = audio {
                    format = format.audio(audio);
                }
                Ok((Box::new(lm), Box::new(format)))
            }
            Family::Qwen4 => {
                let lm = events.loading("decoder", device(true), || {
                    let options = qwen4::Options {
                        device: qwen4::Device::Gpu,
                        weights: config
                            .bits
                            .map_or(qwen4::Weights::Stored, |bits| qwen4::Weights::Quantized {
                                bits,
                                group_size: GROUP,
                            }),
                        max_positions: config.max_positions,
                    };
                    Qwen4Mlx::load(&config.model, options).map_err(at)
                })?;
                let mut format = Qwen4::new(tokenizer)
                    .map_err(|e| e.to_string())?
                    .thinking_tokens(config.thinking_tokens);
                if qwen4_vision::present(&config.model).map_err(at)? {
                    let vision = events.loading("vision", device(true), || {
                        Qwen4MlxVision::load(&config.model).map_err(at)
                    })?;
                    format = format.vision(vision, config.image_tokens).map_err(|e| e.to_string())?;
                }
                Ok((Box::new(lm), Box::new(format)))
            }
        }
    }

    #[cfg(not(all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )))]
    fn on_mlx(_: &Config, _: &Events, _: Tokenizer, _: Family) -> Result<Loaded, String> {
        unreachable!("Source::open refuses a folder here")
    }

    /// The models of `bundle`, on LiteRT.
    fn on_litert(
        config: &Config,
        events: &Events,
        bundle: &Bundle,
        tokenizer: Tokenizer,
        family: Family,
    ) -> Result<Loaded, String> {
        let environment = EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        };
        let lm = events.loading("decoder", device(config.device == Device::Gpu), || {
            let mut options = Options {
                max_positions: config.max_positions,
                device: config.device,
                environment: environment.clone(),
                ..Options::default()
            };
            options.cpu.xnnpack_weight_cache = config.xnnpack_weight_cache.clone();
            if config.threads.is_some() {
                options.cpu.num_threads = config.threads;
            }
            if let Some(folder) = &config.gpu_cache {
                options
                    .keep_gpu_programs(folder, bundle)
                    .map_err(|e| format!("{}: {e}", folder.display()))?;
            }
            BundleLm::load(bundle, options).map_err(|e| e.to_string())
        })?;
        let format: Box<dyn Format> = match family {
            Family::Gemma4 => {
                let vision = events.loading("vision", device(config.vision_on_gpu), || {
                    let options = VisionOptions {
                        accelerators: if config.vision_on_gpu {
                            Accelerators::GPU
                        } else {
                            Accelerators::CPU
                        },
                        environment: environment.clone(),
                        ..VisionOptions::default()
                    };
                    Gemma4Vision::load(bundle, options).map_err(|e| e.to_string())
                })?;
                let vision = takes(config, vision)?;
                let mut format =
                    Gemma4::new(tokenizer, Some(vision), config.image_tokens).thinking_tokens(config.thinking_tokens);
                if gemma4_litert_audio::present(bundle) {
                    let model_path = config.model.clone();
                    let on_gpu = config.device == Device::Gpu;
                    let env = environment.clone();
                    let events = events.clone();
                    let lazy = LazyAudio::new(events, device(on_gpu), MEL_MIN_SAMPLES, move || {
                        let bundle = Bundle::open(&model_path).map_err(|e| format!("{}: {e}", model_path.display()))?;
                        let options = AudioOptions {
                            accelerators: gemma4_litert_audio::accelerators(on_gpu),
                            environment: env.clone(),
                            ..AudioOptions::default()
                        };
                        Gemma4Audio::load(&bundle, options)
                            .map(|loaded| Box::new(loaded) as Box<dyn AudioEncoder>)
                            .map_err(|e| e.to_string())
                    });
                    format = format.audio(Box::new(lazy));
                }
                Box::new(format)
            }
            Family::Qwen4 => {
                let qwen4 = Qwen4::new(tokenizer)
                    .map_err(|e| e.to_string())?
                    .thinking_tokens(config.thinking_tokens);
                // A bundle cut down to text has no vision models, and takes no photo.
                if !qwen4_vision::present(bundle) {
                    Box::new(qwen4)
                } else {
                    let vision = events.loading("vision", device(config.vision_on_gpu), || {
                        let options = VisionOptions {
                            accelerators: if config.vision_on_gpu {
                                Accelerators::GPU
                            } else {
                                Accelerators::CPU
                            },
                            environment: environment.clone(),
                            ..VisionOptions::default()
                        };
                        Qwen4Vision::load(bundle, options).map_err(|e| e.to_string())
                    })?;
                    Box::new(qwen4.vision(vision, config.image_tokens).map_err(|e| e.to_string())?)
                }
            }
        };
        Ok((Box::new(lm), format))
    }

    /// The agent, to set its system prompt and register tools on.
    pub fn agent(&mut self) -> &mut AssistantAgent {
        &mut self.agent
    }

    /// Where the assistant tells its events, for an application to tell its own.
    pub fn events(&self) -> &Events {
        &self.events
    }

    /// The user's turn: `text`, and with `photo` a new photo (at most one per turn; mixed or
    /// multiple media in one turn go through [`Agent::send_with`]). The answer streams as
    /// events, from `turn_start` to `turn_end`.
    pub fn send(&mut self, text: &str, photo: Option<Image>) -> Result<(), String> {
        let turn = self.events.next_turn();
        self.events.emit(
            "turn_start",
            json!({
                "turn": turn,
                "text": text,
                "photo": photo.as_ref().map(|p| json!({"width": p.width, "height": p.height})),
            }),
        );
        let start = Instant::now();
        let events = self.events.clone();
        let images: Vec<Image> = photo.into_iter().collect();
        match self.agent.send(text, &images, |event| events.agent(start, event)) {
            Ok(_) => Ok(()),
            Err(e) => self.events.fail(format!("turn {turn}: {e}")),
        }
    }

    /// The user's turn: `text`, and a `video` (one per turn; mixed or multiple media in one
    /// turn go through [`Agent::send_with`]). The answer streams as events, from `turn_start`
    /// to `turn_end`. A model family that takes no video refuses it.
    pub fn send_video(&mut self, text: &str, video: Video) -> Result<(), String> {
        let turn = self.events.next_turn();
        let (width, height) = video.frames.first().map_or((0, 0), |f| (f.width, f.height));
        self.events.emit(
            "turn_start",
            json!({
                "turn": turn,
                "text": text,
                "photo": Value::Null,
                "video": {"frames": video.frames.len(), "width": width, "height": height},
            }),
        );
        let start = Instant::now();
        let events = self.events.clone();
        match self
            .agent
            .send_with(text, &[Media::Video(video)], |event| events.agent(start, event))
        {
            Ok(_) => Ok(()),
            Err(e) => self.events.fail(format!("turn {turn}: {e}")),
        }
    }

    /// The user's turn: `text`, and an `audio` clip (16 kHz mono up to 30 s; mixed or multiple
    /// media in one turn go through [`Agent::send_with`]). A model without audio support refuses it.
    pub fn send_audio(&mut self, text: &str, audio: Audio) -> Result<(), String> {
        let turn = self.events.next_turn();
        self.events.emit(
            "turn_start",
            json!({
                "turn": turn,
                "text": text,
                "photo": Value::Null,
                "audio": {"samples": audio.samples.len(), "sample_rate": audio.sample_rate},
            }),
        );
        let start = Instant::now();
        let events = self.events.clone();
        match self
            .agent
            .send_with(text, &[Media::Audio(audio)], |event| events.agent(start, event))
        {
            Ok(_) => Ok(()),
            Err(e) => self.events.fail(format!("turn {turn}: {e}")),
        }
    }

    /// Turns the model's thinking on or off, from its next turn (`Agent::thinking`), and
    /// says so.
    pub fn set_thinking(&mut self, on: bool) {
        self.agent.thinking(on);
        self.events.emit("thinking_set", json!({"on": on}));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_configuration_is_read_whole_or_refused() {
        let config = Config::from_json(r#"{"model": "/b/model.litertlm", "device": "cpu"}"#).unwrap();
        assert_eq!(config.model, PathBuf::from("/b/model.litertlm"));
        assert_eq!(config.device, Device::Cpu);
        assert_eq!(config.threads, None, "barz's own count unless one is given");
        let threads = Config::from_json(r#"{"model": "b", "threads": 8}"#).unwrap().threads;
        assert_eq!(threads, Some(8));
        assert!(!config.vision_on_gpu, "the vision encoder follows the decoder's device");
        assert_eq!(
            (config.max_positions, config.image_tokens, config.max_tokens),
            (4096, 280, 768)
        );
        // The model does not think unless asked to.
        assert_eq!((config.thinking, config.thinking_tokens), (false, None));
        let thinking = |value: &str| {
            let config = Config::from_json(&format!(r#"{{"model": "b", "thinking": {value}}}"#))?;
            Ok::<_, String>((config.thinking, config.thinking_tokens))
        };
        assert_eq!(thinking("false"), Ok((false, None)));
        assert_eq!(thinking("true"), Ok((true, None)), "as much as it likes");
        assert_eq!(thinking("40"), Ok((true, Some(40))));
        assert!(thinking("0").is_err() && thinking(r#""yes""#).is_err());
        assert!(config.events.is_none());
        assert_eq!(config.bits, None, "the weights as they are");
        assert_eq!(Config::from_json(r#"{"model": "b", "bits": 8}"#).unwrap().bits, Some(8));

        for (bad, why) in [
            (r#"{"device": "gpu"}"#, "no model"),
            (r#"{"model": "b", "devise": "cpu"}"#, "no setting \"devise\""),
            (r#"{"model": "b", "device": "npu"}"#, "\"gpu\" or \"cpu\""),
            (r#"{"model": "b", "max_positions": -1}"#, "whole number"),
            (r#"{"model": "b", "bits": 3}"#, "4 or 8"),
            (r#"["model"]"#, "not a JSON object"),
        ] {
            let error = Config::from_json(bad).unwrap_err();
            assert!(error.contains(why), "{bad}: {error}");
        }
    }

    #[test]
    fn lazy_audio_loads_on_first_valid_clip_and_recovers_from_load_failure() {
        use barz_gen::causal_lm::Input;
        use barz_gen::models::gemma4::audio::{AudioEncoder, Frames};
        use barz_gen::models::gemma4::{AUDIO, BEGIN_AUDIO, END_AUDIO};
        use barz_gen::tokenizer::TokenId;
        use std::cell::{Cell, RefCell};
        use std::rc::Rc;
        use std::sync::Arc;

        // Synthetic Gemma 4 tokenizer with the audio control pieces matching real token IDs.
        let mut vocab = serde_json::Map::new();
        for i in 0..110usize {
            let name = match i {
                0 => "<pad>".into(),
                1 => "<eos>".into(),
                2 => "<bos>".into(),
                3 => "<unk>".into(),
                49 => "<|tool_call>".into(),
                50 => "<|tool_response>".into(),
                52 => "<|\"|>".into(),
                105 => "<|turn>".into(),
                106 => "<turn|>".into(),
                _ => format!("<unused{i}>"),
            };
            vocab.insert(name, (i as u64).into());
        }
        let mut next = 110u64;
        for ch in ["\u{2581}", "\n", "<", "|", ">", ".", "!", "?"] {
            vocab.insert(ch.into(), next.into());
            next += 1;
        }
        for b in b'a'..=b'z' {
            vocab.insert((b as char).to_string(), next.into());
            next += 1;
        }
        for b in b'A'..=b'Z' {
            vocab.insert((b as char).to_string(), next.into());
            next += 1;
        }
        for b in b'0'..=b'9' {
            vocab.insert((b as char).to_string(), next.into());
            next += 1;
        }
        for byte in 0..=255u8 {
            vocab.insert(format!("<0x{byte:02X}>"), next.into());
            next += 1;
        }
        // Fill contiguous filler IDs up to END_AUDIO (258883) so `expand_media` finds real IDs.
        for id in next..=(END_AUDIO as u64) {
            let piece = match id as TokenId {
                BEGIN_AUDIO => "<|audio>".into(),
                AUDIO => "<|audio|>".into(),
                END_AUDIO => "<audio|>".into(),
                _ => format!("<u{id}>"),
            };
            vocab.insert(piece, id.into());
        }
        let tok_json = json!({
            "model": {"type": "BPE", "unk_token": "<unk>", "byte_fallback": true, "vocab": vocab, "merges": []},
            "added_tokens": [
                {"id": 0, "content": "<pad>", "special": true},
                {"id": 1, "content": "<eos>", "special": true},
                {"id": 2, "content": "<bos>", "special": true},
                {"id": 3, "content": "<unk>", "special": true},
                {"id": 49, "content": "<|tool_call>", "special": true},
                {"id": 50, "content": "<|tool_response>", "special": true},
                {"id": 52, "content": "<|\"|>", "special": true},
                {"id": 105, "content": "<|turn>", "special": true},
                {"id": 106, "content": "<turn|>", "special": true},
                {"id": BEGIN_AUDIO, "content": "<|audio>", "special": true},
                {"id": AUDIO, "content": "<|audio|>", "special": true},
                {"id": END_AUDIO, "content": "<audio|>", "special": true}
            ],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"}
            ]}
        });
        let tokenizer = Tokenizer::from_hf_json(tok_json.to_string().as_bytes()).unwrap();
        let turn_end = tokenizer.piece_to_id("<turn|>").unwrap();

        #[derive(Debug)]
        struct FakeLm {
            vocab: usize,
            cache: Vec<Input>,
            replies: Vec<Vec<TokenId>>,
            turn: usize,
            step: usize,
            after_prefill: bool,
            logits: Vec<f32>,
        }
        impl FakeLm {
            fn new(vocab: usize, replies: Vec<Vec<TokenId>>) -> Self {
                Self {
                    vocab,
                    cache: Vec::new(),
                    replies,
                    turn: 0,
                    step: 0,
                    after_prefill: false,
                    logits: vec![0.0; vocab],
                }
            }
        }
        impl CausalLm for FakeLm {
            fn max_positions(&self) -> usize {
                4096
            }
            fn vocab_size(&self) -> usize {
                self.vocab
            }
            fn position(&self) -> usize {
                self.cache.len()
            }
            fn truncate(&mut self, position: usize) -> barz_gen::causal_lm::Result<()> {
                self.cache.truncate(position);
                Ok(())
            }
            fn prefill(&mut self, tokens: &[TokenId]) -> barz_gen::causal_lm::Result<()> {
                self.cache.extend(tokens.iter().copied().map(Input::Token));
                self.after_prefill = true;
                Ok(())
            }
            fn prefill_inputs(&mut self, inputs: &[Input]) -> barz_gen::causal_lm::Result<()> {
                self.cache.extend_from_slice(inputs);
                self.after_prefill = true;
                Ok(())
            }
            fn decode(&mut self, token: TokenId) -> barz_gen::causal_lm::Result<&[f32]> {
                self.decode_input(&Input::Token(token))
            }
            fn decode_input(&mut self, input: &Input) -> barz_gen::causal_lm::Result<&[f32]> {
                self.cache.push(input.clone());
                if self.after_prefill {
                    self.after_prefill = false;
                    self.turn += 1;
                    self.step = 0;
                }
                self.logits.fill(0.0);
                if let Some(&next) = self.replies[self.turn - 1].get(self.step) {
                    self.logits[next as usize] = 1.0;
                }
                self.step += 1;
                Ok(&self.logits)
            }
        }

        struct FakeEncoder;
        impl AudioEncoder for FakeEncoder {
            fn embed(&mut self, _frames: &Frames) -> barz_gen::causal_lm::Result<Vec<Arc<[f32]>>> {
                Ok(vec![Arc::from([0.25f32; 4])])
            }
            fn embed_samples(&mut self, _samples: &[f32]) -> barz_gen::causal_lm::Result<Vec<Arc<[f32]>>> {
                Ok(vec![Arc::from([0.25f32; 4])])
            }
        }

        let reply = |s: &str| {
            let mut ids = tokenizer.encode(s);
            ids.push(turn_end);
            ids
        };
        let lm = FakeLm::new(
            tokenizer.vocab_size(),
            vec![reply("one"), reply("two"), reply("three"), reply("four")],
        );
        let told: Rc<RefCell<Vec<Value>>> = Rc::new(RefCell::new(Vec::new()));
        let sink = told.clone();
        let recorder = Recorder::new(
            move |line| sink.borrow_mut().push(serde_json::from_str(line).unwrap()),
            None,
        )
        .unwrap();
        let events = Events::new(recorder);

        // Loader closure fails once (simulating a missing/misshapen tensor), then succeeds.
        let load_attempts = Rc::new(Cell::new(0usize));
        let attempts_in_closure = load_attempts.clone();
        let lazy = LazyAudio::new(events.clone(), "gpu", MEL_MIN_SAMPLES, move || {
            let n = attempts_in_closure.get() + 1;
            attempts_in_closure.set(n);
            if n == 1 {
                Err("missing audio tensor".into())
            } else {
                Ok(Box::new(FakeEncoder) as Box<dyn AudioEncoder>)
            }
        });
        let format = Gemma4::new(tokenizer, None, 70).audio(Box::new(lazy));
        let agent = Agent::new(
            Box::new(lm) as Box<dyn CausalLm>,
            Box::new(format) as Box<dyn Format>,
            AgentOptions::default(),
        )
        .unwrap();
        let mut assistant = Assistant { events, agent };

        let events_named =
            |name: &str| -> Vec<Value> { told.borrow().iter().filter(|e| e["event"] == name).cloned().collect() };

        // 1. Text turn before any audio does not load the audio encoder.
        assistant.send("hello", None).unwrap();
        assert_eq!(load_attempts.get(), 0);
        assert!(events_named("loading").is_empty());
        assert_eq!(assistant.agent().transcript().len(), 2);

        // 2. Malformed and too-short (1..=160 for E2B) audio clips fail before attempting any weight load.
        let bad_rate = Audio {
            samples: Arc::from([0.0f32; 320]),
            sample_rate: 44_100,
        };
        assert!(assistant.send_audio("bad rate", bad_rate).is_err());
        let bad_nan = Audio {
            samples: Arc::from([0.0f32, f32::NAN]),
            sample_rate: 16_000,
        };
        assert!(assistant.send_audio("bad nan", bad_nan).is_err());
        let too_short_1 = Audio {
            samples: Arc::from([0.0f32; 1]),
            sample_rate: 16_000,
        };
        assert!(assistant.send_audio("too short 1", too_short_1).is_err());
        let too_short_160 = Audio {
            samples: Arc::from([0.0f32; 160]),
            sample_rate: 16_000,
        };
        assert!(assistant.send_audio("too short 160", too_short_160).is_err());
        assert_eq!(load_attempts.get(), 0);
        assert!(events_named("loading").is_empty());
        assert_eq!(assistant.agent().transcript().len(), 2);

        // 3. First valid audio clip triggers load, which fails: error of that turn only,
        //    history unchanged, no `loaded` event.
        let clip1 = Audio {
            samples: Arc::from([0.1f32; 320]),
            sample_rate: 16_000,
        };
        let err = assistant.send_audio("first clip", clip1.clone()).unwrap_err();
        assert!(err.contains("missing audio tensor"), "{err}");
        assert_eq!(load_attempts.get(), 1);
        assert_eq!(events_named("loading").len(), 1);
        assert!(events_named("loaded").is_empty());
        assert_eq!(
            assistant.agent().transcript().len(),
            2,
            "failed audio load must roll back the turn from history"
        );

        // 4. Text turn after failed audio load still works and does not retry audio load.
        assistant.send("text after failure", None).unwrap();
        assert_eq!(load_attempts.get(), 1);
        assert_eq!(assistant.agent().transcript().len(), 4);
        assert!(
            assistant
                .agent()
                .transcript()
                .iter()
                .all(|m| !format!("{m:?}").contains("first clip")),
            "failed audio turn leaked into history: {:?}",
            assistant.agent().transcript()
        );

        // 5. Next audio clip retries the load, succeeds, and emits `loading` + `loaded` once
        //    between `turn_start` and `prompt`.
        let before_retry = told.borrow().len();
        assistant.send_audio("retry clip", clip1).unwrap();
        assert_eq!(load_attempts.get(), 2);
        let retry_events: Vec<Value> = told.borrow()[before_retry..].to_vec();
        let pos = |name: &str| {
            retry_events
                .iter()
                .position(|e| e["event"] == name)
                .unwrap_or_else(|| panic!("missing {name} in {retry_events:?}"))
        };
        assert!(pos("turn_start") < pos("loading"));
        assert!(pos("loading") < pos("loaded"));
        assert!(pos("loaded") < pos("prompt"));
        assert_eq!(events_named("loaded").len(), 1);
        assert_eq!(events_named("loaded")[0]["model"], "audio");
        assert_eq!(events_named("loaded")[0]["device"], "gpu");
        assert_eq!(assistant.agent().transcript().len(), 6);

        // 6. Second audio clip reuses the already-loaded encoder (no extra load or events).
        let clip2 = Audio {
            samples: Arc::from([0.2f32; 320]),
            sample_rate: 16_000,
        };
        assistant.send_audio("second clip", clip2).unwrap();
        assert_eq!(load_attempts.get(), 2);
        assert_eq!(events_named("loading").len(), 2);
        assert_eq!(events_named("loaded").len(), 1);
        assert_eq!(assistant.agent().transcript().len(), 8);
    }
}
