//! An assistant: Gemma 4 from a LiteRT-LM bundle as an [`Agent`], opened from a
//! configuration, that tells everything it does as events ([`crate::record`]).
//!
//! It is what an application opens, whatever it is written in: in Rust it registers its
//! tools on [`Assistant::agent`] and tells events of its own through [`Assistant::events`];
//! through C (`barz-ffi`) it does the same with callbacks. The assistant has no tools of
//! its own.

use crate::gemma4::Gemma4;
use crate::record::{Events, Recorder, SCHEMA};
use crate::{Agent, AgentOptions, Image};
use barz_gen::models::gemma4::litert::vision::{Gemma4Vision, VisionOptions};
use barz_gen::models::gemma4::litert::{Device, Gemma4LiteRt, Options};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{Accelerators, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use serde_json::{Map, Value, json};
use std::path::PathBuf;
use std::time::Instant;

/// How an assistant is opened.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The Gemma 4 LiteRT-LM bundle.
    pub bundle: PathBuf,
    /// Where each model runs.
    pub device: Device,
    pub vision_on_gpu: bool,
    /// The context length.
    pub max_positions: usize,
    /// The soft tokens a photo is given: one of the bundle's budgets.
    pub image_tokens: usize,
    /// The most tokens one round of an answer may take.
    pub max_tokens: usize,
    /// Whether the model thinks before it answers or calls a tool (`Agent::thinking`): slower,
    /// and what lets it take a request in steps.
    pub thinking: bool,
    /// The most tokens it may think before each answer or call (`Gemma4::thinking_tokens`),
    /// or no bound.
    pub thinking_tokens: Option<usize>,
    /// A file every event is appended to.
    pub events: Option<PathBuf>,
    /// A file for the CPU's packed weights (`CpuOptions::xnnpack_weight_cache`).
    pub xnnpack_weight_cache: Option<PathBuf>,
}

impl Config {
    /// From JSON: `bundle` (required), `device` and `vision_device` (`"gpu"` or `"cpu"`; the
    /// second defaults to the first), `max_positions` (4096), `image_tokens` (280),
    /// `max_tokens` (768), `thinking` (false for none, true for as much as the model likes,
    /// or the most tokens before each answer or call; false), `events`,
    /// `xnnpack_weight_cache`. A key it does not know is refused: a misspelt setting is not
    /// left to act as its default.
    pub fn from_json(text: &str) -> Result<Config, String> {
        let value: Value = serde_json::from_str(text).map_err(|e| format!("the configuration: {e}"))?;
        Config::from_object(value.as_object().ok_or("the configuration is not a JSON object")?)
    }

    /// As [`Config::from_json`], from the object itself: an application with settings of its
    /// own takes them out first.
    pub fn from_object(object: &Map<String, Value>) -> Result<Config, String> {
        const KEYS: [&str; 9] = [
            "thinking",
            "bundle",
            "device",
            "vision_device",
            "max_positions",
            "image_tokens",
            "max_tokens",
            "events",
            "xnnpack_weight_cache",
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
            bundle: path(object, "bundle")?.ok_or("the configuration names no bundle")?,
            device: if on_gpu { Device::Gpu } else { Device::Cpu },
            vision_on_gpu: self::on_gpu(object, "vision_device", on_gpu)?,
            max_positions: number("max_positions", 4096)?,
            image_tokens: number("image_tokens", 280)?,
            max_tokens: number("max_tokens", 768)?,
            thinking,
            thinking_tokens,
            events: path(object, "events")?,
            xnnpack_weight_cache: path(object, "xnnpack_weight_cache")?,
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

/// The assistant: one conversation, told as events.
#[derive(Debug)]
pub struct Assistant {
    events: Events,
    agent: Agent<Gemma4LiteRt, Gemma4>,
}

impl Assistant {
    /// Loads the models `config` names, telling `sink` every event from the first.
    pub fn open(config: &Config, sink: impl FnMut(&str) + 'static) -> Result<Assistant, String> {
        let recorder = Recorder::new(sink, config.events.as_deref()).map_err(|e| format!("the event record: {e}"))?;
        let events = Events::new(recorder);
        match Self::load(config, &events) {
            Ok(agent) => Ok(Assistant { events, agent }),
            Err(message) => events.fail(message),
        }
    }

    fn load(config: &Config, events: &Events) -> Result<Agent<Gemma4LiteRt, Gemma4>, String> {
        let name = |gpu: bool| if gpu { "gpu" } else { "cpu" };
        events.emit(
            "session",
            json!({
                "schema": SCHEMA,
                "barz": env!("CARGO_PKG_VERSION"),
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "bundle": config.bundle.file_name().map(|n| n.to_string_lossy()),
                "max_positions": config.max_positions,
                "image_tokens": config.image_tokens,
                "max_tokens": config.max_tokens,
                "thinking": config.thinking,
                "thinking_tokens": config.thinking_tokens,
            }),
        );
        let environment = EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        };
        let bundle = Bundle::open(&config.bundle).map_err(|e| format!("{}: {e}", config.bundle.display()))?;
        let tokenizer = Tokenizer::from_bundle(&bundle).map_err(|e| e.to_string())?;

        let lm = events.loading("decoder", name(config.device == Device::Gpu), || {
            let mut options = Options {
                max_positions: config.max_positions,
                device: config.device,
                environment: environment.clone(),
                ..Options::default()
            };
            options.cpu.xnnpack_weight_cache = config.xnnpack_weight_cache.clone();
            Gemma4LiteRt::load(&bundle, options).map_err(|e| e.to_string())
        })?;
        let vision = events.loading("vision", name(config.vision_on_gpu), || {
            let options = VisionOptions {
                accelerators: if config.vision_on_gpu {
                    Accelerators::GPU
                } else {
                    Accelerators::CPU
                },
                environment: environment.clone(),
                ..VisionOptions::default()
            };
            Gemma4Vision::load(&bundle, options).map_err(|e| e.to_string())
        })?;
        if !vision.budgets().contains(&config.image_tokens) {
            return Err(format!(
                "a photo of {} tokens; the bundle takes {:?}",
                config.image_tokens,
                vision.budgets()
            ));
        }
        let mut agent = Agent::new(
            lm,
            Gemma4::new(tokenizer, Some(vision), config.image_tokens).thinking_tokens(config.thinking_tokens),
            AgentOptions {
                max_tokens: config.max_tokens,
                ..AgentOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;
        agent.thinking(config.thinking);
        Ok(agent)
    }

    /// The agent, to set its system prompt and register tools on.
    pub fn agent(&mut self) -> &mut Agent<Gemma4LiteRt, Gemma4> {
        &mut self.agent
    }

    /// Where the assistant tells its events, for an application to tell its own.
    pub fn events(&self) -> &Events {
        &self.events
    }

    /// The user's turn: `text`, and with `photo` a new photo. The answer streams as events,
    /// from `turn_start` to `turn_end`.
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
        let config = Config::from_json(r#"{"bundle": "/b/model.litertlm", "device": "cpu"}"#).unwrap();
        assert_eq!(config.bundle, PathBuf::from("/b/model.litertlm"));
        assert_eq!(config.device, Device::Cpu);
        assert!(!config.vision_on_gpu, "the vision encoder follows the decoder's device");
        assert_eq!(
            (config.max_positions, config.image_tokens, config.max_tokens),
            (4096, 280, 768)
        );
        // The model does not think unless asked to.
        assert_eq!((config.thinking, config.thinking_tokens), (false, None));
        let thinking = |value: &str| {
            let config = Config::from_json(&format!(r#"{{"bundle": "b", "thinking": {value}}}"#))?;
            Ok::<_, String>((config.thinking, config.thinking_tokens))
        };
        assert_eq!(thinking("false"), Ok((false, None)));
        assert_eq!(thinking("true"), Ok((true, None)), "as much as it likes");
        assert_eq!(thinking("40"), Ok((true, Some(40))));
        assert!(thinking("0").is_err() && thinking(r#""yes""#).is_err());
        assert!(config.events.is_none());

        for (bad, why) in [
            (r#"{"device": "gpu"}"#, "no bundle"),
            (r#"{"bundle": "b", "devise": "cpu"}"#, "no setting \"devise\""),
            (r#"{"bundle": "b", "device": "npu"}"#, "\"gpu\" or \"cpu\""),
            (r#"{"bundle": "b", "max_positions": -1}"#, "whole number"),
            (r#"["bundle"]"#, "not a JSON object"),
        ] {
            let error = Config::from_json(bad).unwrap_err();
            assert!(error.contains(why), "{bad}: {error}");
        }
    }
}
