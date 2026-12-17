//! An assistant that looks at a photo with its user: Gemma 4 as a `barz_agent::Agent` with
//! two tools, `draw_box` and `track`, and LiftFeat following the drawn boxes into later
//! frames of the same scene. Everything it does it tells through a [`Recorder`].
//!
//! Positions are fractions of an image, 0 at its left and top, 1 at its right and bottom,
//! so a caller draws them on whatever size it shows the image at. The model itself writes
//! thousandths (0 to 1000), the scale Gemma 4 gives boxes in.
//!
//! The events, in the order of a session (each also has `seq` and `ms`):
//!
//! - `session`: the events' schema, barz's version, and how it was opened;
//! - `loading`, `loaded`: each model (`decoder`, `vision`, `tracker`), its device and the
//!   milliseconds it took;
//! - `turn_start`: the user's text and whether a new photo came with it;
//! - `prompt`: a round's prompt is made (a new photo encoded by then), of how many inputs,
//!   and `first_token`: the model has read it and begun to write; each with the
//!   milliseconds since the turn started. A turn has a round more for each time it calls
//!   tools;
//! - `text`: more of the answer (`delta`);
//! - `tool_call`, `tool_result`: a tool the model called, its arguments, what it returned;
//! - `context_rebuilt`: the cache could not be kept as it was;
//! - `turn_end`: the turn's milliseconds, and what it reused, ran and generated;
//! - `boxes`: the boxes now drawn, after a turn that changed them;
//! - `tracking`: following began (`on`, with the reference's keypoints) or ended, and why;
//! - `track_frame`: one later frame: where each box is, by what, and the milliseconds the
//!   network and the matching took;
//! - `error`: something failed, in words.

use crate::record::{Recorder, SCHEMA};
use barz_agent::gemma4::Gemma4;
use barz_agent::{Agent, AgentOptions, Event, Image, Rebuild};
use barz_gen::chat::Tool;
use barz_gen::models::gemma4::litert::vision::{Gemma4Vision, VisionOptions};
use barz_gen::models::gemma4::litert::{Device, Gemma4LiteRt, Options};
use barz_gen::tokenizer::Tokenizer;
use barz_infer::litert::LiteRt;
use barz_infer::{LoadedModel, Runtime, Tensor};
use barz_litert::{Accelerators, CompileOptions, EnvironmentOptions, GpuOptions, GpuPrecision, LogSeverity};
use barz_litertlm::Bundle;
use barz_track::{By, Features, Rect, Settings, Tracker};
use serde_json::{Map, Value, json};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

/// The size LiftFeat was converted for, and its descriptors' width.
const NET_HEIGHT: usize = 480;
const NET_WIDTH: usize = 640;
const NET_CHANNELS: usize = 64;

const SYSTEM: &str = "You look at one photo with the user. When asked to find, show or point at things, call \
                      draw_box once for each thing found. Coordinates are integers from 0 to 1000, relative to the \
                      image: y from the top, x from the left. When asked to track or follow the boxes, call track.";

/// The tokens the model may think before each answer or tool call, unless the configuration
/// says otherwise. Measured on the M5's GPU over the test's four turns (tokens written a
/// turn; whether asked to track a thing not yet found it found it first; how much of the
/// cup its box covered):
///
///   no bound   187, 512, 155, 351   chained   0.72
///   192        187, 302, 155, 344   chained   0.72
///   96         120, 209, 110, 384   chained   0.39
///   32          56, 115,  49,  83   stopped after one call   0.39
///
/// The model works out where a thing is while it thinks, so a thought cut short costs the
/// box before it costs the plan. 192 is the least that cost nothing.
const THINKING_TOKENS: usize = 192;

/// How an assistant is opened.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The Gemma 4 LiteRT-LM bundle.
    pub bundle: PathBuf,
    /// LiftFeat converted to LiteRT, or none to answer `track` with a refusal.
    pub tracker: Option<PathBuf>,
    /// Where each model runs.
    pub device: Device,
    pub vision_on_gpu: bool,
    pub tracker_on_gpu: bool,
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
    /// From JSON: `bundle` (required), `tracker`, `device`, `vision_device` and
    /// `tracker_device` (`"gpu"` or `"cpu"`; the last two default to `device`),
    /// `max_positions` (4096), `image_tokens` (280), `max_tokens` (768), `thinking` (false
    /// for none, true for as much as the model likes, or the most tokens before each answer
    /// or call; 192), `events`, `xnnpack_weight_cache`. A key it does not know is refused: a
    /// misspelt setting is not left to act as its default.
    pub fn from_json(text: &str) -> Result<Config, String> {
        let value: Value = serde_json::from_str(text).map_err(|e| format!("the configuration: {e}"))?;
        let object = value.as_object().ok_or("the configuration is not a JSON object")?;
        const KEYS: [&str; 11] = [
            "thinking",
            "bundle",
            "tracker",
            "device",
            "vision_device",
            "tracker_device",
            "max_positions",
            "image_tokens",
            "max_tokens",
            "events",
            "xnnpack_weight_cache",
        ];
        if let Some(unknown) = object.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(format!("the configuration has no setting {unknown:?}"));
        }
        let path = |key: &str| match object.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(PathBuf::from(s))),
            Some(other) => Err(format!("{key} is a path, not {other}")),
        };
        let gpu = |key: &str, default: bool| match object.get(key) {
            None | Some(Value::Null) => Ok(default),
            Some(Value::String(s)) if s == "gpu" => Ok(true),
            Some(Value::String(s)) if s == "cpu" => Ok(false),
            Some(other) => Err(format!("{key} is \"gpu\" or \"cpu\", not {other}")),
        };
        let number = |key: &str, default: usize| match object.get(key) {
            None | Some(Value::Null) => Ok(default),
            Some(n) => n
                .as_u64()
                .map(|n| n as usize)
                .ok_or(format!("{key} is a whole number, not {n}")),
        };
        let on_gpu = gpu("device", true)?;
        let (thinking, thinking_tokens) = match object.get("thinking") {
            None | Some(Value::Null) => (true, Some(THINKING_TOKENS)),
            Some(Value::Bool(on)) => (*on, None),
            Some(n) => match n.as_u64() {
                Some(tokens) if tokens > 0 => (true, Some(tokens as usize)),
                _ => return Err(format!("thinking is true, false or a number of tokens, not {n}")),
            },
        };
        Ok(Config {
            bundle: path("bundle")?.ok_or("the configuration names no bundle")?,
            tracker: path("tracker")?,
            device: if on_gpu { Device::Gpu } else { Device::Cpu },
            vision_on_gpu: gpu("vision_device", on_gpu)?,
            tracker_on_gpu: gpu("tracker_device", on_gpu)?,
            max_positions: number("max_positions", 4096)?,
            image_tokens: number("image_tokens", 280)?,
            max_tokens: number("max_tokens", 768)?,
            thinking,
            thinking_tokens,
            events: path("events")?,
            xnnpack_weight_cache: path("xnnpack_weight_cache")?,
        })
    }
}

/// A box drawn on the photo, in fractions of it.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelledBox {
    pub label: String,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl LabelledBox {
    fn json(&self) -> Value {
        json!({"label": self.label, "x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1})
    }
}

/// The boxes drawn, and the turn they were drawn in: a turn that draws starts afresh.
#[derive(Debug, Default)]
struct Drawn {
    turn: u64,
    boxes: Vec<LabelledBox>,
}

/// How an image lies in the network's frame, which is wider than tall: a tall image is
/// turned over its diagonal (x and y exchanged), so it fills the frame instead of being
/// squashed into it. Matching does not mind, as long as both images are turned alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Lie {
    transposed: bool,
}

impl Lie {
    fn of(width: usize, height: usize) -> Lie {
        Lie {
            transposed: height > width,
        }
    }

    /// A fraction of the image as a pixel of the network's frame.
    fn to_net(self, x: f64, y: f64) -> (f64, f64) {
        let (x, y) = if self.transposed { (y, x) } else { (x, y) };
        (x * (NET_WIDTH - 1) as f64, y * (NET_HEIGHT - 1) as f64)
    }

    /// A pixel of the network's frame as a fraction of the image.
    fn out_of_net(self, x: f64, y: f64) -> (f64, f64) {
        let (x, y) = (x / (NET_WIDTH - 1) as f64, y / (NET_HEIGHT - 1) as f64);
        if self.transposed { (y, x) } else { (x, y) }
    }
}

/// `rgb` (`height` rows of `width` pixels, a byte a channel) as the network takes it:
/// channels first, 0 to 1, resampled to its frame (bilinear; an image already that size is
/// taken as it is).
fn net_input(rgb: &[u8], width: usize, height: usize, lie: Lie) -> Vec<f32> {
    let mut out = vec![0f32; 3 * NET_HEIGHT * NET_WIDTH];
    // The source's extent along the frame's x and y.
    let (along_x, along_y) = if lie.transposed {
        (height, width)
    } else {
        (width, height)
    };
    let at = |a: usize, b: usize, c: usize| {
        // `a` along the frame's x, `b` along its y.
        let (x, y) = if lie.transposed { (b, a) } else { (a, b) };
        rgb[(y * width + x) * 3 + c] as f32
    };
    let source = |i: usize, n: usize, from: usize| {
        // Pixel centres: frame pixel i covers the same share of the source.
        let s = ((i as f32 + 0.5) * from as f32 / n as f32 - 0.5).clamp(0.0, (from - 1) as f32);
        let low = s.floor() as usize;
        (low, (low + 1).min(from - 1), s - low as f32)
    };
    for y in 0..NET_HEIGHT {
        let (y0, y1, fy) = source(y, NET_HEIGHT, along_y);
        for x in 0..NET_WIDTH {
            let (x0, x1, fx) = source(x, NET_WIDTH, along_x);
            for c in 0..3 {
                let top = at(x0, y0, c) * (1.0 - fx) + at(x1, y0, c) * fx;
                let bottom = at(x0, y1, c) * (1.0 - fx) + at(x1, y1, c) * fx;
                out[(c * NET_HEIGHT + y) * NET_WIDTH + x] = (top * (1.0 - fy) + bottom * fy) / 255.0;
            }
        }
    }
    out
}

/// LiftFeat, loaded.
struct FeatureModel {
    model: Box<dyn LoadedModel>,
    descriptors_at: usize,
    heatmap_at: usize,
    settings: Settings,
}

impl FeatureModel {
    fn load(path: &std::path::Path, on_gpu: bool) -> Result<FeatureModel, String> {
        let runtime = LiteRt::new().map_err(|e| e.to_string())?;
        let model = if on_gpu {
            // In full precision: in half, LiteRT's default on the GPU, the heatmap is far
            // enough from PyTorch's to move a box (docs/design.md, Local features).
            runtime.load_with(
                path,
                &CompileOptions {
                    accelerators: Accelerators::GPU | Accelerators::CPU,
                    gpu: GpuOptions {
                        precision: Some(GpuPrecision::Fp32),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
        } else {
            runtime.load(path, barz_infer::Device::Cpu)
        }
        .map_err(|e| e.to_string())?;
        let signature = model
            .info()
            .signatures
            .first()
            .cloned()
            .ok_or("the tracker's model has no signature")?;
        let output = |shape: [usize; 4]| {
            let wanted: Vec<Option<usize>> = shape.iter().map(|d| Some(*d)).collect();
            signature
                .outputs
                .iter()
                .position(|spec| spec.shape == wanted)
                .ok_or(format!("the tracker's model has no output of shape {shape:?}"))
        };
        Ok(FeatureModel {
            descriptors_at: output([1, NET_CHANNELS, NET_HEIGHT / 8, NET_WIDTH / 8])?,
            heatmap_at: output([1, 1, NET_HEIGHT, NET_WIDTH])?,
            model,
            settings: Settings::default(),
        })
    }

    /// An image's keypoints and descriptors, and the milliseconds the network took.
    fn features(&mut self, rgb: &[u8], width: usize, height: usize, lie: Lie) -> Result<(Features, f64), String> {
        let input = Tensor::new(vec![1, 3, NET_HEIGHT, NET_WIDTH], net_input(rgb, width, height, lie))
            .map_err(|e| e.to_string())?;
        let start = Instant::now();
        let out = self.model.run(0, &[input]).map_err(|e| e.to_string())?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let grid = out[self.descriptors_at]
            .as_slice::<f32>()
            .ok_or("descriptors are not float32")?;
        let heat = out[self.heatmap_at]
            .as_slice::<f32>()
            .ok_or("the heatmap is not float32")?;
        Ok((
            Features::of(heat, grid, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, &self.settings),
            ms,
        ))
    }
}

/// The reference being followed: the photo's features, and how it lay in the frame.
struct Following {
    tracker: Tracker,
    lie: Lie,
}

/// The assistant: one conversation about one photo at a time.
pub struct Assistant {
    recorder: Rc<RefCell<Recorder>>,
    agent: Agent<Gemma4LiteRt, Gemma4>,
    drawn: Rc<RefCell<Drawn>>,
    turn: Rc<Cell<u64>>,
    track_asked: Rc<Cell<bool>>,
    /// Whether boxes are being followed, where the tools can read it.
    on: Rc<Cell<bool>>,
    /// The photo the conversation is about.
    photo: Option<Image>,
    features: Option<FeatureModel>,
    following: Option<Following>,
}

impl std::fmt::Debug for Assistant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Assistant")
            .field("agent", &self.agent)
            .field("drawn", &self.drawn)
            .field("tracker", &self.features.is_some())
            .field("following", &self.following.is_some())
            .finish()
    }
}

fn thousandths(arguments: &Map<String, Value>, key: &str) -> f64 {
    arguments
        .get(key)
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .clamp(0.0, 1000.0)
        / 1000.0
}

fn function(name: &str, description: &str, properties: Value, required: &[&str]) -> Tool {
    serde_json::from_value(json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }))
    .expect("a tool declaration")
}

impl Assistant {
    /// Loads the models `config` names, telling `sink` every event from the first.
    pub fn open(config: &Config, sink: impl FnMut(&str) + 'static) -> Result<Assistant, String> {
        let recorder = Recorder::new(sink, config.events.as_deref()).map_err(|e| format!("the event record: {e}"))?;
        let recorder = Rc::new(RefCell::new(recorder));
        let told = recorder.clone();
        let result = Self::load(config, recorder);
        if let Err(message) = &result {
            told.borrow_mut().emit("error", json!({"message": message}));
        }
        result
    }

    fn load(config: &Config, recorder: Rc<RefCell<Recorder>>) -> Result<Assistant, String> {
        let name = |gpu: bool| if gpu { "gpu" } else { "cpu" };
        recorder.borrow_mut().emit(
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
        // One step of loading, told before and after, with what it took.
        let timed = |what: &str, device: &str, load: &mut dyn FnMut() -> Result<(), String>| {
            recorder
                .borrow_mut()
                .emit("loading", json!({"model": what, "device": device}));
            let start = Instant::now();
            load()?;
            let ms = (start.elapsed().as_secs_f64() * 1e3).round();
            recorder
                .borrow_mut()
                .emit("loaded", json!({"model": what, "device": device, "load_ms": ms}));
            Ok::<(), String>(())
        };
        let environment = EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        };
        let bundle = Bundle::open(&config.bundle).map_err(|e| format!("{}: {e}", config.bundle.display()))?;
        let tokenizer = Tokenizer::from_bundle(&bundle).map_err(|e| e.to_string())?;

        let (mut lm, mut vision, mut features) = (None, None, None);
        timed("decoder", name(config.device == Device::Gpu), &mut || {
            let mut options = Options {
                max_positions: config.max_positions,
                device: config.device,
                environment: environment.clone(),
                ..Options::default()
            };
            options.cpu.xnnpack_weight_cache = config.xnnpack_weight_cache.clone();
            lm = Some(Gemma4LiteRt::load(&bundle, options).map_err(|e| e.to_string())?);
            Ok(())
        })?;
        timed("vision", name(config.vision_on_gpu), &mut || {
            let options = VisionOptions {
                accelerators: if config.vision_on_gpu {
                    Accelerators::GPU
                } else {
                    Accelerators::CPU
                },
                environment: environment.clone(),
                ..VisionOptions::default()
            };
            vision = Some(Gemma4Vision::load(&bundle, options).map_err(|e| e.to_string())?);
            Ok(())
        })?;
        if let Some(path) = &config.tracker {
            timed("tracker", name(config.tracker_on_gpu), &mut || {
                features = Some(FeatureModel::load(path, config.tracker_on_gpu)?);
                Ok(())
            })?;
        }
        let vision = vision.expect("loaded");
        if !vision.budgets().contains(&config.image_tokens) {
            return Err(format!(
                "a photo of {} tokens; the bundle takes {:?}",
                config.image_tokens,
                vision.budgets()
            ));
        }

        let mut agent = Agent::new(
            lm.expect("loaded"),
            Gemma4::new(tokenizer, Some(vision), config.image_tokens).thinking_tokens(config.thinking_tokens),
            AgentOptions {
                max_tokens: config.max_tokens,
                ..AgentOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;
        agent.system(SYSTEM);
        agent.thinking(config.thinking);

        let drawn = Rc::new(RefCell::new(Drawn::default()));
        let turn = Rc::new(Cell::new(0));
        let track_asked = Rc::new(Cell::new(false));
        let on = Rc::new(Cell::new(false));
        let edge = |what: &str| json!({"type": "integer", "description": what});
        // Two tools, each doing one thing and saying what it needs: `draw_box` puts a box on
        // the photo, `track` follows the boxes there are. Asked to track a thing not yet
        // found, the model has to take two steps, and it is its thinking that gets it there
        // (`Config::thinking`): `track` answers that nothing is boxed, the model reasons that
        // it must draw the box first, and does, then tracks. Nothing here reads the user's
        // words or does a step for the model.
        let (boxes, now, followed, asked) = (drawn.clone(), turn.clone(), on.clone(), track_asked.clone());
        agent.tool(
            function(
                "draw_box",
                "Draws a labelled box on the photo around one thing.",
                json!({
                    "label": {"type": "string", "description": "What is in the box."},
                    "y_min": edge("Top edge, 0 to 1000."),
                    "x_min": edge("Left edge, 0 to 1000."),
                    "y_max": edge("Bottom edge, 0 to 1000."),
                    "x_max": edge("Right edge, 0 to 1000."),
                }),
                &["label", "y_min", "x_min", "y_max", "x_max"],
            ),
            move |arguments| {
                let mut drawn = boxes.borrow_mut();
                // The first box of a turn replaces what earlier turns drew.
                if drawn.turn != now.get() {
                    drawn.turn = now.get();
                    drawn.boxes.clear();
                }
                let (xa, xb) = (thousandths(arguments, "x_min"), thousandths(arguments, "x_max"));
                let (ya, yb) = (thousandths(arguments, "y_min"), thousandths(arguments, "y_max"));
                drawn.boxes.push(LabelledBox {
                    label: arguments
                        .get("label")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    x0: xa.min(xb),
                    y0: ya.min(yb),
                    x1: xa.max(xb),
                    y1: ya.max(yb),
                });
                json!({
                    "drawn": true,
                    "boxes_on_photo": drawn.boxes.len(),
                    "tracking": followed.get() || asked.get(),
                })
            },
        );
        let (asked, boxes, can_track) = (track_asked.clone(), drawn.clone(), features.is_some());
        agent.tool(
            function(
                "track",
                "Switches the camera back to live video and keeps the drawn boxes on their things. A thing \
                 must have a box before it can be tracked: call draw_box for it first.",
                json!({}),
                &[],
            ),
            move |_| {
                if !can_track {
                    return json!({"tracking": false, "reason": "no tracker is loaded"});
                }
                if boxes.borrow().boxes.is_empty() {
                    return json!({"tracking": false, "reason": "no boxes are drawn yet"});
                }
                asked.set(true);
                json!({"tracking": true, "boxes": boxes.borrow().boxes.len()})
            },
        );
        Ok(Assistant {
            recorder,
            agent,
            drawn,
            turn,
            track_asked,
            on,
            photo: None,
            features,
            following: None,
        })
    }

    fn emit(&self, event: &str, fields: Value) {
        self.recorder.borrow_mut().emit(event, fields);
    }

    /// Tells an error and hands it back.
    fn fail<T>(&self, message: String) -> Result<T, String> {
        self.emit("error", json!({"message": message}));
        Err(message)
    }

    /// The boxes now drawn.
    pub fn boxes(&self) -> Vec<LabelledBox> {
        self.drawn.borrow().boxes.clone()
    }

    /// Whether boxes are being followed.
    pub fn following(&self) -> bool {
        self.following.is_some()
    }

    /// The user's turn: `text`, and with `photo` a new photo, which the conversation is then
    /// about (its boxes and any following end). The answer streams as events; the turn ends
    /// with the boxes if it changed them, and following begun if it was asked for.
    pub fn send(&mut self, text: &str, photo: Option<Image>) -> Result<(), String> {
        self.turn.set(self.turn.get() + 1);
        let turn = self.turn.get();
        if let Some(photo) = &photo {
            self.photo = Some(photo.clone());
            self.drawn.borrow_mut().boxes.clear();
            self.on.set(false);
            if self.following.take().is_some() {
                self.emit("tracking", json!({"on": false, "reason": "a new photo"}));
            }
        }
        self.emit(
            "turn_start",
            json!({
                "turn": turn,
                "text": text,
                "photo": photo.as_ref().map(|p| json!({"width": p.width, "height": p.height})),
            }),
        );
        self.track_asked.set(false);
        let before = self.boxes();
        let start = Instant::now();
        let recorder = self.recorder.clone();
        let images: Vec<Image> = photo.into_iter().collect();
        let reply = self.agent.send(text, &images, |event| {
            let mut recorder = recorder.borrow_mut();
            let since = || (start.elapsed().as_secs_f64() * 1e3).round();
            match event {
                Event::Prompt { round, inputs } => recorder.emit(
                    "prompt",
                    json!({"turn": turn, "round": round, "inputs": inputs, "since_turn_ms": since()}),
                ),
                Event::FirstToken { round } => recorder.emit(
                    "first_token",
                    json!({"turn": turn, "round": round, "since_turn_ms": since()}),
                ),
                Event::Thinking(delta) => recorder.emit("thinking", json!({"turn": turn, "delta": delta})),
                Event::TextDelta(delta) => recorder.emit("text", json!({"turn": turn, "delta": delta})),
                Event::ToolCall { name, arguments } => {
                    recorder.emit("tool_call", json!({"turn": turn, "name": name, "arguments": arguments}))
                }
                Event::ToolResult { name, result } => {
                    recorder.emit("tool_result", json!({"turn": turn, "name": name, "result": result}))
                }
                Event::ContextRebuilt {
                    reason,
                    kept,
                    prefilled,
                } => recorder.emit(
                    "context_rebuilt",
                    json!({
                        "turn": turn,
                        "reason": match reason {
                            Rebuild::Trimmed => "trimmed",
                            Rebuild::Changed => "changed",
                        },
                        "kept": kept,
                        "prefilled": prefilled,
                    }),
                ),
                Event::TurnEnd { usage } => recorder.emit(
                    "turn_end",
                    json!({
                        "turn": turn,
                        "turn_ms": (start.elapsed().as_secs_f64() * 1e3).round(),
                        "kept": usage.kept,
                        "prefilled": usage.prefilled,
                        "generated": usage.generated,
                        "rounds": usage.rounds,
                    }),
                ),
            }
        });
        if let Err(e) = reply {
            return self.fail(format!("turn {turn}: {e}"));
        }
        let boxes = self.boxes();
        if boxes != before {
            let list: Vec<Value> = boxes.iter().map(LabelledBox::json).collect();
            self.emit("boxes", json!({"turn": turn, "boxes": list}));
        }
        if self.track_asked.get() {
            self.follow()?;
        }
        Ok(())
    }

    /// Begins following the drawn boxes from the photo.
    fn follow(&mut self) -> Result<(), String> {
        let (Some(photo), Some(features)) = (&self.photo, &mut self.features) else {
            self.emit(
                "tracking",
                json!({"on": false, "reason": "there is no photo to follow from"}),
            );
            return Ok(());
        };
        let lie = Lie::of(photo.width, photo.height);
        match features.features(&photo.pixels, photo.width, photo.height, lie) {
            Ok((reference, ms)) => {
                let keypoints = reference.points.len();
                self.on.set(true);
                self.following = Some(Following {
                    tracker: Tracker::new(reference, Settings::default()),
                    lie,
                });
                self.emit(
                    "tracking",
                    json!({"on": true, "keypoints": keypoints, "network_ms": (ms * 10.0).round() / 10.0}),
                );
                Ok(())
            }
            Err(e) => self.fail(format!("the tracker, on the photo: {e}")),
        }
    }

    /// Ends following, if it was on.
    pub fn stop_following(&mut self) {
        self.on.set(false);
        if self.following.take().is_some() {
            self.emit("tracking", json!({"on": false, "reason": "stopped"}));
        }
    }

    /// One later frame of the scene (`height` rows of `width` RGB pixels, lying as the photo
    /// did): tells where each drawn box is in it.
    pub fn track_frame(&mut self, rgb: &[u8], width: usize, height: usize) -> Result<(), String> {
        if rgb.len() != width * height * 3 {
            return self.fail(format!("a frame of {} bytes is not {width} by {height} RGB", rgb.len()));
        }
        let (Some(following), Some(features)) = (&self.following, &mut self.features) else {
            return self.fail("a frame to follow, but nothing is being followed".into());
        };
        let lie = Lie::of(width, height);
        if lie != following.lie {
            return self.fail("the frame is turned the other way from the photo".into());
        }
        let (live, network_ms) = match features.features(rgb, width, height, lie) {
            Ok(found) => found,
            Err(e) => return self.fail(format!("the tracker, on a frame: {e}")),
        };
        let boxes = self.drawn.borrow().boxes.clone();
        let rects: Vec<Rect> = boxes
            .iter()
            .map(|b| {
                let ((xa, ya), (xb, yb)) = (lie.to_net(b.x0, b.y0), lie.to_net(b.x1, b.y1));
                Rect {
                    x0: xa.min(xb),
                    y0: ya.min(yb),
                    x1: xa.max(xb),
                    y1: ya.max(yb),
                }
            })
            .collect();
        let start = Instant::now();
        let followed = following.tracker.follow(&live, &rects);
        let match_ms = start.elapsed().as_secs_f64() * 1e3;
        let list: Vec<Value> = boxes
            .iter()
            .zip(&followed)
            .map(|(drawn, found)| match found {
                None => json!({"label": drawn.label, "found": false}),
                Some(found) => {
                    let corners: Vec<Value> = found
                        .corners
                        .iter()
                        .map(|corner| {
                            let (x, y) = lie.out_of_net(corner.x, corner.y);
                            json!([x, y])
                        })
                        .collect();
                    json!({
                        "label": drawn.label,
                        "found": true,
                        "corners": corners,
                        "by": match found.by {
                            By::Own => "own",
                            By::Whole => "whole",
                        },
                        "agreed": found.agreed,
                    })
                }
            })
            .collect();
        self.emit(
            "track_frame",
            json!({
                "keypoints": live.points.len(),
                "network_ms": (network_ms * 10.0).round() / 10.0,
                "match_ms": (match_ms * 10.0).round() / 10.0,
                "boxes": list,
            }),
        );
        Ok(())
    }
}

/// A photo from `height` rows of `width` RGB pixels.
pub fn photo(rgb: &[u8], width: usize, height: usize) -> Result<Image, String> {
    if width == 0 || height == 0 || rgb.len() != width * height * 3 {
        return Err(format!("a photo of {} bytes is not {width} by {height} RGB", rgb.len()));
    }
    Ok(Image {
        width,
        height,
        pixels: Arc::from(rgb),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_configuration_is_read_whole_or_refused() {
        let config =
            Config::from_json(r#"{"bundle": "/b/model.litertlm", "device": "cpu", "tracker_device": "gpu"}"#).unwrap();
        assert_eq!(config.bundle, PathBuf::from("/b/model.litertlm"));
        assert_eq!(config.device, Device::Cpu);
        assert!(!config.vision_on_gpu, "the vision encoder follows the decoder's device");
        assert!(config.tracker_on_gpu);
        assert_eq!(
            (config.max_positions, config.image_tokens, config.max_tokens),
            (4096, 280, 768)
        );
        // The model thinks, within a bound, unless told otherwise.
        assert_eq!((config.thinking, config.thinking_tokens), (true, Some(192)));
        let thinking = |value: &str| {
            let config = Config::from_json(&format!(r#"{{"bundle": "b", "thinking": {value}}}"#))?;
            Ok::<_, String>((config.thinking, config.thinking_tokens))
        };
        assert_eq!(thinking("false"), Ok((false, None)));
        assert_eq!(thinking("true"), Ok((true, None)), "as much as it likes");
        assert_eq!(thinking("40"), Ok((true, Some(40))));
        assert!(thinking("0").is_err() && thinking(r#""yes""#).is_err());
        assert!(config.tracker.is_none() && config.events.is_none());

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

    /// An image whose pixel at (x, y) is (x, y, 7), so where a sample came from can be read.
    fn ramp(width: usize, height: usize) -> Vec<u8> {
        (0..height)
            .flat_map(|y| (0..width).flat_map(move |x| [x as u8, y as u8, 7]))
            .collect()
    }

    #[test]
    fn an_image_the_networks_size_is_taken_as_it_is() {
        let lie = Lie::of(160, 120);
        assert!(!lie.transposed);
        // A quarter of the frame each way: every frame pixel lies between source pixels.
        let input = net_input(&ramp(160, 120), 160, 120, lie);
        let at = |c: usize, y: usize, x: usize| input[(c * NET_HEIGHT + y) * NET_WIDTH + x] * 255.0;
        // Frame pixel 2 covers source 0.125 to 0.875 of pixel 0..1: centre 0.125.
        assert!((at(0, 0, 2) - 0.125).abs() < 1e-4, "{}", at(0, 0, 2));
        assert!((at(1, 6, 0) - 1.125).abs() < 1e-4, "{}", at(1, 6, 0));
        assert!((at(2, 100, 100) - 7.0).abs() < 1e-4);

        let same = vec![9u8; NET_WIDTH * NET_HEIGHT * 3];
        let input = net_input(&same, NET_WIDTH, NET_HEIGHT, Lie::of(NET_WIDTH, NET_HEIGHT));
        assert!(input.iter().all(|&v| v == 9.0 / 255.0));
    }

    #[test]
    fn a_tall_image_is_turned_over_its_diagonal_and_positions_turn_back() {
        let lie = Lie::of(120, 160);
        assert!(lie.transposed);
        let input = net_input(&ramp(120, 160), 120, 160, lie);
        let at = |c: usize, y: usize, x: usize| input[(c * NET_HEIGHT + y) * NET_WIDTH + x] * 255.0;
        // Along the frame's x runs the image's y (channel 1), along its y the image's x.
        assert!(at(1, 0, 400) > at(1, 0, 40), "the image's y grows along the frame's x");
        assert!((at(1, 300, 2) - 0.125).abs() < 1e-4 && (at(0, 6, 300) - 1.125).abs() < 1e-4);
        for (x, y) in [(0.0, 0.0), (0.25, 0.9), (1.0, 0.5)] {
            let (nx, ny) = lie.to_net(x, y);
            assert_eq!((nx, ny), (y * 639.0, x * 479.0));
            let (bx, by) = lie.out_of_net(nx, ny);
            assert!((bx - x).abs() < 1e-12 && (by - y).abs() < 1e-12);
        }
    }
}
