//! The camera app's own logic, in Rust so that no binding holds any: an assistant that looks
//! at a photo with its user (`barz_agent::assistant::Assistant`: Gemma 4, or Qwen4) with the app's two
//! tools, `detect_objects` and `track_objects`, and LiftFeat following the detected things
//! into later frames of the same scene.
//!
//! It is an application of barz like any other in Rust: its tools are registered through
//! `Agent::tool_asking`, its boxes come from the model's own detection (`Ask::detect`), its
//! tracker is `barz_track::liftfeat::ImageTracker`, and its events go beside the
//! assistant's through the same `Events`. Its C interface ([`ffi`], `include/barz_camera.h`)
//! is what the iOS app calls; the static library it builds holds barz's own C interface
//! (`barz-ffi`) too.
//!
//! Positions are fractions of an image, 0 at its left and top, 1 at its right and bottom,
//! so a caller draws them on whatever size it shows the image at.
//!
//! The events it tells, beside the assistant's (`barz_agent::record`):
//!
//! - `loading`, `loaded` for the `tracker`, after the assistant's models;
//! - `detect`: a tool asked the model on the side to find a thing: the question, the answer
//!   as the model wrote it, how many boxes it held, and the milliseconds;
//! - `boxes`: the boxes now drawn, after a turn that changed them;
//! - `tracking`: following began (`on`, with the reference's keypoints) or ended, and why;
//! - `track_frame`: one later frame: where each box is, by what (`"own"` for local keypoint
//!   matches, `"dense"` for estimated dense template matches; `"found": false` when absent),
//!   and the milliseconds the network and the matching took;
//! - `memory`: the process's memory at key points (`at`: `"loaded"`, `"turn"`, `"following"`,
//!   `"stopped"`): `now_bytes`, `peak_bytes` (the process-lifetime peak since launch), and on
//!   iOS `available_bytes` (headroom remaining before jetsam). On macOS and iOS these are the
//!   physical footprint, which includes Metal GPU buffers; on Linux and Android, resident set
//!   (`VmRSS` and `VmHWM`). `"turn"` also carries `turn`, `photo` and `turn_peak_bytes` (the
//!   largest `now_bytes` sampled across the turn's start, `prompt`, `first_token` and end);
//!   `"following"` carries `frame` (emitted on frame 1 and whenever `now_bytes` rises by at
//!   least 8 MiB above the last reported `now_bytes`, probed every 10th frame); `"stopped"`
//!   carries `frames`.

pub mod ffi;
mod memory;

use barz_agent::assistant::{self, Assistant};
use barz_agent::record::Events;
use barz_agent::{Ask, Image, LabelledBox};
use barz_gen::chat::Tool;
use barz_track::Rect;
use barz_track::liftfeat::ImageTracker;
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

// It names one tool for each kind of request. When it said to detect a thing before
// tracking it, the model, asked on a phone to track the tree, detected the tree as told and
// stopped there.
const SYSTEM: &str = "You look at one photo with the user. To find, show or point at things, call detect_objects \
                      with what to look for. To track or follow things, call track_objects with what to follow. \
                      Act without asking the user first.";

/// How the camera's assistant is opened.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The assistant's own settings. Thinking is off unless asked for: with the tools as
    /// they are the model takes most requests in their steps without it, in a second or two;
    /// thinking takes all of them, in three to sixteen (the M5's GPU, twelve requests:
    /// examples/requests.rs).
    pub assistant: assistant::Config,
    /// LiftFeat converted to LiteRT, or none to answer `track_objects` with a refusal.
    pub tracker: Option<PathBuf>,
    pub tracker_on_gpu: bool,
}

impl Config {
    /// From JSON: the assistant's settings (`assistant::Config::from_json`), and `tracker`
    /// and `tracker_device` (`"gpu"` or `"cpu"`; the assistant's `device` if unset). A key
    /// neither knows is refused.
    pub fn from_json(text: &str) -> Result<Config, String> {
        let value: Value = serde_json::from_str(text).map_err(|e| format!("the configuration: {e}"))?;
        let mut object = value
            .as_object()
            .ok_or("the configuration is not a JSON object")?
            .clone();
        let tracker = assistant::path(&object, "tracker")?;
        let device = assistant::on_gpu(&object, "device", true)?;
        let tracker_on_gpu = assistant::on_gpu(&object, "tracker_device", device)?;
        object.remove("tracker");
        object.remove("tracker_device");
        Ok(Config {
            assistant: assistant::Config::from_object(&object)?,
            tracker,
            tracker_on_gpu,
        })
    }
}

/// The things detected in the photo, and which of them are followed. `detect` is the one
/// writer of what is detected; following only chooses among it, so a thing detected stays
/// detected whatever is followed.
#[derive(Debug, Default)]
struct Things {
    /// The turn the detections were made in: a turn that detects starts afresh.
    turn: u64,
    detected: Vec<LabelledBox>,
    /// The detected things being followed, by where they are in `detected`; none while
    /// nothing was asked to be.
    followed: Option<Vec<usize>>,
}

impl Things {
    /// The boxes drawn: the followed things if some were chosen, or all that is detected.
    fn drawn(&self) -> Vec<LabelledBox> {
        match &self.followed {
            Some(chosen) => chosen.iter().map(|&i| self.detected[i].clone()).collect(),
            None => self.detected.clone(),
        }
    }

    fn clear(&mut self) {
        self.detected.clear();
        self.followed = None;
    }
}

/// How often `track_frame` probes memory after frame 1.
const FOLLOW_PROBE_EVERY: u64 = 10;
/// Rise in `now_bytes` above the last reported `following` reading that triggers another event.
const FOLLOW_GROWTH_BYTES: u64 = 8 * 1024 * 1024;

fn should_probe_following(frame: u64) -> bool {
    frame == 1 || frame.is_multiple_of(FOLLOW_PROBE_EVERY)
}

fn should_report_following(frame: u64, now_bytes: u64, last_reported_now: u64) -> bool {
    frame == 1 || now_bytes >= last_reported_now.saturating_add(FOLLOW_GROWTH_BYTES)
}

/// The camera's assistant: one conversation about one photo at a time.
#[derive(Debug)]
pub struct Camera {
    assistant: Assistant,
    things: Rc<RefCell<Things>>,
    track_asked: Rc<Cell<bool>>,
    /// Whether boxes are being followed, where the tools can read it.
    on: Rc<Cell<bool>>,
    /// The photo the conversation is about.
    photo: Rc<RefCell<Option<Image>>>,
    tracker: Option<ImageTracker>,
    /// Largest `now_bytes` sampled during the turn in progress (start, `prompt`, `first_token`, end).
    turn_peak: Rc<Cell<u64>>,
    /// Frames tracked in the current following run.
    follow_frames: u64,
    /// `now_bytes` of the last `"following"` memory event in the current run.
    follow_last_now: u64,
}

/// A name as it is compared: lower case, without a leading article, a plural's `s` or
/// punctuation at its ends.
fn plain(name: &str) -> String {
    let name = name.trim().trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
    let name = ["the ", "a ", "an ", "that ", "this ", "those ", "these "]
        .iter()
        .find_map(|article| name.strip_prefix(article))
        .unwrap_or(&name);
    name.strip_suffix('s').unwrap_or(name).to_string()
}

/// Whether a detected thing's `label` is what `what` names: the same name, or one within the
/// other ("spoon" and "the silver spoon").
fn same_thing(label: &str, what: &str) -> bool {
    let (label, what) = (plain(label), plain(what));
    !label.is_empty() && !what.is_empty() && (label.contains(&what) || what.contains(&label))
}

/// Whether `what` is one of `names`, as names are compared.
fn among(what: &str, names: &[&str]) -> bool {
    let what = plain(what);
    names.iter().any(|name| plain(name) == what)
}

/// Whether `what` names no one thing but what is drawn: nothing, "it", "those".
fn refers_to_drawn(what: &str) -> bool {
    among(what, &["", "it", "them", "that", "those", "these", "this", "the boxes"])
}

/// Whether `what` names no one thing but all that is detected: "everything", "all".
fn refers_to_all(what: &str) -> bool {
    among(what, &["everything", "all", "all of them", "the objects", "the things"])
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

impl Camera {
    /// Loads the models `config` names, telling `sink` every event from the first.
    pub fn open(config: &Config, mut sink: impl FnMut(&str) + 'static) -> Result<Camera, String> {
        let turn_peak = Rc::new(Cell::new(0u64));
        let sample_peak = turn_peak.clone();
        let mut assistant = Assistant::open(&config.assistant, move |line| {
            let is_turn_step = (line.contains(r#""event":"prompt""#) || line.contains(r#""event":"first_token""#))
                && serde_json::from_str::<Value>(line)
                    .ok()
                    .and_then(|v| {
                        v.get("event")
                            .and_then(Value::as_str)
                            .map(|e| e == "prompt" || e == "first_token")
                    })
                    .unwrap_or(false);
            if is_turn_step && let Some(m) = memory::current() {
                sample_peak.set(sample_peak.get().max(m.now_bytes));
            }
            sink(line);
        })?;
        let events = assistant.events().clone();
        let tracker = match &config.tracker {
            None => None,
            Some(path) => {
                let device = if config.tracker_on_gpu { "gpu" } else { "cpu" };
                let loaded = events.loading("tracker", device, || ImageTracker::load(path, config.tracker_on_gpu));
                match loaded {
                    Ok(tracker) => Some(tracker),
                    Err(message) => return events.fail(message),
                }
            }
        };
        assistant.agent().system(SYSTEM);

        let things = Rc::new(RefCell::new(Things::default()));
        let track_asked = Rc::new(Cell::new(false));
        let on = Rc::new(Cell::new(false));
        let photo: Rc<RefCell<Option<Image>>> = Rc::new(RefCell::new(None));
        // Two tools and one state between them: the things detected. `detect_objects` makes
        // it; `track_objects` follows the things in it that it is asked to, by name, and a
        // thing it is asked to follow that is not there yet it has detected first, by the
        // same detection, into the same state. So what is detected has one maker and one
        // place, and a request to track is one call whether or not the thing was found
        // before. (With `track_objects` answering instead that the thing is not detected, for
        // the model to detect it and track again, the model without thinking stopped at that
        // answer: 5 of 14 requests done, examples/requests.rs. A tool that takes the thing's
        // name is, to this model, the one call to make.)
        //
        // The boxes are the model's own, but not written as a tool's arguments: Gemma 4 asked
        // to "detect" a thing answers in a form it was trained on, and places them far better
        // so (`barz_gen::models::gemma4::detection`; Qwen4 has a form of its own). So the tool asks
        // the model that, on the side (`Ask::detect`), in its family's form.
        //
        // Finds `what` in the photo by asking the model, and keeps what it found: where the
        // found things are among the detected, none if there are none.
        let detect = {
            let (things, shown, told) = (things.clone(), photo.clone(), events.clone());
            move |what: &str, model: &mut dyn Ask| -> Result<Range<usize>, String> {
                let photo = shown.borrow().clone().ok_or("there is no photo")?;
                let start = Instant::now();
                let detection = model.detect(what, &photo).map_err(|e| e.to_string())?;
                told.emit(
                    "detect",
                    json!({
                        "turn": told.turn(),
                        "question": detection.question,
                        "answer": detection.answer,
                        "found": detection.boxes.len(),
                        "detect_ms": (start.elapsed().as_secs_f64() * 1e3).round(),
                    }),
                );
                let mut things = things.borrow_mut();
                // The first detection of a turn replaces what earlier turns detected.
                if things.turn != told.turn() {
                    things.turn = told.turn();
                    things.clear();
                }
                let from = things.detected.len();
                things.detected.extend(detection.boxes);
                Ok(from..things.detected.len())
            }
        };
        let detect = Rc::new(detect);
        let find = detect.clone();
        let labels = |things: &Things, which: &mut dyn Iterator<Item = usize>| -> String {
            let labels: Vec<&str> = which.map(|i| things.detected[i].label.as_str()).collect();
            labels.join(", ")
        };
        let (followed, asked, detected) = (on.clone(), track_asked.clone(), things.clone());
        assistant.agent().tool_asking(
            function(
                "detect_objects",
                "Finds things in the photo and draws a labelled box around each one found. What it finds \
                 stays detected, for track_objects to follow.",
                json!({
                    "what": {
                        "type": "string",
                        "description": "What to look for, as the user said it: \"the cup\", \"the chairs\".",
                    },
                }),
                &["what"],
            ),
            move |arguments, model| {
                let what = arguments.get("what").and_then(Value::as_str).unwrap_or_default().trim();
                match detect(what, model) {
                    Ok(found) if found.is_empty() => {
                        json!({"detected": "nothing", "reason": format!("{what} was not found in the photo")})
                    }
                    Ok(mut found) => json!({
                        "detected": labels(&detected.borrow(), &mut found),
                        "tracking": match followed.get() || asked.get() {
                            true => "on",
                            false => "off; track_objects follows what is detected",
                        },
                    }),
                    Err(reason) => json!({"detected": "nothing", "reason": reason}),
                }
            },
        );
        let (asked, detected, can_track) = (track_asked.clone(), things.clone(), tracker.is_some());
        assistant.agent().tool_asking(
            function(
                "track_objects",
                "Follows things in live video: switches the camera back to live and keeps a box on each \
                 as the camera moves. It follows the detected things named, and detects first any that \
                 are not detected yet.",
                json!({
                    "what": {
                        "type": "string",
                        "description": "What to follow, by name: \"the cup\". \"everything\" for all \
                                        that is detected.",
                    },
                }),
                &["what"],
            ),
            move |arguments, model| {
                if !can_track {
                    return json!({"tracking": "off", "reason": "no tracker is loaded"});
                }
                let what = arguments.get("what").and_then(Value::as_str).unwrap_or_default().trim();
                let unnamed = refers_to_drawn(what) || refers_to_all(what);
                // Of what is detected, the things named; all of it for "everything", and
                // what is drawn of it for "it".
                let named: Vec<usize> = {
                    let things = detected.borrow();
                    let all = 0..things.detected.len();
                    match (refers_to_all(what), refers_to_drawn(what), &things.followed) {
                        (true, _, _) | (_, true, None) => all.collect(),
                        (_, true, Some(chosen)) => chosen.clone(),
                        _ => all.filter(|&i| same_thing(&things.detected[i].label, what)).collect(),
                    }
                };
                let chosen = if !named.is_empty() {
                    named
                } else if unnamed {
                    return json!({"tracking": "off", "reason": "nothing is detected yet; say what to track"});
                } else {
                    // Not detected yet: detected now, as detect_objects would, and those
                    // are what is followed.
                    match find(what, model) {
                        Ok(found) if found.is_empty() => {
                            return json!({"tracking": "off", "reason": format!("{what} was not found in the photo")});
                        }
                        Ok(found) => found.collect(),
                        Err(reason) => return json!({"tracking": "off", "reason": reason}),
                    }
                };
                let mut things = detected.borrow_mut();
                let following = labels(&things, &mut chosen.iter().copied());
                things.followed = Some(chosen);
                asked.set(true);
                json!({"tracking": "on", "following": following, "done": "nothing more to do"})
            },
        );
        let camera = Camera {
            assistant,
            things,
            track_asked,
            on,
            photo,
            tracker,
            turn_peak,
            follow_frames: 0,
            follow_last_now: 0,
        };
        camera.emit_memory("loaded", json!({}));
        Ok(camera)
    }

    fn events(&self) -> &Events {
        self.assistant.events()
    }

    fn emit_memory(&self, at: &str, extra: Value) {
        if let Some(reading) = memory::current() {
            self.emit_memory_reading(at, reading, extra);
        }
    }

    fn emit_memory_reading(&self, at: &str, reading: memory::Memory, extra: Value) {
        let mut fields = serde_json::Map::new();
        fields.insert("at".into(), at.into());
        if let Value::Object(extra) = extra {
            fields.extend(extra);
        }
        fields.insert("now_bytes".into(), reading.now_bytes.into());
        fields.insert("peak_bytes".into(), reading.peak_bytes.into());
        if let Some(available) = reading.available_bytes {
            fields.insert("available_bytes".into(), available.into());
        }
        self.events().emit("memory", Value::Object(fields));
    }

    /// The boxes now drawn.
    pub fn boxes(&self) -> Vec<LabelledBox> {
        self.things.borrow().drawn()
    }

    /// Whether boxes are being followed.
    pub fn following(&self) -> bool {
        self.tracker.as_ref().is_some_and(ImageTracker::following)
    }

    /// The user's turn: `text`, and with `photo` a new photo, which the conversation is then
    /// about (its boxes and any following end). The answer streams as events; the turn ends
    /// with the boxes if it changed them, and following begun if it was asked for.
    pub fn send(&mut self, text: &str, photo: Option<Image>) -> Result<(), String> {
        let had_photo = photo.is_some();
        if let Some(photo) = &photo {
            *self.photo.borrow_mut() = Some(photo.clone());
            self.things.borrow_mut().clear();
            self.end_following("a new photo");
        }
        self.track_asked.set(false);
        self.turn_peak.set(memory::current().map_or(0, |m| m.now_bytes));
        let before = self.boxes();
        self.assistant.send(text, photo)?;
        let boxes = self.boxes();
        if boxes != before {
            let list: Vec<Value> = boxes.iter().map(LabelledBox::json).collect();
            self.events()
                .emit("boxes", json!({"turn": self.events().turn(), "boxes": list}));
        }
        if self.track_asked.get() {
            self.follow()?;
        }
        if let Some(reading) = memory::current() {
            let turn_peak = self.turn_peak.get().max(reading.now_bytes);
            self.emit_memory_reading(
                "turn",
                reading,
                json!({
                    "turn": self.events().turn(),
                    "photo": had_photo,
                    "turn_peak_bytes": turn_peak,
                }),
            );
        }
        Ok(())
    }

    /// Begins following the drawn boxes from the photo.
    fn follow(&mut self) -> Result<(), String> {
        let photo = self.photo.borrow().clone();
        let (Some(photo), Some(tracker)) = (&photo, &mut self.tracker) else {
            self.events().emit(
                "tracking",
                json!({"on": false, "reason": "there is no photo to follow from"}),
            );
            return Ok(());
        };
        match tracker.reference(&photo.pixels, photo.width, photo.height) {
            Ok(reference) => {
                self.on.set(true);
                self.follow_frames = 0;
                self.follow_last_now = 0;
                self.events().emit(
                    "tracking",
                    json!({
                        "on": true,
                        "keypoints": reference.keypoints,
                        "network_ms": (reference.network_ms * 10.0).round() / 10.0,
                    }),
                );
                Ok(())
            }
            Err(e) => self.events().fail(e),
        }
    }

    /// Turns the model's thinking on or off, from its next turn, and says so.
    pub fn set_thinking(&mut self, on: bool) {
        self.assistant.set_thinking(on);
    }

    /// Ends following, if it was on.
    pub fn stop_following(&mut self) {
        self.end_following("stopped");
    }

    fn end_following(&mut self, reason: &str) {
        self.on.set(false);
        let frames = self.follow_frames;
        self.follow_frames = 0;
        self.follow_last_now = 0;
        if self.tracker.as_mut().is_some_and(ImageTracker::stop) {
            self.events().emit("tracking", json!({"on": false, "reason": reason}));
            self.emit_memory("stopped", json!({"frames": frames}));
        }
    }

    /// One later frame of the scene (`height` rows of `width` RGB pixels, lying as the photo
    /// did): tells where each drawn box is in it.
    pub fn track_frame(&mut self, rgb: &[u8], width: usize, height: usize) -> Result<(), String> {
        let boxes = self.boxes();
        let rects: Vec<Rect> = boxes
            .iter()
            .map(|b| Rect {
                x0: b.x0,
                y0: b.y0,
                x1: b.x1,
                y1: b.y1,
            })
            .collect();
        let frame = match &mut self.tracker {
            Some(tracker) => tracker.follow(rgb, width, height, &rects),
            None => Err("a frame to follow, but nothing is being followed".into()),
        };
        let frame = match frame {
            Ok(frame) => frame,
            Err(e) => return self.events().fail(e),
        };
        let list = track_frame_boxes_json(&boxes, &frame.boxes);
        self.events().emit(
            "track_frame",
            json!({
                "keypoints": frame.keypoints,
                "network_ms": (frame.network_ms * 10.0).round() / 10.0,
                "match_ms": (frame.match_ms * 10.0).round() / 10.0,
                "boxes": list,
            }),
        );
        self.follow_frames += 1;
        if should_probe_following(self.follow_frames)
            && let Some(reading) = memory::current()
            && should_report_following(self.follow_frames, reading.now_bytes, self.follow_last_now)
        {
            self.follow_last_now = reading.now_bytes;
            self.emit_memory_reading("following", reading, json!({"frame": self.follow_frames}));
        }
        Ok(())
    }
}

/// Formats followed boxes for the `"track_frame"` JSON event.
pub(crate) fn track_frame_boxes_json(boxes: &[LabelledBox], followed: &[Option<barz_track::Followed>]) -> Vec<Value> {
    boxes
        .iter()
        .zip(followed)
        .map(|(drawn, found)| match found {
            None => json!({"label": drawn.label, "found": false}),
            Some(found) => {
                let corners: Vec<Value> = found.corners.iter().map(|corner| json!([corner.x, corner.y])).collect();
                json!({
                    "label": drawn.label,
                    "found": true,
                    "corners": corners,
                    "by": found.by.name(),
                    "agreed": found.agreed,
                })
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_frame_json_emits_own_dense_and_absent() {
        let mk_box = |label: &str| LabelledBox {
            label: label.into(),
            x0: 0.1,
            y0: 0.1,
            x1: 0.3,
            y1: 0.3,
        };
        let corners = [
            barz_track::Point { x: 0.1, y: 0.1 },
            barz_track::Point { x: 0.3, y: 0.1 },
            barz_track::Point { x: 0.3, y: 0.3 },
            barz_track::Point { x: 0.1, y: 0.3 },
        ];
        let rect = Rect {
            x0: 0.1,
            y0: 0.1,
            x1: 0.3,
            y1: 0.3,
        };
        let drawn = [mk_box("cup"), mk_box("mug"), mk_box("gone")];
        let followed = [
            Some(barz_track::Followed {
                rect,
                corners,
                by: barz_track::By::Own,
                agreed: 14,
            }),
            Some(barz_track::Followed {
                rect,
                corners,
                by: barz_track::By::Dense,
                agreed: 0,
            }),
            None,
        ];
        let out = track_frame_boxes_json(&drawn, &followed);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0]["found"], true);
        assert_eq!(out[0]["by"], "own");
        assert_eq!(out[0]["agreed"], 14);
        assert_eq!(out[1]["found"], true);
        assert_eq!(out[1]["by"], "dense");
        assert_eq!(out[1]["agreed"], 0);
        assert_eq!(out[2]["found"], false);
        assert!(out[2].get("by").is_none());
    }

    #[test]
    fn the_cameras_settings_are_taken_out_of_the_assistants() {
        let config =
            Config::from_json(r#"{"model": "/b/model.litertlm", "device": "cpu", "tracker_device": "gpu"}"#).unwrap();
        assert_eq!(config.assistant.model, PathBuf::from("/b/model.litertlm"));
        assert!(config.tracker.is_none() && config.tracker_on_gpu);
        let config = Config::from_json(r#"{"model": "b", "device": "cpu", "tracker": "/t.tflite"}"#).unwrap();
        assert_eq!(config.tracker, Some(PathBuf::from("/t.tflite")));
        assert!(!config.tracker_on_gpu, "the tracker follows the decoder's device");
        for (bad, why) in [
            (r#"{"model": "b", "tracker_device": "npu"}"#, "\"gpu\" or \"cpu\""),
            (r#"{"model": "b", "trakcer": "t"}"#, "no setting \"trakcer\""),
            (r#"{"tracker": "t"}"#, "no model"),
        ] {
            let error = Config::from_json(bad).unwrap_err();
            assert!(error.contains(why), "{bad}: {error}");
        }
    }

    #[test]
    fn a_thing_to_track_is_matched_to_a_detected_one_by_its_name() {
        // The model names a thing a little differently each time it names it.
        for (label, what) in [
            ("the cup", "cup"),
            ("cup", "The cup."),
            ("spoon", "the silver spoon"),
            ("white ceramic cup", "the cup"),
            ("the chairs", "chair"),
        ] {
            assert!(same_thing(label, what), "{label:?} is {what:?}");
        }
        for (label, what) in [("the cup", "the spoon"), ("spoon", "saucer"), ("", "cup"), ("cup", "")] {
            assert!(!same_thing(label, what), "{label:?} is not {what:?}");
        }
        for drawn in ["", "it", "them", "the boxes", "Those."] {
            assert!(
                refers_to_drawn(drawn) && !refers_to_all(drawn),
                "{drawn:?} is what is drawn"
            );
        }
        for all in ["everything", "all of them", "The things"] {
            assert!(
                refers_to_all(all) && !refers_to_drawn(all),
                "{all:?} is all that is detected"
            );
        }
        for one in ["the cup", "spoon", "the other one"] {
            assert!(!refers_to_all(one) && !refers_to_drawn(one), "{one:?} names a thing");
        }
    }

    #[test]
    fn what_is_followed_is_chosen_among_what_stays_detected() {
        let thing = |label: &str| LabelledBox {
            label: label.into(),
            x0: 0.0,
            y0: 0.0,
            x1: 1.0,
            y1: 1.0,
        };
        let mut things = Things {
            turn: 1,
            detected: vec![thing("cup"), thing("spoon"), thing("saucer")],
            followed: None,
        };
        assert_eq!(things.drawn().len(), 3, "all that is detected is drawn");
        things.followed = Some(vec![1]);
        assert_eq!(things.drawn(), [thing("spoon")], "then what is followed");
        assert_eq!(things.detected.len(), 3, "and the rest stays detected");
        things.clear();
        assert!(things.drawn().is_empty() && things.followed.is_none());
    }

    #[test]
    fn following_memory_reports_frame_one_and_growth_in_now() {
        let mib = 1024 * 1024;
        assert!(should_probe_following(1));
        assert!(!should_probe_following(2));
        assert!(!should_probe_following(9));
        assert!(should_probe_following(10));
        assert!(should_probe_following(20));

        assert!(should_report_following(1, 100 * mib, 0));
        // Flat or small drift does not report.
        assert!(!should_report_following(10, 100 * mib, 100 * mib));
        assert!(!should_report_following(20, 107 * mib, 100 * mib));
        // Slow drift that reaches +8 MiB above the last reported `now` reports.
        assert!(should_report_following(30, 108 * mib, 100 * mib));
        // Dropping below the last reported value does not report.
        assert!(!should_report_following(40, 90 * mib, 108 * mib));
    }
}
