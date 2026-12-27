//! What an assistant does, told as it happens: one JSON object a line, each with the order it
//! came in (`seq`), the milliseconds since the session opened (`ms`, a monotonic clock) and
//! what happened (`event`), then that event's own fields.
//!
//! The same lines go to the caller, to draw from, and to a file if one is given, as the
//! record of the session: what was loaded and where, what was asked, every tool call with
//! its arguments and result, what the cache reused, how long each step took. Nothing is
//! written to the file that the caller was not told, and the caller is told nothing that
//! is not written.
//!
//! The events of any session, in its order (`assistant::Assistant` tells them; an
//! application tells its own beside them, through the same [`Events`]):
//!
//! - `session`: the events' schema, barz's version, the model's name, its family and the
//!   runtime it runs on, and how it was opened;
//! - `loading`, `loaded`: each model, its device and the milliseconds it took (base models
//!   at open; lazy modality encoders such as audio on the first turn that sends one, between
//!   `turn_start` and `prompt`);
//! - `turn_start`: the user's text, and whether a new photo (`photo`: `{"width", "height"}`
//!   or null) or video (`video`: `{"frames", "width", "height"}`, with `photo` null) came
//!   with it;
//! - `retrieved`: the full text of the passages the retriever returned for the turn
//!   (`passages`, empty if none; recorded even if the turn is later refused);
//! - `prompt`: a round's prompt is made (a new photo encoded by then), of how many inputs,
//!   and `first_token`: the model has read it and begun to write; each with the
//!   milliseconds since the turn started. A turn has a round more for each time it calls
//!   tools;
//! - `thinking`, `text`: more of the model's thinking, or of its answer (`delta`);
//! - `tool_call`, `tool_result`: a tool the model called, its arguments, what it returned;
//! - `context_rebuilt`: the cache could not be kept as it was;
//! - `round`: a round's end: what it reused, ran and wrote, the milliseconds reading the
//!   prompt and writing, and the two speeds those give (`prefill_per_s`, `decode_per_s`;
//!   null for a round too short to time);
//! - `turn_end`: the turn's milliseconds, and what it reused, ran and generated;
//! - `thinking_set`: thinking was turned on or off;
//! - `error`: something failed, in words.

use crate::{Event, Rebuild};
use serde_json::{Map, Value, json};
use std::cell::{Cell, RefCell};
use std::io::Write;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

/// The version of the events' shape, named by the first event of every session.
pub const SCHEMA: u64 = 2;

/// Where events go.
pub struct Recorder {
    start: Instant,
    seq: u64,
    sink: Box<dyn FnMut(&str)>,
    file: Option<std::fs::File>,
}

impl std::fmt::Debug for Recorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorder")
            .field("seq", &self.seq)
            .field("file", &self.file.is_some())
            .finish()
    }
}

impl Recorder {
    /// Events to `sink`, and appended to the file at `path` if one is given. One that cannot
    /// be opened is told to `sink` as an `error` event, there being no recorder to tell it.
    pub fn new(sink: impl FnMut(&str) + 'static, path: Option<&Path>) -> Result<Recorder, String> {
        let mut recorder = Recorder {
            start: Instant::now(),
            seq: 0,
            sink: Box::new(sink),
            file: None,
        };
        if let Some(path) = path {
            match std::fs::OpenOptions::new().create(true).append(true).open(path) {
                Ok(file) => recorder.file = Some(file),
                Err(e) => {
                    let message = format!("the event record: {}: {e}", path.display());
                    recorder.emit("error", serde_json::json!({"message": message}));
                    return Err(message);
                }
            }
        }
        Ok(recorder)
    }

    /// Milliseconds since the session opened.
    pub fn ms(&self) -> f64 {
        self.start.elapsed().as_secs_f64() * 1e3
    }

    /// Tells `event` with `fields` (a JSON object; anything else is told as `value`).
    pub fn emit(&mut self, event: &str, fields: Value) {
        let mut line = Map::new();
        line.insert("seq".into(), self.seq.into());
        line.insert("ms".into(), ((self.ms() * 1e3).round() / 1e3).into());
        line.insert("event".into(), event.into());
        match fields {
            Value::Object(fields) => line.extend(fields),
            Value::Null => {}
            other => {
                line.insert("value".into(), other);
            }
        }
        self.seq += 1;
        let text = Value::Object(line).to_string();
        if let Some(file) = &mut self.file {
            // A record that cannot be written is said once, to the caller, and given up.
            if let Err(e) = writeln!(file, "{text}") {
                self.file = None;
                self.emit("error", json!({"message": format!("the event record: {e}")}));
            }
        }
        (self.sink)(&text);
    }

    /// Tells an agent's `event`, of turn `turn`, which started at `start`.
    pub fn agent(&mut self, turn: u64, start: Instant, event: &Event) {
        let since = || (start.elapsed().as_secs_f64() * 1e3).round();
        match event {
            Event::Retrieved { passages } => self.emit("retrieved", json!({"turn": turn, "passages": passages})),
            Event::Prompt { round, inputs } => self.emit(
                "prompt",
                json!({"turn": turn, "round": round, "inputs": inputs, "since_turn_ms": since()}),
            ),
            Event::FirstToken { round } => self.emit(
                "first_token",
                json!({"turn": turn, "round": round, "since_turn_ms": since()}),
            ),
            Event::Thinking(delta) => self.emit("thinking", json!({"turn": turn, "delta": delta})),
            Event::TextDelta(delta) => self.emit("text", json!({"turn": turn, "delta": delta})),
            Event::ToolCall { name, arguments } => {
                self.emit("tool_call", json!({"turn": turn, "name": name, "arguments": arguments}))
            }
            Event::ToolResult { name, result } => {
                self.emit("tool_result", json!({"turn": turn, "name": name, "result": result}))
            }
            Event::ContextRebuilt {
                reason,
                kept,
                prefilled,
            } => self.emit(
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
            Event::Round {
                round,
                kept,
                prefilled,
                generated,
                prefill,
                decode,
            } => {
                // A speed is of enough to time: a few tokens written, and a prompt's
                // worth read (a handful of inputs takes one step whose fixed cost is
                // most of it; on an iPhone 41 inputs read at 250 a second and 607 at 500).
                let rate = |count: usize, least: usize, time: &std::time::Duration| {
                    (count >= least && time.as_secs_f64() > 0.0)
                        .then(|| (count as f64 / time.as_secs_f64() * 10.0).round() / 10.0)
                };
                self.emit(
                    "round",
                    json!({
                        "turn": turn,
                        "round": round,
                        "kept": kept,
                        "prefilled": prefilled,
                        "generated": generated,
                        "prefill_ms": (prefill.as_secs_f64() * 1e3).round(),
                        "decode_ms": (decode.as_secs_f64() * 1e3).round(),
                        "prefill_per_s": rate(*prefilled, 256, prefill),
                        "decode_per_s": rate(*generated, 8, decode),
                    }),
                )
            }
            Event::TurnEnd { usage } => self.emit(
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
    }
}

/// A session's recorder and the number of its turn, shared by all that tell through it: the
/// assistant, and an application's tools telling events of their own.
#[derive(Debug, Clone)]
pub struct Events {
    recorder: Rc<RefCell<Recorder>>,
    turn: Rc<Cell<u64>>,
}

impl Events {
    pub fn new(recorder: Recorder) -> Events {
        Events {
            recorder: Rc::new(RefCell::new(recorder)),
            turn: Rc::new(Cell::new(0)),
        }
    }

    /// Tells `event` with `fields` ([`Recorder::emit`]).
    pub fn emit(&self, event: &str, fields: Value) {
        self.recorder.borrow_mut().emit(event, fields);
    }

    /// Tells an error and hands it back.
    pub fn fail<T>(&self, message: String) -> Result<T, String> {
        self.emit("error", json!({"message": message}));
        Err(message)
    }

    /// The turn the session is in: 0 before its first.
    pub fn turn(&self) -> u64 {
        self.turn.get()
    }

    /// Begins the next turn, and gives its number.
    pub fn next_turn(&self) -> u64 {
        self.turn.set(self.turn.get() + 1);
        self.turn.get()
    }

    /// Tells an agent's `event` of this turn, which started at `start`.
    pub fn agent(&self, start: Instant, event: &Event) {
        self.recorder.borrow_mut().agent(self.turn.get(), start, event);
    }

    /// Loads a model by `load`, telling `loading` before and `loaded`, with the milliseconds
    /// it took, after.
    pub fn loading<T>(&self, model: &str, device: &str, load: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        self.emit("loading", json!({"model": model, "device": device}));
        let start = Instant::now();
        let loaded = load()?;
        let ms = (start.elapsed().as_secs_f64() * 1e3).round();
        self.emit("loaded", json!({"model": model, "device": device, "load_ms": ms}));
        Ok(loaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn the_caller_and_the_file_get_the_same_lines_in_order() {
        let path = std::env::temp_dir().join(format!("barz-agent-record-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let told = Rc::new(RefCell::new(Vec::new()));
        let sink = told.clone();
        let mut recorder = Recorder::new(move |line| sink.borrow_mut().push(line.to_string()), Some(&path)).unwrap();
        recorder.emit("one", serde_json::json!({"a": 1}));
        recorder.emit("two", Value::Null);
        recorder.emit("three", serde_json::json!("bare"));
        drop(recorder);
        let written = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let told = told.borrow();
        assert_eq!(
            written.lines().collect::<Vec<_>>(),
            told.iter().map(String::as_str).collect::<Vec<_>>()
        );
        let lines: Vec<Value> = told.iter().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 3);
        for (i, line) in lines.iter().enumerate() {
            assert_eq!(line["seq"], i as u64);
            assert!(line["ms"].as_f64().unwrap() >= 0.0);
        }
        assert_eq!(
            (&lines[0]["event"], &lines[0]["a"]),
            (&Value::from("one"), &Value::from(1))
        );
        assert_eq!(lines[1].as_object().unwrap().len(), 3, "no fields of its own");
        assert_eq!(lines[2]["value"], "bare");
    }

    #[test]
    fn retrieved_event_records_passages_including_empty() {
        let told = Rc::new(RefCell::new(Vec::new()));
        let sink = told.clone();
        let mut recorder = Recorder::new(move |line| sink.borrow_mut().push(line.to_string()), None).unwrap();
        let now = Instant::now();
        recorder.agent(
            1,
            now,
            &Event::Retrieved {
                passages: vec!["fact a".into(), "fact b".into()],
            },
        );
        recorder.agent(2, now, &Event::Retrieved { passages: Vec::new() });
        let lines: Vec<Value> = told.borrow().iter().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines[0]["event"], "retrieved");
        assert_eq!(lines[0]["turn"], 1);
        assert_eq!(lines[0]["passages"], json!(["fact a", "fact b"]));
        assert_eq!(lines[1]["event"], "retrieved");
        assert_eq!(lines[1]["turn"], 2);
        assert_eq!(lines[1]["passages"], json!([]));
    }
}
