//! What barz does, told as it happens: one JSON object a line, each with the order it came
//! in (`seq`), the milliseconds since the session opened (`ms`, a monotonic clock) and what
//! happened (`event`), then that event's own fields.
//!
//! The same lines go to the caller, to draw from, and to a file if one is given, as the
//! record of the session: what was loaded and where, what was asked, every tool call with
//! its arguments and result, what the cache reused, how long each step took. Nothing is
//! written to the file that the caller was not told, and the caller is told nothing that
//! is not written.

use serde_json::{Map, Value};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// The version of the events' shape, named by the first event of every session.
pub const SCHEMA: u64 = 1;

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
    /// Events to `sink`, and appended to the file at `path` if one is given.
    pub fn new(sink: impl FnMut(&str) + 'static, path: Option<&Path>) -> std::io::Result<Recorder> {
        let file = path
            .map(|p| std::fs::OpenOptions::new().create(true).append(true).open(p))
            .transpose()?;
        Ok(Recorder {
            start: Instant::now(),
            seq: 0,
            sink: Box::new(sink),
            file,
        })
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
                self.emit(
                    "error",
                    serde_json::json!({"message": format!("the event record: {e}")}),
                );
            }
        }
        (self.sink)(&text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn the_caller_and_the_file_get_the_same_lines_in_order() {
        let path = std::env::temp_dir().join(format!("barz-ffi-record-{}.jsonl", std::process::id()));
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
}
