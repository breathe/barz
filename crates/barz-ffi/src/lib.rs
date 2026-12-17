//! barz for an application that is not written in Rust: an [`assistant::Assistant`] behind a
//! C interface (`include/barz.h`), which a Swift or Kotlin binding wraps.
//!
//! The interface is five calls and one callback. Everything the assistant does comes back
//! through the callback as a line of JSON ([`record`]), the answer's text among it as it is
//! generated, so a binding needs no types of barz's but the events it chooses to read.
//!
//! One thread at a time: a handle is not shared between threads, and a call returns when
//! its work is done, having told its events from the calling thread. An application calls
//! from a queue of its own, off its main thread (loading takes seconds).

pub mod assistant;
pub mod record;

use assistant::{Assistant, Config};
use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Told each event: `json` is `len` bytes of UTF-8, one JSON object, valid for the call.
pub type BarzEventFn = Option<extern "C" fn(context: *mut c_void, json: *const c_char, len: usize)>;

/// An open assistant: what a handle points to.
#[derive(Debug)]
pub struct Barz {
    assistant: Assistant,
}

/// Runs `work`, so that nothing unwinds into the caller: a panic is told as an error
/// event where it can be, and the call fails.
fn guarded(work: impl FnOnce() -> bool) -> bool {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or(false)
}

/// `rgb` as `height` rows of `width` RGB pixels, or None for none or a size that overflows.
///
/// # Safety
/// `rgb` is null or `width * height * 3` readable bytes.
unsafe fn pixels<'a>(rgb: *const u8, width: usize, height: usize) -> Option<&'a [u8]> {
    let len = width.checked_mul(height)?.checked_mul(3)?;
    (!rgb.is_null()).then(|| unsafe { std::slice::from_raw_parts(rgb, len) })
}

/// # Safety
/// `text` is null or a NUL-terminated string.
unsafe fn text<'a>(text: *const c_char) -> Option<&'a str> {
    if text.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(text) }.to_str().ok()
}

/// Opens an assistant as `config` (JSON, [`Config::from_json`]) says, loading its models.
/// Every event from then on goes to `on_event` with `context`. Null if it could not be
/// opened, the reason told as an `error` event first.
///
/// # Safety
/// `config` is a NUL-terminated string. `on_event` may be called, with `context`, during
/// this and every later call on the handle, from the calling thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_open(config: *const c_char, on_event: BarzEventFn, context: *mut c_void) -> *mut Barz {
    // The context is the caller's to keep valid; an address crosses into the closure.
    let context = context as usize;
    // A null callback drops the events.
    let tell = move |line: &str| {
        if let Some(on_event) = on_event {
            on_event(context as *mut c_void, line.as_ptr().cast(), line.len());
        }
    };
    let mut opened = std::ptr::null_mut();
    guarded(|| {
        let config = unsafe { text(config) }
            .ok_or_else(|| "the configuration is not UTF-8".to_string())
            .and_then(Config::from_json);
        match config.and_then(|config| Assistant::open(&config, tell)) {
            Ok(assistant) => opened = Box::into_raw(Box::new(Barz { assistant })),
            // A failure before any model loads has no recorder to tell it.
            Err(message) => {
                let line = serde_json::json!({"seq": 0, "ms": 0.0, "event": "error", "message": message}).to_string();
                tell(&line);
            }
        }
        true
    });
    opened
}

/// The user's turn: `text`, and with `rgb` not null a new photo of `height` rows of `width`
/// RGB pixels (a byte a channel, copied before this returns). Returns when the turn is
/// over, its events told on the way. False if it failed (an `error` event says why).
///
/// # Safety
/// `barz` is a handle [`barz_open`] gave and [`barz_close`] has not taken. `text` is a
/// NUL-terminated string. `rgb` is null or `width * height * 3` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_send(
    barz: *mut Barz,
    text_: *const c_char,
    rgb: *const u8,
    width: usize,
    height: usize,
) -> bool {
    guarded(|| {
        let Some(barz) = (unsafe { barz.as_mut() }) else {
            return false;
        };
        let Some(text) = (unsafe { text(text_) }) else {
            return false;
        };
        let photo = match rgb.is_null() {
            true => None,
            false => match unsafe { pixels(rgb, width, height) }.map(|rgb| assistant::photo(rgb, width, height)) {
                Some(Ok(photo)) => Some(photo),
                _ => return false,
            },
        };
        barz.assistant.send(text, photo).is_ok()
    })
}

/// One later frame of the scene being followed (as [`barz_send`]'s photo): tells a
/// `track_frame` event with where each box is. False if nothing is being followed or it
/// failed.
///
/// # Safety
/// As [`barz_send`]; `rgb` is `width * height * 3` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_track_frame(barz: *mut Barz, rgb: *const u8, width: usize, height: usize) -> bool {
    guarded(|| {
        let Some(barz) = (unsafe { barz.as_mut() }) else {
            return false;
        };
        let Some(rgb) = (unsafe { pixels(rgb, width, height) }) else {
            return false;
        };
        barz.assistant.track_frame(rgb, width, height).is_ok()
    })
}

/// Ends following, if it was on (a `tracking` event says so).
///
/// # Safety
/// `barz` is a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_stop_tracking(barz: *mut Barz) {
    guarded(|| {
        if let Some(barz) = unsafe { barz.as_mut() } {
            barz.assistant.stop_following();
        }
        true
    });
}

/// Turns the model's thinking on or off, from its next turn (a `thinking_set` event says
/// so). Thinking is slower, and what lets the model take a request in steps.
///
/// # Safety
/// `barz` is a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_set_thinking(barz: *mut Barz, on: bool) {
    guarded(|| {
        if let Some(barz) = unsafe { barz.as_mut() } {
            barz.assistant.set_thinking(on);
        }
        true
    });
}

/// Closes an assistant, freeing its models. The handle is not used again.
///
/// # Safety
/// `barz` is null or a handle [`barz_open`] gave, closed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_close(barz: *mut Barz) {
    if !barz.is_null() {
        guarded(|| {
            drop(unsafe { Box::from_raw(barz) });
            true
        });
    }
}
