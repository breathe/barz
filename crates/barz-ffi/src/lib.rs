//! barz for an application that is not written in Rust: a C interface (`include/barz.h`),
//! which a Swift or Kotlin binding wraps. It holds no application's logic, only the
//! boundary:
//!
//! - an assistant ([`barz_agent::assistant::Assistant`]): opened from a JSON configuration,
//!   given a system prompt and the application's tools, and sent the user's turns;
//! - a tool, declared by the application ([`barz_register_tool`]): when the model calls it,
//!   its callback is handed the arguments and a call ([`BarzCall`]), through which it gives
//!   its result and may ask the model something on the side;
//! - a tracker ([`BarzTracker`]): LiftFeat following boxes from one image into later ones,
//!   usable with or without an assistant.
//!
//! Everything an assistant does comes back through one callback as a line of JSON
//! ([`barz_agent::record`]), the answer's text among it as it is generated, so a binding
//! needs no types of barz's but the events it chooses to read.
//!
//! An application whose tools are written in Rust registers them on the same
//! `Agent::tool_asking` this does, and adds its own calls beside these in one static library
//! (`apps/camera/core`); the helpers here ([`guarded`], [`pixels`], [`text`], [`sink`]) are
//! for it too.
//!
//! One thread at a time: a handle is not shared between threads, and a call returns when
//! its work is done, having told its events from the calling thread. An application calls
//! from a queue of its own, off its main thread (loading takes seconds).

use barz_agent::assistant::{Assistant, Config};
use barz_agent::{Ask, Audio, Image, Video};
use barz_track::Rect;
use barz_track::liftfeat::ImageTracker;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

/// Told each event: `json` is `len` bytes of UTF-8, one JSON object, valid for the call.
pub type BarzEventFn = Option<extern "C" fn(context: *mut c_void, json: *const c_char, len: usize)>;

/// Runs a tool the model called: `arguments` is `len` bytes of UTF-8, the call's arguments
/// as one JSON object, and `call` takes the result. Both are valid only for the call.
pub type BarzToolFn =
    Option<extern "C" fn(context: *mut c_void, call: *mut BarzCall, arguments: *const c_char, len: usize)>;

/// An open assistant: what a handle points to.
#[derive(Debug)]
pub struct Barz {
    assistant: Assistant,
}

/// A tool call in progress: what its callback is handed, and no longer than it runs.
pub struct BarzCall {
    /// The model, lent by the agent for the call.
    model: *mut dyn Ask,
    result: Option<Value>,
    /// The last text handed out, kept until the next or the call's end.
    text: String,
}

impl std::fmt::Debug for BarzCall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BarzCall").field("result", &self.result).finish()
    }
}

/// A tracker: what its handle points to.
#[derive(Debug)]
pub struct BarzTracker {
    tracker: ImageTracker,
}

/// Where a box is in a followed frame, in fractions of it (`barz.h`). A box is reported as
/// found only on evidence from the thing itself (local keypoint matches or a passing dense
/// template match).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarzFollowed {
    /// Whether the box was found; the rest is meaningless if not.
    pub found: bool,
    /// True when placed by local keypoint matches inside the box itself (strong evidence,
    /// confirmed); false when placed by dense template matching (weak evidence, estimated).
    pub own: bool,
    /// How many local keypoint matches agreed with where it was placed (`0` for dense matches).
    pub agreed: usize,
    /// Its four corners, x then y, from the top left clockwise: the box turned and scaled.
    pub corners: [f64; 8],
}

thread_local! {
    /// Why the last call on this thread that says so failed.
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// Keeps `message` as the thread's last error, and gives false.
fn failed(message: impl Into<String>) -> bool {
    let message = message.into().replace('\0', " ");
    LAST_ERROR.with(|last| *last.borrow_mut() = CString::new(message).unwrap_or_default());
    false
}

/// Runs `work`, so that nothing unwinds into the caller: a panic fails the call.
pub fn guarded(work: impl FnOnce() -> bool) -> bool {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or(false)
}

/// `rgb` as `height` rows of `width` RGB pixels, or None for none or a size that overflows
/// or exceeds `isize::MAX`.
///
/// # Safety
/// `rgb` is null or `width * height * 3` readable bytes.
pub unsafe fn pixels<'a>(rgb: *const u8, width: usize, height: usize) -> Option<&'a [u8]> {
    let len = width.checked_mul(height)?.checked_mul(3)?;
    if len > isize::MAX as usize {
        return None;
    }
    (!rgb.is_null()).then(|| unsafe { std::slice::from_raw_parts(rgb, len) })
}

/// # Safety
/// `text` is null or a NUL-terminated string.
pub unsafe fn text<'a>(text: *const c_char) -> Option<&'a str> {
    if text.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(text) }.to_str().ok()
}

/// # Safety
/// `bytes` is null or `len` readable bytes.
unsafe fn sized_text<'a>(bytes: *const c_char, len: usize) -> Option<&'a str> {
    if bytes.is_null() {
        return None;
    }
    std::str::from_utf8(unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), len) }).ok()
}

/// What tells `on_event` each line, with `context`: a null callback drops the events.
pub fn sink(on_event: BarzEventFn, context: *mut c_void) -> impl FnMut(&str) + Clone + 'static {
    // The context is the caller's to keep valid; an address crosses into the closure.
    let context = context as usize;
    move |line: &str| {
        if let Some(on_event) = on_event {
            on_event(context as *mut c_void, line.as_ptr().cast(), line.len());
        }
    }
}

/// Tells `message` as an `error` event to a caller no session was opened for: a failure
/// before any model loads has no recorder to tell it.
pub fn tell_unopened(mut tell: impl FnMut(&str), message: &str) {
    tell(&json!({"seq": 0, "ms": 0.0, "event": "error", "message": message}).to_string());
}

/// A new photo from a call's `rgb`, `width` and `height`: none for a null `rgb`, an error for
/// a size that is not the bytes'.
///
/// # Safety
/// `rgb` is null or `width * height * 3` readable bytes.
pub unsafe fn photo(rgb: *const u8, width: usize, height: usize) -> Result<Option<Image>, String> {
    if rgb.is_null() {
        return Ok(None);
    }
    let rgb = unsafe { pixels(rgb, width, height) }.ok_or("a photo too large to measure")?;
    Image::from_rgb(rgb, width, height).map(Some)
}

/// A new video from a call's contiguous `rgb` buffer (`frames` frames, each `height` rows
/// of `width` RGB pixels) and optional `seconds` (`frames` doubles, or null for two frames a
/// second starting at 0).
///
/// # Safety
/// `rgb` is null or `frames * width * height * 3` readable bytes. `seconds` is null or an
/// aligned pointer to `frames` readable `f64`s.
pub unsafe fn video(
    rgb: *const u8,
    frames: usize,
    width: usize,
    height: usize,
    seconds: *const f64,
) -> Result<Video, String> {
    if frames == 0 || width == 0 || height == 0 {
        return Err(format!("a video of {frames} frames of {width} by {height}"));
    }
    if rgb.is_null() {
        return Err("a video with no pixels".into());
    }
    let frame_bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("a video too large to measure")?;
    let total_bytes = frame_bytes
        .checked_mul(frames)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or("a video too large to measure")?;
    let seconds = if seconds.is_null() {
        None
    } else {
        frames
            .checked_mul(std::mem::size_of::<f64>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or("a video's times are too large to measure")?;
        if !seconds.is_aligned() {
            return Err("a video's times are not aligned".into());
        }
        Some(unsafe { std::slice::from_raw_parts(seconds, frames) }.to_vec())
    };
    let bytes = unsafe { std::slice::from_raw_parts(rgb, total_bytes) };
    let frames: Vec<Image> = bytes
        .chunks_exact(frame_bytes)
        .map(|frame| Image::from_rgb(frame, width, height))
        .collect::<Result<_, _>>()?;
    Ok(match seconds {
        Some(seconds) => Video { frames, seconds },
        None => Video::at_default_rate(frames),
    })
}

/// A new audio clip from a call's mono `f32` buffer (`sample_count` samples at
/// `sample_rate` Hz, copied before this returns; 16 kHz mono, 1 to 480,000 samples / 30 s,
/// finite values only; no resampling).
///
/// # Safety
/// `samples` is null or an aligned pointer to `sample_count` readable `f32`s.
pub unsafe fn audio(samples: *const f32, sample_count: usize, sample_rate: u32) -> Result<Audio, String> {
    if sample_count == 0 {
        return Err("an audio clip with 0 samples".into());
    }
    if samples.is_null() {
        return Err("an audio clip with no samples".into());
    }
    sample_count
        .checked_mul(std::mem::size_of::<f32>())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or("an audio clip too large to measure")?;
    if !samples.is_aligned() {
        return Err("an audio clip's samples are not aligned".into());
    }
    let slice = unsafe { std::slice::from_raw_parts(samples, sample_count) };
    Audio::from_pcm_f32(slice, sample_rate)
}

/// Tells `message` as an `error` event on `barz` and gives false.
fn send_failed(barz: &Barz, message: impl Into<String>) -> bool {
    let _ = barz.assistant.events().fail::<()>(message.into());
    false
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
    let tell = sink(on_event, context);
    let mut opened = std::ptr::null_mut();
    guarded(|| {
        let config = unsafe { text(config) }
            .ok_or_else(|| "the configuration is not UTF-8".to_string())
            .and_then(Config::from_json);
        match config {
            Ok(config) => {
                if let Ok(assistant) = Assistant::open(&config, tell) {
                    opened = Box::into_raw(Box::new(Barz { assistant }));
                }
            }
            Err(message) => tell_unopened(tell, &message),
        }
        true
    });
    opened
}

/// Sets the system prompt: what the model is told before the conversation.
///
/// # Safety
/// `barz` is a live handle. `text` is a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_system(barz: *mut Barz, text_: *const c_char) -> bool {
    guarded(|| {
        let (Some(barz), Some(text)) = (unsafe { barz.as_mut() }, unsafe { text(text_) }) else {
            return false;
        };
        barz.assistant.agent().system(text);
        true
    })
}

/// Declares a tool the model may call: `declaration` is an OpenAI-style function as JSON
/// (`{"type": "function", "function": {"name", "description", "parameters"}}`), and `run`
/// is called with `context` each time the model calls it, during [`barz_send`], on its
/// thread. Calls are held to the declaration's schema by the model's grammar. False, with
/// [`barz_last_error`], for a declaration that is not one.
///
/// # Safety
/// `barz` is a live handle. `declaration` is a NUL-terminated string. `run` may be called
/// with `context` during every later [`barz_send`] on the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_register_tool(
    barz: *mut Barz,
    declaration: *const c_char,
    run: BarzToolFn,
    context: *mut c_void,
) -> bool {
    guarded(|| {
        let (Some(barz), Some(run)) = (unsafe { barz.as_mut() }, run) else {
            return failed("no assistant, or no callback");
        };
        let declaration = match unsafe { text(declaration) }.map(serde_json::from_str::<Value>) {
            Some(Ok(Value::Object(declaration))) => declaration,
            Some(Err(e)) => return failed(format!("the tool's declaration: {e}")),
            _ => return failed("the tool's declaration is not a JSON object"),
        };
        let function = declaration.get("function").and_then(Value::as_object);
        if function
            .unwrap_or(&declaration)
            .get("name")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
        {
            return failed("the tool's declaration names no function");
        }
        let context = context as usize;
        barz.assistant
            .agent()
            .tool_asking(Value::Object(declaration), move |arguments, model| {
                let arguments = Value::Object(arguments.clone()).to_string();
                let mut call = BarzCall {
                    // The agent lends the model for this closure's run, and the call does not
                    // outlive it: the handle is this frame's, and the callback returns first.
                    model: unsafe { std::mem::transmute::<&mut dyn Ask, *mut dyn Ask>(model) },
                    result: None,
                    text: String::new(),
                };
                run(
                    context as *mut c_void,
                    &raw mut call,
                    arguments.as_ptr().cast(),
                    arguments.len(),
                );
                call.result
                    .take()
                    .unwrap_or_else(|| json!({"error": "the tool gave no result"}))
            });
        true
    })
}

/// Gives a tool call its result: `json` is `len` bytes of UTF-8, any JSON value, which goes
/// back to the model. Copied before this returns; the last one given stands. False for
/// bytes that are not JSON.
///
/// # Safety
/// `call` is the handle a [`BarzToolFn`] was called with, during that call. `json` is `len`
/// readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_call_result(call: *mut BarzCall, json: *const c_char, len: usize) -> bool {
    guarded(|| {
        let (Some(call), Some(text)) = (unsafe { call.as_mut() }, unsafe { sized_text(json, len) }) else {
            return failed("no call, or a result that is not UTF-8");
        };
        match serde_json::from_str(text) {
            Ok(result) => {
                call.result = Some(result);
                true
            }
            Err(e) => failed(format!("the tool's result: {e}")),
        }
    })
}

/// Hands `text` out through a call: its bytes, and their count in `len`.
fn lend(call: &mut BarzCall, text: String, len: *mut usize) -> *const c_char {
    call.text = text;
    if let Some(len) = unsafe { len.as_mut() } {
        *len = call.text.len();
    }
    call.text.as_ptr().cast()
}

/// Asks the model something on the side, from inside a tool call: a question of its own,
/// apart from the conversation (no system prompt, tools or thinking), answered in full
/// before this returns, in at most `max_tokens`. With `with_image` it is asked about the
/// conversation's newest image. The answer is `*len` bytes of UTF-8 (not NUL-terminated),
/// valid until the call next asks or its callback returns; null if it failed
/// ([`barz_last_error`]).
///
/// # Safety
/// `call` is the handle a [`BarzToolFn`] was called with, during that call. `question` is a
/// NUL-terminated string. `len` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_call_ask(
    call: *mut BarzCall,
    question: *const c_char,
    with_image: bool,
    max_tokens: usize,
    len: *mut usize,
) -> *const c_char {
    let mut answer = std::ptr::null();
    guarded(|| {
        let (Some(call), Some(question)) = (unsafe { call.as_mut() }, unsafe { text(question) }) else {
            return failed("no call, or a question that is not UTF-8");
        };
        let model = unsafe { &mut *call.model };
        let images: Vec<Image> = match with_image {
            true => match model.last_image() {
                Some(image) => vec![image],
                None => return failed("the conversation holds no image to ask about"),
            },
            false => Vec::new(),
        };
        match model.ask(question, &images, max_tokens) {
            Ok(text) => {
                answer = lend(call, text, len);
                true
            }
            Err(e) => failed(e.to_string()),
        }
    });
    answer
}

/// Has the model find `what` in the conversation's newest image, from inside a tool call,
/// asked and read in the model family's own form for boxes. The answer is `*len` bytes of
/// JSON (as [`barz_call_ask`]'s): `{"question", "answer", "boxes": [{"label", "x0", "y0",
/// "x1", "y1"}]}`, the question as it was put, the answer as the model wrote it, and the
/// boxes read from it in fractions of the image. Null if it failed ([`barz_last_error`]).
///
/// # Safety
/// As [`barz_call_ask`]; `what` is a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_call_detect(call: *mut BarzCall, what: *const c_char, len: *mut usize) -> *const c_char {
    let mut answer = std::ptr::null();
    guarded(|| {
        let (Some(call), Some(what)) = (unsafe { call.as_mut() }, unsafe { text(what) }) else {
            return failed("no call, or a thing to detect that is not UTF-8");
        };
        let model = unsafe { &mut *call.model };
        let Some(image) = model.last_image() else {
            return failed("the conversation holds no image to detect in");
        };
        match model.detect(what, &image) {
            Ok(detection) => {
                let boxes: Vec<Value> = detection.boxes.iter().map(|found| found.json()).collect();
                let text = json!({"question": detection.question, "answer": detection.answer, "boxes": boxes});
                answer = lend(call, text.to_string(), len);
                true
            }
            Err(e) => failed(e.to_string()),
        }
    });
    answer
}

/// The user's turn: `text`, and with `rgb` not null a new photo of `height` rows of `width`
/// RGB pixels (a byte a channel, copied before this returns). Returns when the turn is
/// over, its events told and its tools called on the way. False if it failed (an `error`
/// event says why). One photo per turn; mixed or multiple media in one turn require the
/// Rust [`barz_agent::Agent`].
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
            return send_failed(barz, "the turn's text is not UTF-8");
        };
        let photo = match unsafe { photo(rgb, width, height) } {
            Ok(photo) => photo,
            Err(message) => return send_failed(barz, message),
        };
        barz.assistant.send(text, photo).is_ok()
    })
}

/// The user's turn with a video: `text`, and `frames` frames laid out end to end in `rgb`,
/// each `height` rows of `width` RGB pixels (a byte a channel, copied before this returns;
/// `frames`, `width` and `height` non-zero). `seconds` is null (for two frames a second,
/// starting at 0) or an aligned pointer to `frames` readable `f64`s (copied before this
/// returns): times that are not finite, are negative, or go backwards (equal is allowed) are
/// refused. Returns when the turn is over, its events told and its tools called on the way.
/// False if it failed (an `error` event says why). One video per turn; mixed or multiple
/// media in one turn require the Rust [`barz_agent::Agent`].
///
/// # Safety
/// `barz` is a handle [`barz_open`] gave and [`barz_close`] has not taken. `text` is a
/// NUL-terminated string. `rgb` is `frames * width * height * 3` readable bytes. `seconds`
/// is null or an aligned pointer to `frames` readable `f64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_send_video(
    barz: *mut Barz,
    text_: *const c_char,
    rgb: *const u8,
    frames: usize,
    width: usize,
    height: usize,
    seconds: *const f64,
) -> bool {
    guarded(|| {
        let Some(barz) = (unsafe { barz.as_mut() }) else {
            return false;
        };
        let Some(text) = (unsafe { text(text_) }) else {
            return send_failed(barz, "the turn's text is not UTF-8");
        };
        let video = match unsafe { video(rgb, frames, width, height, seconds) } {
            Ok(video) => video,
            Err(message) => return send_failed(barz, message),
        };
        barz.assistant.send_video(text, video).is_ok()
    })
}

/// The user's turn with an audio clip: `text`, and `sample_count` mono 32-bit float samples
/// at `sample_rate` Hz (copied before this returns; 16 kHz mono, 1 to 480,000 samples / 30 s,
/// finite values only; no resampling). Returns when the turn is over, its events told and
/// its tools called on the way. False if it failed (an `error` event says why; a model
/// without audio support refuses it and the conversation goes on). One audio clip per turn;
/// mixed or multiple media in one turn require the Rust [`barz_agent::Agent`].
///
/// # Safety
/// `barz` is a handle [`barz_open`] gave and [`barz_close`] has not taken. `text` is a
/// NUL-terminated string. `samples` is an aligned pointer to `sample_count` readable `f32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_send_audio(
    barz: *mut Barz,
    text_: *const c_char,
    samples: *const f32,
    sample_count: usize,
    sample_rate: u32,
) -> bool {
    guarded(|| {
        let Some(barz) = (unsafe { barz.as_mut() }) else {
            return false;
        };
        let Some(text) = (unsafe { text(text_) }) else {
            return send_failed(barz, "the turn's text is not UTF-8");
        };
        let clip = match unsafe { audio(samples, sample_count, sample_rate) } {
            Ok(clip) => clip,
            Err(message) => return send_failed(barz, message),
        };
        barz.assistant.send_audio(text, clip).is_ok()
    })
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

/// Opens a tracker with LiftFeat converted to LiteRT at `model`, on the GPU or the CPU.
/// Null if it could not be loaded ([`barz_last_error`]).
///
/// # Safety
/// `model` is a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_tracker_open(model: *const c_char, on_gpu: bool) -> *mut BarzTracker {
    let mut opened = std::ptr::null_mut();
    guarded(|| {
        let Some(model) = (unsafe { text(model) }) else {
            return failed("the tracker's model is not a path");
        };
        match ImageTracker::load(Path::new(model), on_gpu) {
            Ok(tracker) => {
                opened = Box::into_raw(Box::new(BarzTracker { tracker }));
                true
            }
            Err(e) => failed(e),
        }
    });
    opened
}

/// Takes an image (`height` rows of `width` RGB pixels) as the reference: the one boxes are
/// drawn on, and later frames are matched against. False if it failed
/// ([`barz_last_error`]).
///
/// # Safety
/// `tracker` is a live handle. `rgb` is `width * height * 3` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_tracker_reference(
    tracker: *mut BarzTracker,
    rgb: *const u8,
    width: usize,
    height: usize,
) -> bool {
    guarded(|| {
        let (Some(tracker), Some(rgb)) = (unsafe { tracker.as_mut() }, unsafe { pixels(rgb, width, height) }) else {
            return failed("no tracker, or no image");
        };
        match tracker.tracker.reference(rgb, width, height) {
            Ok(_) => true,
            Err(e) => failed(e),
        }
    })
}

/// Where each of `count` boxes drawn on the reference is in a later frame of the same
/// scene, lying as the reference did. `boxes` is four numbers a box (its left, top, right
/// and bottom, in fractions of the image); `out` takes a [`BarzFollowed`] for each. False
/// if nothing is being followed or it failed ([`barz_last_error`]).
///
/// # Safety
/// `tracker` is a live handle. `rgb` is `width * height * 3` readable bytes, `boxes` is
/// `count * 4` readable numbers, and `out` is room for `count` results.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_tracker_follow(
    tracker: *mut BarzTracker,
    rgb: *const u8,
    width: usize,
    height: usize,
    boxes: *const f64,
    count: usize,
    out: *mut BarzFollowed,
) -> bool {
    guarded(|| {
        let (Some(tracker), Some(rgb)) = (unsafe { tracker.as_mut() }, unsafe { pixels(rgb, width, height) }) else {
            return failed("no tracker, or no frame");
        };
        if count > 0 && (boxes.is_null() || out.is_null()) {
            return failed("boxes to follow, but nowhere to read them or to put them");
        }
        let rects: Vec<Rect> = (0..count)
            .map(|i| {
                let edges = unsafe { std::slice::from_raw_parts(boxes.add(i * 4), 4) };
                Rect {
                    x0: edges[0],
                    y0: edges[1],
                    x1: edges[2],
                    y1: edges[3],
                }
            })
            .collect();
        let frame = match tracker.tracker.follow(rgb, width, height, &rects) {
            Ok(frame) => frame,
            Err(e) => return failed(e),
        };
        for (i, found) in frame.boxes.iter().enumerate() {
            let followed = match found {
                None => BarzFollowed {
                    found: false,
                    own: false,
                    agreed: 0,
                    corners: [0.0; 8],
                },
                Some(found) => {
                    let mut corners = [0.0; 8];
                    for (at, corner) in found.corners.iter().enumerate() {
                        (corners[at * 2], corners[at * 2 + 1]) = (corner.x, corner.y);
                    }
                    BarzFollowed {
                        found: true,
                        own: found.by == barz_track::By::Own,
                        agreed: found.agreed,
                        corners,
                    }
                }
            };
            unsafe { out.add(i).write(followed) };
        }
        true
    })
}

/// Forgets the reference: nothing is followed until another is taken.
///
/// # Safety
/// `tracker` is a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_tracker_stop(tracker: *mut BarzTracker) {
    guarded(|| {
        if let Some(tracker) = unsafe { tracker.as_mut() } {
            tracker.tracker.stop();
        }
        true
    });
}

/// Closes a tracker, freeing its model. The handle is not used again.
///
/// # Safety
/// `tracker` is null or a handle [`barz_tracker_open`] gave, closed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_tracker_close(tracker: *mut BarzTracker) {
    if !tracker.is_null() {
        guarded(|| {
            drop(unsafe { Box::from_raw(tracker) });
            true
        });
    }
}

/// Why the last call on this thread that names this failed: a NUL-terminated string, valid
/// until the next such failure on the thread. Empty if none has.
#[unsafe(no_mangle)]
pub extern "C" fn barz_last_error() -> *const c_char {
    LAST_ERROR.with(|last| last.borrow().as_ptr())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_slices_frames_defaults_times_and_refuses_bad_sizes_without_reading() {
        let mut rgb = vec![10u8; 2 * 2 * 3];
        rgb.extend_from_slice(&[20u8; 2 * 2 * 3]);
        rgb.extend_from_slice(&[30u8; 2 * 2 * 3]);

        // Null seconds gives two frames a second starting at 0.
        let default = unsafe { video(rgb.as_ptr(), 3, 2, 2, std::ptr::null()) }.unwrap();
        assert_eq!(default.frames.len(), 3);
        assert_eq!(default.seconds, [0.0, 0.5, 1.0]);
        assert_eq!((default.frames[0].width, default.frames[0].height), (2, 2));
        assert!(default.frames[0].pixels.iter().all(|&b| b == 10));
        assert!(default.frames[1].pixels.iter().all(|&b| b == 20));
        assert!(default.frames[2].pixels.iter().all(|&b| b == 30));

        // Explicit seconds are copied.
        let times = [0.25, 1.5, 3.0];
        let timed = unsafe { video(rgb.as_ptr(), 3, 2, 2, times.as_ptr()) }.unwrap();
        assert_eq!(timed.seconds, times);

        // Zero counts and null pixels are refused.
        assert!(unsafe { video(rgb.as_ptr(), 0, 2, 2, std::ptr::null()) }.is_err());
        assert!(unsafe { video(rgb.as_ptr(), 1, 0, 2, std::ptr::null()) }.is_err());
        assert!(unsafe { video(rgb.as_ptr(), 1, 2, 0, std::ptr::null()) }.is_err());
        assert!(unsafe { video(std::ptr::null(), 1, 2, 2, std::ptr::null()) }.is_err());

        // Sizes whose byte count fits in usize but exceeds isize::MAX must be refused
        // before forming any slice (both for RGB pixels and for the f64 seconds array).
        let dummy_byte = 0u8;
        let dummy_time = 0.0f64;
        let rgb_over_isize = (isize::MAX as usize / 3) + 1;
        assert!(rgb_over_isize.checked_mul(3).unwrap() > isize::MAX as usize);
        assert!(unsafe { pixels(&raw const dummy_byte, rgb_over_isize, 1) }.is_none());
        assert!(unsafe { photo(&raw const dummy_byte, rgb_over_isize, 1) }.is_err());
        assert!(unsafe { video(&raw const dummy_byte, 1, rgb_over_isize, 1, std::ptr::null()) }.is_err());

        // Here RGB bytes (frames * 3) fit in isize::MAX, while frames * sizeof(f64)
        // fits in usize and exceeds isize::MAX.
        let frames_over_isize_times = (isize::MAX as usize / std::mem::size_of::<f64>()) + 1;
        assert!(frames_over_isize_times.checked_mul(3).unwrap() <= isize::MAX as usize);
        assert!(frames_over_isize_times.checked_mul(std::mem::size_of::<f64>()).unwrap() > isize::MAX as usize);
        assert!(
            unsafe {
                video(
                    &raw const dummy_byte,
                    frames_over_isize_times,
                    1,
                    1,
                    &raw const dummy_time,
                )
            }
            .is_err()
        );

        // Unaligned seconds pointer is refused (1 byte past an f64-aligned address).
        let aligned_times = [0.0f64; 2];
        let unaligned = aligned_times.as_ptr().cast::<u8>().wrapping_add(1).cast::<f64>();
        assert!(!unaligned.is_aligned());
        assert!(unsafe { video(rgb.as_ptr(), 1, 2, 2, unaligned) }.is_err());
    }
}
