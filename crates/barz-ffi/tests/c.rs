//! barz through its C interface, as an application not written in Rust drives it: an
//! assistant given a tool of the application's own, which asks the model on the side through
//! its call; and a tracker used by itself.
//!
//! The bundle and the images are test data of the checks only (flake.nix, `testEnv`);
//! a plain `cargo test` skips these. Not on aarch64-linux, which has no converter.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_ffi::{
    BarzCall, BarzFollowed, barz_call_ask, barz_call_detect, barz_call_result, barz_close, barz_last_error, barz_open,
    barz_register_tool, barz_send, barz_system, barz_tracker_close, barz_tracker_follow, barz_tracker_open,
    barz_tracker_reference, barz_tracker_stop,
};
use barz_testing::absent;
use serde_json::{Value, json};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

/// What the callbacks were told.
#[derive(Default)]
struct Told {
    lines: Vec<String>,
    /// What the tool was called with, and what it learnt from the model on the side.
    arguments: Vec<Value>,
    detections: Vec<Value>,
    colours: Vec<String>,
}

extern "C" fn on_event(context: *mut c_void, json: *const c_char, len: usize) {
    let told = unsafe { &mut *(context as *mut Told) };
    let bytes = unsafe { std::slice::from_raw_parts(json.cast::<u8>(), len) };
    let line = std::str::from_utf8(bytes).unwrap().to_string();
    eprintln!("{line}");
    told.lines.push(line);
}

unsafe fn lent(bytes: *const c_char, len: usize) -> String {
    assert!(!bytes.is_null(), "{:?}", last_error());
    String::from_utf8(unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), len) }.to_vec()).unwrap()
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(barz_last_error()) }
        .to_str()
        .unwrap()
        .to_string()
}

/// The application's tool: counts a thing in the photo by having the model detect it, and
/// asks the model its colour, both on the side through the call.
extern "C" fn count_things(context: *mut c_void, call: *mut BarzCall, arguments: *const c_char, len: usize) {
    let told = unsafe { &mut *(context as *mut Told) };
    let arguments: Value = serde_json::from_str(&unsafe { lent(arguments, len) }).unwrap();
    let what = arguments["what"].as_str().unwrap().to_string();
    told.arguments.push(arguments);

    let mut len = 0;
    let thing = CString::new(what.clone()).unwrap();
    let detection = unsafe { barz_call_detect(call, thing.as_ptr(), &raw mut len) };
    let detection: Value = serde_json::from_str(&unsafe { lent(detection, len) }).unwrap();
    let count = detection["boxes"].as_array().unwrap().len();
    told.detections.push(detection);

    let question = CString::new(format!("What colour is {what}? One word.")).unwrap();
    let colour = unsafe { barz_call_ask(call, question.as_ptr(), true, 8, &raw mut len) };
    let colour = unsafe { lent(colour, len) };
    told.colours.push(colour.clone());

    // A result that is not JSON is refused, and the call still has none.
    let bad = "{not json";
    assert!(!unsafe { barz_call_result(call, bad.as_ptr().cast(), bad.len()) });
    assert!(last_error().contains("the tool's result"), "{}", last_error());
    let result = json!({"count": count, "colour": colour.trim()}).to_string();
    assert!(unsafe { barz_call_result(call, result.as_ptr().cast(), result.len()) });
}

impl Told {
    fn named(&self, name: &str) -> Vec<Value> {
        self.lines
            .iter()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|e| e["event"] == name)
            .collect()
    }
}

fn decode_rgb(path: &Path) -> (usize, usize, Vec<u8>) {
    let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let mut reader = png::Decoder::new(file).read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buffer).unwrap();
    assert_eq!(frame.color_type, png::ColorType::Rgb);
    (
        frame.width as usize,
        frame.height as usize,
        buffer[..frame.buffer_size()].to_vec(),
    )
}

fn coffee() -> (usize, usize, Vec<u8>) {
    decode_rgb(
        &barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA")
            .join("images")
            .join("coffee.png"),
    )
}

fn a_tool_of_the_applications(device: &str) {
    let bundle = barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm");
    // On the GPU, with a folder for the delegate's compiled programs: it is filled.
    let gpu_cache = std::env::temp_dir().join(format!("barz-ffi-gpu-cache-{}", std::process::id()));
    let mut settings = json!({"model": bundle, "device": device});
    if device == "gpu" {
        settings["gpu_cache"] = json!(gpu_cache);
    }
    let config = CString::new(settings.to_string()).unwrap();
    let mut told = Told::default();
    let context = (&raw mut told).cast::<c_void>();
    let barz = unsafe { barz_open(config.as_ptr(), Some(on_event), context) };
    assert!(!barz.is_null(), "{:?}", told.lines);
    let loaded: Vec<String> = told
        .named("loaded")
        .iter()
        .map(|e| e["model"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(loaded, ["decoder", "vision"], "an assistant has no tracker of its own");
    if device == "gpu" {
        let kept = std::fs::read_dir(&gpu_cache).unwrap().count();
        std::fs::remove_dir_all(&gpu_cache).unwrap();
        assert!(kept > 0, "the delegate kept nothing in its folder");
    }

    let system =
        CString::new("You look at one photo with the user. To count things in it, call count_things.").unwrap();
    assert!(unsafe { barz_system(barz, system.as_ptr()) });
    // What is not a declaration is refused, and said.
    for (bad, why) in [
        ("not json", "the tool's declaration"),
        ("[1]", "not a JSON object"),
        (r#"{"type": "function", "function": {}}"#, "names no function"),
    ] {
        let bad = CString::new(bad).unwrap();
        assert!(!unsafe { barz_register_tool(barz, bad.as_ptr(), Some(count_things), context) });
        assert!(last_error().contains(why), "{}", last_error());
    }
    let declaration = CString::new(
        json!({"type": "function", "function": {
            "name": "count_things",
            "description": "Counts things of one kind in the photo, and says their colour.",
            "parameters": {"type": "object", "properties": {
                "what": {"type": "string", "description": "What to count: \"the cup\"."},
            }, "required": ["what"]},
        }})
        .to_string(),
    )
    .unwrap();
    assert!(unsafe { barz_register_tool(barz, declaration.as_ptr(), Some(count_things), context) });

    let (width, height, rgb) = coffee();
    let text = CString::new("How many cups are in this photo?").unwrap();
    assert!(unsafe { barz_send(barz, text.as_ptr(), rgb.as_ptr(), width, height) });

    // The model called the application's tool, with arguments of the declared shape.
    let calls = told.named("tool_call");
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0]["name"], "count_things");
    assert_eq!(told.arguments.len(), 1);
    assert_eq!(told.arguments[0], calls[0]["arguments"]);
    assert!(
        told.arguments[0]["what"].as_str().unwrap().contains("cup"),
        "{}",
        told.arguments[0]
    );
    // Inside it the model was asked on the side: for boxes in its own form, about the
    // conversation's photo, and a plain question.
    let detection = &told.detections[0];
    assert!(
        detection["question"].as_str().unwrap().starts_with("Detect "),
        "{detection}"
    );
    assert!(detection["answer"].as_str().unwrap().contains("box_2d"), "{detection}");
    let boxes = detection["boxes"].as_array().unwrap();
    assert_eq!(boxes.len(), 1, "one cup: {detection}");
    let centre = (boxes[0]["x0"].as_f64().unwrap() + boxes[0]["x1"].as_f64().unwrap()) / 2.0;
    assert!(
        (0.35..0.65).contains(&centre),
        "the cup is the photo's middle: {detection}"
    );
    assert!(
        told.colours[0].to_lowercase().contains("white"),
        "the cup is white: {:?}",
        told.colours
    );
    // Its result went back to the model, which answered from it.
    let results = told.named("tool_result");
    assert_eq!(results[0]["result"]["count"], 1, "{results:?}");
    // The questions on the side took the cache and gave it back: the round after the tool
    // kept the conversation, photo and all, and ran only the call and its result.
    let rounds = told.named("round");
    let (kept, prefilled) = (
        rounds[1]["kept"].as_u64().unwrap(),
        rounds[1]["prefilled"].as_u64().unwrap(),
    );
    assert!(kept > 280 && prefilled < 80, "{rounds:?}");
    assert!(
        told.named("context_rebuilt").is_empty(),
        "{:?}",
        told.named("context_rebuilt")
    );
    let answer: String = told
        .named("text")
        .iter()
        .map(|e| e["delta"].as_str().unwrap().to_string())
        .collect();
    assert!(
        answer.contains('1') || answer.to_lowercase().contains("one"),
        "{answer:?}"
    );
    assert!(told.named("error").is_empty(), "{:?}", told.named("error"));
    unsafe { barz_close(barz) };
}

#[test]
fn a_tool_of_the_applications_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    a_tool_of_the_applications("cpu");
}

#[test]
fn a_tool_of_the_applications_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") || !barz_testing::gpu_present() {
        return;
    }
    barz_testing::on_gpu_hardware(|| a_tool_of_the_applications("gpu"));
}

/// Another tool of the application's: the weather, from a table.
extern "C" fn get_weather(context: *mut c_void, call: *mut BarzCall, arguments: *const c_char, len: usize) {
    let told = unsafe { &mut *(context as *mut Told) };
    let arguments: Value = serde_json::from_str(&unsafe { lent(arguments, len) }).unwrap();
    let city = arguments["city"].as_str().unwrap_or_default().to_string();
    told.arguments.push(arguments);
    // Boxes are of things in a photo: with none in the conversation it fails, and says so.
    let mut len = 0;
    let thing = CString::new("the cup").unwrap();
    assert!(unsafe { barz_call_detect(call, thing.as_ptr(), &raw mut len) }.is_null());
    assert!(!last_error().is_empty());
    let result = json!({"city": city, "celsius": -4, "sky": "clear"}).to_string();
    assert!(unsafe { barz_call_result(call, result.as_ptr().cast(), result.len()) });
}

/// A conversation with the weather tool, on the model `config` names, whose family and
/// runtime nothing else says: the tool is declared and called the same on each, and a
/// photo then goes to it the same way, or is refused by one that `sees` nothing.
fn the_weather_and_a_photo(config: &Value, family: &str, runtime: &str, sees: bool) {
    let config = CString::new(config.to_string()).unwrap();
    let mut told = Told::default();
    let context = (&raw mut told).cast::<c_void>();
    let barz = unsafe { barz_open(config.as_ptr(), Some(on_event), context) };
    assert!(!barz.is_null(), "{:?}", told.lines);
    let session = &told.named("session")[0];
    assert_eq!(
        (&session["family"], &session["runtime"]),
        (&json!(family), &json!(runtime))
    );
    let loaded: Vec<String> = told
        .named("loaded")
        .iter()
        .map(|e| e["model"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(loaded, if sees { &["decoder", "vision"][..] } else { &["decoder"] });

    let system = CString::new("You are terse. Use the tool for any weather question.").unwrap();
    assert!(unsafe { barz_system(barz, system.as_ptr()) });
    let declaration = CString::new(
        json!({"type": "function", "function": {
            "name": "get_weather",
            "description": "Gets the current weather in a city.",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string", "description": "The city's name."},
            }, "required": ["city"]},
        }})
        .to_string(),
    )
    .unwrap();
    assert!(unsafe { barz_register_tool(barz, declaration.as_ptr(), Some(get_weather), context) });

    let text = CString::new("What's the weather in Oslo right now?").unwrap();
    assert!(unsafe { barz_send(barz, text.as_ptr(), std::ptr::null(), 0, 0) });
    let calls = told.named("tool_call");
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0]["arguments"], json!({"city": "Oslo"}));
    assert_eq!(told.arguments, [json!({"city": "Oslo"})]);
    let answer: String = told
        .named("text")
        .iter()
        .map(|e| e["delta"].as_str().unwrap().to_string())
        .collect();
    assert!(answer.contains("-4") || answer.contains("−4"), "{answer:?}");
    assert!(told.named("error").is_empty(), "{:?}", told.named("error"));

    let before = told.named("text").len();
    let (width, height, rgb) = coffee();
    let text = CString::new("Now leave the weather. What is in this photo? One sentence.").unwrap();
    let sent = unsafe { barz_send(barz, text.as_ptr(), rgb.as_ptr(), width, height) };
    assert_eq!(sent, sees);
    if !sees {
        let error = told.named("error").pop().unwrap();
        assert!(
            error["message"].as_str().unwrap().contains("no vision models"),
            "{error}"
        );
        unsafe { barz_close(barz) };
        return;
    }
    let answer: String = told.named("text")[before..]
        .iter()
        .map(|e| e["delta"].as_str().unwrap().to_string())
        .collect();
    let lower = answer.to_lowercase();
    assert!(lower.contains("cup") || lower.contains("coffee"), "{answer:?}");
    assert!(told.named("error").is_empty(), "{:?}", told.named("error"));
    unsafe { barz_close(barz) };
}

/// Another family: Qwen4, from the bundle published for it.
#[test]
fn a_tool_of_the_applications_on_qwen4() {
    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    let model = barz_testing::data_path("BARZ_QWEN4_BUNDLE").join("model.litertlm");
    // Eight threads: on one, the default, a model this size writes a token in seconds.
    let config = json!({"model": model, "device": "cpu", "threads": 8, "max_positions": 2048, "max_tokens": 300});
    the_weather_and_a_photo(&config, "qwen4", "litert", true);
}

/// Another runtime: Gemma 4 on MLX, the model a folder.
#[cfg(target_os = "macos")]
#[test]
fn a_tool_of_the_applications_on_mlx_on_the_gpu() {
    if absent("BARZ_GEMMA4_MLX_QAT") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    let config = json!({"model": barz_testing::data_path("BARZ_GEMMA4_MLX_QAT"), "max_positions": 2048});
    the_weather_and_a_photo(&config, "gemma4", "mlx", true);
}

/// Both at once: Qwen4 on MLX, from the weights as published, rounded to 8 bits as they load.
/// It is its text decoder alone, and says so to a photo.
#[cfg(target_os = "macos")]
#[test]
fn a_tool_of_the_applications_on_qwen4_on_mlx_on_the_gpu() {
    if absent("BARZ_QWEN4_HF") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    let config = json!({
        "model": barz_testing::data_path("BARZ_QWEN4_HF"), "bits": 8, "max_positions": 4096, "max_tokens": 300,
    });
    the_weather_and_a_photo(&config, "qwen4", "mlx", false);
}

#[test]
fn a_bad_configuration_opens_nothing_and_says_why() {
    let mut told = Told::default();
    let context = (&raw mut told).cast::<c_void>();
    for (config, why) in [
        (r#"{"model": "/nowhere/model.litertlm"}"#, "/nowhere/model.litertlm"),
        (r#"{"modle": "x"}"#, "no setting"),
        // Its record cannot be written, so nothing is there yet to tell events with.
        (
            r#"{"model": "x", "events": "/nowhere/events.jsonl"}"#,
            "/nowhere/events.jsonl",
        ),
        // A folder is MLX's: with a setting that is LiteRT's on macOS, and at all elsewhere.
        (r#"{"model": "/", "threads": 2}"#, "MLX"),
        (r#"{"model": "/", "device": "cpu"}"#, "MLX"),
        // And a bundle is LiteRT's, its weights rounded when it was made.
        (r#"{"model": "/nowhere/model.litertlm", "bits": 8}"#, "bits is MLX's"),
        // The camera's settings are the camera's (apps/camera/core), not every assistant's.
        (r#"{"model": "x", "tracker": "t"}"#, "no setting \"tracker\""),
        ("not json", "the configuration"),
    ] {
        told.lines.clear();
        let config = CString::new(config).unwrap();
        let barz = unsafe { barz_open(config.as_ptr(), Some(on_event), context) };
        assert!(barz.is_null());
        let last = told.named("error").pop().unwrap();
        assert!(last["message"].as_str().unwrap().contains(why), "{last}");
    }
}

/// A tracker by itself: a reference, boxes of the caller's own, and frames to find them in.
#[test]
fn a_tracker_follows_boxes_without_an_assistant() {
    if absent("BARZ_LIFTFEAT_TESTDATA") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    let nowhere = CString::new("/nowhere/liftfeat.tflite").unwrap();
    assert!(unsafe { barz_tracker_open(nowhere.as_ptr(), false) }.is_null());
    assert!(!last_error().is_empty());

    let model = barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA").join("liftfeat_480x640.tflite");
    let model = CString::new(model.to_str().unwrap()).unwrap();
    let tracker = unsafe { barz_tracker_open(model.as_ptr(), false) };
    assert!(!tracker.is_null(), "{}", last_error());

    let (width, height, rgb) = coffee();
    // The cup, and a box of nothing in the corner.
    let boxes = [0.28, 0.05, 0.68, 0.72, 0.0, 0.9, 0.05, 1.0];
    let mut out = [BarzFollowed {
        found: false,
        own: false,
        agreed: 0,
        corners: [0.0; 8],
    }; 2];
    let follow = |rgb: &[u8], out: &mut [BarzFollowed; 2]| unsafe {
        barz_tracker_follow(
            tracker,
            rgb.as_ptr(),
            width,
            height,
            boxes.as_ptr(),
            2,
            out.as_mut_ptr(),
        )
    };
    // A frame before a reference is refused, and said.
    assert!(!follow(&rgb, &mut out));
    assert!(last_error().contains("nothing is being followed"), "{}", last_error());

    assert!(unsafe { barz_tracker_reference(tracker, rgb.as_ptr(), width, height) });
    // The reference itself as a frame: the cup's box is where it was drawn.
    assert!(follow(&rgb, &mut out), "{}", last_error());
    assert!(out[0].found && out[0].own && out[0].agreed > 10, "{:?}", out[0]);
    let expected = [0.28, 0.05, 0.68, 0.05, 0.68, 0.72, 0.28, 0.72];
    for (got, want) in out[0].corners.iter().zip(expected) {
        assert!((got - want).abs() < 0.01, "{:?}", out[0]);
    }

    // The same scene moved 30 pixels right and 20 down, its edge repeated: so is the box.
    let mut moved = vec![0u8; rgb.len()];
    for y in 0..height {
        for x in 0..width {
            let (sx, sy) = (x.saturating_sub(30), y.saturating_sub(20));
            moved[(y * width + x) * 3..][..3].copy_from_slice(&rgb[(sy * width + sx) * 3..][..3]);
        }
    }
    assert!(follow(&moved, &mut out), "{}", last_error());
    assert!(out[0].found, "{:?}", out[0]);
    let (dx, dy) = (30.0 / width as f64, 20.0 / height as f64);
    assert!(
        (out[0].corners[0] - 0.28 - dx).abs() < 0.01 && (out[0].corners[1] - 0.05 - dy).abs() < 0.01,
        "{:?}, moved by ({dx:.3}, {dy:.3})",
        out[0]
    );

    // Stopped, a frame is refused again.
    unsafe { barz_tracker_stop(tracker) };
    assert!(!follow(&rgb, &mut out));
    unsafe { barz_tracker_close(tracker) };
}
