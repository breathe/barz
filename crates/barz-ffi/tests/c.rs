//! barz through its C interface, as an application not written in Rust drives it: an
//! assistant given a tool of the application's own, which asks the model on the side through
//! its call; and a tracker used by itself.
//!
//! The bundle and the images are test data of the checks only (flake.nix, `testEnv`);
//! a plain `cargo test` skips these. Not on aarch64-linux, which has no converter.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_ffi::{
    BarzCall, BarzFollowed, barz_call_ask, barz_call_detect, barz_call_result, barz_close, barz_last_error, barz_open,
    barz_register_tool, barz_send, barz_send_audio, barz_send_video, barz_system, barz_tracker_close,
    barz_tracker_follow, barz_tracker_open, barz_tracker_reference, barz_tracker_stop,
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

    // A malformed photo, video, or audio clip emits an error event and returns false (barz.h).
    let bad_rgb = [0u8; 3];
    let bad_text = CString::new("ignored").unwrap();
    assert!(!unsafe { barz_send(barz, bad_text.as_ptr(), bad_rgb.as_ptr(), 0, 0) });
    assert_eq!(told.named("error").len(), 1, "{:?}", told.named("error"));
    assert!(!unsafe { barz_send_video(barz, bad_text.as_ptr(), std::ptr::null(), 1, 32, 32, std::ptr::null()) });
    assert_eq!(told.named("error").len(), 2, "{:?}", told.named("error"));
    let quiet = [0.0f32; 640];
    assert!(!unsafe { barz_send_audio(barz, bad_text.as_ptr(), std::ptr::null(), 640, 16_000) });
    assert_eq!(told.named("error").len(), 3, "{:?}", told.named("error"));
    assert!(!unsafe { barz_send_audio(barz, bad_text.as_ptr(), quiet.as_ptr(), 0, 16_000) });
    assert_eq!(told.named("error").len(), 4, "{:?}", told.named("error"));
    assert!(!unsafe { barz_send_audio(barz, bad_text.as_ptr(), quiet.as_ptr(), quiet.len(), 44_100) });
    assert_eq!(told.named("error").len(), 5, "{:?}", told.named("error"));
    assert!(!unsafe { barz_send_audio(barz, bad_text.as_ptr(), quiet.as_ptr(), 160, 16_000) });
    assert_eq!(told.named("error").len(), 6, "{:?}", told.named("error"));
    assert!(
        told.named("loaded").iter().all(|e| e["model"] != "audio"),
        "malformed and too-short clips must not trigger lazy audio load"
    );

    // Gemma 4 on LiteRT takes audio: a valid clip lazily loads the audio encoder once and runs.
    let listen = CString::new("What is in this audio?").unwrap();
    assert!(unsafe { barz_send_audio(barz, listen.as_ptr(), quiet.as_ptr(), quiet.len(), 16_000) });
    let audio_start = told.named("turn_start").pop().unwrap();
    assert!(audio_start["photo"].is_null(), "{audio_start}");
    assert_eq!(audio_start["audio"], json!({"samples": 640, "sample_rate": 16_000}));
    assert_eq!(told.named("error").len(), 6, "{:?}", told.named("error"));
    let audio_loaded: Vec<Value> = told
        .named("loaded")
        .into_iter()
        .filter(|e| e["model"] == "audio")
        .collect();
    assert_eq!(audio_loaded.len(), 1, "{audio_loaded:?}");
    assert_eq!(audio_loaded[0]["device"], device);

    // Gemma 4 takes no video: it refuses one with an error event, does not keep it in the
    // transcript, and the conversation goes on afterwards.
    let clip = vec![0u8; 2 * 32 * 32 * 3];
    let watch = CString::new("What is in this video?").unwrap();
    assert!(!unsafe { barz_send_video(barz, watch.as_ptr(), clip.as_ptr(), 2, 32, 32, std::ptr::null()) });
    let start = told.named("turn_start").pop().unwrap();
    assert!(start["photo"].is_null(), "{start}");
    assert_eq!(start["video"], json!({"frames": 2, "width": 32, "height": 32}));
    let errors = told.named("error");
    assert_eq!(errors.len(), 7, "{errors:?}");
    assert!(
        errors[6]["message"].as_str().unwrap().contains("no video"),
        "{}",
        errors[6]
    );
    let before = told.named("text").len();
    let follow_up = CString::new("What is 2 + 2? Answer with one digit.").unwrap();
    assert!(unsafe { barz_send(barz, follow_up.as_ptr(), std::ptr::null(), 0, 0) });
    assert_eq!(told.named("error").len(), 7, "{:?}", told.named("error"));
    let reply: String = told.named("text")[before..]
        .iter()
        .map(|e| e["delta"].as_str().unwrap().to_string())
        .collect();
    assert!(reply.contains('4'), "{reply:?}");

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
/// photo then goes to it the same way.
fn the_weather_and_a_photo(config: &Value, family: &str, runtime: &str) {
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
    assert_eq!(loaded, ["decoder", "vision"]);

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
    assert!(unsafe { barz_send(barz, text.as_ptr(), rgb.as_ptr(), width, height) });
    let answer: String = told.named("text")[before..]
        .iter()
        .map(|e| e["delta"].as_str().unwrap().to_string())
        .collect();
    let lower = answer.to_lowercase();
    assert!(lower.contains("cup") || lower.contains("coffee"), "{answer:?}");
    assert!(told.named("error").is_empty(), "{:?}", told.named("error"));
    let loaded_after: Vec<String> = told
        .named("loaded")
        .iter()
        .map(|e| e["model"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        loaded_after,
        ["decoder", "vision"],
        "text/photo session must not load optional audio encoder"
    );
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
    the_weather_and_a_photo(&config, "qwen4", "litert");
}

/// Another runtime: Gemma 4 on MLX, the model a folder.
#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
#[test]
fn a_tool_of_the_applications_on_mlx_on_the_gpu() {
    if absent("BARZ_GEMMA4_MLX_QAT") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    let config = json!({"model": barz_testing::data_path("BARZ_GEMMA4_MLX_QAT"), "max_positions": 2048});
    the_weather_and_a_photo(&config, "gemma4", "mlx");
}

/// Both at once: Qwen4 on MLX, from the weights as published, rounded to 8 bits as they load.
#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
#[test]
fn a_tool_of_the_applications_on_qwen4_on_mlx_on_the_gpu() {
    if absent("BARZ_QWEN4_HF") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    let config = json!({
        "model": barz_testing::data_path("BARZ_QWEN4_HF"), "bits": 8, "max_positions": 4096, "max_tokens": 300,
    });
    the_weather_and_a_photo(&config, "qwen4", "mlx");
}

/// Six frames of a red square crossing a white field (matching `qwen4_agent`'s video test),
/// laid out end to end as one contiguous RGB buffer.
fn crossing_rgb(leftward: bool) -> (usize, usize, usize, Vec<u8>) {
    const FRAMES: usize = 6;
    let (width, height, side) = (384, 256, 64);
    let mut rgb = Vec::with_capacity(FRAMES * width * height * 3);
    for i in 0..FRAMES {
        let step = if leftward { FRAMES - 1 - i } else { i };
        let left = step * (width - side) / (FRAMES - 1);
        let mut frame = vec![255u8; width * height * 3];
        for y in 96..96 + side {
            for x in left..left + side {
                frame[(y * width + x) * 3..][..3].copy_from_slice(&[220, 0, 0]);
            }
        }
        rgb.extend_from_slice(&frame);
    }
    (FRAMES, width, height, rgb)
}

/// Tool callback that checks what `barz_call_ask(with_image=true)` and `barz_call_detect`
/// see during a conversation with videos (and optionally an earlier photo).
extern "C" fn check_side_image(context: *mut c_void, call: *mut BarzCall, _arguments: *const c_char, _len: usize) {
    let told = unsafe { &mut *(context as *mut Told) };
    let mut len = 0;
    let question = CString::new("What is in this photo? One sentence.").unwrap();
    let answer = unsafe { barz_call_ask(call, question.as_ptr(), true, 32, &raw mut len) };
    let thing = CString::new("the cup").unwrap();
    let result = if answer.is_null() {
        let ask_err = last_error();
        assert!(unsafe { barz_call_detect(call, thing.as_ptr(), &raw mut len) }.is_null());
        let detect_err = last_error();
        told.colours.push(format!("none:{ask_err}|{detect_err}"));
        json!({"has_photo": false})
    } else {
        let answer = unsafe { lent(answer, len) };
        told.colours.push(answer.clone());
        let detection = unsafe { barz_call_detect(call, thing.as_ptr(), &raw mut len) };
        let detection: Value = serde_json::from_str(&unsafe { lent(detection, len) }).unwrap();
        let count = detection["boxes"].as_array().unwrap().len();
        told.detections.push(detection);
        json!({"has_photo": true, "count": count, "answer": answer.trim()})
    };
    let result = result.to_string();
    assert!(unsafe { barz_call_result(call, result.as_ptr().cast(), result.len()) });
}

/// Video through C on Qwen4 in one load: explicit times, bad times refused without poisoning
/// the conversation, default times (NULL), and `barz_call_ask`/`barz_call_detect` seeing no
/// image after video-only turns and seeing an older photo after a photo then a video.
#[test]
fn a_video_through_c_on_qwen4_on_the_gpu() {
    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") || !barz_testing::gpu_present() {
        return;
    }
    barz_testing::on_gpu_hardware(|| {
        let model = barz_testing::data_path("BARZ_QWEN4_BUNDLE").join("model.litertlm");
        let config = CString::new(
            json!({"model": model, "device": "gpu", "max_positions": 4096, "max_tokens": 128}).to_string(),
        )
        .unwrap();
        let mut told = Told::default();
        let context = (&raw mut told).cast::<c_void>();
        let barz = unsafe { barz_open(config.as_ptr(), Some(on_event), context) };
        assert!(!barz.is_null(), "{:?}", told.lines);

        let declaration = CString::new(
            json!({"type": "function", "function": {
                "name": "check_photo",
                "description": "Checks whether the conversation has a photo and reports its cup colour.",
                "parameters": {"type": "object", "properties": {}}
            }})
            .to_string(),
        )
        .unwrap();
        assert!(unsafe { barz_register_tool(barz, declaration.as_ptr(), Some(check_side_image), context) });

        let question = CString::new(
            "Which way does the red square move across the video: to the left or to the right? Answer with one word.",
        )
        .unwrap();

        // 1. Rightward clip with explicit timestamps.
        let (frames, width, height, right_rgb) = crossing_rgb(false);
        let times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
        let before = told.named("text").len();
        assert!(unsafe {
            barz_send_video(
                barz,
                question.as_ptr(),
                right_rgb.as_ptr(),
                frames,
                width,
                height,
                times.as_ptr(),
            )
        });
        let start = told.named("turn_start").pop().unwrap();
        assert!(start["photo"].is_null(), "{start}");
        assert_eq!(
            start["video"],
            json!({"frames": frames, "width": width, "height": height})
        );
        let answer: String = told.named("text")[before..]
            .iter()
            .map(|e| e["delta"].as_str().unwrap().to_string())
            .collect();
        let lower = answer.to_lowercase();
        assert!(lower.contains("right") && !lower.contains("left"), "{answer:?}");
        assert!(told.named("error").is_empty(), "{:?}", told.named("error"));

        // 2. Backwards timestamps are refused with an error event and do not poison the conversation.
        let bad_times = [0.0, 1.0, 0.5, 1.5, 2.0, 2.5];
        assert!(!unsafe {
            barz_send_video(
                barz,
                question.as_ptr(),
                right_rgb.as_ptr(),
                frames,
                width,
                height,
                bad_times.as_ptr(),
            )
        });
        assert_eq!(told.named("error").len(), 1, "{:?}", told.named("error"));

        // 3. Leftward clip with NULL timestamps (default 2 fps).
        let (frames, width, height, left_rgb) = crossing_rgb(true);
        let before = told.named("text").len();
        assert!(unsafe {
            barz_send_video(
                barz,
                question.as_ptr(),
                left_rgb.as_ptr(),
                frames,
                width,
                height,
                std::ptr::null(),
            )
        });
        let start = told.named("turn_start").pop().unwrap();
        assert!(start["photo"].is_null(), "{start}");
        assert_eq!(
            start["video"],
            json!({"frames": frames, "width": width, "height": height})
        );
        let answer: String = told.named("text")[before..]
            .iter()
            .map(|e| e["delta"].as_str().unwrap().to_string())
            .collect();
        let lower = answer.to_lowercase();
        assert!(lower.contains("left") && !lower.contains("right"), "{answer:?}");

        // 4. In a conversation with only videos, a tool sees no image.
        let call_tool = CString::new("Call check_photo now and report its result.").unwrap();
        assert!(unsafe { barz_send(barz, call_tool.as_ptr(), std::ptr::null(), 0, 0) });
        assert_eq!(told.colours.len(), 1, "{:?}", told.colours);
        assert!(
            told.colours[0].starts_with("none:") && told.colours[0].contains("no image"),
            "{:?}",
            told.colours
        );

        // 5. After a photo and then another video, the tool sees the older photo.
        let (pw, ph, photo_rgb) = coffee();
        let show_photo = CString::new("Look at this photo. Reply with one word.").unwrap();
        assert!(unsafe { barz_send(barz, show_photo.as_ptr(), photo_rgb.as_ptr(), pw, ph) });
        let two_frames = &right_rgb[..2 * width * height * 3];
        let video_and_tool = CString::new("Call check_photo now and report its result.").unwrap();
        assert!(unsafe {
            barz_send_video(
                barz,
                video_and_tool.as_ptr(),
                two_frames.as_ptr(),
                2,
                width,
                height,
                std::ptr::null(),
            )
        });
        assert_eq!(told.colours.len(), 2, "{:?}", told.colours);
        let side = told.colours[1].to_lowercase();
        assert!(
            (side.contains("cup") || side.contains("coffee")) && !side.contains("square"),
            "{:?}",
            told.colours
        );
        assert_eq!(told.detections.len(), 1, "{:?}", told.detections);
        assert!(
            !told.detections[0]["boxes"].as_array().unwrap().is_empty(),
            "{}",
            told.detections[0]
        );
        assert_eq!(told.named("error").len(), 1, "{:?}", told.named("error"));

        unsafe { barz_close(barz) };
    });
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

/// Over the C tracker boundary: local keypoint matches report `found && own`, a low-keypoint
/// box on a shifted same scene falls back to dense (`found && !own && agreed == 0`), and an
/// absent box (day-2 `box 2` in `BARZ_LIFTFEAT_TESTDATA`, or a blank frame) reports `!found`.
#[test]
fn a_tracker_reports_dense_and_absent_boxes_over_c() {
    if absent("BARZ_LIFTFEAT_TESTDATA") {
        return;
    }
    let dir = barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA");
    let model = CString::new(dir.join("liftfeat_480x640.tflite").to_str().unwrap()).unwrap();
    let tracker = unsafe { barz_tracker_open(model.as_ptr(), false) };
    assert!(!tracker.is_null(), "{}", last_error());

    let (w, h) = (640usize, 480usize);
    let load_rgb = |name: &str| -> Vec<u8> {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        let (words, rest) = bytes.as_chunks::<4>();
        assert!(rest.is_empty());
        let chw: Vec<f32> = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let plane = w * h;
        let mut rgb = vec![0u8; plane * 3];
        for i in 0..plane {
            rgb[i * 3] = (chw[i].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb[i * 3 + 1] = (chw[plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb[i * 3 + 2] = (chw[2 * plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        rgb
    };
    let ref_rgb = load_rgb("ref_input.f32");
    let live_rgb = load_rgb("live_input.f32");
    assert!(unsafe { barz_tracker_reference(tracker, ref_rgb.as_ptr(), w, h) });

    // Boxes 0, 1, 2 from boxes.txt (normalized to [0, 1]).
    let boxes = [
        100.0 / 639.0,
        100.0 / 479.0,
        300.0 / 639.0,
        300.0 / 479.0,
        350.0 / 639.0,
        150.0 / 479.0,
        560.0 / 639.0,
        400.0 / 479.0,
        0.0 / 639.0,
        400.0 / 479.0,
        60.0 / 639.0,
        470.0 / 479.0,
    ];
    let mut out = [BarzFollowed {
        found: false,
        own: false,
        agreed: 0,
        corners: [0.0; 8],
    }; 3];
    assert!(
        unsafe { barz_tracker_follow(tracker, live_rgb.as_ptr(), w, h, boxes.as_ptr(), 3, out.as_mut_ptr()) },
        "{}",
        last_error()
    );
    assert!(out[0].found && out[0].own && out[0].agreed >= 20, "{:?}", out[0]);
    assert!(out[1].found && out[1].own && out[1].agreed >= 20, "{:?}", out[1]);
    assert!(!out[2].found, "absent day-2 box 2 must not be found: {:?}", out[2]);

    // Shifted + softly defocused same scene (+24, +16): keypoint count inside small box 2 drops
    // below 6 so it matches via dense (`found && !own && agreed == 0`).
    let mut shifted_sharp = vec![0u8; ref_rgb.len()];
    for y in 0..h {
        let sy = y.saturating_sub(16);
        for x in 0..w {
            let sx = x.saturating_sub(24);
            shifted_sharp[(y * w + x) * 3..][..3].copy_from_slice(&ref_rgb[(sy * w + sx) * 3..][..3]);
        }
    }
    let mut shifted = vec![0u8; ref_rgb.len()];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0u32; 3];
            let mut cnt = 0u32;
            for dy in -3isize..=3 {
                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -3isize..=3 {
                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let off = (yy * w + xx) * 3;
                    for c in 0..3 {
                        acc[c] += shifted_sharp[off + c] as u32;
                    }
                    cnt += 1;
                }
            }
            let dst = (y * w + x) * 3;
            for c in 0..3 {
                shifted[dst + c] = (acc[c] / cnt) as u8;
            }
        }
    }
    assert!(
        unsafe { barz_tracker_follow(tracker, shifted.as_ptr(), w, h, boxes.as_ptr(), 3, out.as_mut_ptr()) },
        "{}",
        last_error()
    );
    assert!(
        out[2].found && !out[2].own && out[2].agreed == 0,
        "expected dense match on defocused shifted box 2: {:?}",
        out[2]
    );

    // Blank frame drops every box.
    let blank = vec![128u8; ref_rgb.len()];
    assert!(
        unsafe { barz_tracker_follow(tracker, blank.as_ptr(), w, h, boxes.as_ptr(), 3, out.as_mut_ptr()) },
        "{}",
        last_error()
    );
    assert!(out.iter().all(|b| !b.found), "blank frame must find nothing: {out:?}");

    unsafe { barz_tracker_close(tracker) };
}

/// Shared Gemma 4 C audio check (MLX and LiteRT): only decoder and vision load at `barz_open`;
/// malformed or too-short clips before the first valid clip do not trigger an audio load;
/// turn 1 emits `loading` and `loaded` for `"audio"` once between `turn_start` and `prompt`;
/// a text follow-up reuses the cached audio prefix; and a second audio clip emits no further
/// audio load events.
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(target_os = "linux", target_arch = "x86_64")
))]
fn an_audio_clip_on_gemma4(
    config_json: Value,
    audio_dir_var: &str,
    expected_audio_device: &str,
    reject_160_samples: bool,
) {
    let audio_dir = barz_testing::data_path(audio_dir_var);
    let clip1 = barz_agent::Audio::from_wav_file(&audio_dir.join("clips/andrew_keen.wav")).unwrap();
    let clip2 = barz_agent::Audio::from_wav_file(&audio_dir.join("clips/jim_stolze.wav")).unwrap();

    let config = CString::new(config_json.to_string()).unwrap();
    let mut told = Told::default();
    let context = (&raw mut told).cast::<c_void>();
    let barz = unsafe { barz_open(config.as_ptr(), Some(on_event), context) };
    assert!(!barz.is_null(), "{:?}", told.lines);

    // At open: only decoder and vision load; audio stays lazy.
    let loaded: Vec<String> = told
        .named("loaded")
        .iter()
        .map(|e| e["model"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(loaded, ["decoder", "vision"]);

    // Invalid (and for E2B, 1..=160-sample) audio calls before the first valid clip fail with
    // error events, do not load the audio encoder, and do not poison the conversation.
    let bad_q = CString::new("ignored").unwrap();
    let nan_buf = [0.0f32, f32::NAN];
    let too_long = vec![0.0f32; 480_001];
    assert!(!unsafe { barz_send_audio(barz, bad_q.as_ptr(), clip1.samples.as_ptr(), 640, 44_100) });
    assert!(!unsafe { barz_send_audio(barz, bad_q.as_ptr(), nan_buf.as_ptr(), nan_buf.len(), 16_000) });
    assert!(!unsafe { barz_send_audio(barz, bad_q.as_ptr(), too_long.as_ptr(), too_long.len(), 16_000) });
    let mut expected_errors = 3usize;
    if reject_160_samples {
        let short_160 = [0.0f32; 160];
        assert!(!unsafe { barz_send_audio(barz, bad_q.as_ptr(), short_160.as_ptr(), short_160.len(), 16_000) });
        expected_errors += 1;
    }
    assert_eq!(told.named("error").len(), expected_errors, "{:?}", told.named("error"));
    let audio_events = |told: &Told, event: &str| -> Vec<Value> {
        told.named(event)
            .into_iter()
            .filter(|e| e["model"] == "audio")
            .collect()
    };
    assert!(audio_events(&told, "loading").is_empty());
    assert!(audio_events(&told, "loaded").is_empty());

    // Turn 1: first valid audio clip triggers lazy load once between `turn_start` and `prompt`.
    let before_turn1 = told.lines.len();
    let q1 = CString::new("Who is speaking in this audio clip? Reply with their full name.").unwrap();
    assert!(unsafe { barz_send_audio(barz, q1.as_ptr(), clip1.samples.as_ptr(), clip1.samples.len(), 16_000) });
    let turn1_events: Vec<Value> = told.lines[before_turn1..]
        .iter()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();
    let pos = |name: &str| {
        turn1_events
            .iter()
            .position(|e| e["event"] == name)
            .unwrap_or_else(|| panic!("missing {name} in turn 1 events"))
    };
    assert!(pos("turn_start") < pos("loading"));
    assert!(pos("loading") < pos("loaded"));
    assert!(pos("loaded") < pos("prompt"));
    let audio_loading = audio_events(&told, "loading");
    let audio_loaded = audio_events(&told, "loaded");
    assert_eq!(audio_loading.len(), 1, "{audio_loading:?}");
    assert_eq!(audio_loaded.len(), 1, "{audio_loaded:?}");
    assert_eq!(audio_loading[0]["device"], expected_audio_device);
    assert_eq!(audio_loaded[0]["device"], expected_audio_device);

    let start = told.named("turn_start").pop().unwrap();
    assert!(start["photo"].is_null(), "{start}");
    assert_eq!(
        start["audio"],
        json!({"samples": clip1.samples.len(), "sample_rate": 16_000})
    );
    let answer1: String = told
        .named("text")
        .iter()
        .map(|e| e["delta"].as_str().unwrap().to_string())
        .collect();
    assert!(
        answer1.to_lowercase().contains("andrew"),
        "expected speaker name Andrew, got {answer1:?}"
    );
    assert_eq!(told.named("error").len(), expected_errors, "{:?}", told.named("error"));

    // Turn 2: follow-up text turn reuses the cached audio prefix (`kept > 152`).
    let before = told.named("text").len();
    let q2 = CString::new("Which U.S. state did the speaker mention? Answer in one word.").unwrap();
    assert!(unsafe { barz_send(barz, q2.as_ptr(), std::ptr::null(), 0, 0) });
    let rounds = told.named("round");
    let last_round = rounds.last().unwrap();
    assert!(
        last_round["kept"].as_u64().unwrap() > 152,
        "follow-up must reuse cached audio prefix: {last_round}"
    );
    let answer2: String = told.named("text")[before..]
        .iter()
        .map(|e| e["delta"].as_str().unwrap().to_string())
        .collect();
    assert!(
        answer2.to_lowercase().contains("california"),
        "expected California, got {answer2:?}"
    );
    assert_eq!(audio_events(&told, "loading").len(), 1);
    assert_eq!(audio_events(&told, "loaded").len(), 1);

    // Turn 3: second audio clip emits no additional audio `loading`/`loaded` events.
    let before3 = told.named("text").len();
    let q3 = CString::new("What city is the TEDx event in this new audio clip in? Answer in one word.").unwrap();
    assert!(unsafe { barz_send_audio(barz, q3.as_ptr(), clip2.samples.as_ptr(), clip2.samples.len(), 16_000) });
    let answer3: String = told.named("text")[before3..]
        .iter()
        .map(|e| e["delta"].as_str().unwrap().to_string())
        .collect();
    assert!(
        answer3.to_lowercase().contains("amsterdam"),
        "expected city Amsterdam, got {answer3:?}"
    );
    assert_eq!(audio_events(&told, "loading").len(), 1);
    assert_eq!(audio_events(&told, "loaded").len(), 1);
    assert_eq!(told.named("error").len(), expected_errors, "{:?}", told.named("error"));

    unsafe { barz_close(barz) };
}

#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
fn an_audio_clip_on_gemma4_mlx(model_var: &str, expected_audio_device: &str, reject_160_samples: bool) {
    if absent(model_var) || absent("BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA") || !barz_testing::gpu_present() {
        return;
    }
    let model = barz_testing::data_path(model_var);
    an_audio_clip_on_gemma4(
        json!({
            "model": model.to_str().unwrap(),
            "max_positions": 2048,
            "max_tokens": 96,
        }),
        "BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA",
        expected_audio_device,
        reject_160_samples,
    );
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(target_os = "linux", target_arch = "x86_64")
))]
fn an_audio_clip_on_gemma4_litert(on_gpu: bool) {
    if absent("BARZ_GEMMA4_BUNDLE")
        || absent("BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA")
        || (on_gpu && !barz_testing::gpu_present())
    {
        return;
    }
    let bundle = barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm");
    let dev = if on_gpu { "gpu" } else { "cpu" };
    let run = || {
        an_audio_clip_on_gemma4(
            json!({
                "model": bundle.to_str().unwrap(),
                "device": dev,
                "max_positions": 2048,
                "max_tokens": 96,
            }),
            "BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA",
            dev,
            true,
        );
    };
    if on_gpu {
        barz_testing::on_gpu_hardware(run);
    } else {
        run();
    }
}

/// Gemma 4 12B on MLX through the C interface (`barz_send_audio`): lazy CPU audio load.
#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
#[test]
fn an_audio_clip_on_gemma4_12b_mlx_on_the_gpu() {
    an_audio_clip_on_gemma4_mlx("BARZ_GEMMA4_12B_MLX_8BIT", "cpu", false);
}

/// Gemma 4 E2B QAT on MLX through the C interface (`barz_send_audio`): lazy GPU Conformer load.
#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
#[test]
fn an_audio_clip_on_gemma4_e2b_mlx_on_the_gpu() {
    an_audio_clip_on_gemma4_mlx("BARZ_GEMMA4_MLX_QAT", "gpu", true);
}

/// Gemma 4 E2B on LiteRT CPU through the C interface (`barz_send_audio`): lazy CPU audio load.
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(target_os = "linux", target_arch = "x86_64")
))]
#[test]
fn an_audio_clip_on_gemma4_litert_on_the_cpu() {
    an_audio_clip_on_gemma4_litert(false);
}

/// Gemma 4 E2B on LiteRT GPU through the C interface (`barz_send_audio`): lazy GPU audio load.
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(target_os = "linux", target_arch = "x86_64")
))]
#[test]
fn an_audio_clip_on_gemma4_litert_on_the_gpu() {
    an_audio_clip_on_gemma4_litert(true);
}

/// Phone headroom and short -> long -> short latency check: keeps decoder, vision, and
/// LiftFeat tracking loaded simultaneously while running a 3 s clip (cold lazy load), a 30 s
/// clip, and a 3 s clip (warm), reporting memory footprint and `os_proc_available_memory`
/// (asserting >= 1.5 GiB available on iOS).
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(target_os = "linux", target_arch = "x86_64")
))]
#[test]
fn an_audio_clip_with_tracker_headroom_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE")
        || absent("BARZ_LIFTFEAT_TESTDATA")
        || absent("BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA")
        || !barz_testing::gpu_present()
    {
        return;
    }
    let bundle = barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm");
    let liftfeat = barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA").join("liftfeat_480x640.tflite");
    let audio_dir = barz_testing::data_path("BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA");
    let andrew = barz_agent::Audio::from_wav_file(&audio_dir.join("clips/andrew_keen.wav")).unwrap();
    let short_3s = &andrew.samples[..48_000];
    let long_30s = barz_agent::Audio::from_wav_file(&audio_dir.join("clips/max_480000.wav")).unwrap();

    let report = |stage: &str| {
        let m = barz_testing::memory();
        let avail = barz_testing::available_memory();
        let avail_str = avail
            .map(|b| format!("{:.1} MiB", b as f64 / 1_048_576.0))
            .unwrap_or_else(|| "n/a".into());
        eprintln!(
            "  headroom[{stage}]: footprint={:.1} MiB peak={:.1} MiB available={avail_str}",
            m.now as f64 / 1_048_576.0,
            m.peak as f64 / 1_048_576.0,
        );
        if cfg!(target_os = "ios") {
            let avail_bytes = avail.expect("iOS os_proc_available_memory");
            const MIN_HEADROOM: u64 = 1_536 * 1024 * 1024;
            assert!(
                avail_bytes >= MIN_HEADROOM,
                "iOS headroom at {stage} dropped to {:.1} MiB (< 1536.0 MiB)",
                avail_bytes as f64 / 1_048_576.0
            );
        }
    };

    barz_testing::on_gpu_hardware(|| {
        let model_c = CString::new(liftfeat.to_str().unwrap()).unwrap();
        let tracker = unsafe { barz_tracker_open(model_c.as_ptr(), true) };
        assert!(!tracker.is_null(), "{}", last_error());

        let config = CString::new(
            json!({
                "model": bundle.to_str().unwrap(),
                "device": "gpu",
                "max_positions": 2048,
                "max_tokens": 32,
            })
            .to_string(),
        )
        .unwrap();
        let mut told = Told::default();
        let context = (&raw mut told).cast::<c_void>();
        let barz = unsafe { barz_open(config.as_ptr(), Some(on_event), context) };
        assert!(!barz.is_null(), "{:?}", told.lines);
        report("after_open_decoder_vision_tracker");

        let q_short = CString::new("Who is speaking? Reply in two words.").unwrap();
        let t0 = std::time::Instant::now();
        assert!(unsafe { barz_send_audio(barz, q_short.as_ptr(), short_3s.as_ptr(), short_3s.len(), 16_000) });
        let cold_3s_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!("  headroom: 3s_cold_turn={cold_3s_ms:.1}ms");
        report("after_3s_cold");

        let q_long = CString::new("Is anyone speaking? Answer yes or no.").unwrap();
        let t1 = std::time::Instant::now();
        assert!(unsafe {
            barz_send_audio(
                barz,
                q_long.as_ptr(),
                long_30s.samples.as_ptr(),
                long_30s.samples.len(),
                16_000,
            )
        });
        let long_30s_ms = t1.elapsed().as_secs_f64() * 1e3;
        eprintln!("  headroom: 30s_turn={long_30s_ms:.1}ms");
        report("after_30s_long");

        let t2 = std::time::Instant::now();
        assert!(unsafe { barz_send_audio(barz, q_short.as_ptr(), short_3s.as_ptr(), short_3s.len(), 16_000) });
        let warm_3s_ms = t2.elapsed().as_secs_f64() * 1e3;
        eprintln!("  headroom: 3s_warm_turn={warm_3s_ms:.1}ms");
        report("after_3s_warm");

        assert!(told.named("error").is_empty(), "{:?}", told.named("error"));
        unsafe {
            barz_close(barz);
            barz_tracker_close(tracker);
        }
    });
}
