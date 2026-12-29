//! The camera's assistant through its C interface, as an application drives it: a photo and a
//! question, a request to find something, a request to follow it, and frames to follow it
//! in. Checked on what the callback was told, which is all an application sees.
//!
//! The bundle and the images are test data of the checks only (flake.nix, `testEnv`);
//! a plain `cargo test` skips these. Not on aarch64-linux, which has no converter.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_camera::ffi::{
    barz_camera_close as barz_close, barz_camera_open as barz_open, barz_camera_send as barz_send,
    barz_camera_stop_tracking as barz_stop_tracking, barz_camera_track_frame as barz_track_frame,
};
use barz_testing::absent;
use serde_json::{Value, json};
use std::ffi::{CString, c_char, c_void};
use std::path::Path;

/// What the callback was told.
#[derive(Default)]
struct Told {
    lines: Vec<String>,
}

extern "C" fn on_event(context: *mut c_void, json: *const c_char, len: usize) {
    let told = unsafe { &mut *(context as *mut Told) };
    let bytes = unsafe { std::slice::from_raw_parts(json.cast::<u8>(), len) };
    let line = std::str::from_utf8(bytes).unwrap().to_string();
    eprintln!("{line}");
    told.lines.push(line);
}

impl Told {
    fn events(&self) -> Vec<Value> {
        self.lines.iter().map(|l| serde_json::from_str(l).unwrap()).collect()
    }

    /// The events named `name` told since event `from`.
    fn named(&self, name: &str, from: usize) -> Vec<Value> {
        self.events()
            .into_iter()
            .skip(from)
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

fn assert_memory(event: &Value, at: &str) {
    assert_eq!(event["at"], at, "{event}");
    let now = event["now_bytes"].as_u64().unwrap();
    let peak = event["peak_bytes"].as_u64().unwrap();
    assert!(now > 0, "now_bytes > 0: {event}");
    assert!(peak >= now, "peak_bytes >= now_bytes: {event}");
    #[cfg(target_os = "ios")]
    assert!(event["available_bytes"].as_u64().is_some(), "{event}");
    #[cfg(not(target_os = "ios"))]
    assert!(event.get("available_bytes").is_none(), "{event}");
}

fn session(device: &str) {
    let bundle = barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm");
    let tracker = barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA").join("liftfeat_480x640.tflite");
    let images = barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA").join("images");
    let record = std::env::temp_dir().join(format!("barz-camera-{device}-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&record);
    let config = CString::new(
        json!({
            "model": bundle,
            "tracker": tracker,
            "device": device,
            "events": record,
        })
        .to_string(),
    )
    .unwrap();
    let mut told = Told::default();
    let context = (&raw mut told).cast::<c_void>();
    let barz = unsafe { barz_open(config.as_ptr(), Some(on_event), context) };
    assert!(!barz.is_null(), "{:?}", told.lines);
    assert_eq!(told.events()[0]["event"], "session");
    assert_eq!(told.events()[0]["schema"], 2);
    let loaded: Vec<String> = told
        .named("loaded", 0)
        .iter()
        .map(|e| format!("{} on {}", e["model"].as_str().unwrap(), e["device"].as_str().unwrap()))
        .collect();
    assert_eq!(
        loaded,
        [
            format!("decoder on {device}"),
            format!("vision on {device}"),
            format!("tracker on {device}")
        ]
    );
    let mem_loaded = told.named("memory", 0);
    assert_eq!(mem_loaded.len(), 1, "{mem_loaded:?}");
    assert_memory(&mem_loaded[0], "loaded");

    let send = |text: &str, photo: Option<&(usize, usize, Vec<u8>)>| {
        let text = CString::new(text).unwrap();
        let (rgb, width, height) = match photo {
            Some((width, height, rgb)) => (rgb.as_ptr(), *width, *height),
            None => (std::ptr::null(), 0, 0),
        };
        assert!(unsafe { barz_send(barz, text.as_ptr(), rgb, width, height) });
    };

    // A frame before anything is followed is refused, and said.
    let coffee = decode_rgb(&images.join("coffee.png"));
    assert!(!unsafe { barz_track_frame(barz, coffee.2.as_ptr(), coffee.0, coffee.1) });
    assert!(told.lines.last().unwrap().contains("nothing is being followed"));

    // The photo and a question: the answer streams as text.
    let from = told.lines.len();
    send("What is in this photo? One sentence.", Some(&coffee));
    let start = &told.named("turn_start", from)[0];
    assert_eq!(start["photo"], json!({"width": 600, "height": 400}));
    let answer: String = told
        .named("text", from)
        .iter()
        .map(|e| e["delta"].as_str().unwrap().to_string())
        .collect();
    assert!(told.named("text", from).len() > 3, "streamed in pieces: {answer:?}");
    assert!(answer.to_lowercase().contains("cup"), "{answer:?}");
    // The turn's steps, in order: the prompt made (the photo in it, 280 inputs and more),
    // the first token, then the model's thinking if it thinks, then its answer.
    let order: Vec<String> = told
        .events()
        .iter()
        .skip(from)
        .map(|e| e["event"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(order[..3], ["turn_start", "prompt", "first_token"], "{order:?}");
    assert!(order[3] == "thinking" || order[3] == "text", "{order:?}");
    let (thought, said) = (
        order.iter().rposition(|e| e == "thinking"),
        order.iter().position(|e| e == "text"),
    );
    assert!(
        thought.is_none_or(|t| Some(t) < said),
        "thinking comes before the answer: {order:?}"
    );
    let prompt = &told.named("prompt", from)[0];
    assert!(
        prompt["inputs"].as_u64().unwrap() > 280 && prompt["round"] == 0,
        "{prompt}"
    );
    let first = &told.named("first_token", from)[0];
    assert!(first["since_turn_ms"].as_f64().unwrap() >= prompt["since_turn_ms"].as_f64().unwrap());
    let end = &told.named("turn_end", from)[0];
    assert!(end["generated"].as_u64().unwrap() > 3 && end["turn_ms"].as_f64().unwrap() > 0.0);
    assert!(told.named("boxes", from).is_empty(), "nothing was drawn");
    let mem_photo = told.named("memory", from);
    assert_eq!(mem_photo.len(), 1, "{mem_photo:?}");
    assert_memory(&mem_photo[0], "turn");
    assert_eq!(mem_photo[0]["photo"], true, "{}", mem_photo[0]);
    let turn_peak = mem_photo[0]["turn_peak_bytes"].as_u64().unwrap();
    assert!(
        turn_peak >= mem_photo[0]["now_bytes"].as_u64().unwrap(),
        "{}",
        mem_photo[0]
    );
    assert!(
        mem_photo[0]["peak_bytes"].as_u64().unwrap() >= turn_peak,
        "{}",
        mem_photo[0]
    );

    // Find the cup: a tool call, and the boxes after it. The cup is the photo's middle.
    let from = told.lines.len();
    send("Find the cup.", None);
    let calls = told.named("tool_call", from);
    assert!(
        !calls.is_empty() && calls.iter().all(|c| c["name"] == "detect_objects"),
        "{calls:?}"
    );
    // The tool asked the model on the side, in the model's own terms, and says what it
    // asked and was answered.
    let asked = &told.named("detect", from)[0];
    assert!(asked["question"].as_str().unwrap().starts_with("Detect "), "{asked}");
    assert!(asked["answer"].as_str().unwrap().contains("box_2d"), "{asked}");
    let boxes = told.named("boxes", from);
    assert_eq!(boxes.len(), 1, "told once, after the turn");
    let drawn = boxes[0]["boxes"].as_array().unwrap();
    assert!(!drawn.is_empty());
    let edge = |b: &Value, key: &str| b[key].as_f64().unwrap();
    let cup = &drawn[0];
    // The cup itself spans about x 0.28 to 0.68 and y 0.05 to 0.72 (by eye). Asked in its
    // own terms the model boxes it closely: on the M5's GPU 0.283 to 0.713 by 0.043 to 0.713,
    // an overlap of 0.90 of their union. (Written as a tool's four arguments the same model's
    // box overlapped 0.72 at best, and 0.39 after one tool's description changed.)
    let (x0, y0, x1, y1) = (edge(cup, "x0"), edge(cup, "y0"), edge(cup, "x1"), edge(cup, "y1"));
    let shared = (x1.min(0.68) - x0.max(0.28)).max(0.0) * (y1.min(0.72) - y0.max(0.05)).max(0.0);
    let overlap = shared / ((x1 - x0) * (y1 - y0) + 0.40 * 0.67 - shared);
    eprintln!("the cup's box overlaps the cup by {overlap:.2} of their union");
    assert!(
        overlap > 0.75,
        "the box is the cup's: {cup}, an overlap of {overlap:.2}"
    );
    // The second turn reused the photo from the cache.
    let end = &told.named("turn_end", from)[0];
    assert!(end["kept"].as_u64().unwrap() > 280, "{end}");

    // Follow it: the tool, then following begun from the photo.
    let from = told.lines.len();
    send("Now track it.", None);
    let calls = told.named("tool_call", from);
    assert!(calls.iter().any(|c| c["name"] == "track_objects"), "{calls:?}");
    let tracking = told.named("tracking", from);
    assert_eq!(tracking.len(), 1);
    assert_eq!(tracking[0]["on"], true);
    assert!(tracking[0]["keypoints"].as_u64().unwrap() > 100, "{}", tracking[0]);
    // The box followed is the newest drawn: the cup's, unless this turn drew it again.
    let again = told.named("boxes", from);
    let cup = again.last().map_or(cup, |event| &event["boxes"][0]);

    // The photo itself as a later frame: the box is where it was drawn.
    let from = told.lines.len();
    assert!(unsafe { barz_track_frame(barz, coffee.2.as_ptr(), coffee.0, coffee.1) });
    let mem_follow = told.named("memory", from);
    assert_eq!(mem_follow.len(), 1, "{mem_follow:?}");
    assert_memory(&mem_follow[0], "following");
    assert_eq!(mem_follow[0]["frame"], 1, "{}", mem_follow[0]);
    let frame = &told.named("track_frame", from)[0];
    let found = &frame["boxes"][0];
    assert_eq!(found["found"], true, "{frame}");
    let corners: Vec<(f64, f64)> = found["corners"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c[0].as_f64().unwrap(), c[1].as_f64().unwrap()))
        .collect();
    let expected = [
        (edge(cup, "x0"), edge(cup, "y0")),
        (edge(cup, "x1"), edge(cup, "y0")),
        (edge(cup, "x1"), edge(cup, "y1")),
        (edge(cup, "x0"), edge(cup, "y1")),
    ];
    for (got, want) in corners.iter().zip(expected) {
        assert!(
            (got.0 - want.0).abs() < 0.01 && (got.1 - want.1).abs() < 0.01,
            "a corner at {got:?}, drawn at {want:?}"
        );
    }

    // The same scene moved: the photo shifted 30 pixels right and 20 down, its edge
    // repeated. The box moves with it.
    let (width, height, rgb) = &coffee;
    let mut moved = vec![0u8; rgb.len()];
    for y in 0..*height {
        for x in 0..*width {
            let (sx, sy) = (x.saturating_sub(30), y.saturating_sub(20));
            moved[(y * width + x) * 3..][..3].copy_from_slice(&rgb[(sy * width + sx) * 3..][..3]);
        }
    }
    let from = told.lines.len();
    assert!(unsafe { barz_track_frame(barz, moved.as_ptr(), *width, *height) });
    let found = &told.named("track_frame", from)[0]["boxes"][0];
    assert_eq!(found["found"], true, "{found}");
    assert_eq!(found["by"], "own", "{found}");
    let corner = (
        found["corners"][0][0].as_f64().unwrap(),
        found["corners"][0][1].as_f64().unwrap(),
    );
    let (dx, dy) = (30.0 / *width as f64, 20.0 / *height as f64);
    assert!(
        (corner.0 - expected[0].0 - dx).abs() < 0.01 && (corner.1 - expected[0].1 - dy).abs() < 0.01,
        "the top left corner at {corner:?}, drawn at {:?} and moved by ({dx:.3}, {dy:.3})",
        expected[0]
    );

    // An unrelated blank frame drops the box rather than projecting a scene-only box.
    let blank = vec![128u8; rgb.len()];
    let from = told.lines.len();
    assert!(unsafe { barz_track_frame(barz, blank.as_ptr(), *width, *height) });
    let absent_box = &told.named("track_frame", from)[0]["boxes"][0];
    assert_eq!(absent_box["found"], false, "{absent_box}");

    // Stopped, a frame is refused again.
    let from = told.lines.len();
    unsafe { barz_stop_tracking(barz) };
    assert_eq!(told.named("tracking", from).last().unwrap()["on"], false);
    let mem_stopped = told.named("memory", from);
    assert_eq!(mem_stopped.len(), 1, "{mem_stopped:?}");
    assert_memory(&mem_stopped[0], "stopped");
    assert_eq!(mem_stopped[0]["frames"], 3, "{}", mem_stopped[0]);
    assert!(!unsafe { barz_track_frame(barz, coffee.2.as_ptr(), coffee.0, coffee.1) });

    // A new photo, and asked at once to track a thing nobody has found yet: the model
    // calls track_objects for the spoon, which has it detected (the same question to the
    // model as detect_objects asks, into the same state) and follows it. Nothing in barz
    // reads the user's words: the model named the thing.
    let from = told.lines.len();
    send("Track the spoon.", Some(&coffee));
    let calls = told.named("tool_call", from);
    let track = calls
        .iter()
        .rfind(|c| c["name"] == "track_objects")
        .unwrap_or_else(|| panic!("{calls:?}"));
    assert!(
        track["arguments"]["what"].as_str().unwrap().contains("spoon"),
        "{track}"
    );
    let asked = &told.named("detect", from)[0];
    assert!(asked["question"].as_str().unwrap().contains("spoon"), "{asked}");
    assert!(
        told.named("thinking", from).is_empty(),
        "thinking is off unless asked for"
    );
    let tracking = told.named("tracking", from);
    assert_eq!(tracking.last().unwrap()["on"], true, "{tracking:?}");
    // The spoon lies from its handle at the top right of the cup to its bowl on the saucer:
    // about x 0.53 to 0.69, y 0.16 to 0.81.
    let shown = told.named("boxes", from);
    let spoon = &shown.last().unwrap()["boxes"][0];
    let (x, y) = (
        (edge(spoon, "x0") + edge(spoon, "x1")) / 2.0,
        (edge(spoon, "y0") + edge(spoon, "y1")) / 2.0,
    );
    eprintln!("the spoon's box: {spoon}");
    assert!(
        (0.5..0.75).contains(&x) && (0.3..0.7).contains(&y),
        "the spoon at ({x:.2}, {y:.2})"
    );
    unsafe { barz_stop_tracking(barz) };

    unsafe { barz_close(barz) };

    // The record holds exactly what the callback was told, in order.
    let written = std::fs::read_to_string(&record).unwrap();
    std::fs::remove_file(&record).unwrap();
    assert_eq!(
        written.lines().collect::<Vec<_>>(),
        told.lines.iter().map(String::as_str).collect::<Vec<_>>()
    );
    for (i, event) in told.events().iter().enumerate() {
        assert_eq!(event["seq"], i as u64, "{event}");
    }
}

#[test]
fn a_bad_configuration_opens_nothing_and_says_why() {
    let mut told = Told::default();
    let context = (&raw mut told).cast::<c_void>();
    for (config, why) in [
        (r#"{"model": "/nowhere/model.litertlm"}"#, "/nowhere/model.litertlm"),
        (r#"{"bundel": "x"}"#, "no setting"),
        ("not json", "the configuration"),
    ] {
        told.lines.clear();
        let config = CString::new(config).unwrap();
        let barz = unsafe { barz_open(config.as_ptr(), Some(on_event), context) };
        assert!(barz.is_null());
        let last = told.events().pop().unwrap();
        assert_eq!(last["event"], "error");
        assert!(last["message"].as_str().unwrap().contains(why), "{last}");
    }
}

#[test]
fn a_session_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE")
        || absent("BARZ_LIFTFEAT_TESTDATA")
        || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA")
    {
        return;
    }
    session("cpu");
}

#[test]
fn a_session_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE")
        || absent("BARZ_LIFTFEAT_TESTDATA")
        || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA")
        || !barz_testing::gpu_present()
    {
        return;
    }
    barz_testing::on_gpu_hardware(|| session("gpu"));
}

/// The same camera on another family: Qwen4, from its published bundle, with nothing of the
/// camera's changed. It finds the cup in a photo, boxing it in its own form for boxes, and
/// follows it when asked to; a thing that is not there it does not follow.
#[test]
fn a_session_on_qwen4_on_the_gpu() {
    if absent("BARZ_QWEN4_BUNDLE")
        || absent("BARZ_LIFTFEAT_TESTDATA")
        || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA")
        || !barz_testing::gpu_present()
    {
        return;
    }
    let config = barz_camera::Config::from_json(
        &json!({
            "model": barz_testing::data_path("BARZ_QWEN4_BUNDLE").join("model.litertlm"),
            "tracker": barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA").join("liftfeat_480x640.tflite"),
            "device": "gpu",
            "max_positions": 2048,
        })
        .to_string(),
    )
    .unwrap();
    let told: std::rc::Rc<std::cell::RefCell<Vec<Value>>> = Default::default();
    let sink = told.clone();
    let mut camera = barz_testing::on_gpu_hardware(|| {
        barz_camera::Camera::open(&config, move |line| {
            sink.borrow_mut().push(serde_json::from_str(line).unwrap());
        })
        .unwrap()
    });
    assert_eq!(told.borrow()[0]["family"], "qwen4");
    let images = barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA").join("images");
    let (width, height, rgb) = decode_rgb(&images.join("coffee.png"));
    let photo = || barz_agent::Image::from_rgb(&rgb, width, height).unwrap();
    let calls = |told: &[Value], from: usize| -> Vec<String> {
        told[from..]
            .iter()
            .filter(|e| e["event"] == "tool_call")
            .map(|e| e["name"].as_str().unwrap().to_string())
            .collect()
    };

    let from = told.borrow().len();
    camera.send("Find the cup.", Some(photo())).unwrap();
    assert_eq!(
        calls(&told.borrow(), from),
        ["detect_objects"],
        "{:?}",
        &told.borrow()[from..]
    );
    let boxes = camera.boxes();
    assert_eq!(boxes.len(), 1, "{boxes:?}");
    let across = (boxes[0].x0 + boxes[0].x1) / 2.0;
    assert!((0.3..0.7).contains(&across), "the cup is the photo's middle: {boxes:?}");
    assert!(!camera.following());

    let from = told.borrow().len();
    camera.send("Now track it.", None).unwrap();
    assert_eq!(
        calls(&told.borrow(), from),
        ["track_objects"],
        "{:?}",
        &told.borrow()[from..]
    );
    assert!(camera.following());

    camera.stop_following();
    camera.send("track the bicycle", Some(photo())).unwrap();
    assert!(!camera.following(), "there is no bicycle");
    let errors: Vec<Value> = told
        .borrow()
        .iter()
        .filter(|e| e["event"] == "error")
        .cloned()
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
}
