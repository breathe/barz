//! The assistant through its C interface, as an application drives it: a photo and a
//! question, a request to find something, a request to follow it, and frames to follow it
//! in. Checked on what the callback was told, which is all an application sees.
//!
//! The bundle and the images are test data of the checks' shell only (flake.nix, `testEnv`);
//! a plain `cargo test` skips these. Not on aarch64-linux, which has no converter.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_ffi::{barz_close, barz_open, barz_send, barz_stop_tracking, barz_track_frame};
use serde_json::{Value, json};
use std::ffi::{CString, c_char, c_void};
use std::path::Path;

fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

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

fn session(device: &str) {
    let bundle = barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm");
    let tracker = barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA").join("liftfeat_480x640.tflite");
    let images = barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA").join("images");
    let record = std::env::temp_dir().join(format!("barz-ffi-{device}-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&record);
    let config = CString::new(
        json!({
            "bundle": bundle,
            "tracker": tracker,
            "device": device,
            "max_positions": 2048,
            "events": record,
        })
        .to_string(),
    )
    .unwrap();
    let mut told = Told::default();
    let context = (&raw mut told).cast::<c_void>();
    let barz = unsafe { barz_open(config.as_ptr(), on_event, context) };
    assert!(!barz.is_null(), "{:?}", told.lines);
    assert_eq!(told.events()[0]["event"], "session");
    assert_eq!(told.events()[0]["schema"], 1);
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
    let end = &told.named("turn_end", from)[0];
    assert!(end["generated"].as_u64().unwrap() > 3 && end["turn_ms"].as_f64().unwrap() > 0.0);
    assert!(told.named("boxes", from).is_empty(), "nothing was drawn");

    // Find the cup: a tool call, and the boxes after it. The cup is the photo's middle.
    let from = told.lines.len();
    send("Find the cup.", None);
    let calls = told.named("tool_call", from);
    assert!(
        !calls.is_empty() && calls.iter().all(|c| c["name"] == "draw_box"),
        "{calls:?}"
    );
    let boxes = told.named("boxes", from);
    assert_eq!(boxes.len(), 1, "told once, after the turn");
    let drawn = boxes[0]["boxes"].as_array().unwrap();
    assert_eq!(drawn.len(), calls.len());
    let edge = |b: &Value, key: &str| b[key].as_f64().unwrap();
    let cup = &drawn[0];
    assert!(
        edge(cup, "x0") < 0.5 && edge(cup, "x1") > 0.5 && edge(cup, "y0") < 0.4 && edge(cup, "y1") > 0.4,
        "the box holds the cup's middle: {cup}"
    );
    assert!(
        edge(cup, "x1") - edge(cup, "x0") > 0.15 && edge(cup, "y1") - edge(cup, "y0") > 0.15,
        "{cup}"
    );
    // The second turn reused the photo from the cache.
    let end = &told.named("turn_end", from)[0];
    assert!(end["kept"].as_u64().unwrap() > 280, "{end}");

    // Follow it: the tool, then following begun from the photo.
    let from = told.lines.len();
    send("Now track it.", None);
    let calls = told.named("tool_call", from);
    assert!(calls.iter().any(|c| c["name"] == "track"), "{calls:?}");
    let tracking = told.named("tracking", from);
    assert_eq!(tracking.len(), 1);
    assert_eq!(tracking[0]["on"], true);
    assert!(tracking[0]["keypoints"].as_u64().unwrap() > 100, "{}", tracking[0]);

    // The photo itself as a later frame: the box is where it was drawn.
    let from = told.lines.len();
    assert!(unsafe { barz_track_frame(barz, coffee.2.as_ptr(), coffee.0, coffee.1) });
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

    // Stopped, a frame is refused again.
    unsafe { barz_stop_tracking(barz) };
    assert_eq!(told.named("tracking", from).last().unwrap()["on"], false);
    assert!(!unsafe { barz_track_frame(barz, coffee.2.as_ptr(), coffee.0, coffee.1) });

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
        (r#"{"bundle": "/nowhere/model.litertlm"}"#, "/nowhere/model.litertlm"),
        (r#"{"bundel": "x"}"#, "no setting"),
        ("not json", "the configuration"),
    ] {
        told.lines.clear();
        let config = CString::new(config).unwrap();
        let barz = unsafe { barz_open(config.as_ptr(), on_event, context) };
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
