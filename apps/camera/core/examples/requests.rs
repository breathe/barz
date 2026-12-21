//! What the assistant does with each of a list of requests, one line a request: the tools it
//! called in order, whether following began, what was boxed, and the turn's tokens and time.
//! For seeing how surely the model takes a request in the steps the tools need, under a
//! thinking setting, before a phone is asked to.
//!
//!   requests IMAGE.png THINKING [REQUEST...]
//!
//! THINKING is `off`, `on`, or the most tokens of thinking before each answer or call. Each
//! request is sent with the image as a new photo; one written `first >> second` is two turns
//! about the same photo. With none given, a list of its own. The bundle and the tracker are
//! `BARZ_GEMMA4_BUNDLE` and `BARZ_LIFTFEAT_TESTDATA`, which the checks have; `BARZ_DEVICE`
//! (`gpu`, the default, or `cpu`).
use barz_agent::Image;
use barz_camera::{Camera, Config};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::rc::Rc;

const REQUESTS: [&str; 14] = [
    "Find the cup. >> track the spoon",
    "Find the cup and the spoon. >> track the spoon",
    "Track the spoon.",
    "track the cup",
    "Follow the saucer.",
    "can you track the spoon for me",
    "keep a box on the cup as I move",
    "Find the cup.",
    "Find the cup and the spoon.",
    "where is the spoon?",
    "track the bicycle",
    "What is in this photo?",
    "Find the cup. >> Now track it.",
    "What is in this photo? >> track the spoon",
];

fn main() {
    let mut args = std::env::args().skip(1);
    let (image, thinking) = (args.next().expect("an image"), args.next().expect("a thinking setting"));
    let given: Vec<String> = args.collect();
    let requests: Vec<&str> = match given.is_empty() {
        true => REQUESTS.to_vec(),
        false => given.iter().map(String::as_str).collect(),
    };
    let file = std::io::BufReader::new(std::fs::File::open(&image).unwrap());
    let mut reader = png::Decoder::new(file).read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buffer).unwrap();
    let rgb = buffer[..frame.buffer_size()].to_vec();
    let (width, height) = (frame.width as usize, frame.height as usize);

    let path = |var: &str| std::path::PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("{var}")));
    let config = Config::from_json(
        &json!({
            "bundle": path("BARZ_GEMMA4_BUNDLE").join("model.litertlm"),
            "tracker": path("BARZ_LIFTFEAT_TESTDATA").join("liftfeat_480x640.tflite"),
            "device": std::env::var("BARZ_DEVICE").unwrap_or_else(|_| "gpu".into()),
            "thinking": match thinking.as_str() {
                "off" => json!(false),
                "on" => json!(true),
                tokens => json!(tokens.parse::<u64>().expect("off, on or a number of tokens")),
            },
        })
        .to_string(),
    )
    .unwrap();
    let told: Rc<RefCell<Vec<Value>>> = Rc::default();
    let sink = told.clone();
    let mut assistant = Camera::open(&config, move |line| {
        sink.borrow_mut().push(serde_json::from_str(line).unwrap());
    })
    .unwrap();

    println!("thinking {thinking}");
    println!(
        "{:<46} {:<44} {:<9} {:>6} {:>7}  boxed",
        "request", "calls", "following", "tokens", "seconds"
    );
    for request in requests {
        let from = told.borrow().len();
        for (i, turn) in request.split(">>").map(str::trim).enumerate() {
            let with = (i == 0).then(|| Image::from_rgb(&rgb, width, height).unwrap());
            if let Err(e) = assistant.send(turn, with) {
                println!("{request:<46} FAILED: {e}");
            }
        }
        let events = told.borrow()[from..].to_vec();
        let named = |name: &str| {
            events
                .iter()
                .filter(|e| e["event"] == name)
                .cloned()
                .collect::<Vec<_>>()
        };
        let calls: Vec<String> = named("tool_call")
            .iter()
            .map(|c| {
                let tool = if c["name"] == "detect_objects" {
                    "detect"
                } else {
                    "track"
                };
                format!("{tool}({})", c["arguments"]["what"].as_str().unwrap_or_default())
            })
            .collect();
        let following = named("tracking").last().is_some_and(|t| t["on"] == true);
        let boxed: Vec<String> = named("boxes")
            .last()
            .map(|b| {
                b["boxes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|b| b["label"].as_str().unwrap().to_string())
                    .collect()
            })
            .unwrap_or_default();
        let ends = named("turn_end");
        let tokens: u64 = ends.iter().map(|e| e["generated"].as_u64().unwrap()).sum();
        let seconds: f64 = ends.iter().map(|e| e["turn_ms"].as_f64().unwrap()).sum::<f64>() / 1e3;
        println!(
            "{request:<46} {:<44} {:<9} {tokens:>6} {seconds:>7.1}  {}",
            calls.join(", "),
            if following { "yes" } else { "no" },
            boxed.join(", ")
        );
        if following {
            assistant.stop_following();
        }
    }
}
