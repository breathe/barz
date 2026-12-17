//! barz as an agent runtime, end to end on Gemma 4 E2B from the bundle barz converts: whole
//! conversations through barz's own stack (render, tokenize, expand images, `Session`,
//! generate, parse), on the CPU and the GPU.
//!
//! - two turns of text, the second reusing the first's cache;
//! - a tool call: the model calls a tool, barz parses the call, the tool's result goes back,
//!   and the model answers from it;
//! - an image, then a question about it in a second turn.
//!
//! Each prints its transcript and what each turn did with the cache (`--nocapture`).
//!
//! The bundle and the test images are test data of the checks' shell only (flake.nix,
//! `testEnv`); a plain `cargo test` skips these. Not on aarch64-linux, which has no converter.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

use barz_gen::chat::{Content, Conversation, Message, Part, Role, ToolCall};
use barz_gen::models::gemma4::litert::vision::{Gemma4Vision, VisionOptions};
use barz_gen::models::gemma4::litert::{Device, Gemma4LiteRt, Options};
use barz_gen::models::gemma4::{self, Response, image};
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::Session;
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{Accelerators, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

/// Where a turn stops: `<eos>`, `<turn|>`, and `<|tool_response>` (a call awaiting its result).
const STOP: [u32; 3] = [1, 106, 50];

/// Gemma 4 on `device`, with its tokenizer, and a vision encoder on the same device.
struct Agent {
    session: Session<Gemma4LiteRt>,
    vision: Gemma4Vision,
    tokenizer: Tokenizer,
    device: Device,
}

impl Agent {
    fn load(device: Device) -> Agent {
        let dir = PathBuf::from(std::env::var("BARZ_GEMMA4_BUNDLE").unwrap());
        let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
        let tokenizer = Tokenizer::from_hf_json(&bundle.hf_tokenizer_json().unwrap().unwrap()).unwrap();
        let environment = EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        };
        let load = || {
            let lm = Gemma4LiteRt::load(
                &bundle,
                Options {
                    max_positions: 2048,
                    device,
                    environment: environment.clone(),
                    ..Options::default()
                },
            )
            .unwrap();
            let vision = Gemma4Vision::load(
                &bundle,
                VisionOptions {
                    accelerators: match device {
                        Device::Cpu => Accelerators::CPU,
                        Device::Gpu => Accelerators::GPU,
                    },
                    environment: environment.clone(),
                    ..VisionOptions::default()
                },
            )
            .unwrap();
            (lm, vision)
        };
        let (lm, vision) = match device {
            Device::Cpu => load(),
            Device::Gpu => barz_testing::on_gpu_hardware(load),
        };
        Agent {
            session: Session::new(lm).unwrap(),
            vision,
            tokenizer,
            device,
        }
    }

    /// The model's next turn in `conversation`, greedily: its images encoded (in order of
    /// their parts), the conversation rendered with the model's turn opened, fed to the
    /// session (which reuses what the cache already holds), generated, and parsed. Prints
    /// what the cache did and what the model wrote.
    fn turn(&mut self, conversation: &Conversation, images: &[&[u8]], sizes: &[(usize, usize)]) -> Response {
        let rows: Vec<Vec<Arc<[f32]>>> = images
            .iter()
            .zip(sizes)
            .map(|(pixels, &(width, height))| {
                let patches = image::preprocess(image::Rgb8 { width, height, pixels }, 280).unwrap();
                let encoded = self.vision.encode(280, &patches.patches, &patches.positions).unwrap();
                encoded.valid_embeddings().map(Arc::from).collect()
            })
            .collect();
        let text = gemma4::render(&Conversation {
            add_generation_prompt: true,
            ..conversation.clone()
        })
        .unwrap();
        let prompt = gemma4::expand_images(&self.tokenizer.encode(&text), &rows).unwrap();
        let mut sampler = SamplerState::new(Sampler::Greedy);
        let (out, stop) = self
            .session
            .generate(&prompt, 160, &STOP, &mut sampler, |_| true)
            .unwrap();
        let plan = self.session.last_plan().unwrap();
        let written = self.tokenizer.decode(&out).unwrap();
        eprintln!(
            "[{:?}] prompt {} inputs: {} kept from the cache, {} rewound, {} run; generated {} tokens, stopped at {stop:?}",
            self.device,
            prompt.len(),
            plan.keep,
            plan.rewind,
            plan.prefill,
            out.len()
        );
        eprintln!("[{:?}] model wrote: {written:?}", self.device);
        gemma4::parse_response(&written).unwrap()
    }
}

fn user(text: &str) -> Message {
    Message::text(Role::User, text)
}

fn assistant(response: &Response) -> Message {
    let mut message = Message::text(Role::Assistant, response.content.clone());
    message.tool_calls = response.tool_calls.clone();
    message
}

/// Two turns of text: the second's prompt is the first's, the model's answer and a new
/// question, and the session runs only what the cache does not already hold.
fn two_turns(device: Device) {
    let mut agent = Agent::load(device);
    let mut conversation = Conversation {
        messages: vec![user("What is the capital of France? Answer in one word.")],
        ..Conversation::default()
    };
    let first = agent.turn(&conversation, &[], &[]);
    assert!(first.content.contains("Paris"), "{first:?}");
    let cached = agent.session.inputs().len();
    conversation.messages.push(assistant(&first));
    conversation.messages.push(user("And of Germany? One word."));
    let second = agent.turn(&conversation, &[], &[]);
    assert!(second.content.contains("Berlin"), "{second:?}");
    let plan = *agent.session.last_plan().unwrap();
    // Everything up to the end of the model's first answer was in the cache already.
    assert!(
        plan.keep + 1 >= cached,
        "the second turn kept {} of the {cached} inputs the first left",
        plan.keep
    );
}

/// A tool call: the model, offered a weather tool, calls it for Paris; barz parses the call,
/// runs a stand-in tool, puts its result in the conversation, and the model answers from it.
fn tool_call(device: Device) {
    let mut agent = Agent::load(device);
    let weather = json!({"type": "function", "function": {
        "name": "get_weather",
        "description": "Gets the current weather in a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "The city's name."}
        }, "required": ["city"]}
    }});
    let mut conversation = Conversation {
        messages: vec![user("What's the weather in Paris right now?")],
        tools: vec![weather],
        ..Conversation::default()
    };
    let call = agent.turn(&conversation, &[], &[]);
    assert_eq!(call.tool_calls.len(), 1, "{call:?}");
    let ToolCall { name, arguments, .. } = &call.tool_calls[0];
    assert_eq!(name, "get_weather");
    let city = arguments
        .as_ref()
        .and_then(|a| a["city"].as_str())
        .unwrap_or_default()
        .to_string();
    assert!(city.contains("Paris"), "called for {city:?}");
    eprintln!("[{device:?}] barz parsed: {name}(city: {city:?})");

    // The tool, standing in for a real one.
    let result = json!({"city": city, "temperature_c": 17, "conditions": "light rain"});
    let mut called = assistant(&call);
    called.tool_calls[0].id = Some("call-1".into());
    conversation.messages.push(called);
    let mut reply = Message::text(Role::Tool, result.to_string());
    reply.tool_call_id = Some("call-1".into());
    conversation.messages.push(reply);
    eprintln!("[{device:?}] the tool returned: {result}");

    let answer = agent.turn(&conversation, &[], &[]);
    assert!(answer.tool_calls.is_empty(), "{answer:?}");
    let lower = answer.content.to_lowercase();
    assert!(
        answer.content.contains("17") && lower.contains("rain"),
        "answered {:?}",
        answer.content
    );
}

/// An image, then a question about it: the first turn holds the image's soft tokens, the
/// second asks about the picture without sending it again.
fn image_then_question(device: Device) {
    let mut agent = Agent::load(device);
    let dir = PathBuf::from(std::env::var("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA").unwrap());
    let (width, height, rgb) = decode_rgb(&dir.join("images/coffee.png"));
    let mut first = Message::text(Role::User, "");
    first.content = Content::Parts(vec![
        Part::Image,
        Part::Text("What is in this image? One sentence.".into()),
    ]);
    let mut conversation = Conversation {
        messages: vec![first],
        ..Conversation::default()
    };
    let described = agent.turn(&conversation, &[&rgb], &[(width, height)]);
    let lower = described.content.to_lowercase();
    assert!(lower.contains("cup") || lower.contains("coffee"), "{described:?}");
    let cached = agent.session.inputs().len();
    conversation.messages.push(assistant(&described));
    conversation
        .messages
        .push(user("What is the cup sitting on? Answer in one word."));
    // The image is still in the conversation, so it is encoded again and its rows compare
    // equal to those the cache holds.
    let followed = agent.turn(&conversation, &[&rgb], &[(width, height)]);
    assert!(followed.content.to_lowercase().contains("saucer"), "{followed:?}");
    let plan = *agent.session.last_plan().unwrap();
    assert!(
        plan.keep + 1 >= cached,
        "the second turn kept {} of the {cached} inputs the first left",
        plan.keep
    );
}

fn decode_rgb(path: &Path) -> (usize, usize, Vec<u8>) {
    let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let mut reader = png::Decoder::new(file).read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buffer).unwrap();
    let bytes = &buffer[..frame.buffer_size()];
    let rgb = match frame.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Grayscale => bytes.iter().flat_map(|&g| [g, g, g]).collect(),
        other => panic!("{}: a {other:?} PNG", path.display()),
    };
    (frame.width as usize, frame.height as usize, rgb)
}

#[test]
fn two_turns_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    two_turns(Device::Cpu);
}

#[test]
fn two_turns_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    two_turns(Device::Gpu);
}

#[test]
fn tool_call_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    tool_call(Device::Cpu);
}

#[test]
fn tool_call_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    tool_call(Device::Gpu);
}

#[test]
fn image_then_question_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    image_then_question(Device::Cpu);
}

#[test]
fn image_then_question_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") || !barz_testing::gpu_present() {
        return;
    }
    image_then_question(Device::Gpu);
}
