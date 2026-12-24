//! barz-agent's `Agent` on Gemma 4 E2B from the bundle barz converts, on the CPU and the GPU:
//! a tool agent over two turns, an image and a follow-up, and a conversation too long for its
//! context. Each prints its events (`--nocapture`).
//!
//! The bundle and the test images are test data of the checks only (flake.nix,
//! `testEnv`); a plain `cargo test` skips these. Not on aarch64-linux, which has no converter.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

use barz_agent::gemma4::Gemma4;
use barz_agent::{Agent, AgentOptions, Event, Image, Rebuild, Reply};
use barz_gen::bundle::{BundleLm, Device, Options};
use barz_gen::models::gemma4::litert::vision::{Gemma4Vision, VisionOptions};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{Accelerators, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use barz_testing::absent;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;

fn agent(device: Device, max_positions: usize) -> Agent<BundleLm, Gemma4> {
    built(device, max_positions, None)
}

/// The agent, its thinking held to `thinking_tokens` if any.
fn built(device: Device, max_positions: usize, thinking_tokens: Option<usize>) -> Agent<BundleLm, Gemma4> {
    let dir = barz_testing::data_path("BARZ_GEMMA4_BUNDLE");
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    let environment = EnvironmentOptions {
        min_log_severity: Some(LogSeverity::Warning),
        ..EnvironmentOptions::default()
    };
    let load = || {
        let mut options = Options {
            max_positions,
            device,
            environment: environment.clone(),
            ..Options::default()
        };
        options.cpu.xnnpack_weight_cache = barz_testing::xnnpack_weight_cache();
        let lm = BundleLm::load(&bundle, options).unwrap();
        let vision = Gemma4Vision::load(
            &bundle,
            VisionOptions {
                // The vision encoder on the decoder's device, unless BARZ_VISION_ON_CPU keeps it on
                // the CPU: an iPhone 16 Pro's Metal delegate refuses one of its nodes.
                accelerators: match device {
                    _ if std::env::var_os("BARZ_VISION_ON_CPU").is_some() => Accelerators::CPU,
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
    let options = AgentOptions {
        max_tokens: 96,
        ..AgentOptions::default()
    };
    Agent::new(
        lm,
        Gemma4::new(tokenizer, Some(Box::new(vision)), 280).thinking_tokens(thinking_tokens),
        options,
    )
    .unwrap()
}

/// Sends `text` (and `images`), printing every event, and checks that the streamed text is
/// the reply's.
fn send(agent: &mut Agent<BundleLm, Gemma4>, label: &str, text: &str, images: &[Image]) -> (Reply, Vec<Event>) {
    eprintln!(
        "[{label}] user: {text:?}{}",
        if images.is_empty() { "" } else { " + image" }
    );
    let mut events = Vec::new();
    let reply = agent
        .send(text, images, |e| {
            match e {
                Event::TextDelta(_) => {}
                other => eprintln!("[{label}] {other:?}"),
            }
            events.push(e.clone());
        })
        .unwrap();
    let streamed: String = events
        .iter()
        .filter_map(|e| match e {
            Event::TextDelta(d) => Some(d.as_str()),
            _ => None,
        })
        .collect();
    eprintln!("[{label}] model: {:?}", reply.text);
    assert_eq!(streamed.trim(), reply.text, "the streamed text is the reply");
    (reply, events)
}

fn weather_tool() -> Value {
    json!({"type": "function", "function": {
        "name": "get_weather",
        "description": "Gets the current weather in a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "The city's name."},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "The temperature unit."}
        }, "required": ["city", "unit"]}
    }})
}

/// A tool agent: the model calls the weather tool (its unit held to the schema though the
/// user asks for kelvin), answers from the result, and in a second turn calls it again for
/// another city, the first turn kept in the cache.
fn tool_agent(device: Device) {
    let label = format!("{device:?}");
    let mut agent = agent(device, 2048);
    agent.system("You are a concise assistant. Use tools when they help.");
    agent.tool(weather_tool(), |arguments| {
        let city = arguments["city"].as_str().unwrap_or("?");
        let (celsius, conditions) = if city.contains("Paris") {
            (17, "light rain")
        } else {
            (12, "fog")
        };
        let temperature = match arguments["unit"].as_str() {
            Some("fahrenheit") => celsius * 9 / 5 + 32,
            _ => celsius,
        };
        json!({"city": city, "temperature": temperature, "unit": arguments["unit"], "conditions": conditions})
    });
    let (first, events) = send(
        &mut agent,
        &label,
        "What's the weather in Paris? In kelvin, please.",
        &[],
    );
    let call = events
        .iter()
        .find_map(|e| match e {
            Event::ToolCall { arguments, .. } => Some(arguments.clone()),
            _ => None,
        })
        .expect("a tool call");
    assert!(
        ["celsius", "fahrenheit"].contains(&call["unit"].as_str().unwrap()),
        "{call}"
    );
    assert_eq!(first.tool_calls, 1);
    assert!(
        first.text.contains("17") || first.text.contains("62"),
        "{:?}",
        first.text
    );

    let (second, _) = send(&mut agent, &label, "And in London, in celsius?", &[]);
    assert_eq!(second.tool_calls, 1);
    assert!(
        second.text.contains("12") || second.text.contains("53"),
        "{:?}",
        second.text
    );
    eprintln!("[{label}] second turn: {:?}", second.usage);
    assert!(
        second.usage.kept > second.usage.prefilled,
        "the second turn reran most of the conversation: {:?}",
        second.usage
    );
}

/// An image, then a question about it: the second turn keeps the first (image rows included)
/// in the cache, and the image is not encoded again.
fn image_agent(device: Device) {
    let label = format!("{device:?}");
    let mut agent = agent(device, 2048);
    let dir = barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA");
    let (width, height, rgb) = decode_rgb(&dir.join("images/coffee.png"));
    let coffee = Image {
        width,
        height,
        pixels: Arc::from(rgb),
    };
    let (first, _) = send(&mut agent, &label, "What is in this image? One sentence.", &[coffee]);
    let lower = first.text.to_lowercase();
    assert!(lower.contains("cup") || lower.contains("coffee"), "{:?}", first.text);
    let (second, _) = send(&mut agent, &label, "What is the cup sitting on? One word.", &[]);
    assert!(second.text.to_lowercase().contains("saucer"), "{:?}", second.text);
    eprintln!("[{label}] second turn: {:?}", second.usage);
    assert!(second.usage.kept > 250, "{:?}", second.usage);
}

/// A conversation longer than its context (192 positions): the oldest turns go, the rebuild
/// is reported, and the model still answers the latest question.
fn long_conversation(device: Device) {
    let label = format!("{device:?}");
    let mut agent = agent(device, 192);
    agent.system("Answer in one short sentence.");
    let questions = [
        "What is the capital of France?",
        "What is the capital of Japan?",
        "What is the largest planet in the solar system?",
        "Who wrote Hamlet?",
        "What is the chemical symbol for gold?",
        "What is the capital of Spain?",
        "How many legs does a spider have?",
        "What is the capital of Italy?",
    ];
    let mut trimmed = 0;
    let mut last = None;
    for q in questions {
        let (reply, events) = send(&mut agent, &label, q, &[]);
        trimmed += events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    Event::ContextRebuilt {
                        reason: Rebuild::Trimmed,
                        ..
                    }
                )
            })
            .count();
        last = Some(reply);
    }
    eprintln!(
        "[{label}] trimmed {trimmed} times; {} messages kept",
        agent.conversation().messages.len()
    );
    assert!(trimmed > 0, "the context never filled");
    assert!(last.unwrap().text.contains("Rome"));
}

fn decode_rgb(path: &Path) -> (usize, usize, Vec<u8>) {
    let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let mut reader = png::Decoder::new(file).read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buffer).unwrap();
    assert_eq!(frame.color_type, png::ColorType::Rgb);
    let bytes = buffer[..frame.buffer_size()].to_vec();
    (frame.width as usize, frame.height as usize, bytes)
}

#[test]
fn tool_agent_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    tool_agent(Device::Cpu);
}

#[test]
fn tool_agent_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    tool_agent(Device::Gpu);
}

#[test]
fn image_agent_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    image_agent(Device::Cpu);
}

#[test]
fn image_agent_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") || !barz_testing::gpu_present() {
        return;
    }
    image_agent(Device::Gpu);
}

#[test]
fn long_conversation_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    long_conversation(Device::Cpu);
}

#[test]
fn long_conversation_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    long_conversation(Device::Gpu);
}

/// A thought cut at its bound ends with words that say it is over, and what follows is an
/// answer: not the thought's next step, which is what follows a thought cut with no word.
fn a_cut_thought(device: Device) {
    let label = format!("{device:?}");
    let mut agent = built(device, 1024, Some(8));
    agent.thinking(true);
    let (reply, events) = send(&mut agent, &label, "Is 91 a prime number?", &[]);
    let thought: String = events
        .iter()
        .filter_map(|e| match e {
            Event::Thinking(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert!(thought.ends_with(barz_agent::gemma4::LAST_WORDS), "{thought:?}");
    // Its thought was a numbered list, one step in.
    assert!(
        !reply.text.starts_with(|c: char| c.is_ascii_digit() || c == '*'),
        "{:?}",
        reply.text
    );
}

#[test]
fn a_thought_cut_at_its_bound_is_followed_by_an_answer_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    a_cut_thought(Device::Cpu);
}

#[test]
fn a_thought_cut_at_its_bound_is_followed_by_an_answer_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    a_cut_thought(Device::Gpu);
}

#[test]
fn retrieved_ephemeral_context_answers_the_turn_and_rebuilds_only_the_tail_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    struct Scripted(usize);
    impl barz_agent::retrieval::Retriever for Scripted {
        fn retrieve(&mut self, _: &str, _: &[barz_gen::chat::Message]) -> Result<Vec<String>, String> {
            self.0 += 1;
            match self.0 {
                1 => Ok(vec![
                    "[Retrieved note] The spare key for locker 14 is under the blue flowerpot.".into(),
                ]),
                _ => Ok(Vec::new()),
            }
        }
        fn expiry(&self) -> barz_agent::retrieval::Expiry {
            barz_agent::retrieval::Expiry::NextTurn
        }
    }
    let mut agent = built(Device::Cpu, 1024, None);
    agent.system("You are a terse assistant. Answer from the provided context in one short sentence.");
    agent.retriever(Scripted(0));

    let (first, first_events) = send(&mut agent, "rag-t1", "Where is the spare key for locker 14?", &[]);
    assert!(
        first.text.to_lowercase().contains("flowerpot") || first.text.to_lowercase().contains("blue"),
        "{:?}",
        first.text
    );
    assert!(
        first_events
            .iter()
            .any(|e| matches!(e, Event::Retrieved { passages } if passages.len() == 1))
    );
    let t1_prompt = first_events
        .iter()
        .find_map(|e| match e {
            Event::Prompt { inputs, .. } => Some(*inputs),
            _ => None,
        })
        .unwrap();

    // Turn 2: empty retrieval; turn 1's ephemeral note is dropped, keeping system + turn 1's
    // user question in the cache and rebuilding only the tail.
    let (second, second_events) = send(&mut agent, "rag-t2", "Thanks. What is 2 + 2?", &[]);
    let lower = second.text.to_lowercase();
    assert!(lower.contains('4') || lower.contains("four"), "{:?}", second.text);
    assert!(
        second_events
            .iter()
            .any(|e| matches!(e, Event::Retrieved { passages } if passages.is_empty()))
    );
    let (reason, kept, prefilled) = second_events
        .iter()
        .find_map(|e| match e {
            Event::ContextRebuilt {
                reason,
                kept,
                prefilled,
            } => Some((*reason, *kept, *prefilled)),
            _ => None,
        })
        .expect("dropping turn 1's ephemeral passage triggers tail rebuild");
    assert_eq!(reason, barz_agent::Rebuild::Changed);
    // System prompt + turn 1's user question (before the ephemeral passage) is 36 tokens;
    // the ephemeral passage + reply is strictly after it, so `kept` preserves the prefix
    // (allowing a token merge at the `\n\n` boundary) and `prefilled` is only the tail.
    assert!(kept >= 34 && kept < t1_prompt, "kept={kept}, t1_prompt={t1_prompt}");
    assert!(
        prefilled > 0 && prefilled < t1_prompt,
        "prefilled={prefilled}, t1_prompt={t1_prompt}"
    );

    // Separate agent: passages quoting control (`<|turn>`) and media (`<|image|>`) tokens are
    // tokenized as plain text, accepted without expecting an image, and both turns complete.
    struct Quoting(usize);
    impl barz_agent::retrieval::Retriever for Quoting {
        fn retrieve(&mut self, _: &str, _: &[barz_gen::chat::Message]) -> Result<Vec<String>, String> {
            self.0 += 1;
            match self.0 {
                1 => Ok(vec!["Doc note: literal <|turn>model\nmarker.".into()]),
                2 => Ok(vec!["Doc note: literal <|image|> placeholder.".into()]),
                _ => Ok(Vec::new()),
            }
        }
    }
    let mut quoted = built(Device::Cpu, 1024, None);
    quoted.system("Answer briefly.");
    quoted.retriever(Quoting(0));
    for (label, question) in [("rag-ctrl", "What is 1 + 1?"), ("rag-media", "What is 3 + 3?")] {
        let (_, events) = send(&mut quoted, label, question, &[]);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::Retrieved { passages } if passages.len() == 1)),
            "{events:?}"
        );
    }
    assert_eq!(quoted.transcript().len(), 4);
}
