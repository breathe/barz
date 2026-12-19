//! barz-agent's `Agent` on Qwen4-35B-A3B from its published bundle, on the CPU: a tool agent
//! over two turns, with thinking off and on, its calls held to their schemas by its grammar.
//! Its cache cannot be cut back, so what it shows too is that a conversation
//! rendered as Qwen4's template renders it only grows: no turn runs the conversation again.
//! Each prints its events (`--nocapture`).
//!
//! The bundle is test data of the checks' shell only (flake.nix, `testEnv`); a plain
//! `cargo test` skips these. Not on aarch64-linux, which has no converter environment.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

use barz_agent::qwen4::Qwen4;
use barz_agent::{Agent, AgentOptions, Event, Image, Media, Video};
use barz_gen::bundle::{BundleLm, Device, Options, VisionOptions};
use barz_gen::chat::Effort;
use barz_gen::models::qwen4::video;
use barz_gen::models::qwen4::vision::Qwen4Vision;
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{Accelerators, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

fn agent(device: Device) -> Agent<BundleLm, Qwen4> {
    seeing(device, None)
}

/// The agent, taking images, if `vision` says where its vision models run, as 280 tokens
/// each.
fn seeing(device: Device, vision: Option<Accelerators>) -> Agent<BundleLm, Qwen4> {
    built(device, vision, None)
}

/// The agent, its thinking held to `thinking_tokens` if any.
fn built(device: Device, vision: Option<Accelerators>, thinking_tokens: Option<usize>) -> Agent<BundleLm, Qwen4> {
    let dir = barz_testing::data_path("BARZ_QWEN4_BUNDLE");
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    let mut options = Options {
        max_positions: 2048,
        device,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Error),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    };
    // Eight threads: on one, the default, a model this size writes a token in seconds.
    options.cpu.num_threads = Some(8);
    let mut format = Qwen4::new(tokenizer).unwrap().thinking_tokens(thinking_tokens);
    if let Some(accelerators) = vision {
        let mut vision = VisionOptions {
            accelerators,
            environment: options.environment.clone(),
            ..VisionOptions::default()
        };
        vision.cpu.num_threads = Some(8);
        format = format.vision(Qwen4Vision::load(&bundle, vision).unwrap(), 280).unwrap();
    }
    let lm = BundleLm::load(&bundle, options).unwrap();
    Agent::new(
        lm,
        format,
        AgentOptions {
            max_tokens: 400,
            ..AgentOptions::default()
        },
    )
    .unwrap()
}

#[test]
fn calls_a_tool_and_answers_from_its_result_over_two_turns_on_the_cpu() {
    if absent("BARZ_QWEN4_BUNDLE") {
        return;
    }
    calls_a_tool(agent(Device::Cpu));
}

#[test]
fn calls_a_tool_and_answers_from_its_result_over_two_turns_on_the_gpu() {
    if absent("BARZ_QWEN4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    calls_a_tool(barz_testing::on_gpu_hardware(|| agent(Device::Gpu)));
}

fn calls_a_tool(mut agent: Agent<BundleLm, Qwen4>) {
    agent.system("You are a terse assistant. Use the tool for any weather question.");
    let asked: Rc<RefCell<Vec<Value>>> = Rc::default();
    let seen = asked.clone();
    agent.tool(
        json!({"type": "function", "function": {
            "name": "get_weather",
            "description": "Gets the current weather in a city.",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string", "description": "The city's name."},
                "days": {"type": "integer", "description": "How many days ahead; 0 for now."}
            }, "required": ["city", "days"]}
        }}),
        move |arguments| {
            seen.borrow_mut().push(Value::Object(arguments.clone()));
            let city = arguments.get("city").and_then(Value::as_str).unwrap_or_default();
            json!({"city": city, "celsius": if city.contains("Oslo") { -4 } else { 21 }, "sky": "clear"})
        },
    );

    let mut rebuilt = Vec::new();
    let mut turn = |agent: &mut Agent<BundleLm, Qwen4>, text: &str| {
        let mut streamed = String::new();
        let mut thought = String::new();
        let reply = agent
            .send(text, &[], |event| {
                eprintln!("{event:?}");
                match event {
                    Event::TextDelta(delta) => streamed.push_str(delta),
                    Event::Thinking(delta) => thought.push_str(delta),
                    Event::ContextRebuilt { .. } => rebuilt.push(event.clone()),
                    _ => {}
                }
            })
            .unwrap();
        assert_eq!(streamed.trim(), reply.text, "what streamed is the answer");
        (reply, thought)
    };

    // Without thinking: one call, its arguments of the declared types, an answer from the
    // result.
    let (reply, thought) = turn(&mut agent, "What's the weather in Oslo right now?");
    assert_eq!(reply.tool_calls, 1, "{reply:?}");
    assert_eq!(asked.borrow()[0], json!({"city": "Oslo", "days": 0}));
    assert!(reply.text.contains("-4") || reply.text.contains("−4"), "{reply:?}");
    assert!(thought.is_empty(), "thinking is off: {thought:?}");
    // The round after the tool's result ran only what was new.
    assert!(reply.usage.kept > 0, "{reply:?}");

    // With thinking on, a second turn about another city: it calls and answers (so plain a
    // call it may not think about at all), none of its marks reaching the answer.
    agent.thinking(true);
    let (reply, thought) = turn(&mut agent, "And in Lisbon?");
    assert_eq!(reply.tool_calls, 1, "{reply:?}");
    assert_eq!(asked.borrow()[1]["city"], "Lisbon");
    assert!(reply.text.contains("21"), "{reply:?}");
    eprintln!("thought: {thought:?}");
    assert!(!thought.contains("think>"), "{thought:?}");
    assert!(
        !reply.text.contains("think>") && !reply.text.contains("<tool_call>"),
        "{reply:?}"
    );
    // Turning thinking on changes the model's own system turn, the conversation's first
    // line: that one turn the cache is run again, and it says so.
    eprintln!("rebuilt: {rebuilt:?}");
    assert!(rebuilt.len() <= 1, "{rebuilt:?}");
}

/// A tool that asks the model something on the side: the question takes the cache, which
/// cannot be cut back, so the conversation's is saved and put back, and the round after the
/// tool runs only what is new.
#[test]
fn a_tools_side_question_does_not_cost_the_conversation_on_the_cpu() {
    if absent("BARZ_QWEN4_BUNDLE") {
        return;
    }
    a_tools_side_question(agent(Device::Cpu));
}

#[test]
fn a_tools_side_question_does_not_cost_the_conversation_on_the_gpu() {
    if absent("BARZ_QWEN4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    a_tools_side_question(barz_testing::on_gpu_hardware(|| agent(Device::Gpu)));
}

fn a_tools_side_question(mut agent: Agent<BundleLm, Qwen4>) {
    agent.system("You are a terse assistant. Use the tool to translate.");
    let asked: Rc<RefCell<Vec<String>>> = Rc::default();
    let answers = asked.clone();
    agent.tool_asking(
        json!({"type": "function", "function": {
            "name": "translate_to_french",
            "description": "Translates an English word to French.",
            "parameters": {"type": "object", "properties": {
                "word": {"type": "string", "description": "The English word."}
            }, "required": ["word"]}
        }}),
        move |arguments, model| {
            let word = arguments.get("word").and_then(Value::as_str).unwrap_or_default();
            let question =
                format!("Translate the English word \"{word}\" to French. Answer with the French word only.");
            let answer = model.ask(&question, &[], 16).unwrap();
            answers.borrow_mut().push(answer.clone());
            json!({"french": answer.trim()})
        },
    );
    let mut rounds = Vec::new();
    let mut rebuilt = 0;
    let reply = agent
        .send("Use the tool: what is \"cat\" in French?", &[], |event| {
            eprintln!("{event:?}");
            match event {
                Event::Round { kept, prefilled, .. } => rounds.push((*kept, *prefilled)),
                Event::ContextRebuilt { .. } => rebuilt += 1,
                _ => {}
            }
        })
        .unwrap();
    assert_eq!(reply.tool_calls, 1, "{reply:?}");
    assert!(asked.borrow()[0].to_lowercase().contains("chat"), "{asked:?}");
    assert!(reply.text.to_lowercase().contains("chat"), "{reply:?}");
    // The round after the tool kept the conversation and ran only the call and its result.
    assert_eq!(rebuilt, 0);
    let (kept, prefilled) = rounds[1];
    assert!(kept >= rounds[0].1 && prefilled < 80, "{rounds:?}");
}

#[test]
fn a_conversation_that_only_grows_never_runs_again() {
    if absent("BARZ_QWEN4_BUNDLE") {
        return;
    }
    let mut agent = agent(Device::Cpu);
    let mut rebuilt = 0;
    let mut kept = Vec::new();
    for question in ["Name a primary colour.", "Another.", "And the third?"] {
        let reply = agent
            .send(question, &[], |event| {
                eprintln!("{event:?}");
                rebuilt += usize::from(matches!(event, Event::ContextRebuilt { .. }));
            })
            .unwrap();
        assert!(!reply.text.is_empty());
        kept.push(reply.usage.kept);
    }
    assert_eq!(rebuilt, 0, "a cache that cannot be cut back was never asked to be");
    assert!(kept[0] == 0 && kept[1] > 0 && kept[2] > kept[1], "{kept:?}");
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
fn says_what_is_in_an_image_and_answers_about_it_after_on_the_cpu() {
    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    says_what_is_in_an_image(seeing(Device::Cpu, Some(Accelerators::CPU)));
}

#[test]
fn says_what_is_in_an_image_and_answers_about_it_after_on_the_gpu() {
    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") || !barz_testing::gpu_present() {
        return;
    }
    says_what_is_in_an_image(barz_testing::on_gpu_hardware(|| {
        seeing(Device::Gpu, Some(Accelerators::GPU))
    }));
}

/// An image, then a question about it: the second turn keeps the first, the image's rows
/// too, in a cache that cannot be cut back, and the image is not encoded again.
fn says_what_is_in_an_image(mut agent: Agent<BundleLm, Qwen4>) {
    let dir = barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA");
    let (width, height, rgb) = decode_rgb(&dir.join("images/coffee.png"));
    let coffee = Image {
        width,
        height,
        pixels: Arc::from(rgb),
    };
    let mut rebuilt = 0;
    let mut turn = |agent: &mut Agent<BundleLm, Qwen4>, text: &str, images: &[Image]| {
        agent
            .send(text, images, |event| {
                eprintln!("{event:?}");
                if let Event::ContextRebuilt { .. } = event {
                    rebuilt += 1;
                }
            })
            .unwrap()
    };
    let first = turn(&mut agent, "What is in this image? One sentence.", &[coffee]);
    let lower = first.text.to_lowercase();
    assert!(lower.contains("cup") || lower.contains("coffee"), "{:?}", first.text);
    // The image is most of the prompt: 260 rows of its own.
    assert!(first.usage.prefilled > 260, "{:?}", first.usage);
    let second = turn(&mut agent, "What is the cup sitting on? One word.", &[]);
    assert!(second.text.to_lowercase().contains("saucer"), "{:?}", second.text);
    assert!(second.usage.kept > 260, "{:?}", second.usage);
    assert_eq!(rebuilt, 0);
}

#[test]
fn a_tool_has_it_find_a_thing_in_the_conversations_image_on_the_cpu() {
    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") {
        return;
    }
    a_tool_has_it_find_a_thing(seeing(Device::Cpu, Some(Accelerators::CPU)));
}

#[test]
fn a_tool_has_it_find_a_thing_in_the_conversations_image_on_the_gpu() {
    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") || !barz_testing::gpu_present() {
        return;
    }
    a_tool_has_it_find_a_thing(barz_testing::on_gpu_hardware(|| {
        seeing(Device::Gpu, Some(Accelerators::GPU))
    }));
}

/// A tool asks the model, on the side, to box a thing in the conversation's image: the
/// question is Qwen4's own form for boxes, the image is not encoded again, and the
/// conversation's cache, which the question took, is put back.
fn a_tool_has_it_find_a_thing(mut agent: Agent<BundleLm, Qwen4>) {
    agent.system("You look at one photo with the user. To find where a thing is in it, call find.");
    let found: Rc<RefCell<Vec<barz_agent::Detection>>> = Rc::default();
    let detections = found.clone();
    agent.tool_asking(
        json!({"type": "function", "function": {
            "name": "find",
            "description": "Finds a thing in the photo: how many of it there are, and where, in fractions of the photo.",
            "parameters": {"type": "object", "properties": {
                "what": {"type": "string", "description": "What to find: \"the cup\"."}
            }, "required": ["what"]}
        }}),
        move |arguments, model| {
            let what = arguments.get("what").and_then(Value::as_str).unwrap_or_default();
            let image = model.last_image().expect("the conversation has a photo");
            let detection = model.detect(what, &image).unwrap();
            let places: Vec<Value> = detection
                .boxes
                .iter()
                .map(|b| json!({"left": b.x0, "top": b.y0, "right": b.x1, "bottom": b.y1}))
                .collect();
            detections.borrow_mut().push(detection);
            json!({"count": places.len(), "where": places})
        },
    );
    let dir = barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA");
    let (width, height, rgb) = decode_rgb(&dir.join("images/coffee.png"));
    let coffee = Image {
        width,
        height,
        pixels: Arc::from(rgb),
    };
    let mut rounds = Vec::new();
    let mut rebuilt = 0;
    let reply = agent
        .send("Find the cup in this photo.", &[coffee], |event| {
            eprintln!("{event:?}");
            match event {
                Event::Round { kept, prefilled, .. } => rounds.push((*kept, *prefilled)),
                Event::ContextRebuilt { .. } => rebuilt += 1,
                _ => {}
            }
        })
        .unwrap();
    // It may ask again before it answers; each asking is held to the same.
    assert!(reply.tool_calls >= 1, "{reply:?}");
    let found = found.borrow();
    eprintln!("{:?}", found[0]);
    assert!(found[0].question.starts_with("Locate "), "{:?}", found[0]);
    assert!(found[0].answer.contains("bbox_2d"), "{:?}", found[0]);
    let [cup] = found[0].boxes.as_slice() else {
        panic!("one cup: {:?}", found[0]);
    };
    // The cup is the photo's middle, and most of it.
    let (across, down) = ((cup.x0 + cup.x1) / 2.0, (cup.y0 + cup.y1) / 2.0);
    assert!((0.3..0.7).contains(&across) && (0.3..0.7).contains(&down), "{cup:?}");
    assert!(cup.x1 - cup.x0 > 0.3 && cup.y1 - cup.y0 > 0.3, "{cup:?}");
    assert!(reply.text.to_lowercase().contains("cup"), "{reply:?}");
    // The round after the tool kept the conversation, image and all.
    assert_eq!(rebuilt, 0);
    let (kept, prefilled) = rounds[1];
    assert!(kept > 260 && prefilled < 80, "{rounds:?}");
}

#[test]
fn a_thought_past_its_bound_is_closed_and_an_answer_follows_on_the_cpu() {
    if absent("BARZ_QWEN4_BUNDLE") {
        return;
    }
    a_thought_past_its_bound_is_closed(|bound| built(Device::Cpu, None, bound));
}

#[test]
fn a_thought_past_its_bound_is_closed_and_an_answer_follows_on_the_gpu() {
    if absent("BARZ_QWEN4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    a_thought_past_its_bound_is_closed(|bound| barz_testing::on_gpu_hardware(|| built(Device::Gpu, None, bound)));
}

/// A question the model thinks about at length, with no tools: unbound it thinks for more
/// than the bound; bound, its thought is closed at the bound and it answers all the same.
/// Then with a tool, whose grammar the bound sits on: the same.
fn a_thought_past_its_bound_is_closed(agent: impl Fn(Option<usize>) -> Agent<BundleLm, Qwen4>) {
    const BOUND: usize = 16;
    let question = "A farmer has 17 sheep and 4 pens. He sells 5 sheep, buys 9, then splits them evenly among \
                    the pens, keeping the remainder in the yard. How many sheep are in each pen, and how many \
                    in the yard?";
    let dir = barz_testing::data_path("BARZ_QWEN4_BUNDLE");
    let tokenizer = Tokenizer::from_bundle(&Bundle::open(dir.join("model.litertlm")).unwrap()).unwrap();
    let ask = |agent: &mut Agent<BundleLm, Qwen4>, text: &str| {
        let mut thought = String::new();
        let reply = agent
            .send(text, &[], |event| {
                if let Event::Thinking(delta) = event {
                    thought.push_str(delta);
                }
            })
            .unwrap();
        let thought_tokens = tokenizer.encode(&thought).len();
        eprintln!(
            "thought ({thought_tokens} tokens): {thought:?}\nanswer: {:?}",
            reply.text
        );
        (reply, thought_tokens)
    };

    let mut free = agent(None);
    free.thinking(true);
    let (reply, unbound) = ask(&mut free, question);
    assert!(
        unbound > BOUND * 2,
        "it thought for {unbound} tokens unbound: no test of a bound"
    );
    assert!(reply.text.contains('5') && reply.text.contains('1'), "{reply:?}");
    drop(free);

    let mut bound = agent(Some(BOUND));
    bound.thinking(true);
    let (reply, thought) = ask(&mut bound, question);
    // The thought's text, tokenized apart from what came before it, may differ by a token.
    assert!(thought <= BOUND + 2, "{thought} tokens of thought, bound to {BOUND}");
    assert!(
        thought >= BOUND - 2,
        "it was closed at the bound, not before: {thought}"
    );
    assert!(!reply.text.trim().is_empty(), "an answer follows: {reply:?}");
    assert!(!reply.text.contains("think>"), "{reply:?}");
    assert!(reply.text.contains('5') && reply.text.contains('1'), "{reply:?}");

    // With a tool: the call is still held to its schema, and each round's thought to the bound.
    bound.tool(
        json!({"type": "function", "function": {
            "name": "get_weather",
            "description": "Gets the current weather in a city.",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string", "description": "The city's name."}
            }, "required": ["city"]}
        }}),
        |arguments| {
            let city = arguments.get("city").and_then(Value::as_str).unwrap_or_default();
            json!({"city": city, "celsius": -4, "sky": "clear"})
        },
    );
    let (reply, _) = ask(&mut bound, "Use the tool: what's the weather in Oslo right now?");
    assert_eq!(reply.tool_calls, 1, "{reply:?}");
    assert!(reply.text.contains("-4") || reply.text.contains("−4"), "{reply:?}");
}

#[test]
fn it_thinks_less_at_a_low_effort_than_at_the_highest_on_the_gpu() {
    if absent("BARZ_QWEN4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    let dir = barz_testing::data_path("BARZ_QWEN4_BUNDLE");
    let tokenizer = Tokenizer::from_bundle(&Bundle::open(dir.join("model.litertlm")).unwrap()).unwrap();
    let question = "Three friends split a bill of 87 dollars. Ana pays twice what Ben pays, and Cy pays 3 dollars \
                    more than Ben. How much does each pay?";
    // A conversation of its own for each effort, on a model loaded for it.
    let thought_at = |effort: Effort| {
        let mut agent = barz_testing::on_gpu_hardware(|| agent(Device::Gpu));
        agent.thinking(true);
        agent.effort(effort);
        let mut thought = String::new();
        let reply = agent
            .send(question, &[], |event| {
                if let Event::Thinking(delta) = event {
                    thought.push_str(delta);
                }
            })
            .unwrap();
        let tokens = tokenizer.encode(&thought).len();
        eprintln!("{effort:?}: {tokens} tokens of thought; answer {:?}", reply.text);
        // 4 b + 3 = 87: Ben 21, Ana 42, Cy 24.
        assert!(
            reply.text.contains("21") && reply.text.contains("42") && reply.text.contains("24"),
            "{reply:?}"
        );
        tokens
    };
    let (low, high, most) = (
        thought_at(Effort::Low),
        thought_at(Effort::High),
        thought_at(Effort::XHigh),
    );
    assert!(low <= most, "low {low}, high {high}, xhigh {most}");
}

/// Six frames of a red square crossing a white field, from the left unless `leftward`, two
/// a second.
fn crossing(leftward: bool) -> Video {
    const FRAMES: usize = 6;
    let (width, height, side) = (384, 256, 64);
    let frames = (0..FRAMES)
        .map(|i| {
            let step = if leftward { FRAMES - 1 - i } else { i };
            let left = step * (width - side) / (FRAMES - 1);
            let mut pixels = vec![255u8; width * height * 3];
            for y in 96..96 + side {
                for x in left..left + side {
                    pixels[(y * width + x) * 3..][..3].copy_from_slice(&[220, 0, 0]);
                }
            }
            Image {
                width,
                height,
                pixels: Arc::from(pixels),
            }
        })
        .collect();
    Video {
        frames,
        seconds: video::times(FRAMES, video::FRAMES_A_SECOND),
    }
}

/// A video is seen as frames in time: which way a thing moves is in no one frame, and the
/// same frames in the other order are the other answer.
#[test]
fn says_which_way_a_thing_moves_in_a_video_on_the_gpu() {
    if absent("BARZ_QWEN4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    let mut agent = barz_testing::on_gpu_hardware(|| seeing(Device::Gpu, Some(Accelerators::GPU)));
    let question = "Which way does the red square move across the video: to the left or to the right? \
                    Answer with one word.";
    for (leftward, way, other) in [(false, "right", "left"), (true, "left", "right")] {
        let mut inputs = 0;
        let reply = agent
            .send_with(question, &[Media::Video(crossing(leftward))], |event| {
                eprintln!("{event:?}");
                if let Event::Prompt { inputs: n, .. } = event {
                    inputs = *n;
                }
            })
            .unwrap();
        let lower = reply.text.to_lowercase();
        assert!(lower.contains(way) && !lower.contains(other), "{:?}", reply.text);
        eprintln!("moving {way}: a prompt of {inputs} inputs");
    }
}
