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
use barz_agent::{Agent, AgentOptions, Event};
use barz_gen::bundle::{BundleLm, Device, Options};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::rc::Rc;

fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

fn agent(device: Device) -> Agent<BundleLm, Qwen4> {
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
    let lm = BundleLm::load(&bundle, options).unwrap();
    Agent::new(
        lm,
        Qwen4::new(tokenizer).unwrap(),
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
