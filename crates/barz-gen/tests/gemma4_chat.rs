//! barz's Gemma 4 renderer against Gemma 4's own chat template, through transformers'
//! apply_chat_template (nix/testdata/gemma4-chat.nix): the same text for every case.
//!
//! Not on aarch64-linux, where the flake has no transformers to make the reference.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_gen::chat::{Content, Conversation, Message, Part, Role, ToolCall, ToolResponse};
use barz_gen::models::gemma4;
use serde_json::Value;

/// Whether this test's data is absent: the checks' shell sets it (flake.nix, `testEnv`), the
/// development shell does not, to stay light. A plain `cargo test` there skips the test, saying
/// so; `provable check` always runs it.
fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

fn testdata() -> std::path::PathBuf {
    std::env::var("BARZ_GEMMA4_CHAT_TESTDATA")
        .expect("BARZ_GEMMA4_CHAT_TESTDATA names the Gemma 4 chat references; the checks' shell sets it")
        .into()
}

fn str_of(v: &Value) -> Option<String> {
    v.as_str().map(str::to_owned)
}

fn content(v: &Value) -> Content {
    match v {
        Value::String(s) => Content::Text(s.clone()),
        Value::Array(parts) => Content::Parts(
            parts
                .iter()
                .map(|p| match p["type"].as_str() {
                    Some("text") => Part::Text(p["text"].as_str().unwrap_or("").to_owned()),
                    Some("image" | "image_url") => Part::Image,
                    Some("audio" | "input_audio") => Part::Audio,
                    Some("video") => Part::Video,
                    other => panic!("part type {other:?}"),
                })
                .collect(),
        ),
        _ => Content::None,
    }
}

/// An OpenAI-style message, as the cases write them.
fn message(m: &Value) -> Message {
    let role = match m["role"].as_str().unwrap() {
        "system" => Role::System,
        "developer" => Role::Developer,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => panic!("role {other}"),
    };
    let tool_calls = m["tool_calls"]
        .as_array()
        .map(|calls| {
            calls
                .iter()
                .map(|c| ToolCall {
                    id: str_of(&c["id"]),
                    name: c["function"]["name"].as_str().unwrap().to_owned(),
                    arguments: c["function"]["arguments"].as_object().cloned(),
                })
                .collect()
        })
        .unwrap_or_default();
    let tool_responses = m["tool_responses"]
        .as_array()
        .map(|rs| {
            rs.iter()
                .map(|r| ToolResponse {
                    name: str_of(&r["name"]),
                    response: r["response"].clone(),
                })
                .collect()
        })
        .unwrap_or_default();
    Message {
        role,
        content: content(&m["content"]),
        reasoning: str_of(&m["reasoning"]),
        tool_calls,
        tool_responses,
        tool_call_id: str_of(&m["tool_call_id"]),
        name: str_of(&m["name"]),
    }
}

#[test]
fn renders_every_case_as_gemma4s_template_does() {
    if absent("BARZ_GEMMA4_CHAT_TESTDATA") {
        return;
    }
    let read =
        |name| -> Value { serde_json::from_str(&std::fs::read_to_string(testdata().join(name)).unwrap()).unwrap() };
    let (cases, expected) = (read("cases.json"), read("expected.json"));
    let (cases, expected) = (cases.as_array().unwrap(), expected.as_array().unwrap());
    assert_eq!(cases.len(), expected.len());
    let mut wrong = Vec::new();
    for (case, want) in cases.iter().zip(expected) {
        let flag = |k: &str| case[k].as_bool().unwrap_or(false);
        let conversation = Conversation {
            messages: case["messages"].as_array().unwrap().iter().map(message).collect(),
            tools: case["tools"].as_array().cloned().unwrap_or_default(),
            add_generation_prompt: flag("add_generation_prompt"),
            enable_thinking: flag("enable_thinking"),
            preserve_thinking: flag("preserve_thinking"),
        };
        let got = gemma4::render(&conversation).unwrap();
        let want = want["text"].as_str().unwrap();
        if got != want {
            wrong.push(format!("{}:\n  want {want:?}\n  got  {got:?}", case["name"]));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {} differ:\n{}",
        wrong.len(),
        cases.len(),
        wrong.join("\n")
    );
}
