//! The chat cases barz's tests share, as they write conversations: OpenAI-style messages
//! with tools, read into barz's own `Conversation`.
#![allow(dead_code)]

use barz_gen::chat::{Content, Conversation, Message, Part, Role, ToolCall, ToolResponse};
use serde_json::Value;

pub fn str_of(v: &Value) -> Option<String> {
    v.as_str().map(str::to_owned)
}

pub fn content(v: &Value) -> Content {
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
pub fn message(m: &Value) -> Message {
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
        written: None,
    }
}

/// A case's conversation: its messages, tools and flags.
pub fn conversation(case: &Value) -> Conversation {
    let flag = |k: &str| case[k].as_bool().unwrap_or(false);
    Conversation {
        messages: case["messages"].as_array().unwrap().iter().map(message).collect(),
        tools: case["tools"].as_array().cloned().unwrap_or_default(),
        add_generation_prompt: flag("add_generation_prompt"),
        enable_thinking: flag("enable_thinking"),
        preserve_thinking: flag("preserve_thinking"),
        ..Conversation::default()
    }
}
