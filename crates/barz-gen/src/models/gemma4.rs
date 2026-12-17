//! Gemma 4: its chat format, and (with the `litert` feature) its LiteRT-LM bundles on LiteRT
//! ([`litert`]).
//!
//! [`render`] writes a [`Conversation`] exactly as Gemma 4's own chat template
//! (`chat_template.jinja`, Google's "canonical" template of 2026-07-09) does, checked
//! string-exact against `apply_chat_template` (`nix/testdata/gemma4-chat.nix`). The
//! template's rules, in the order it applies them:
//!
//! - `<bos>`, then a system turn when thinking is on, tools are offered, or the first
//!   message is a system or developer message: `<|think|>` if thinking, that message's text
//!   (trimmed), each tool's declaration in `<|tool>…<tool|>`, then `<turn|>`;
//! - each message but `tool` ones opens `<|turn>{role}` (assistant is `model`), unless it is
//!   an assistant message right after another, which continues the same turn;
//! - an assistant's reasoning appears as `<|channel>thought\n…\n<channel|>` only after the
//!   last user message (or, with `preserve_thinking`, on messages with tool calls);
//! - tool calls are `<|tool_call>call:{name}{key:value,…}<tool_call|>`, keys sorted, strings
//!   in `<|"|>` quotes; their results, from the `tool` messages that follow (or the message's
//!   own `tool_responses`), are `<|tool_response>response:{name}{…}<tool_response|>`;
//! - content is trimmed, a model's with any `<|channel>…<channel|>` thinking cut out; media
//!   parts become `<|image|>`, `<|audio|>`, `<|video|>`;
//! - a turn ends `<turn|>\n`, except a model turn continued by the next message, a tool call
//!   left without its result (which ends `<|tool_response>`, for the result to follow), and
//!   tool results that end the conversation with no content after them.

pub mod image;
#[cfg(feature = "litert")]
pub mod litert;

use crate::causal_lm::Input;
use crate::chat::{Content, Conversation, Message, Part, Role, Tool};
use crate::models::py;
use crate::tokenizer::TokenId;
use serde_json::{Map, Value};
use std::sync::Arc;

/// The string quote of Gemma 4's tool syntax.
const QUOTE: &str = "<|\"|>";

/// What the template refuses, or a tool declaration this renderer cannot write the way the
/// template would.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Gemma 4 chat format: {}", self.0)
    }
}

impl std::error::Error for Error {}

/// `<|image>`: where an image's soft tokens begin.
pub const BEGIN_IMAGE: TokenId = 255_999;
/// `<|image|>`: what [`render`] writes for an image part, and the token each soft token
/// stands for.
pub const IMAGE: TokenId = 258_880;
/// `<image|>`: where an image's soft tokens end.
pub const END_IMAGE: TokenId = 258_882;

/// A rendered and tokenized prompt with each `<|image|>` (one per image part, as [`render`]
/// writes them) expanded as transformers' `Gemma4Processor` does: `<|image>`, the image's soft
/// tokens, `<image|>`, with nothing around them. `images` gives each image's soft-token
/// embeddings, in order.
pub fn expand_images(tokens: &[TokenId], images: &[Vec<Arc<[f32]>>]) -> Result<Vec<Input>, Error> {
    let placeholders = tokens.iter().filter(|&&t| t == IMAGE).count();
    if placeholders != images.len() {
        return Err(Error(format!(
            "{placeholders} image parts in the prompt, {} images given",
            images.len()
        )));
    }
    let mut images = images.iter();
    let mut out = Vec::with_capacity(tokens.len() + images.len() * 2);
    for &t in tokens {
        if t != IMAGE {
            out.push(Input::Token(t));
            continue;
        }
        let image = images.next().expect("counted");
        out.push(Input::Token(BEGIN_IMAGE));
        out.extend(image.iter().map(|e| Input::Embedding(e.clone())));
        out.push(Input::Token(END_IMAGE));
    }
    Ok(out)
}

/// Writes `conversation` in Gemma 4's chat format, `<bos>` first.
pub fn render(conversation: &Conversation) -> Result<String, Error> {
    let Conversation {
        messages,
        tools,
        add_generation_prompt,
        enable_thinking,
        preserve_thinking,
    } = conversation;
    let mut out = String::from("<bos>");
    let mut prev_type: Option<&str> = None;
    let mut prev_non_tool_role: Option<&Role> = None;

    let first_is_system = messages
        .first()
        .is_some_and(|m| matches!(m.role, Role::System | Role::Developer));
    let mut rest: &[Message] = messages;
    if *enable_thinking || !tools.is_empty() || first_is_system {
        out.push_str("<|turn>system\n");
        if *enable_thinking {
            out.push_str("<|think|>\n");
            prev_type = Some("think");
        }
        if first_is_system {
            match &messages[0].content {
                Content::Text(t) => out.push_str(py::strip(t)),
                Content::Parts(parts) => {
                    for part in parts {
                        let text = match part {
                            Part::Text(t) => t.as_str(),
                            _ => "",
                        };
                        out.push_str(py::strip(text));
                        out.push(' ');
                    }
                }
                Content::None => {}
            }
            rest = &messages[1..];
        }
        if !tools.is_empty() {
            for tool in tools {
                out.push_str("<|tool>");
                out.push_str(py::strip(&declaration(tool)?));
                out.push_str("<tool|>");
            }
            prev_type = Some("tool");
        }
        out.push_str("<turn|>\n");
    }

    let last_user = rest.iter().rposition(|m| m.role == Role::User);
    for (i, message) in rest.iter().enumerate() {
        if message.role == Role::Tool {
            continue;
        }
        prev_type = None;
        let role = match message.role {
            Role::Assistant => "model",
            ref other => other.as_str(),
        };
        let continues_model_turn = role == "model" && prev_non_tool_role == Some(&Role::Assistant);
        if !continues_model_turn {
            out.push_str("<|turn>");
            out.push_str(role);
            out.push('\n');
        }

        let after_last_user = last_user.is_none_or(|u| i > u);
        let thinking_gate = after_last_user || (*preserve_thinking && !message.tool_calls.is_empty());
        if let Some(thinking) = message.reasoning.as_deref().filter(|t| !t.is_empty())
            && thinking_gate
        {
            out.push_str("<|channel>thought\n");
            out.push_str(thinking);
            out.push_str("\n<channel|>");
        }

        for call in &message.tool_calls {
            out.push_str("<|tool_call>call:");
            out.push_str(&call.name);
            out.push('{');
            if let Some(arguments) = &call.arguments {
                out.push_str(&arguments_of(arguments, false)?);
            }
            out.push_str("}<tool_call|>");
        }
        if !message.tool_calls.is_empty() {
            prev_type = Some("tool_call");
        }

        let mut wrote_responses = false;
        if !message.tool_responses.is_empty() {
            for r in &message.tool_responses {
                let name = r.name.as_deref().filter(|n| !n.is_empty()).unwrap_or("unknown");
                out.push_str(&tool_response(name, &r.response)?);
                wrote_responses = true;
                prev_type = Some("tool_response");
            }
        } else if !message.tool_calls.is_empty() {
            // The tool messages right after this one are its results.
            for follow in rest[i + 1..].iter().take_while(|m| m.role == Role::Tool) {
                // A result is named by the call whose id it answers. With no ids, every call
                // "matches", and the last one's name is used, as the template does.
                let mut name = follow
                    .name
                    .clone()
                    .filter(|n| !n.is_empty())
                    .unwrap_or_else(|| "unknown".into());
                for call in &message.tool_calls {
                    if call.id == follow.tool_call_id {
                        name = call.name.clone();
                    }
                }
                match &follow.content {
                    Content::Text(t) => out.push_str(&tool_response(&name, &Value::String(t.clone()))?),
                    Content::Parts(parts) => {
                        let text: String = parts
                            .iter()
                            .filter_map(|p| match p {
                                Part::Text(t) => Some(t.as_str()),
                                _ => None,
                            })
                            .collect();
                        out.push_str(&tool_response(&name, &Value::String(text))?);
                        for part in parts {
                            out.push_str(placeholder(part));
                        }
                    }
                    Content::None => out.push_str(&tool_response(&name, &Value::Null)?),
                }
                wrote_responses = true;
                prev_type = Some("tool_response");
            }
        }

        let content = match &message.content {
            Content::Text(t) => text_of(role, t),
            Content::Parts(parts) => parts
                .iter()
                .map(|p| match p {
                    Part::Text(t) => text_of(role, t),
                    media => placeholder(media).to_string(),
                })
                .collect(),
            Content::None => String::new(),
        };
        out.push_str(&content);
        let has_content = !py::strip(&content).is_empty();

        let next_non_tool = rest[i + 1..].iter().find(|m| m.role != Role::Tool);
        let continues_into_next = role == "model"
            && next_non_tool.is_some_and(|m| m.role == Role::Assistant)
            && (message.tool_calls.is_empty() || wrote_responses);
        if prev_type == Some("tool_call") && !wrote_responses {
            out.push_str("<|tool_response>");
        } else if continues_into_next {
        } else if !(wrote_responses && !has_content && next_non_tool.is_none()) {
            out.push_str("<turn|>\n");
        }
        prev_non_tool_role = Some(&message.role);
    }

    if *add_generation_prompt {
        match prev_type {
            Some("tool_response") if *enable_thinking => out.push_str("<|channel>thought\n"),
            Some("tool_response" | "tool_call") => {}
            _ => out.push_str("<|turn>model\n"),
        }
    }
    Ok(out)
}

fn placeholder(part: &Part) -> &'static str {
    match part {
        Part::Image => "<|image|>",
        Part::Audio => "<|audio|>",
        Part::Video => "<|video|>",
        Part::Text(_) => "",
    }
}

/// A message's text: a model's with its thinking cut out, every role's trimmed.
fn text_of(role: &str, text: &str) -> String {
    if role == "model" {
        strip_thinking(text)
    } else {
        py::strip(text).to_string()
    }
}

/// Removes every `<|channel>…<channel|>` span, then trims.
fn strip_thinking(text: &str) -> String {
    let mut result = String::new();
    for part in text.split("<channel|>") {
        match part.split_once("<|channel>") {
            Some((before, _)) => result.push_str(before),
            None => result.push_str(part),
        }
    }
    py::strip(&result).to_string()
}

/// `key:value,…` for a call's arguments: keys sorted, unquoted.
fn arguments_of(arguments: &Map<String, Value>, escape_keys: bool) -> Result<String, Error> {
    let mut out = String::new();
    for (n, (key, value)) in py::dictsort(arguments).into_iter().enumerate() {
        if n > 0 {
            out.push(',');
        }
        out.push_str(key);
        out.push(':');
        out.push_str(&argument(value, escape_keys));
    }
    Ok(out)
}

/// The template's `format_argument`: a JSON value in Gemma 4's tool syntax.
fn argument(value: &Value, escape_keys: bool) -> String {
    match value {
        Value::Null => "null".into(),
        Value::String(s) => format!("{QUOTE}{s}{QUOTE}"),
        Value::Bool(b) => b.to_string(),
        Value::Object(map) => {
            let items: Vec<String> = py::dictsort(map)
                .into_iter()
                .map(|(k, v)| {
                    let key = if escape_keys {
                        format!("{QUOTE}{k}{QUOTE}")
                    } else {
                        k.clone()
                    };
                    format!("{key}:{}", argument(v, escape_keys))
                })
                .collect();
            format!("{{{}}}", items.join(","))
        }
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(|v| argument(v, escape_keys)).collect();
            format!("[{}]", items.join(","))
        }
        Value::Number(n) => py::number(n),
    }
}

/// `<|tool_response>response:{name}{…}<tool_response|>`.
fn tool_response(name: &str, response: &Value) -> Result<String, Error> {
    let body = match response {
        Value::Object(map) => arguments_of(map, false)?,
        other => format!("value:{}", argument(other, false)),
    };
    Ok(format!("<|tool_response>response:{name}{{{body}}}<tool_response|>"))
}

/// Jinja's truthiness of a JSON value.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
    }
}

/// A string field, as the template writes it (`''` where absent).
fn string_of<'a>(v: Option<&'a Value>, what: &str) -> Result<&'a str, Error> {
    match v {
        None | Some(Value::Null) => Ok(""),
        Some(Value::String(s)) => Ok(s),
        Some(other) => Err(Error(format!("{what} {other} is not a string"))),
    }
}

/// A schema's `type`, upper-cased (`''` where absent).
fn type_of(schema: &Value) -> Result<String, Error> {
    string_of(schema.get("type"), "a schema type").map(py::upper)
}

/// `[<|"|>a<|"|>,…]` for a `required` list.
fn quoted_list(v: &Value) -> Result<String, Error> {
    let items = v
        .as_array()
        .ok_or_else(|| Error(format!("required {v} is not a list")))?;
    let items: Result<Vec<String>, Error> = items
        .iter()
        .map(|i| string_of(Some(i), "a required entry").map(|s| format!("{QUOTE}{s}{QUOTE}")))
        .collect();
    Ok(format!("[{}]", items?.join(",")))
}

/// The template's `format_function_declaration`.
fn declaration(tool: &Tool) -> Result<String, Error> {
    let function = tool
        .get("function")
        .ok_or_else(|| Error(format!("tool {tool} has no function")))?;
    let mut out = format!(
        "declaration:{}{{description:{QUOTE}{}{QUOTE}",
        string_of(function.get("name"), "a tool name")?,
        string_of(function.get("description"), "a tool description")?,
    );
    if let Some(params) = function.get("parameters").filter(|p| truthy(Some(p))) {
        out.push_str(",parameters:{");
        if let Some(props) = params.get("properties").filter(|p| truthy(Some(p))) {
            let props = props
                .as_object()
                .ok_or_else(|| Error("parameters.properties is not an object".into()))?;
            out.push_str("properties:{");
            out.push_str(&parameters(props, false)?);
            out.push_str("},");
        }
        if let Some(required) = params.get("required").filter(|r| truthy(Some(r))) {
            out.push_str("required:");
            out.push_str(&quoted_list(required)?);
            out.push(',');
        }
        // Without a type, the template never closes `parameters:{`; neither does this.
        if truthy(params.get("type")) {
            out.push_str(&format!("type:{QUOTE}{}{QUOTE}}}", type_of(params)?));
        }
    }
    if let Some(response) = function.get("response") {
        out.push_str(",response:{");
        if truthy(response.get("description")) {
            out.push_str(&format!(
                "description:{QUOTE}{}{QUOTE},",
                string_of(response.get("description"), "a response description")?
            ));
        }
        if type_of(response)? == "OBJECT" {
            out.push_str(&format!("type:{QUOTE}OBJECT{QUOTE}}}"));
        }
    }
    out.push('}');
    Ok(out)
}

/// The template's `format_parameters`: each property as `name:{description,…,type}`.
fn parameters(properties: &Map<String, Value>, filter_keys: bool) -> Result<String, Error> {
    const STANDARD_KEYS: [&str; 5] = ["description", "type", "properties", "required", "nullable"];
    let mut out = String::new();
    let mut first = true;
    for (key, value) in py::dictsort(properties) {
        if filter_keys && STANDARD_KEYS.contains(&key.as_str()) {
            continue;
        }
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str(key);
        out.push_str(":{");
        let mut comma = false;
        if truthy(value.get("description")) {
            out.push_str(&format!(
                "description:{QUOTE}{}{QUOTE}",
                string_of(value.get("description"), "a description")?
            ));
            comma = true;
        }
        // A comma before each part but the first.
        let mut sep = |out: &mut String| {
            if comma {
                out.push(',');
            }
            comma = true;
        };
        let ty = type_of(value)?;
        if ty == "STRING" {
            if truthy(value.get("enum")) {
                sep(&mut out);
                out.push_str("enum:");
                out.push_str(&argument(&value["enum"], true));
            }
        } else if ty == "ARRAY"
            && let Some(items) = value.get("items").and_then(Value::as_object).filter(|i| !i.is_empty())
        {
            sep(&mut out);
            out.push_str("items:{");
            let mut first_item = true;
            for (item_key, item_value) in py::dictsort(items) {
                if item_value.is_null() {
                    continue;
                }
                if !first_item {
                    out.push(',');
                }
                first_item = false;
                match item_key.as_str() {
                    "properties" => {
                        out.push_str("properties:{");
                        if let Some(map) = item_value.as_object() {
                            out.push_str(&parameters(map, false)?);
                        }
                        out.push('}');
                    }
                    "required" => {
                        out.push_str("required:");
                        out.push_str(&quoted_list(item_value)?);
                    }
                    "type" => {
                        out.push_str("type:");
                        let upper = match item_value {
                            Value::String(s) => Value::String(py::upper(s)),
                            Value::Array(types) => Value::Array(
                                types
                                    .iter()
                                    .map(|t| string_of(Some(t), "an item type").map(|s| Value::String(py::upper(s))))
                                    .collect::<Result<_, _>>()?,
                            ),
                            other => {
                                return Err(Error(format!("items type {other} is neither a string nor a list")));
                            }
                        };
                        out.push_str(&argument(&upper, true));
                    }
                    _ => {
                        out.push_str(item_key);
                        out.push(':');
                        out.push_str(&argument(item_value, true));
                    }
                }
            }
            out.push('}');
        }
        if truthy(value.get("nullable")) {
            sep(&mut out);
            out.push_str("nullable:true");
        }
        if ty == "OBJECT" {
            match value.get("properties").and_then(Value::as_object) {
                Some(props) => {
                    sep(&mut out);
                    out.push_str("properties:{");
                    out.push_str(&parameters(props, false)?);
                    out.push('}');
                }
                None => {
                    let map = value
                        .as_object()
                        .ok_or_else(|| Error(format!("property {key} is not an object")))?;
                    sep(&mut out);
                    out.push_str("properties:{");
                    out.push_str(&parameters(map, true)?);
                    out.push('}');
                }
            }
            if truthy(value.get("required")) {
                sep(&mut out);
                out.push_str("required:");
                out.push_str(&quoted_list(&value["required"])?);
            }
        }
        sep(&mut out);
        out.push_str(&format!("type:{QUOTE}{ty}{QUOTE}}}"));
    }
    Ok(out)
}
