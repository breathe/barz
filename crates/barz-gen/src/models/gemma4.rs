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

pub mod audio;
pub mod detection;
pub mod grammar;
pub mod image;
#[cfg(feature = "litert")]
pub mod litert;
#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub mod mlx;

pub use grammar::ToolGrammar;

use crate::causal_lm::Input;
use crate::chat::{Content, Conversation, Message, Part, Role, Tool, ToolCall};
use crate::models::py;
use crate::tokenizer::{TokenId, Tokenizer};
use serde_json::{Map, Value};
use std::ops::Range;
use std::path::Path;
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
/// `<|audio>`: where an audio clip's soft tokens begin.
pub const BEGIN_AUDIO: TokenId = 256_000;
/// `<|audio|>`: what [`render`] writes for an audio part, and the token each soft token
/// stands for.
pub const AUDIO: TokenId = 258_881;
/// `<audio|>`: where an audio clip's soft tokens end (`eoa_token_index` in `config.json`).
pub const END_AUDIO: TokenId = 258_883;

/// Gemma 4's control and media token pieces, shared by both Hugging Face and SentencePiece
/// tokenizers when encoding plain spans ([`Tokenizer::encode_with_plain_spans`]).
pub const CONTROL_PIECES: &[&str] = &[
    "<pad>",
    "<eos>",
    "<bos>",
    "<unk>",
    "<mask>",
    "<|tool>",
    "<tool|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<|\"|>",
    "<|think|>",
    "<|channel>",
    "<channel|>",
    "<|turn>",
    "<turn|>",
    "<|image>",
    "<|audio>",
    "<|image|>",
    "<|audio|>",
    "<image|>",
    "<audio|>",
    "<|video|>",
];

/// A rendered and tokenized prompt with each `<|image|>` and `<|audio|>` placeholder
/// expanded as transformers' `Gemma4Processor` / `Gemma4UnifiedProcessor` does:
/// - `<|image|>` → `<|image>`, the image's [`Input::Embedding`] soft tokens, `<image|>`
/// - `<|audio|>` → `<|audio>`, the audio clip's [`Input::CausalEmbedding`] soft tokens, `<audio|>`
pub fn expand_media(
    tokens: &[TokenId],
    images: &[Vec<Arc<[f32]>>],
    audios: &[Vec<Arc<[f32]>>],
) -> Result<Vec<Input>, Error> {
    let image_placeholders = tokens.iter().filter(|&&t| t == IMAGE).count();
    if image_placeholders != images.len() {
        return Err(Error(format!(
            "{image_placeholders} image parts in the prompt, {} images given",
            images.len()
        )));
    }
    let audio_placeholders = tokens.iter().filter(|&&t| t == AUDIO).count();
    if audio_placeholders != audios.len() {
        return Err(Error(format!(
            "{audio_placeholders} audio parts in the prompt, {} audio clips given",
            audios.len()
        )));
    }
    let mut images = images.iter();
    let mut audios = audios.iter();
    let mut out = Vec::with_capacity(tokens.len() + (images.len() + audios.len()) * 2);
    for &t in tokens {
        if t == IMAGE {
            let image = images.next().expect("counted");
            out.push(Input::Token(BEGIN_IMAGE));
            out.extend(image.iter().map(|e| Input::Embedding(e.clone(), None)));
            out.push(Input::Token(END_IMAGE));
        } else if t == AUDIO {
            let audio = audios.next().expect("counted");
            out.push(Input::Token(BEGIN_AUDIO));
            out.extend(audio.iter().map(|e| Input::CausalEmbedding(e.clone())));
            out.push(Input::Token(END_AUDIO));
        } else {
            out.push(Input::Token(t));
        }
    }
    Ok(out)
}

/// Expands `<|image|>` placeholders when no audio parts are present ([`expand_media`]).
pub fn expand_images(tokens: &[TokenId], images: &[Vec<Arc<[f32]>>]) -> Result<Vec<Input>, Error> {
    expand_media(tokens, images, &[])
}

/// Expands `<|audio|>` placeholders when no image parts are present ([`expand_media`]).
pub fn expand_audio(tokens: &[TokenId], audios: &[Vec<Arc<[f32]>>]) -> Result<Vec<Input>, Error> {
    expand_media(tokens, &[], audios)
}

/// A rendered Gemma 4 prompt together with the byte ranges in [`text`](Self::text) that came
/// from untrusted content (user text, retrieved passages, tool results, and text-rendered
/// assistant turns, thinking, and tool-call arguments).
///
/// System/developer text and tool declarations stay outside `plain_spans` (trusted): an
/// application that pastes untrusted text into its system prompt gets no protection there.
/// Tokenizing with [`Tokenizer::encode_with_plain_spans`] prevents untrusted text from
/// forging control or media token ids; it does not prevent plain text from persuading the
/// model, nor does it alter canonical template string checks such as stripping
/// `<|channel>…<channel|>` spans from past model text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rendered {
    pub text: String,
    pub plain_spans: Vec<Range<usize>>,
}

impl Rendered {
    fn new(prefix: &str) -> Self {
        Rendered {
            text: String::from(prefix),
            plain_spans: Vec::new(),
        }
    }

    fn push_trusted(&mut self, s: &str) {
        self.text.push_str(s);
    }

    fn push_plain(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(s);
        let end = self.text.len();
        if let Some(last) = self.plain_spans.last_mut()
            && last.end == start
        {
            last.end = end;
        } else {
            self.plain_spans.push(start..end);
        }
    }

    fn push(&mut self, s: &str, plain: bool) {
        if plain {
            self.push_plain(s);
        } else {
            self.push_trusted(s);
        }
    }
}

/// Per-model rendering differences read from a Gemma 4 model's own `chat_template.jinja`
/// (or `tokenizer_config.json`), never guessed from model size.
///
/// The default matches Gemma 4 E2B/E4B's canonical template (`close_empty_thought: false`);
/// Gemma 4 12B's `chat_template.jinja` emits `<|channel>thought\n<channel|>` right after
/// `<|turn>model\n` when `add_generation_prompt && !enable_thinking`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RenderOptions {
    /// Emit `<|channel>thought\n<channel|>` immediately after `<|turn>model\n` when
    /// `add_generation_prompt` is true and `enable_thinking` is false.
    pub close_empty_thought: bool,
}

impl RenderOptions {
    /// Reads the rendering options from a Gemma 4 Jinja chat template string.
    pub fn from_template(template: &str) -> Result<Self, Error> {
        let Some(pos) = template.rfind("add_generation_prompt") else {
            return Err(Error(
                "chat template does not contain an `add_generation_prompt` section".into(),
            ));
        };
        let tail = &template[pos..];
        if !tail.contains("<|turn>model") {
            return Err(Error(
                "chat template's `add_generation_prompt` section does not open `<|turn>model`".into(),
            ));
        }
        let has_empty_thought_header =
            tail.contains("<|channel>thought\\n<channel|>") || tail.contains("<|channel>thought\n<channel|>");
        let close_empty_thought = tail.contains("not enable_thinking") && has_empty_thought_header;
        Ok(RenderOptions { close_empty_thought })
    }

    /// Reads the rendering options from a Hugging Face / MLX model directory's
    /// `chat_template.jinja` (falling back to `tokenizer_config.json`'s `chat_template`).
    pub fn from_dir(dir: &Path) -> Result<Self, Error> {
        let jinja = dir.join("chat_template.jinja");
        if jinja.is_file() {
            let text = std::fs::read_to_string(&jinja).map_err(|e| Error(format!("{}: {e}", jinja.display())))?;
            return Self::from_template(&text);
        }
        let tok_cfg = dir.join("tokenizer_config.json");
        if tok_cfg.is_file() {
            let text = std::fs::read_to_string(&tok_cfg).map_err(|e| Error(format!("{}: {e}", tok_cfg.display())))?;
            let json: Value = serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", tok_cfg.display())))?;
            if let Some(template) = json.get("chat_template").and_then(Value::as_str) {
                return Self::from_template(template);
            }
        }
        Err(Error(format!(
            "{}: neither chat_template.jinja nor tokenizer_config.json chat_template found",
            dir.display()
        )))
    }
}

/// Writes `conversation` in Gemma 4's chat format, `<bos>` first, with default (E2B/E4B)
/// template options.
pub fn render(conversation: &Conversation) -> Result<String, Error> {
    render_with_options(conversation, RenderOptions::default())
}

/// Writes `conversation` in Gemma 4's chat format, `<bos>` first, using `options` read from
/// the loaded model's chat template ([`RenderOptions::from_dir`]).
pub fn render_with_options(conversation: &Conversation, options: RenderOptions) -> Result<String, Error> {
    render_with_spans_options(conversation, options).map(|r| r.text)
}

/// Writes `conversation` in Gemma 4's chat format together with the byte spans of untrusted
/// content for [`Tokenizer::encode_with_plain_spans`], with default (E2B/E4B) template options.
///
/// System/developer prose and tool declarations remain outside `plain_spans` (trusted); an
/// application that pastes untrusted text into its system prompt gets no protection there.
pub fn render_with_spans(conversation: &Conversation) -> Result<Rendered, Error> {
    render_with_spans_options(conversation, RenderOptions::default())
}

/// [`render_with_spans`] with explicit [`RenderOptions`] read from the loaded model's template.
pub fn render_with_spans_options(conversation: &Conversation, options: RenderOptions) -> Result<Rendered, Error> {
    let Conversation {
        messages,
        tools,
        add_generation_prompt,
        enable_thinking,
        preserve_thinking,
        // Gemma 4 thinks or does not: it has no degrees.
        effort: _,
    } = conversation;
    let mut out = Rendered::new("<bos>");
    let mut prev_type: Option<&str> = None;
    let mut prev_non_tool_role: Option<&Role> = None;

    let first_is_system = messages
        .first()
        .is_some_and(|m| matches!(m.role, Role::System | Role::Developer));
    let mut rest: &[Message] = messages;
    if *enable_thinking || !tools.is_empty() || first_is_system {
        out.push_trusted("<|turn>system\n");
        if *enable_thinking {
            out.push_trusted("<|think|>\n");
            prev_type = Some("think");
        }
        if first_is_system {
            match &messages[0].content {
                Content::Text(t) => out.push_trusted(py::strip(t)),
                Content::Parts(parts) => {
                    for part in parts.iter().filter(|p| !matches!(p, Part::Ephemeral(_))) {
                        let text = match part {
                            Part::Text(t) => t.as_str(),
                            _ => "",
                        };
                        out.push_trusted(py::strip(text));
                        out.push_trusted(" ");
                    }
                    for part in parts {
                        if let Part::Ephemeral(t) = part {
                            out.push_plain(py::strip(t));
                            out.push_trusted(" ");
                        }
                    }
                }
                Content::None => {}
            }
            rest = &messages[1..];
        }
        if !tools.is_empty() {
            for tool in tools {
                out.push_trusted("<|tool>");
                out.push_trusted(py::strip(&declaration(tool)?));
                out.push_trusted("<tool|>");
            }
            prev_type = Some("tool");
        }
        out.push_trusted("<turn|>\n");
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
        let plain_content = !matches!(message.role, Role::System | Role::Developer);
        let continues_model_turn = role == "model" && prev_non_tool_role == Some(&Role::Assistant);
        if !continues_model_turn {
            out.push_trusted("<|turn>");
            out.push_trusted(role);
            out.push_trusted("\n");
        }

        let after_last_user = last_user.is_none_or(|u| i > u);
        let thinking_gate = after_last_user || (*preserve_thinking && !message.tool_calls.is_empty());
        if let Some(thinking) = message.reasoning.as_deref().filter(|t| !t.is_empty())
            && thinking_gate
        {
            out.push_trusted("<|channel>thought\n");
            out.push_plain(thinking);
            out.push_trusted("\n<channel|>");
        }

        for call in &message.tool_calls {
            out.push_trusted("<|tool_call>call:");
            out.push_plain(&call.name);
            out.push_trusted("{");
            if let Some(arguments) = &call.arguments {
                write_arguments(&mut out, arguments, false);
            }
            out.push_trusted("}<tool_call|>");
        }
        if !message.tool_calls.is_empty() {
            prev_type = Some("tool_call");
        }

        let mut wrote_responses = false;
        if !message.tool_responses.is_empty() {
            for r in &message.tool_responses {
                let name = r.name.as_deref().filter(|n| !n.is_empty()).unwrap_or("unknown");
                write_tool_response(&mut out, name, &r.response);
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
                    Content::Text(t) => write_tool_response(&mut out, &name, &Value::String(t.clone())),
                    Content::Parts(parts) => {
                        let mut text: String = parts
                            .iter()
                            .filter_map(|p| match p {
                                Part::Text(t) => Some(t.as_str()),
                                _ => None,
                            })
                            .collect();
                        for part in parts {
                            if let Part::Ephemeral(t) = part
                                && !t.is_empty()
                            {
                                if !text.is_empty() {
                                    text.push_str("\n\n");
                                }
                                text.push_str(t);
                            }
                        }
                        write_tool_response(&mut out, &name, &Value::String(text));
                        for part in parts {
                            out.push_trusted(placeholder(part));
                        }
                    }
                    Content::None => write_tool_response(&mut out, &name, &Value::Null),
                }
                wrote_responses = true;
                prev_type = Some("tool_response");
            }
        }

        let content_start = out.text.len();
        match &message.content {
            Content::Text(t) => out.push(&text_of(role, t), plain_content),
            Content::Parts(parts) => {
                for part in parts {
                    match part {
                        Part::Text(t) => out.push(&text_of(role, t), plain_content),
                        Part::Ephemeral(_) => {}
                        media => out.push_trusted(placeholder(media)),
                    }
                }
                for part in parts {
                    if let Part::Ephemeral(t) = part {
                        let piece = text_of(role, t);
                        if !piece.is_empty() {
                            if out.text.len() > content_start {
                                out.push_trusted("\n\n");
                            }
                            out.push_plain(&piece);
                        }
                    }
                }
            }
            Content::None => {}
        }
        let has_content = !py::strip(&out.text[content_start..]).is_empty();

        let next_non_tool = rest[i + 1..].iter().find(|m| m.role != Role::Tool);
        let continues_into_next = role == "model"
            && next_non_tool.is_some_and(|m| m.role == Role::Assistant)
            && (message.tool_calls.is_empty() || wrote_responses);
        if prev_type == Some("tool_call") && !wrote_responses {
            out.push_trusted("<|tool_response>");
        } else if continues_into_next {
        } else if !(wrote_responses && !has_content && next_non_tool.is_none()) {
            out.push_trusted("<turn|>\n");
        }
        prev_non_tool_role = Some(&message.role);
    }

    if *add_generation_prompt {
        match prev_type {
            Some("tool_response") if *enable_thinking => out.push_trusted("<|channel>thought\n"),
            Some("tool_response" | "tool_call") => {}
            _ => {
                out.push_trusted("<|turn>model\n");
                if options.close_empty_thought && !*enable_thinking {
                    out.push_trusted("<|channel>thought\n<channel|>");
                }
            }
        }
    }
    Ok(out)
}

/// Renders and tokenizes `conversation` with Gemma 4's control and media pieces blocked
/// inside untrusted content spans ([`render_with_spans`]), with default (E2B/E4B) options.
///
/// System/developer text and tool declarations stay outside `plain_spans` (trusted).
pub fn prompt(conversation: &Conversation, tokenizer: &Tokenizer) -> Result<Vec<TokenId>, Error> {
    prompt_with_options(conversation, tokenizer, RenderOptions::default())
}

/// [`prompt`] with explicit [`RenderOptions`] read from the loaded model's chat template.
pub fn prompt_with_options(
    conversation: &Conversation,
    tokenizer: &Tokenizer,
    options: RenderOptions,
) -> Result<Vec<TokenId>, Error> {
    let rendered = render_with_spans_options(conversation, options)?;
    Ok(tokenizer.encode_with_plain_spans(&rendered.text, &rendered.plain_spans, CONTROL_PIECES))
}

fn placeholder(part: &Part) -> &'static str {
    match part {
        Part::Image => "<|image|>",
        Part::Audio => "<|audio|>",
        Part::Video => "<|video|>",
        Part::Text(_) | Part::Ephemeral(_) => "",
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

/// `key:value,…` for a call's arguments or a response object: keys sorted, unquoted, with
/// keys and string leaves marked plain while template punctuation and `<|"|>` delimiters stay
/// trusted.
fn write_arguments(out: &mut Rendered, arguments: &Map<String, Value>, escape_keys: bool) {
    for (n, (key, value)) in py::dictsort(arguments).into_iter().enumerate() {
        if n > 0 {
            out.push_trusted(",");
        }
        out.push_plain(key);
        out.push_trusted(":");
        write_argument(out, value, escape_keys);
    }
}

/// The template's `format_argument` writing into `out`, marking keys and string leaves plain
/// while keeping `{`, `}`, `[`, `]`, `,`, `:` and `<|"|>` delimiters trusted.
fn write_argument(out: &mut Rendered, value: &Value, escape_keys: bool) {
    match value {
        Value::Null => out.push_trusted("null"),
        Value::String(s) => {
            out.push_trusted(QUOTE);
            out.push_plain(s);
            out.push_trusted(QUOTE);
        }
        Value::Bool(b) => out.push_trusted(if *b { "true" } else { "false" }),
        Value::Object(map) => {
            out.push_trusted("{");
            for (n, (k, v)) in py::dictsort(map).into_iter().enumerate() {
                if n > 0 {
                    out.push_trusted(",");
                }
                if escape_keys {
                    out.push_trusted(QUOTE);
                    out.push_plain(k);
                    out.push_trusted(QUOTE);
                } else {
                    out.push_plain(k);
                }
                out.push_trusted(":");
                write_argument(out, v, escape_keys);
            }
            out.push_trusted("}");
        }
        Value::Array(items) => {
            out.push_trusted("[");
            for (n, v) in items.iter().enumerate() {
                if n > 0 {
                    out.push_trusted(",");
                }
                write_argument(out, v, escape_keys);
            }
            out.push_trusted("]");
        }
        Value::Number(n) => out.push_trusted(&py::number(n)),
    }
}

/// The template's `format_argument` for trusted schema declarations.
fn argument(value: &Value, escape_keys: bool) -> String {
    let mut out = Rendered::new("");
    write_argument(&mut out, value, escape_keys);
    out.text
}

/// `<|tool_response>response:{name}{…}<tool_response|>`, marking `name` and payload keys /
/// string leaves plain while keeping template syntax and `<|"|>` delimiters trusted.
fn write_tool_response(out: &mut Rendered, name: &str, response: &Value) {
    out.push_trusted("<|tool_response>response:");
    out.push_plain(name);
    out.push_trusted("{");
    match response {
        Value::Object(map) => write_arguments(out, map, false),
        other => {
            out.push_trusted("value:");
            write_argument(out, other, false);
        }
    }
    out.push_trusted("}<tool_response|>");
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

/// What the model wrote in one turn: its text, its thinking, and the tools it called.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Response {
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// Reads what the model generated in a turn, the inverse of how [`render`] writes an
/// assistant message: thinking in `<|channel>thought\n…\n<channel|>`, each call as
/// `<|tool_call>call:{name}{key:value,…}<tool_call|>` (strings in `<|"|>` quotes, numbers,
/// `true`, `false`, `null`, `{…}`, `[…]`), the rest the content, trimmed. A trailing
/// `<turn|>`, `<|tool_response>` or `<eos>` (where the model stopped) is dropped: left in,
/// a turn that is only `<eos>` would be kept as the model's words and shown to it again.
/// Thinking the model did not close (it ran out of tokens) is thinking to its end.
pub fn parse_response(text: &str) -> Result<Response, Error> {
    let mut rest = text.trim_end();
    for end in ["<eos>", "<turn|>", "<|tool_response>"] {
        rest = rest.strip_suffix(end).unwrap_or(rest).trim_end();
    }
    let mut content = String::new();
    let mut reasoning = None;
    let mut tool_calls = Vec::new();
    while !rest.is_empty() {
        let thought = rest.find("<|channel>thought\n");
        let call = rest.find("<|tool_call>call:");
        match (thought, call) {
            (Some(t), c) if c.is_none_or(|c| t < c) => {
                content.push_str(&rest[..t]);
                let body = &rest[t + "<|channel>thought\n".len()..];
                let (thinking, after) = match body.find("<channel|>") {
                    Some(end) => (&body[..end], &body[end + "<channel|>".len()..]),
                    None => (body, ""),
                };
                reasoning = Some(thinking.trim_end_matches('\n').to_string());
                rest = after;
            }
            (_, Some(c)) => {
                content.push_str(&rest[..c]);
                let body = &rest[c + "<|tool_call>call:".len()..];
                let open = body
                    .find('{')
                    .ok_or_else(|| Error(format!("a tool call without arguments: {body:?}")))?;
                let name = body[..open].to_string();
                let mut parser = Arguments { text: &body[open..] };
                let arguments = parser.object(false)?;
                let after = parser
                    .text
                    .strip_prefix("<tool_call|>")
                    .ok_or_else(|| Error(format!("a tool call to {name} without its <tool_call|>")))?;
                tool_calls.push(ToolCall {
                    id: None,
                    name,
                    arguments: Some(arguments),
                });
                rest = after;
            }
            _ => {
                content.push_str(rest);
                rest = "";
            }
        }
    }
    Ok(Response {
        content: content.trim().to_string(),
        reasoning,
        tool_calls,
    })
}

/// A cursor over Gemma 4's tool-argument syntax.
struct Arguments<'a> {
    text: &'a str,
}

impl Arguments<'_> {
    fn eat(&mut self, s: &str) -> bool {
        match self.text.strip_prefix(s) {
            Some(rest) => {
                self.text = rest;
                true
            }
            None => false,
        }
    }

    fn expect(&mut self, s: &str) -> Result<(), Error> {
        if self.eat(s) {
            Ok(())
        } else {
            Err(Error(format!("expected {s:?} in tool arguments at {:?}", self.text)))
        }
    }

    /// A `<|"|>`-quoted string.
    fn string(&mut self) -> Result<String, Error> {
        self.expect(QUOTE)?;
        let end = self
            .text
            .find(QUOTE)
            .ok_or_else(|| Error("an unterminated string in tool arguments".into()))?;
        let s = self.text[..end].to_string();
        self.text = &self.text[end + QUOTE.len()..];
        Ok(s)
    }

    /// `{key:value,…}`, keys bare (the top level, and nested objects of calls) or quoted.
    fn object(&mut self, quoted_keys: bool) -> Result<Map<String, Value>, Error> {
        self.expect("{")?;
        let mut map = Map::new();
        if self.eat("}") {
            return Ok(map);
        }
        loop {
            let key = if self.text.starts_with(QUOTE) || quoted_keys {
                self.string()?
            } else {
                let end = self
                    .text
                    .find(':')
                    .ok_or_else(|| Error(format!("a key without its value at {:?}", self.text)))?;
                let key = self.text[..end].to_string();
                self.text = &self.text[end..];
                key
            };
            self.expect(":")?;
            let value = self.value()?;
            map.insert(key, value);
            if self.eat("}") {
                return Ok(map);
            }
            self.expect(",")?;
        }
    }

    fn value(&mut self) -> Result<Value, Error> {
        if self.text.starts_with(QUOTE) {
            return Ok(Value::String(self.string()?));
        }
        if self.text.starts_with('{') {
            return Ok(Value::Object(self.object(false)?));
        }
        if self.eat("[") {
            let mut items = Vec::new();
            if self.eat("]") {
                return Ok(Value::Array(items));
            }
            loop {
                items.push(self.value()?);
                if self.eat("]") {
                    return Ok(Value::Array(items));
                }
                self.expect(",")?;
            }
        }
        // A bare word: true, false, null or a number, up to the next delimiter.
        let end = self
            .text
            .find([',', '}', ']'])
            .ok_or_else(|| Error(format!("an unterminated value at {:?}", self.text)))?;
        let word = &self.text[..end];
        self.text = &self.text[end..];
        match word {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            "null" => Ok(Value::Null),
            _ => serde_json::from_str::<serde_json::Number>(word)
                .map(Value::Number)
                .map_err(|_| Error(format!("a value {word:?} in tool arguments"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{Message, Role};
    use serde_json::json;

    /// A call the renderer writes parses back to itself: every JSON type, nested objects and
    /// arrays, strings with commas, colons and braces.
    #[test]
    fn parses_what_render_writes() {
        let arguments = json!({
            "city": "Paris, France: {centre}",
            "days": 3,
            "celsius": true,
            "ratio": -0.5,
            "nothing": null,
            "tags": ["a", 1, false, {"deep": [2, "x"]}],
            "where": {"lat": 48.85, "names": ["Lutèce"]}
        });
        let mut message = Message::text(Role::Assistant, "Let me check.");
        message.reasoning = Some("The user wants weather.".into());
        message.tool_calls = vec![ToolCall {
            id: None,
            name: "get_weather".into(),
            arguments: Some(arguments.as_object().unwrap().clone()),
        }];
        let conversation = Conversation {
            messages: vec![Message::text(Role::User, "Weather?"), message],
            ..Conversation::default()
        };
        let text = render(&conversation).unwrap();
        let turn = text.rsplit("<|turn>model\n").next().unwrap();
        let response = parse_response(turn).unwrap();
        assert_eq!(response.tool_calls.len(), 1);
        assert_eq!(response.tool_calls[0].name, "get_weather");
        assert_eq!(
            Value::Object(response.tool_calls[0].arguments.clone().unwrap()),
            arguments
        );
        assert_eq!(response.content, "Let me check.");
    }

    #[test]
    fn reads_text_thinking_and_where_the_model_stopped() {
        let r = parse_response("<|channel>thought\nHmm.\n<channel|>Paris.<turn|>").unwrap();
        assert_eq!(r.content, "Paris.");
        assert_eq!(r.reasoning.as_deref(), Some("Hmm."));
        let r = parse_response("<|tool_call>call:f{x:1}<tool_call|><|tool_response>").unwrap();
        assert_eq!(r.tool_calls[0].arguments.as_ref().unwrap()["x"], json!(1));
        assert!(parse_response("<|tool_call>call:f{x:1}").is_err());
    }

    #[test]
    fn ephemeral_parts_render_last_and_match_plain_messages_once_dropped() {
        let with_parts = |parts: Vec<Part>| Conversation {
            messages: vec![Message {
                content: Content::Parts(parts),
                ..Message::text(Role::User, "")
            }],
            add_generation_prompt: true,
            ..Conversation::default()
        };
        // Ephemeral renders last even when placed before text or image, separated by \n\n.
        let ordered = render(&with_parts(vec![
            Part::Ephemeral("Passage A".into()),
            Part::Image,
            Part::Text("What is this?".into()),
            Part::Ephemeral("Passage B".into()),
        ]))
        .unwrap();
        assert_eq!(
            ordered,
            "<bos><|turn>user\n<|image|>What is this?\n\nPassage A\n\nPassage B<turn|>\n<|turn>model\n"
        );
        // Photo with empty text and an ephemeral passage.
        let photo_only = render(&with_parts(vec![
            Part::Image,
            Part::Text(String::new()),
            Part::Ephemeral("Passage A".into()),
        ]))
        .unwrap();
        assert_eq!(
            photo_only,
            "<bos><|turn>user\n<|image|>\n\nPassage A<turn|>\n<|turn>model\n"
        );
        // Whitespace-only ephemeral adds no separator.
        let blank_ephemeral = render(&with_parts(vec![
            Part::Text("Hello".into()),
            Part::Ephemeral("   ".into()),
        ]))
        .unwrap();
        // Dropped ephemeral (Parts([Text])) renders byte-for-byte like Content::Text.
        let dropped = render(&with_parts(vec![Part::Text("Hello".into())])).unwrap();
        let plain = render(&Conversation {
            messages: vec![Message::text(Role::User, "Hello")],
            add_generation_prompt: true,
            ..Conversation::default()
        })
        .unwrap();
        assert_eq!(dropped, plain);
        assert_eq!(blank_ephemeral, plain);
        // Dropped ephemeral on a photo + empty text matches a photo that never had any.
        let photo_dropped = render(&with_parts(vec![Part::Image, Part::Text(String::new())])).unwrap();
        let photo_plain = render(&with_parts(vec![Part::Image])).unwrap();
        assert_eq!(photo_dropped, photo_plain);

        // System turn and tool results also render Part::Ephemeral last.
        let mut system = Message::text(Role::System, "");
        system.content = Content::Parts(vec![Part::Ephemeral("extra".into()), Part::Text("base".into())]);
        let sys_rendered = render(&Conversation {
            messages: vec![system],
            ..Conversation::default()
        })
        .unwrap();
        assert_eq!(sys_rendered, "<bos><|turn>system\nbase extra <turn|>\n");

        // A literal image placeholder inside an ephemeral passage produces an unmatched
        // IMAGE token, which expand_images refuses.
        assert!(expand_images(&[IMAGE], &[]).is_err());
    }

    #[test]
    fn render_options_detects_e2b_vs_12b_template_and_renders_empty_thought_header() {
        let e2b_tail = r#"
{%- if add_generation_prompt -%}
    {%- if ns.prev_message_type != 'tool_response' and ns.prev_message_type != 'tool_call' -%}
        {{- '<|turn>model\n' -}}
    {%- elif ns.prev_message_type == 'tool_response' and enable_thinking -%}
        {{- '<|channel>thought\n' -}}
    {%- endif -%}
{%- endif -%}"#;
        let g12b_tail = r#"
{%- if add_generation_prompt -%}
    {%- if ns.prev_message_type != 'tool_response' and ns.prev_message_type != 'tool_call' -%}
        {{- '<|turn>model\n' -}}
        {%- if not enable_thinking -%}
            {{- '<|channel>thought\n<channel|>' -}}
        {%- endif -%}
    {%- elif ns.prev_message_type == 'tool_response' and enable_thinking -%}
        {{- '<|channel>thought\n' -}}
    {%- endif -%}
{%- endif -%}"#;

        let e2b = RenderOptions::from_template(e2b_tail).unwrap();
        let g12b = RenderOptions::from_template(g12b_tail).unwrap();
        assert!(!e2b.close_empty_thought);
        assert!(g12b.close_empty_thought);
        assert!(RenderOptions::from_template("not a gemma template").is_err());

        let base = Conversation {
            messages: vec![Message::text(Role::User, "Hello")],
            add_generation_prompt: true,
            ..Conversation::default()
        };
        assert_eq!(
            render_with_options(&base, e2b).unwrap(),
            "<bos><|turn>user\nHello<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            render_with_options(&base, g12b).unwrap(),
            "<bos><|turn>user\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
        // With thinking enabled, both emit `<|turn>model\n` without `<channel|>`.
        let thinking = Conversation {
            enable_thinking: true,
            ..base
        };
        assert_eq!(
            render_with_options(&thinking, g12b).unwrap(),
            render_with_options(&thinking, e2b).unwrap()
        );
    }
}
