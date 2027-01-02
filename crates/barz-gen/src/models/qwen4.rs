//! Qwen4: its chat format, as the bundle published for LiteRT-LM carries it.
//!
//! [`render`] writes a [`Conversation`] exactly as the bundle's own template does (kept as
//! `testdata/qwen4-chat-template.jinja`, and checked to be the bundle's), which is LiteRT-LM's
//! for this model and not the one the model's Hugging Face repository has: it differs so
//! that a conversation's rendering only grows from turn to turn, which a cache that cannot
//! be cut back needs. Checked string-exact against that template run by Jinja, and against
//! what LiteRT-LM itself renders (`nix/testdata/qwen4-chat.nix`). The template's rules:
//!
//! - first a system turn of the model's own: `Reasoning effort is set to {effort}.`, the
//!   conversation's effort (`low`, `high` or `xhigh`) with thinking on and `off` without,
//!   and, if tools are offered, how to call them and each
//!   tool's declaration as JSON, a line each, in `<tools>…</tools>`;
//! - each user or system message is `<|im_start|>{role}\n{content}<|im_end|>\n`, its content
//!   as it is; an image part is `<|vision_start|><|image_pad|><|vision_end|>`, a video
//!   `<|video_pad|>` between the same, audio `<|audio_start|><|audio_pad|><|audio_end|>`;
//! - an assistant message opens `<|im_start|>assistant\n<think>…</think>`, its thinking
//!   there only with `preserve_thinking` (and empty otherwise: thinking is dropped from
//!   every past turn, not only those before the last user's), then its content, trimmed,
//!   then each tool call as
//!   `<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n…</function>\n</tool_call>`,
//!   a string's value as it is and any other as JSON;
//! - a tool's result is a turn of its own, `<|im_start|>tool\n{result}\n<|im_end|>\n`, an
//!   object or a list as JSON and anything else as text;
//! - the model's turn is opened with `<|im_start|>assistant\n<think>`, and closed at once
//!   (`</think>`) when thinking is off.
//!
//! JSON is written as Python's `json.dumps` writes it (`models::py`).

pub mod detection;
pub mod grammar;
pub mod image;
#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub mod mlx;
pub mod video;
#[cfg(feature = "litert")]
pub mod vision;

pub use grammar::ToolGrammar;

use crate::causal_lm::{Input, Place};
use crate::chat::{Content, Conversation, Message, Part, Role, Tool, ToolCall};
use crate::models::py;
use crate::tokenizer::{TokenId, Tokenizer};
use serde_json::{Map, Value};
use std::ops::Range;
use std::sync::Arc;

/// What the template cannot render.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Qwen4 chat format: {}", self.0)
    }
}

impl std::error::Error for Error {}

/// The pieces a turn stops at: the end of a turn, and the end of text.
pub const STOP: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

/// Qwen4's control, media and structural token pieces, shared by both Hugging Face and
/// SentencePiece tokenizers when encoding plain spans ([`Tokenizer::encode_with_plain_spans`]).
pub const CONTROL_PIECES: &[&str] = &[
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
];

/// How the model's system turn tells it to call a tool.
const HOW_TO_CALL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n\
                           <function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n\
                           </parameter>\n</function>\n</tool_call>";

/// A rendered text buffer paired with the byte spans of untrusted content inside it.
#[derive(Default)]
struct TextBuf {
    text: String,
    plain_spans: Vec<Range<usize>>,
}

impl TextBuf {
    fn from_trusted(s: String) -> Self {
        TextBuf {
            text: s,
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

    fn flush_into(&mut self, done: &mut Vec<Segment<'_>>) {
        if !self.text.is_empty() {
            done.push(Segment::Text {
                text: std::mem::take(&mut self.text),
                plain_spans: std::mem::take(&mut self.plain_spans),
            });
        }
    }

    /// Appends `other` clipped to `[start..end)`, shifting its plain spans into `self`.
    fn push_slice(&mut self, other: &TextBuf, start: usize, end: usize) {
        if start >= end {
            return;
        }
        let base = self.text.len();
        self.text.push_str(&other.text[start..end]);
        for span in &other.plain_spans {
            let s = span.start.max(start);
            let e = span.end.min(end);
            if s < e {
                let shifted_start = base + (s - start);
                let shifted_end = base + (e - start);
                if let Some(last) = self.plain_spans.last_mut()
                    && last.end == shifted_start
                {
                    last.end = shifted_end;
                } else {
                    self.plain_spans.push(shifted_start..shifted_end);
                }
            }
        }
    }
}

/// A message's content as the template's `format_content` writes it.
fn format_content(content: &Content, plain: bool, split_videos: bool, out: &mut TextBuf, done: &mut Vec<Segment<'_>>) {
    match content {
        Content::None => {}
        Content::Text(text) => out.push(text, plain),
        Content::Parts(parts) => {
            let mut had_content = false;
            for part in parts {
                match part {
                    Part::Text(text) => {
                        if !text.is_empty() {
                            had_content = true;
                        }
                        out.push(text, plain);
                    }
                    Part::Ephemeral(_) => {}
                    Part::Image => {
                        had_content = true;
                        out.push_trusted("<|vision_start|><|image_pad|><|vision_end|>");
                    }
                    Part::Video => {
                        had_content = true;
                        if split_videos {
                            out.flush_into(done);
                            done.push(Segment::Video);
                        } else {
                            out.push_trusted(VIDEO_MARK);
                        }
                    }
                    Part::Audio => {
                        had_content = true;
                        out.push_trusted("<|audio_start|><|audio_pad|><|audio_end|>");
                    }
                }
            }
            for part in parts {
                if let Part::Ephemeral(text) = part
                    && !text.is_empty()
                {
                    if had_content {
                        out.push_trusted("\n\n");
                    }
                    had_content = true;
                    out.push_plain(text);
                }
            }
        }
    }
}

/// A tool's result as its turn holds it: JSON for an object or a list (a result given as
/// text that is one is read as one), and the text itself otherwise.
fn tool_result(text: &str) -> String {
    match serde_json::from_str::<Value>(text) {
        Ok(value @ (Value::Object(_) | Value::Array(_))) => py::json_dumps(&value),
        _ => text.to_owned(),
    }
}

/// Renders `conversation` as Qwen4's template does.
pub fn render(conversation: &Conversation) -> Result<String, Error> {
    let segments = segments(conversation, false, false)?;
    Ok(segments
        .into_iter()
        .map(|segment| match segment {
            Segment::Text { text, .. } => text,
            Segment::Video | Segment::Written(_) => unreachable!("not asked for"),
        })
        .collect())
}

/// `conversation` as the tokens of its prompt: [`render`]'s text in `tokenizer`'s tokens,
/// with user text, retrieved passages, tool results, and text-rendered assistant turns
/// tokenized with [`CONTROL_PIECES`] blocked so they cannot forge structural or media token
/// ids. System messages and tool declarations remain trusted (outside plain spans): an
/// application that pastes untrusted text into its system prompt gets no protection there.
///
/// Each assistant message that keeps the tokens the model wrote it as ([`Message::written`])
/// stands as those exact tokens, not rendered again from what was read of them. The template
/// writes a past turn without its thinking and trimmed, which is not what the model wrote:
/// rendered so, a turn the cache holds would have to be run again, and with it, on a cache
/// that cannot be cut back, the whole conversation.
///
/// The tokens join the text around them at special tokens (a turn's opening and its
/// thinking's), where the tokenizer splits the same whatever is on either side.
pub fn prompt(conversation: &Conversation, tokenizer: &Tokenizer) -> Result<Vec<TokenId>, Error> {
    let mut tokens = Vec::new();
    for segment in segments(conversation, true, false)? {
        match segment {
            Segment::Text { text, plain_spans } => {
                tokens.extend(tokenizer.encode_with_plain_spans(&text, &plain_spans, CONTROL_PIECES));
            }
            Segment::Written(written) => tokens.extend_from_slice(written),
            Segment::Video => unreachable!("not asked for"),
        }
    }
    Ok(tokens)
}

/// The piece an image part's place is marked with, between `<|vision_start|>` and
/// `<|vision_end|>`.
pub const IMAGE_PAD: &str = "<|image_pad|>";

/// What a video part is rendered as. All of it is replaced: each pair of the video's frames
/// has its own `<|vision_start|>` and `<|vision_end|>`.
pub const VIDEO_MARK: &str = "<|vision_start|><|video_pad|><|vision_end|>";

/// An image, or two frames of a video, as the decoder takes it: its embeddings, one a token,
/// in reading order, `across` of them to a row of the image.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageRows {
    pub embeddings: Vec<Arc<[f32]>>,
    pub across: usize,
}

impl ImageRows {
    /// The decoder's inputs, each in the place of a `pad` token.
    fn inputs(&self, pad: TokenId) -> impl Iterator<Item = Input> {
        self.embeddings.iter().enumerate().map(move |(i, embedding)| {
            let place = Place {
                token: pad,
                row: (i / self.across) as u32,
                column: (i % self.across) as u32,
            };
            Input::Embedding(embedding.clone(), Some(place))
        })
    }
}

/// A video as the decoder takes it: for each pair of its frames, when it is (seconds) and
/// its embeddings.
pub type VideoRows = Vec<(f64, ImageRows)>;

/// The piece a video's embeddings stand in the place of.
const VIDEO_PAD: &str = "<|video_pad|>";

/// [`prompt`], with each image part's mark replaced by that image's embeddings, one for
/// each of its tokens: `images` gives them, in the conversation's order. The marks around
/// it stay as the tokens they are. Each typed [`Part::Video`] part is replaced whole by its
/// pairs of frames, in order, each `<1.5 seconds><|vision_start|>`, its rows,
/// `<|vision_end|>` ([`video::mark`]); the text before a video, each pair's opening and its
/// end are tokenized apart, as LiteRT-LM does. Literal media marks inside untrusted text
/// (user text, retrieved passages, tool results, or text-rendered assistant history) stay
/// plain text and never trigger image or video expansion. System messages and tool
/// declarations stay trusted. A turn kept as the model wrote it is not looked into: a mark
/// the model wrote is a token like any other.
pub fn prompt_with_images(
    conversation: &Conversation,
    tokenizer: &Tokenizer,
    images: &[ImageRows],
    videos: &[VideoRows],
) -> Result<Vec<Input>, Error> {
    let id = |piece: &str| {
        tokenizer
            .piece_to_id(piece)
            .ok_or_else(|| Error(format!("the tokenizer has no {piece}")))
    };
    let (pad, video_pad) = (id(IMAGE_PAD)?, id(VIDEO_PAD)?);
    let mut inputs = Vec::new();
    let (mut placed, mut shown) = (0, 0);
    for segment in segments(conversation, true, true)? {
        match segment {
            Segment::Text { text, plain_spans } => {
                for token in tokenizer.encode_with_plain_spans(&text, &plain_spans, CONTROL_PIECES) {
                    if token != pad {
                        inputs.push(Input::Token(token));
                    } else if let Some(image) = images.get(placed) {
                        inputs.extend(image.inputs(pad));
                        placed += 1;
                    } else {
                        placed += 1;
                    }
                }
            }
            Segment::Video => {
                for (seconds, rows) in videos.get(shown).into_iter().flatten() {
                    let opening = format!("{}<|vision_start|>", video::mark(*seconds));
                    inputs.extend(tokenizer.encode(&opening).into_iter().map(Input::Token));
                    inputs.extend(rows.inputs(video_pad));
                    inputs.extend(tokenizer.encode("<|vision_end|>").into_iter().map(Input::Token));
                }
                shown += 1;
            }
            Segment::Written(written) => inputs.extend(written.iter().map(|&t| Input::Token(t))),
        }
    }
    if placed != images.len() || shown != videos.len() {
        return Err(Error(format!(
            "{placed} image parts and {shown} video parts in the prompt, {} images and {} videos given",
            images.len(),
            videos.len()
        )));
    }
    Ok(inputs)
}

/// What an assistant's turn the model wrote is kept as ([`Message::written`]): what the
/// prompt put after the turn's opening (the thinking's mark, closed too if thinking was
/// off), then `generated`, the turn's end added if it did not end with it.
pub fn written(generated: &[TokenId], thinking: bool, tokenizer: &Tokenizer) -> Result<Vec<TokenId>, Error> {
    let id = |piece: &str| {
        tokenizer
            .piece_to_id(piece)
            .ok_or_else(|| Error(format!("the tokenizer has no {piece}")))
    };
    let mut tokens = vec![id("<think>")?];
    if !thinking {
        tokens.push(id("</think>")?);
    }
    tokens.extend_from_slice(generated);
    let end = id(STOP[0])?;
    if tokens.last() != Some(&end) {
        tokens.push(end);
    }
    Ok(tokens)
}

/// A stretch of a rendered conversation: text (with plain byte spans), a typed video slot,
/// or the tokens of a turn as it was written.
enum Segment<'a> {
    Text {
        text: String,
        plain_spans: Vec<Range<usize>>,
    },
    Video,
    Written(&'a [TokenId]),
}

/// `conversation` as the template renders it, in stretches: all text, unless `written`
/// asks for the turns that keep their tokens as those tokens or `split_videos` asks for
/// typed [`Part::Video`] slots.
fn segments(conversation: &Conversation, written: bool, split_videos: bool) -> Result<Vec<Segment<'_>>, Error> {
    let mut done = Vec::new();
    let effort = if conversation.enable_thinking {
        conversation.effort.name()
    } else {
        "off"
    };
    let mut out = TextBuf::from_trusted(format!("<|im_start|>system\nReasoning effort is set to {effort}."));
    if !conversation.tools.is_empty() {
        out.push_trusted(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for tool in &conversation.tools {
            out.push_trusted(&py::json_dumps(tool));
            out.push_trusted("\n");
        }
        out.push_trusted(HOW_TO_CALL);
    }
    out.push_trusted("<|im_end|>\n");

    for message in &conversation.messages {
        match message.role {
            Role::User | Role::System => {
                let plain = message.role == Role::User;
                out.push_trusted("<|im_start|>");
                out.push_trusted(message.role.as_str());
                out.push_trusted("\n");
                format_content(&message.content, plain, split_videos, &mut out, &mut done);
                out.push_trusted("<|im_end|>\n");
            }
            Role::Assistant => match (&message.written, written) {
                (Some(tokens), true) => {
                    out.push_trusted("<|im_start|>assistant\n");
                    out.flush_into(&mut done);
                    done.push(Segment::Written(tokens));
                    out.push_trusted("\n");
                }
                _ => assistant(
                    message,
                    conversation.preserve_thinking,
                    split_videos,
                    &mut out,
                    &mut done,
                ),
            },
            Role::Tool => match &message.content {
                // Each part a result of its own, as the template takes a list of them.
                Content::Parts(parts) => {
                    for part in parts {
                        out.push_trusted("<|im_start|>tool\n");
                        format_content(
                            &Content::Parts(vec![part.clone()]),
                            true,
                            split_videos,
                            &mut out,
                            &mut done,
                        );
                        out.push_trusted("\n<|im_end|>\n");
                    }
                }
                Content::Text(text) => {
                    out.push_trusted("<|im_start|>tool\n");
                    out.push_plain(&tool_result(text));
                    out.push_trusted("\n<|im_end|>\n");
                }
                Content::None => {}
            },
            // The template has no branch for it: such a message would be dropped unsaid.
            Role::Developer => return Err(Error("a developer message; Qwen4 has system messages".into())),
        }
    }
    if conversation.add_generation_prompt {
        out.push_trusted("<|im_start|>assistant\n<think>");
        if !conversation.enable_thinking {
            out.push_trusted("</think>");
        }
    }
    out.flush_into(&mut done);
    Ok(done)
}

fn assistant(
    message: &Message,
    preserve_thinking: bool,
    split_videos: bool,
    out: &mut TextBuf,
    done: &mut Vec<Segment<'_>>,
) {
    let mut content_done = Vec::new();
    let mut content_tail = TextBuf::default();
    format_content(
        &message.content,
        true,
        split_videos,
        &mut content_tail,
        &mut content_done,
    );

    out.push_trusted("<|im_start|>assistant\n<think>");
    if preserve_thinking {
        out.push_plain(py::strip(message.reasoning.as_deref().unwrap_or("")));
    }
    out.push_trusted("</think>");

    if content_done.is_empty() {
        let trimmed = py::strip(&content_tail.text);
        let start = trimmed.as_ptr() as usize - content_tail.text.as_ptr() as usize;
        out.push_slice(&content_tail, start, start + trimmed.len());
    } else {
        // Trim leading whitespace before the first video and trailing whitespace after the last.
        let mut trimmed_leading = false;
        for seg in content_done {
            match seg {
                Segment::Text { text, plain_spans } => {
                    let buf = TextBuf { text, plain_spans };
                    let start = if !trimmed_leading {
                        trimmed_leading = true;
                        let s = py::strip_start(&buf.text);
                        s.as_ptr() as usize - buf.text.as_ptr() as usize
                    } else {
                        0
                    };
                    out.push_slice(&buf, start, buf.text.len());
                }
                Segment::Video => {
                    trimmed_leading = true;
                    out.flush_into(done);
                    done.push(Segment::Video);
                }
                Segment::Written(_) => unreachable!("content has no written segment"),
            }
        }
        let end = py::strip_end(&content_tail.text).len();
        out.push_slice(&content_tail, 0, end);
    }

    for call in &message.tool_calls {
        out.push_trusted("<tool_call>\n<function=");
        out.push_plain(&call.name);
        out.push_trusted(">\n");
        for (name, value) in call.arguments.iter().flatten() {
            out.push_trusted("<parameter=");
            out.push_plain(name);
            out.push_trusted(">\n");
            match value {
                Value::String(text) => out.push_plain(text),
                other => out.push_plain(&py::json_dumps(other)),
            }
            out.push_trusted("\n</parameter>\n");
        }
        out.push_trusted("</function>\n</tool_call>");
    }
    out.push_trusted("<|im_end|>\n");
}

/// What the model wrote in one turn: its text, its thinking, and the tools it called.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Response {
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// Reads what the model generated in a turn, the inverse of how [`render`] writes an
/// assistant message. The prompt opened `<think>` for it, so what comes before `</think>`
/// is its thinking (none if the prompt closed it too, thinking being off; all of it if the
/// model never closed it, having run out of tokens). After it, each
/// `<tool_call>…</tool_call>` is a call, and the rest the content, trimmed. A trailing
/// `<|im_end|>` or `<|endoftext|>`, where the model stopped, is dropped.
///
/// A parameter's value is text in this format whatever it stands for, so `tools` says which
/// it is: one whose declared type is `string` is the text itself, and any other is read as
/// JSON (`3`, `true`, `[1, 2]`), or kept as text if it is not JSON.
pub fn parse_response(text: &str, tools: &[Tool], thinking: bool) -> Result<Response, Error> {
    let mut text = text;
    for stop in STOP {
        text = text.strip_suffix(stop).unwrap_or(text);
    }
    let (reasoning, mut rest) = match (text.split_once("</think>"), thinking) {
        (Some((thought, rest)), _) => (thought.strip_prefix("<think>").unwrap_or(thought), rest),
        (None, true) => (text.strip_prefix("<think>").unwrap_or(text), ""),
        (None, false) => ("", text),
    };
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    while let Some((before, after)) = rest.split_once("<tool_call>") {
        content.push_str(before);
        let (body, after) = after
            .split_once("</tool_call>")
            .ok_or_else(|| Error("a <tool_call> that is not closed".into()))?;
        tool_calls.push(call(body, tools)?);
        rest = after;
    }
    content.push_str(rest);
    let reasoning = py::strip(reasoning);
    Ok(Response {
        content: py::strip(&content).to_owned(),
        reasoning: (!reasoning.is_empty()).then(|| reasoning.to_owned()),
        tool_calls,
    })
}

/// One call from the text between its fences: `<function=NAME>` and each
/// `<parameter=KEY>\nVALUE\n</parameter>`.
fn call(body: &str, tools: &[Tool]) -> Result<ToolCall, Error> {
    let bad = || Error(format!("a tool call that is not one: {body:?}"));
    let (_, after) = body.split_once("<function=").ok_or_else(bad)?;
    let (name, after) = after.split_once('>').ok_or_else(bad)?;
    let (mut parameters, _) = after.rsplit_once("</function>").ok_or_else(bad)?;
    if name.is_empty() || name.contains('\n') {
        return Err(bad());
    }
    // The declared type of each of this tool's parameters.
    let declared = tools.iter().find_map(|tool| {
        let function = tool.get("function").unwrap_or(tool);
        (function.get("name")?.as_str()? == name).then(|| function.get("parameters")?.get("properties"))?
    });
    let mut arguments = Map::new();
    while let Some((_, after)) = parameters.split_once("<parameter=") {
        let (key, after) = after.split_once('>').ok_or_else(bad)?;
        let (value, after) = after.split_once("</parameter>").ok_or_else(bad)?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let is_string = declared
            .and_then(|properties| properties.get(key)?.get("type")?.as_str())
            .is_some_and(|ty| ty == "string");
        let value = match serde_json::from_str::<Value>(value) {
            Ok(read) if !is_string => read,
            _ => Value::String(value.to_owned()),
        };
        arguments.insert(key.to_owned(), value);
        parameters = after;
    }
    Ok(ToolCall {
        id: None,
        name: name.to_owned(),
        arguments: Some(arguments),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Vec<Tool> {
        vec![
            json!({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "zip": {"type": "string"},
                           "opts": {"type": "object"}}}}}),
        ]
    }

    #[test]
    fn reads_back_the_calls_it_renders() {
        let arguments = json!({"city": "Zürich <b>", "days": 3, "zip": "8001", "opts": {"b": [1, 2.5, null, true]}});
        let mut message = Message::text(Role::Assistant, "  Looking.  ");
        message.tool_calls = vec![ToolCall {
            id: None,
            name: "get_weather".into(),
            arguments: arguments.as_object().cloned(),
        }];
        let mut rendered = TextBuf::default();
        let mut done = Vec::new();
        assistant(&message, false, false, &mut rendered, &mut done);
        // What the model would have written after the prompt's `<think>`: from `</think>`.
        let written = rendered.text.strip_prefix("<|im_start|>assistant\n<think>").unwrap();
        let response = parse_response(written.trim_end(), &tools(), true).unwrap();
        assert_eq!(response.content, "Looking.");
        assert_eq!(response.reasoning, None);
        assert_eq!(response.tool_calls, message.tool_calls);
        // A string that reads as a number stays a string, by its declared type.
        assert_eq!(response.tool_calls[0].arguments.as_ref().unwrap()["zip"], json!("8001"));
    }

    #[test]
    fn reads_thinking_whether_or_not_it_was_closed() {
        let closed = parse_response("  It is Paris.\n</think>\n\nParis.<|im_end|>", &[], true).unwrap();
        assert_eq!(closed.reasoning.as_deref(), Some("It is Paris."));
        assert_eq!(closed.content, "Paris.");
        let cut = parse_response("It is probably", &[], true).unwrap();
        assert_eq!(
            (cut.reasoning.as_deref(), cut.content.as_str()),
            (Some("It is probably"), "")
        );
        // With thinking off the prompt closed it: all the model wrote is its answer.
        let off = parse_response("Paris.<|im_end|>", &[], false).unwrap();
        assert_eq!((off.reasoning, off.content.as_str()), (None, "Paris."));
    }

    #[test]
    fn refuses_a_call_it_cannot_read() {
        for bad in [
            "<tool_call>\n<function=f>\n",
            "<tool_call>no function</tool_call>",
            "<tool_call><function=f><parameter=a>1</function></tool_call>",
        ] {
            assert!(parse_response(bad, &[], false).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_tools_result_is_json_only_if_it_is_an_object_or_a_list() {
        assert_eq!(
            tool_result(r#"{"temp":21,"sky":"clear"}"#),
            r#"{"temp": 21, "sky": "clear"}"#
        );
        assert_eq!(tool_result("[1,2]"), "[1, 2]");
        assert_eq!(tool_result("21"), "21");
        assert_eq!(tool_result("12:00"), "12:00");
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
        // Ephemeral renders last even when placed before media and text.
        let ordered = render(&with_parts(vec![
            Part::Ephemeral("Passage A".into()),
            Part::Image,
            Part::Text("What is this?".into()),
            Part::Ephemeral("Passage B".into()),
        ]))
        .unwrap();
        assert!(
            ordered.contains(
                "<|vision_start|><|image_pad|><|vision_end|>What is this?\n\nPassage A\n\nPassage B<|im_end|>"
            ),
            "{ordered}"
        );
        // Photo with empty text and an ephemeral passage.
        let photo_only = render(&with_parts(vec![
            Part::Image,
            Part::Text(String::new()),
            Part::Ephemeral("Passage A".into()),
        ]))
        .unwrap();
        assert!(
            photo_only.contains("<|vision_start|><|image_pad|><|vision_end|>\n\nPassage A<|im_end|>"),
            "{photo_only}"
        );
        // Dropped ephemeral renders byte-for-byte like a message that never had any.
        let dropped = render(&with_parts(vec![Part::Text("Hello".into())])).unwrap();
        let plain = render(&Conversation {
            messages: vec![Message::text(Role::User, "Hello")],
            add_generation_prompt: true,
            ..Conversation::default()
        })
        .unwrap();
        assert_eq!(dropped, plain);
        let photo_dropped = render(&with_parts(vec![Part::Image, Part::Text(String::new())])).unwrap();
        let photo_plain = render(&with_parts(vec![Part::Image])).unwrap();
        assert_eq!(photo_dropped, photo_plain);

        // Literal VIDEO_MARK and IMAGE_PAD in an ephemeral passage stay plain text and do
        // not trigger video or image expansion in prompt_with_images.
        let tok_json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "<|im_end|>": 0, "<|endoftext|>": 1, "<|image_pad|>": 2, "<|video_pad|>": 3,
                    "<|vision_start|>": 4, "<|vision_end|>": 5, "<|im_start|>": 6,
                    "<think>": 7, "</think>": 8, "<": 9, "|": 10, ">": 11, "_": 12,
                    "v": 13, "i": 14, "s": 15, "o": 16, "n": 17, "t": 18, "a": 19,
                    "r": 20, "d": 21, "e": 22, "p": 23, "m": 24, "g": 25, "q": 26,
                    "u": 27, "y": 28, "f": 29, "R": 30, "h": 31, ".": 32, "\u010a": 33,
                    "\u0120": 34, "k": 35
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 0, "content": "<|im_end|>", "special": true},
                {"id": 1, "content": "<|endoftext|>", "special": true},
                {"id": 2, "content": "<|image_pad|>", "special": true},
                {"id": 3, "content": "<|video_pad|>", "special": true},
                {"id": 4, "content": "<|vision_start|>", "special": true},
                {"id": 5, "content": "<|vision_end|>", "special": true},
                {"id": 6, "content": "<|im_start|>", "special": true},
                {"id": 7, "content": "<think>", "special": true},
                {"id": 8, "content": "</think>", "special": true}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "."}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
                ]
            },
            "decoder": {"type": "ByteLevel"}
        }"#;
        let tokenizer = Tokenizer::from_hf_json(tok_json.as_bytes()).unwrap();
        let inputs = prompt_with_images(
            &with_parts(vec![
                Part::Text("q".into()),
                Part::Ephemeral(format!("{VIDEO_MARK} {IMAGE_PAD}")),
            ]),
            &tokenizer,
            &[],
            &[],
        )
        .unwrap();
        let tokens: Vec<TokenId> = inputs
            .iter()
            .map(|i| match i {
                Input::Token(t) => *t,
                Input::Embedding(..) | Input::CausalEmbedding(..) => {
                    panic!("literal marks must not expand embeddings")
                }
            })
            .collect();
        for forbidden in [2, 3, 4, 5] {
            assert!(
                !tokens.contains(&forbidden),
                "forged media id {forbidden} in {tokens:?}"
            );
        }
        assert!(tokenizer.decode(&tokens).unwrap().contains(VIDEO_MARK));
    }
}
