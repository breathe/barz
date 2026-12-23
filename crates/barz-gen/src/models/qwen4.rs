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
#[cfg(all(feature = "mlx", target_os = "macos"))]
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

/// Qwen4's control, media and structural token pieces, used with [`Tokenizer::special_in`]
/// beside the tokenizer's own special/added pieces so SentencePiece bundles catch the same
/// tokens as Hugging Face `tokenizer.json`.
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

/// A message's content as the template's `format_content` writes it.
fn format_content(content: &Content, out: &mut String) {
    match content {
        Content::None => {}
        Content::Text(text) => out.push_str(text),
        Content::Parts(parts) => {
            let start = out.len();
            for part in parts {
                match part {
                    Part::Text(text) => out.push_str(text),
                    Part::Ephemeral(_) => {}
                    Part::Image => out.push_str("<|vision_start|><|image_pad|><|vision_end|>"),
                    Part::Video => out.push_str("<|vision_start|><|video_pad|><|vision_end|>"),
                    Part::Audio => out.push_str("<|audio_start|><|audio_pad|><|audio_end|>"),
                }
            }
            for part in parts {
                if let Part::Ephemeral(text) = part
                    && !text.is_empty()
                {
                    if out.len() > start {
                        out.push_str("\n\n");
                    }
                    out.push_str(text);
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
    let segments = segments(conversation, false)?;
    Ok(segments
        .into_iter()
        .map(|segment| match segment {
            Segment::Text(text) => text,
            Segment::Written(_) => unreachable!("not asked for"),
        })
        .collect())
}

/// `conversation` as the tokens of its prompt: [`render`]'s text in `tokenizer`'s tokens,
/// but for each assistant message that keeps the tokens the model wrote it as
/// ([`Message::written`]), which stand as they are, not rendered again from what was read
/// of them. The template writes a past turn without its thinking and trimmed, which is not
/// what the model wrote: rendered so, a turn the cache holds would have to be run again,
/// and with it, on a cache that cannot be cut back, the whole conversation.
///
/// The tokens join the text around them at special tokens (a turn's opening and its
/// thinking's), where the tokenizer splits the same whatever is on either side.
pub fn prompt(conversation: &Conversation, tokenizer: &Tokenizer) -> Result<Vec<TokenId>, Error> {
    let mut tokens = Vec::new();
    for segment in segments(conversation, true)? {
        match segment {
            Segment::Text(text) => tokens.extend(tokenizer.encode(&text)),
            Segment::Written(written) => tokens.extend_from_slice(written),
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
/// it stay as the tokens they are. Each video part is replaced whole by its pairs of
/// frames, in order, each `<1.5 seconds><|vision_start|>`, its rows, `<|vision_end|>`
/// ([`video::mark`]); the text before a video, each pair's opening and its end are tokenized
/// apart, as LiteRT-LM does. A turn kept as the model wrote it is not looked into: a mark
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
    for segment in segments(conversation, true)? {
        match segment {
            Segment::Text(text) => {
                for (i, piece) in text.split(VIDEO_MARK).enumerate() {
                    if i > 0 {
                        for (seconds, rows) in videos.get(shown).into_iter().flatten() {
                            let opening = format!("{}<|vision_start|>", video::mark(*seconds));
                            inputs.extend(tokenizer.encode(&opening).into_iter().map(Input::Token));
                            inputs.extend(rows.inputs(video_pad));
                            inputs.extend(tokenizer.encode("<|vision_end|>").into_iter().map(Input::Token));
                        }
                        shown += 1;
                    }
                    for token in tokenizer.encode(piece) {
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

/// A stretch of a rendered conversation: text, or the tokens of a turn as it was written.
enum Segment<'a> {
    Text(String),
    Written(&'a [TokenId]),
}

/// `conversation` as the template renders it, in stretches: all text, unless `written`
/// asks for the turns that keep their tokens as those tokens.
fn segments(conversation: &Conversation, written: bool) -> Result<Vec<Segment<'_>>, Error> {
    let mut done = Vec::new();
    let effort = if conversation.enable_thinking {
        conversation.effort.name()
    } else {
        "off"
    };
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if !conversation.tools.is_empty() {
        out.push_str(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for tool in &conversation.tools {
            out.push_str(&py::json_dumps(tool));
            out.push('\n');
        }
        out.push_str(HOW_TO_CALL);
    }
    out.push_str("<|im_end|>\n");

    for message in &conversation.messages {
        match message.role {
            Role::User | Role::System => {
                out.push_str("<|im_start|>");
                out.push_str(message.role.as_str());
                out.push('\n');
                format_content(&message.content, &mut out);
                out.push_str("<|im_end|>\n");
            }
            Role::Assistant => match (&message.written, written) {
                (Some(tokens), true) => {
                    out.push_str("<|im_start|>assistant\n");
                    done.push(Segment::Text(std::mem::take(&mut out)));
                    done.push(Segment::Written(tokens));
                    out.push('\n');
                }
                _ => assistant(message, conversation.preserve_thinking, &mut out),
            },
            Role::Tool => match &message.content {
                // Each part a result of its own, as the template takes a list of them.
                Content::Parts(parts) => {
                    for part in parts {
                        out.push_str("<|im_start|>tool\n");
                        format_content(&Content::Parts(vec![part.clone()]), &mut out);
                        out.push_str("\n<|im_end|>\n");
                    }
                }
                Content::Text(text) => {
                    out.push_str("<|im_start|>tool\n");
                    out.push_str(&tool_result(text));
                    out.push_str("\n<|im_end|>\n");
                }
                Content::None => {}
            },
            // The template has no branch for it: such a message would be dropped unsaid.
            Role::Developer => return Err(Error("a developer message; Qwen4 has system messages".into())),
        }
    }
    if conversation.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if !conversation.enable_thinking {
            out.push_str("</think>");
        }
    }
    done.push(Segment::Text(out));
    Ok(done)
}

fn assistant(message: &Message, preserve_thinking: bool, out: &mut String) {
    let mut content = String::new();
    format_content(&message.content, &mut content);
    out.push_str("<|im_start|>assistant\n<think>");
    if preserve_thinking {
        out.push_str(py::strip(message.reasoning.as_deref().unwrap_or("")));
    }
    out.push_str("</think>");
    out.push_str(py::strip(&content));
    for call in &message.tool_calls {
        out.push_str("<tool_call>\n<function=");
        out.push_str(&call.name);
        out.push_str(">\n");
        for (name, value) in call.arguments.iter().flatten() {
            out.push_str("<parameter=");
            out.push_str(name);
            out.push_str(">\n");
            match value {
                Value::String(text) => out.push_str(text),
                other => out.push_str(&py::json_dumps(other)),
            }
            out.push_str("\n</parameter>\n");
        }
        out.push_str("</function>\n</tool_call>");
    }
    out.push_str("<|im_end|>\n");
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
        let mut rendered = String::new();
        assistant(&message, false, &mut rendered);
        // What the model would have written after the prompt's `<think>`: from `</think>`.
        let written = rendered.strip_prefix("<|im_start|>assistant\n<think>").unwrap();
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

        // Literal VIDEO_MARK in an ephemeral passage is refused by prompt_with_images when
        // no video was provided.
        let tok_json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {"<|im_end|>": 0, "<|endoftext|>": 1, "<|image_pad|>": 2, "<|video_pad|>": 3},
                "merges": []
            },
            "added_tokens": [
                {"id": 0, "content": "<|im_end|>", "special": true},
                {"id": 1, "content": "<|endoftext|>", "special": true},
                {"id": 2, "content": "<|image_pad|>", "special": true},
                {"id": 3, "content": "<|video_pad|>", "special": true}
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
        let err = prompt_with_images(
            &with_parts(vec![Part::Text("q".into()), Part::Ephemeral(VIDEO_MARK.into())]),
            &tokenizer,
            &[],
            &[],
        )
        .unwrap_err();
        assert!(err.0.contains("1 video parts"), "{err}");
    }
}
