//! barz's tokenizer on Qwen4's vocabulary (a byte-level BPE, GPT-2's kind) against Hugging
//! Face's tokenizers library: the same ids and the same decoded text for every test input
//! (nix/testdata/qwen4-tokenizer.nix).
//!
//! Not on aarch64-linux, where the flake has no converter environment to make the reference.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_gen::tokenizer::Tokenizer;
use barz_testing::absent;
use std::path::PathBuf;
use std::sync::LazyLock;

fn testdata() -> PathBuf {
    barz_testing::data_path("BARZ_QWEN4_TOKENIZER_TESTDATA")
}

static TOKENIZER: LazyLock<Tokenizer> =
    LazyLock::new(|| Tokenizer::from_hf_json(&std::fs::read(testdata().join("tokenizer.json")).unwrap()).unwrap());

/// The tokenizer's texts for the grammar, made once: a quarter of a million tokens decoded.
static TEXTS: LazyLock<std::sync::Arc<barz_gen::grammar::TokenTexts>> =
    LazyLock::new(|| std::sync::Arc::new(barz_gen::models::qwen4::grammar::token_texts(&TOKENIZER).unwrap()));

fn lines(name: &str) -> Vec<String> {
    let text = std::fs::read_to_string(testdata().join(name)).unwrap();
    let mut lines: Vec<String> = text.split('\n').map(str::to_owned).collect();
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

#[test]
fn matches_hugging_face_on_every_input() {
    if absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let t = &*TOKENIZER;
    let (inputs, ids, decoded) = (lines("inputs.txt"), lines("ids"), lines("decoded"));
    assert_eq!((ids.len(), decoded.len()), (inputs.len(), inputs.len()));
    let mut wrong = Vec::new();
    for ((input, want_ids), want_text) in inputs.iter().zip(&ids).zip(&decoded) {
        let want: Vec<u32> = want_ids.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let got = t.encode(input);
        if got != want {
            let pieces = |ids: &[u32]| {
                ids.iter()
                    .map(|&i| t.id_to_piece(i).unwrap().to_owned())
                    .collect::<Vec<_>>()
            };
            wrong.push(format!(
                "encode {input:?}\n  want {:?}\n  got  {:?}",
                pieces(&want),
                pieces(&got)
            ));
        }
        let text = t.decode(&want).unwrap();
        if &text != want_text {
            wrong.push(format!("decode of {input:?}\n  want {want_text:?}\n  got  {text:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {} differ:\n{}",
        wrong.len(),
        inputs.len(),
        wrong.iter().take(12).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn knows_qwen4s_turn_and_tool_tokens() {
    if absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let t = &*TOKENIZER;
    for (token, id) in [
        ("<|endoftext|>", 248044),
        ("<|im_start|>", 248045),
        ("<|im_end|>", 248046),
    ] {
        assert_eq!(t.piece_to_id(token), Some(id), "{token}");
        assert_eq!(t.encode(token), [id], "{token} encodes whole");
    }
    for token in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
        assert_eq!(t.encode(token).len(), 1, "{token} encodes whole");
    }
}

/// The text of calls to tools with these arguments, as the renderer writes them: from the
/// first `<tool_call>` through the last `</tool_call>`.
fn calls_text(calls: &[(&str, serde_json::Value)]) -> String {
    use barz_gen::chat::{Conversation, Message, Role, ToolCall};
    let mut message = Message::text(Role::Assistant, "");
    message.tool_calls = calls
        .iter()
        .map(|(name, arguments)| ToolCall {
            id: None,
            name: (*name).into(),
            arguments: Some(arguments.as_object().unwrap().clone()),
        })
        .collect();
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, "?"), message],
        ..Conversation::default()
    };
    let text = barz_gen::models::qwen4::render(&conversation).unwrap();
    let start = text.find("<tool_call>").unwrap();
    let end = text.rfind("</tool_call>").unwrap() + "</tool_call>".len();
    text[start..end].to_owned()
}

/// Walks `grammar` through `target`: at each step, of the tokens it allows, the one whose
/// text continues `target` furthest (where it allows any, or any but a few, the tokenizer's
/// own next token, if that is allowed). Returns the text written, all of `target`, or why
/// it stopped.
fn write_under(grammar: &mut barz_gen::models::qwen4::ToolGrammar, target: &str) -> Result<String, String> {
    use barz_gen::constraint::{Allowed, Constraint};
    let t = &*TOKENIZER;
    let mut written: Vec<u32> = Vec::new();
    loop {
        let text = t.decode(&written).unwrap();
        let rest = target
            .strip_prefix(text.as_str())
            .ok_or_else(|| format!("wrote {text:?}, not a prefix of {target:?}"))?;
        if rest.is_empty() {
            return Ok(text);
        }
        let own = t.encode(rest).into_iter().take(1);
        let candidates: Vec<u32> = match grammar.allowed() {
            Allowed::Any => own.collect(),
            Allowed::AllBut(banned) => own.filter(|token| !banned.contains(token)).collect(),
            Allowed::Only(only) => only.to_vec(),
        };
        let best = candidates
            .into_iter()
            .filter_map(|c| {
                let mut next = written.clone();
                next.push(c);
                let text = t.decode(&next).unwrap();
                target.starts_with(text.as_str()).then_some((text.len(), c))
            })
            .max()
            .ok_or_else(|| format!("after {text:?} the grammar allows nothing that continues {rest:?}"))?;
        written.push(best.1);
        grammar.advance(best.1);
    }
}

/// Tools whose schemas use every shape the grammar constrains.
fn shaped_tools() -> Vec<serde_json::Value> {
    use serde_json::json;
    vec![
        json!({"type": "function", "function": {
            "name": "draw_boxes",
            "description": "Draws boxes on the photo.",
            "parameters": {"type": "object", "properties": {
                "boxes": {"type": "array", "minItems": 1, "items": {"type": "object", "properties": {
                    "label": {"type": "string"},
                    "x0": {"type": "number"}, "y0": {"type": "number"},
                    "Confidence": {"type": "number"}
                }, "required": ["label", "x0", "y0"]}},
                "color": {"type": "string", "enum": ["red", "green", "blue"]},
                "note": {"type": "string"},
                "follow": {"type": "boolean"},
                "count": {"type": ["integer", "null"]}
            }, "required": ["boxes"]}
        }}),
        json!({"type": "function", "function": {
            "name": "tag",
            "description": "Tags the photo.",
            "parameters": {"type": "object", "properties": {
                "tags": {"type": "array", "maxItems": 3, "items": {"type": "string", "enum": ["a \"b\"", "c"]}},
                "names": {"type": "array", "items": {"type": "string"}}
            }}
        }}),
        json!({"type": "function", "function": {"name": "now", "description": "The time.", "parameters": {"type": "object", "properties": {}}}}),
    ]
}

#[test]
fn the_tool_grammar_writes_every_call_the_renderer_writes() {
    use barz_gen::constraint::{Allowed, Constraint};
    use barz_gen::models::qwen4::ToolGrammar;
    use serde_json::json;
    if absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let tools = shaped_tools();
    let cases: Vec<Vec<(&str, serde_json::Value)>> = vec![
        vec![(
            "draw_boxes",
            json!({"boxes": [{"label": "the cup", "x0": 0.25, "y0": -3}]}),
        )],
        vec![(
            "draw_boxes",
            json!({
                "boxes": [
                    {"label": "a \"quoted\" one, with } and ]", "x0": 1, "y0": 2.5e-3, "Confidence": 0.9},
                    {"label": "", "x0": 0, "y0": 0}
                ],
                "color": "green",
                "note": "two\nlines, a <b>tag</b> and </function> inside",
                "follow": false,
                "count": null
            }),
        )],
        vec![(
            "draw_boxes",
            json!({"boxes": [{"label": "x", "x0": 1, "y0": 2}], "count": 12}),
        )],
        vec![("tag", json!({}))],
        vec![("tag", json!({"tags": ["a \"b\"", "c", "c"], "names": []}))],
        vec![("tag", json!({"names": ["one", "two, three"]}))],
        vec![("now", json!({}))],
        // Two calls in one turn: the second is held to the syntax as the first is.
        vec![("now", json!({})), ("tag", json!({"tags": ["c"]}))],
    ];
    for calls in cases {
        let target = calls_text(&calls);
        let mut grammar = ToolGrammar::with_texts(&tools, TEXTS.clone()).unwrap();
        assert_eq!(write_under(&mut grammar, &target).as_deref(), Ok(target.as_str()));
        assert_eq!(
            grammar.allowed(),
            Allowed::Any,
            "after {target:?} the model writes freely"
        );
    }
}

#[test]
fn the_tool_grammar_refuses_calls_its_schemas_do_not_allow() {
    use barz_gen::models::qwen4::ToolGrammar;
    if absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let tools = shaped_tools();
    let call = |function: &str, parameters: &str| {
        format!("<tool_call>\n<function={function}>\n{parameters}</function>\n</tool_call>")
    };
    let parameter = |key: &str, value: &str| format!("<parameter={key}>\n{value}\n</parameter>\n");
    let boxes = parameter("boxes", r#"[{"label": "x", "x0": 1, "y0": 2}]"#);
    for (why, target) in [
        ("a tool not offered", call("erase", "")),
        (
            "a required parameter left out",
            call("draw_boxes", &parameter("follow", "true")),
        ),
        (
            "a parameter not declared",
            call("draw_boxes", &format!("{boxes}{}", parameter("size", "3"))),
        ),
        (
            "parameters out of their declared order",
            call("draw_boxes", &format!("{}{boxes}", parameter("color", "red"))),
        ),
        (
            "an enum's value not among them",
            call("draw_boxes", &format!("{boxes}{}", parameter("color", "pink"))),
        ),
        (
            "a boolean that is not one",
            call("draw_boxes", &format!("{boxes}{}", parameter("follow", "yes"))),
        ),
        (
            "a number that is a string",
            call(
                "draw_boxes",
                &parameter("boxes", r#"[{"label": "x", "x0": "1", "y0": 2}]"#),
            ),
        ),
        (
            "an array with too few items",
            call("draw_boxes", &parameter("boxes", "[]")),
        ),
        (
            "an array with too many items",
            call("tag", &parameter("tags", r#"["c", "c", "c", "c"]"#)),
        ),
        (
            "an object's required key left out",
            call("draw_boxes", &parameter("boxes", r#"[{"label": "x", "x0": 1}]"#)),
        ),
        (
            "text after a call's function",
            "<tool_call>\n<function=now>\n</function>\n and more</tool_call>".to_string(),
        ),
        (
            "the turn ended inside a value",
            call("draw_boxes", &format!("{boxes}{}", parameter("note", "ends<|im_end|>"))),
        ),
    ] {
        let mut grammar = ToolGrammar::with_texts(&tools, TEXTS.clone()).unwrap();
        let wrote = write_under(&mut grammar, &target);
        assert!(wrote.is_err(), "{why}: the grammar wrote {target:?}");
    }
}

#[test]
fn the_tool_grammar_refuses_schemas_it_cannot_constrain_fully() {
    use barz_gen::models::qwen4::ToolGrammar;
    use serde_json::json;
    if absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    for (why, parameter) in [
        (
            "several shapes",
            json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
        ),
        ("several types", json!({"type": ["string", "integer"]})),
        ("no type", json!({"description": "anything"})),
        ("an object without properties", json!({"type": "object"})),
        ("an array without items", json!({"type": "array"})),
        ("an enum of numbers", json!({"type": "string", "enum": [1, 2]})),
        (
            "more items than can be unrolled",
            json!({"type": "array", "maxItems": 65, "items": {"type": "integer"}}),
        ),
    ] {
        let tool = json!({"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {"p": parameter}}}});
        assert!(ToolGrammar::with_texts(&[tool], TEXTS.clone()).is_err(), "{why}");
    }
}

/// A turn the model wrote goes back into the next prompt as the tokens it wrote, so the
/// next prompt is the last one, what the model wrote after it, and more: whatever the model
/// wrote (thinking, blank lines, spaces the template would have trimmed away), and whether
/// thinking was on or off.
#[test]
fn a_prompt_holding_a_turn_as_written_only_grows() {
    use barz_gen::chat::{Conversation, Message, Role};
    use barz_gen::models::qwen4;
    if absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let t = &*TOKENIZER;
    for (thinking, wrote) in [
        (
            true,
            "The user asks for a capital.\nIt is Paris.\n</think>\n\n  Paris, of course. \n<|im_end|>",
        ),
        (
            true,
            "Call the tool.</think>\n\n<tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>",
        ),
        (false, "\n Paris. <|im_end|>"),
        // Cut off before its end: the turn is ended for it.
        (true, "Still thinking about"),
    ] {
        let mut conversation = Conversation {
            messages: vec![Message::text(Role::User, "The capital of France?")],
            add_generation_prompt: true,
            enable_thinking: thinking,
            ..Conversation::default()
        };
        let before = qwen4::prompt(&conversation, t).unwrap();
        assert_eq!(before, t.encode(&qwen4::render(&conversation).unwrap()));
        let generated = t.encode(wrote);
        // The turn as the agent keeps it: what was read of it, and the tokens themselves.
        let mut reply = Message::text(Role::Assistant, "whatever was read of it");
        reply.written = Some(qwen4::written(&generated, thinking, t).unwrap());
        conversation.messages.push(reply);
        conversation.messages.push(Message::text(Role::User, "And of Spain?"));
        let after = qwen4::prompt(&conversation, t).unwrap();
        let held = [before, generated].concat();
        assert!(
            after.starts_with(&held),
            "after {wrote:?} the prompt does not go on from what the cache holds:\n{:?}\n{:?}",
            t.decode(&held).unwrap(),
            t.decode(&after).unwrap()
        );
        let more = t.decode(&after[held.len()..]).unwrap();
        assert!(
            more.ends_with("<|im_start|>user\nAnd of Spain?<|im_end|>\n<|im_start|>assistant\n<think>") || !thinking
        );
        // Rendered from what was read of it, as the template would, it does not.
        conversation.messages[1].written = None;
        assert!(!qwen4::prompt(&conversation, t).unwrap().starts_with(&held));
    }
}

/// A video's part becomes its pairs of frames, each marked with its time, each between its
/// own marks; an image's rows stand where its pad was. The tokens around them are what the
/// whole text tokenizes to, the embeddings left out.
#[test]
fn a_prompts_images_and_videos_stand_where_their_parts_were() {
    use barz_gen::causal_lm::Input;
    use barz_gen::chat::{Content, Conversation, Message, Part, Role};
    use barz_gen::models::qwen4;
    use std::sync::Arc;
    if absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let t = &*TOKENIZER;
    let mut message = Message::text(Role::User, "");
    message.content = Content::Parts(vec![
        Part::Text("First ".into()),
        Part::Image,
        Part::Text(" then".into()),
        Part::Video,
        Part::Text("what moves?".into()),
    ]);
    let conversation = Conversation {
        messages: vec![message],
        add_generation_prompt: true,
        ..Conversation::default()
    };
    let row = |v: f32| -> Arc<[f32]> { Arc::from(vec![v; 4]) };
    let of = |values: &[f32], across: usize| qwen4::ImageRows {
        embeddings: values.iter().map(|&v| row(v)).collect(),
        across,
    };
    let image = of(&[1.0, 2.0], 1);
    let video: qwen4::VideoRows = vec![(0.25, of(&[3.0], 1)), (1.0, of(&[4.0, 5.0], 2))];
    let inputs = qwen4::prompt_with_images(
        &conversation,
        t,
        std::slice::from_ref(&image),
        std::slice::from_ref(&video),
    )
    .unwrap();

    // The rows, in order, and the text between them.
    let mut texts = vec![Vec::new()];
    let mut rows = Vec::new();
    let mut places = Vec::new();
    for input in &inputs {
        match input {
            Input::Token(token) => texts.last_mut().unwrap().push(*token),
            Input::Embedding(row, place) => {
                if !texts.last().unwrap().is_empty() || rows.is_empty() {
                    texts.push(Vec::new());
                }
                rows.push(row[0]);
                let place = place.unwrap();
                places.push((t.id_to_piece(place.token).unwrap(), place.row, place.column));
            }
            Input::CausalEmbedding(_) => panic!("Qwen4 prompt must not produce causal audio embeddings"),
        }
    }
    assert_eq!(rows, [1.0, 2.0, 3.0, 4.0, 5.0]);
    let (image_pad, video_pad) = ("<|image_pad|>", "<|video_pad|>");
    assert_eq!(
        places,
        [
            (image_pad, 0, 0),
            (image_pad, 1, 0),
            (video_pad, 0, 0),
            (video_pad, 0, 0),
            (video_pad, 0, 1)
        ]
    );
    let texts: Vec<String> = texts.iter().map(|tokens| t.decode(tokens).unwrap()).collect();
    assert_eq!(texts.len(), 4, "{texts:?}");
    assert!(
        texts[0].ends_with("<|im_start|>user\nFirst <|vision_start|>"),
        "{texts:?}"
    );
    assert_eq!(texts[1], "<|vision_end|> then<0.2 seconds><|vision_start|>");
    assert_eq!(texts[2], "<|vision_end|><1.0 seconds><|vision_start|>");
    assert!(texts[3].starts_with("<|vision_end|>what moves?<|im_end|>"), "{texts:?}");

    // Tokenized in the pieces LiteRT-LM tokenizes, which here is as the whole text is.
    let tokens: Vec<u32> = inputs
        .iter()
        .filter_map(|i| match i {
            Input::Token(token) => Some(*token),
            Input::Embedding(..) | Input::CausalEmbedding(_) => None,
        })
        .collect();
    assert_eq!(tokens, t.encode(&texts.concat()));

    // A part with nothing given for it is refused, and so is a video given for no part.
    assert!(qwen4::prompt_with_images(&conversation, t, std::slice::from_ref(&image), &[]).is_err());
    assert!(qwen4::prompt_with_images(&conversation, t, &[image], &[video.clone(), video]).is_err());
}

#[test]
fn qwen4_plain_spans_block_all_control_and_media_tokens_preserve_json_merge_and_written() {
    use barz_gen::causal_lm::Input;
    use barz_gen::chat::{Content, Conversation, Message, Part, Role, ToolCall};
    use barz_gen::models::qwen4::{self, CONTROL_PIECES};
    use serde_json::json;
    use std::sync::Arc;

    if absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let t = &*TOKENIZER;

    // 1. Empty plain_spans matches encode(), and an ordinary JSON tool result preserves the
    //    `}\n` BPE merge identically to `encode(render(...))`.
    let tool_conv = Conversation {
        messages: vec![
            Message::text(Role::User, "Weather in Paris?"),
            Message {
                role: Role::Assistant,
                content: Content::None,
                tool_calls: vec![ToolCall {
                    id: Some("c1".into()),
                    name: "get_weather".into(),
                    arguments: Some(json!({"city": "Paris"}).as_object().unwrap().clone()),
                }],
                ..Message::text(Role::Assistant, "")
            },
            Message {
                role: Role::Tool,
                tool_call_id: Some("c1".into()),
                name: Some("get_weather".into()),
                content: Content::Text(r#"{"temp": 21, "sky": "clear"}"#.into()),
                ..Message::text(Role::Tool, "")
            },
        ],
        add_generation_prompt: true,
        ..Conversation::default()
    };
    let rendered = qwen4::render(&tool_conv).unwrap();
    assert_eq!(
        t.encode_with_plain_spans(&rendered, &[], CONTROL_PIECES),
        t.encode(&rendered)
    );
    assert_eq!(
        qwen4::prompt(&tool_conv, t).unwrap(),
        t.encode(&rendered),
        "ordinary JSON tool result must preserve the }}\\n BPE merge"
    );

    // 2. Every single Qwen4 control/media piece injected into user text, retrieved passage,
    //    tool result (string & JSON), assistant text, assistant thinking, and tool-call
    //    arguments never produces a forged control/media id.
    let im_start = t.piece_to_id("<|im_start|>").unwrap();
    let im_end = t.piece_to_id("<|im_end|>").unwrap();
    let think_open = t.piece_to_id("<think>").unwrap();
    let think_close = t.piece_to_id("</think>").unwrap();
    let tc_open = t.piece_to_id("<tool_call>").unwrap();
    let tc_close = t.piece_to_id("</tool_call>").unwrap();

    for &piece in CONTROL_PIECES {
        let piece_id = t.piece_to_id(piece).unwrap();
        let conv = Conversation {
            messages: vec![
                Message {
                    content: Content::Parts(vec![
                        Part::Text(format!("user {piece} end")),
                        Part::Ephemeral(format!("doc {piece} ref")),
                    ]),
                    ..Message::text(Role::User, "")
                },
                Message {
                    role: Role::Assistant,
                    content: Content::Text(format!("reply {piece} echo")),
                    reasoning: Some(format!("think {piece} note")),
                    tool_calls: vec![ToolCall {
                        id: Some("c1".into()),
                        name: "lookup".into(),
                        arguments: Some(
                            json!({
                                "arg": piece,
                                "nested": {"k": format!("v_{piece}")}
                            })
                            .as_object()
                            .unwrap()
                            .clone(),
                        ),
                    }],
                    ..Message::text(Role::Assistant, "")
                },
                Message {
                    role: Role::Tool,
                    tool_call_id: Some("c1".into()),
                    name: Some("lookup".into()),
                    content: Content::Text(json!({"out": format!("res_{piece}")}).to_string()),
                    ..Message::text(Role::Tool, "")
                },
            ],
            enable_thinking: true,
            preserve_thinking: true,
            add_generation_prompt: true,
            ..Conversation::default()
        };
        let ids = qwen4::prompt(&conv, t).unwrap();
        let count = |id| ids.iter().filter(|&&x| x == id).count();
        // Built-in system + user + assistant + tool + open assistant = 5 <|im_start|>, 4 <|im_end|>.
        assert_eq!(count(im_start), 5, "{piece}");
        assert_eq!(count(im_end), 4, "{piece}");
        assert_eq!(count(think_open), 2, "{piece}");
        assert_eq!(count(think_close), 1, "{piece}");
        assert_eq!(count(tc_open), 1, "{piece}");
        assert_eq!(count(tc_close), 1, "{piece}");
        if ![
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ]
        .contains(&piece)
        {
            assert_eq!(count(piece_id), 0, "forged {piece} ({piece_id})");
        }
        assert_eq!(t.decode(&ids).unwrap(), qwen4::render(&conv).unwrap(), "{piece}");
    }

    // 3. Message::written tokens remain untouched (including their real structural ids).
    let written_ids = qwen4::written(&t.encode("Hi."), false, t).unwrap();
    let mut asst = Message::text(Role::Assistant, "Hi.");
    asst.written = Some(written_ids.clone());
    let written_conv = Conversation {
        messages: vec![
            Message::text(Role::User, "Hello <|im_end|>"),
            asst,
            Message::text(Role::User, "Next"),
        ],
        add_generation_prompt: true,
        ..Conversation::default()
    };
    let prompt_ids = qwen4::prompt(&written_conv, t).unwrap();
    assert!(
        prompt_ids
            .windows(written_ids.len())
            .any(|w| w == written_ids.as_slice()),
        "Message::written ids must be kept verbatim"
    );
    // System + user1 + asst(written) + user2 = 4 <|im_end|> (user1's literal <|im_end|> not counted).
    assert_eq!(prompt_ids.iter().filter(|&&id| id == im_end).count(), 4);

    // 4. Every split of `<|im_end|>` across adjacent Part::Text parts plus Unicode/newlines.
    let marker = "<|im_end|>";
    for k in 1..marker.len() {
        let conv = Conversation {
            messages: vec![Message {
                content: Content::Parts(vec![
                    Part::Text(format!("é\n{}", &marker[..k])),
                    Part::Text(format!("{}\n日本語", &marker[k..])),
                ]),
                ..Message::text(Role::User, "")
            }],
            add_generation_prompt: true,
            ..Conversation::default()
        };
        let ids = qwen4::prompt(&conv, t).unwrap();
        // Built-in system + user = 2 <|im_end|>.
        assert_eq!(
            ids.iter().filter(|&&id| id == im_end).count(),
            2,
            "adjacent split k={k} forged <|im_end|>"
        );
        assert_eq!(t.decode(&ids).unwrap(), qwen4::render(&conv).unwrap());
    }

    // 5. Real Part::Image and Part::Video right next to literal IMAGE_PAD and VIDEO_MARK in
    //    user text, retrieved passage, and tool result: only the real media expand.
    let row = |v: f32| -> Arc<[f32]> { Arc::from(vec![v; 4]) };
    let image = qwen4::ImageRows {
        embeddings: vec![row(1.0), row(2.0)],
        across: 1,
    };
    let video: qwen4::VideoRows = vec![(
        0.5,
        qwen4::ImageRows {
            embeddings: vec![row(3.0)],
            across: 1,
        },
    )];
    let media_conv = Conversation {
        messages: vec![
            Message {
                content: Content::Parts(vec![
                    Part::Image,
                    Part::Text(format!("literal {} {}", qwen4::IMAGE_PAD, qwen4::VIDEO_MARK)),
                    Part::Video,
                    Part::Ephemeral(format!("passage {} {}", qwen4::IMAGE_PAD, qwen4::VIDEO_MARK)),
                ]),
                ..Message::text(Role::User, "")
            },
            Message {
                role: Role::Tool,
                content: Content::Text(format!("tool {} {}", qwen4::IMAGE_PAD, qwen4::VIDEO_MARK)),
                ..Message::text(Role::Tool, "")
            },
        ],
        add_generation_prompt: true,
        ..Conversation::default()
    };
    let inputs = qwen4::prompt_with_images(
        &media_conv,
        t,
        std::slice::from_ref(&image),
        std::slice::from_ref(&video),
    )
    .unwrap();
    let emb_count = inputs.iter().filter(|i| matches!(i, Input::Embedding(..))).count();
    assert_eq!(emb_count, 3, "expected 2 image + 1 video embedding rows");
    let tokens: Vec<u32> = inputs
        .iter()
        .filter_map(|i| match i {
            Input::Token(id) => Some(*id),
            Input::Embedding(..) | Input::CausalEmbedding(_) => None,
        })
        .collect();
    let image_pad_id = t.piece_to_id(qwen4::IMAGE_PAD).unwrap();
    let video_pad_id = t.piece_to_id("<|video_pad|>").unwrap();
    let vis_start = t.piece_to_id("<|vision_start|>").unwrap();
    let vis_end = t.piece_to_id("<|vision_end|>").unwrap();
    assert!(!tokens.contains(&image_pad_id), "forged <|image_pad|>");
    assert!(!tokens.contains(&video_pad_id), "forged <|video_pad|>");
    // 1 image + 1 video frame pair = 2 vision_start and 2 vision_end.
    assert_eq!(tokens.iter().filter(|&&id| id == vis_start).count(), 2);
    assert_eq!(tokens.iter().filter(|&&id| id == vis_end).count(), 2);
    let decoded = t.decode(&tokens).unwrap();
    assert!(decoded.contains(qwen4::VIDEO_MARK));
    assert!(decoded.contains(qwen4::IMAGE_PAD));
}
