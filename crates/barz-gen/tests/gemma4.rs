//! barz's tokenizer on Gemma 4's own tokenizer.json against Hugging Face's tokenizers (which
//! transformers' AutoTokenizer was checked to agree with when the reference was made): the
//! same ids and the same decoded text for every test input (nix/testdata/gemma4-tokenizer.nix).
//!
//! Not on aarch64-linux, where the flake has no converter environment to make the reference.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_gen::tokenizer::Tokenizer;
use barz_testing::absent;
use std::path::PathBuf;
use std::sync::LazyLock;

fn testdata() -> PathBuf {
    barz_testing::data_path("BARZ_GEMMA4_TOKENIZER_TESTDATA")
}

static TOKENIZER: LazyLock<Tokenizer> =
    LazyLock::new(|| Tokenizer::from_hf_json(&std::fs::read(testdata().join("tokenizer.json")).unwrap()).unwrap());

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
    if absent("BARZ_GEMMA4_TOKENIZER_TESTDATA") {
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
        wrong.join("\n")
    );
}

#[test]
fn knows_gemma4s_turn_and_tool_tokens() {
    if absent("BARZ_GEMMA4_TOKENIZER_TESTDATA") {
        return;
    }
    let t = &*TOKENIZER;
    for (token, id) in [
        ("<bos>", 2),
        ("<eos>", 1),
        ("<|turn>", 105),
        ("<turn|>", 106),
        ("<|tool_call>", 48),
        ("<|image|>", 258880),
    ] {
        assert_eq!(t.piece_to_id(token), Some(id), "{token}");
        assert_eq!(t.encode(token), [id], "{token} encodes whole");
    }
    assert_eq!(t.vocab_size(), 262144);
}

/// The text of a call to `name` with `arguments`, as the renderer writes it, through to
/// `<|tool_response>`, where the grammar ends.
fn call_text(name: &str, arguments: serde_json::Value) -> String {
    use barz_gen::chat::{Conversation, Message, Role, ToolCall};
    let mut message = Message::text(Role::Assistant, "");
    message.tool_calls = vec![ToolCall {
        id: None,
        name: name.into(),
        arguments: Some(arguments.as_object().unwrap().clone()),
    }];
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, "?"), message],
        ..Conversation::default()
    };
    let text = barz_gen::models::gemma4::render(&conversation).unwrap();
    let start = text.find("<|tool_call>").unwrap();
    let end = text.find("<tool_call|>").unwrap() + "<tool_call|>".len();
    format!("{}<|tool_response>", &text[start..end])
}

/// Walks `grammar` through `target`: at each step, of the tokens it allows, the one whose
/// text continues `target` furthest (in a string, where it allows any, the tokenizer's own
/// next token). Returns the text written once the grammar is done, or why it stopped.
fn write_under(grammar: &mut barz_gen::models::gemma4::ToolGrammar, target: &str) -> Result<String, String> {
    use barz_gen::constraint::{Allowed, Constraint};
    let t = &*TOKENIZER;
    let mut written: Vec<u32> = Vec::new();
    while !grammar.done() {
        let text = t.decode(&written).unwrap();
        let rest = target
            .strip_prefix(text.as_str())
            .ok_or_else(|| format!("wrote {text:?}, not a prefix of {target:?}"))?;
        if rest.is_empty() {
            return Err(format!("wrote all of {target:?} and the grammar is not done"));
        }
        let candidates: Vec<u32> = match grammar.allowed() {
            Allowed::Any | Allowed::AllBut(_) => t.encode(rest).into_iter().take(1).collect(),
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
    Ok(t.decode(&written).unwrap())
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
                    "x1": {"type": "number"}, "y1": {"type": "number"},
                    "Confidence": {"type": "number"}
                }, "required": ["label", "x0", "y0", "x1", "y1"]}},
                "color": {"type": "string", "enum": ["red", "green", "blue"]},
                "note": {"type": ["string", "null"]},
                "follow": {"type": "boolean"}
            }, "required": ["boxes"]}
        }}),
        json!({"type": "function", "function": {
            "name": "tag",
            "description": "Tags the photo.",
            "parameters": {"type": "object", "properties": {
                "tags": {"type": "array", "maxItems": 3, "items": {"type": "string"}},
                "scores": {"type": "array", "items": {"type": "integer"}},
                "where": {"type": "object", "properties": {
                    "lat": {"type": "number"}, "lon": {"type": "number"},
                    "name": {"type": "string", "nullable": true}
                }, "required": ["lat", "lon"]}
            }, "required": ["tags"]}
        }}),
        json!({"type": "function", "function": {
            "name": "get_weather",
            "description": "Gets the current weather in a city.",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
            }, "required": ["city", "unit"]}
        }}),
    ]
}

#[test]
fn the_tool_grammar_writes_every_call_the_renderer_writes() {
    use barz_gen::models::gemma4::ToolGrammar;
    use serde_json::json;
    if absent("BARZ_GEMMA4_TOKENIZER_TESTDATA") {
        return;
    }
    let tools = shaped_tools();
    let calls = [
        (
            "draw_boxes",
            json!({"boxes": [{"label": "chair", "x0": 10, "y0": 20.5, "x1": 110, "y1": 220}]}),
        ),
        (
            "draw_boxes",
            json!({"boxes": [
                {"label": "chair", "x0": 1, "y0": 2, "x1": 3, "y1": 4, "Confidence": 0.9},
                {"label": "a \"table\", maybe", "x0": -1.5, "y0": 0, "x1": 1e3, "y1": 7}
            ], "color": "green", "note": null, "follow": true}),
        ),
        (
            "draw_boxes",
            json!({"boxes": [{"label": "x", "x0": 0, "y0": 0, "x1": 0, "y1": 0}], "note": "a note"}),
        ),
        ("tag", json!({"tags": []})),
        ("tag", json!({"tags": ["kitchen", "morning", "two chairs"]})),
        (
            "tag",
            json!({"tags": ["one"], "scores": [3, -2, 100], "where": {"lat": 48.85, "lon": 2.35}}),
        ),
        (
            "tag",
            json!({"tags": ["one"], "scores": [], "where": {"lat": 1, "lon": 2, "name": null}}),
        ),
        (
            "tag",
            json!({"tags": ["one"], "where": {"lat": 1, "lon": 2, "name": "Paris"}}),
        ),
        ("get_weather", json!({"city": "Paris", "unit": "celsius"})),
    ];
    for (name, arguments) in calls {
        let target = call_text(name, arguments);
        let mut grammar = ToolGrammar::new(&tools, &TOKENIZER).unwrap();
        let written = write_under(&mut grammar, &target).unwrap_or_else(|why| panic!("{name}: {why}"));
        assert_eq!(written, target);
        assert_eq!(grammar.tool(), None, "done");
        // What the grammar wrote reads back as the call.
        let response = barz_gen::models::gemma4::parse_response(&written.replace("<|tool_response>", "")).unwrap();
        assert_eq!(response.tool_calls[0].name, name);
    }
}

#[test]
fn the_tool_grammar_refuses_calls_its_schemas_do_not_allow() {
    use barz_gen::models::gemma4::ToolGrammar;
    use serde_json::json;
    if absent("BARZ_GEMMA4_TOKENIZER_TESTDATA") {
        return;
    }
    let tools = shaped_tools();
    let wrong = [
        // A required array left out, and one emptied below its minItems.
        ("draw_boxes", json!({"color": "red"})),
        ("draw_boxes", json!({"boxes": []})),
        // A required key of an item left out.
        (
            "draw_boxes",
            json!({"boxes": [{"label": "chair", "x0": 1, "y0": 2, "x1": 3}]}),
        ),
        // A value outside its enum, a string for a number, a number for a boolean.
        (
            "draw_boxes",
            json!({"boxes": [{"label": "c", "x0": 1, "y0": 2, "x1": 3, "y1": 4}], "color": "pink"}),
        ),
        (
            "draw_boxes",
            json!({"boxes": [{"label": "c", "x0": "one", "y0": 2, "x1": 3, "y1": 4}]}),
        ),
        (
            "draw_boxes",
            json!({"boxes": [{"label": "c", "x0": 1, "y0": 2, "x1": 3, "y1": 4}], "follow": 1}),
        ),
        // More items than maxItems; null where the schema does not allow it; a key it does
        // not declare.
        ("tag", json!({"tags": ["a", "b", "c", "d"]})),
        ("tag", json!({"tags": null})),
        ("tag", json!({"tags": ["a"], "colour": "red"})),
        ("get_weather", json!({"city": "Paris", "unit": "kelvin"})),
    ];
    for (name, arguments) in wrong {
        let target = call_text(name, arguments.clone());
        let mut grammar = ToolGrammar::new(&tools, &TOKENIZER).unwrap();
        assert!(
            write_under(&mut grammar, &target).is_err(),
            "{name} {arguments}: the grammar wrote it"
        );
    }
}

#[test]
fn the_tool_grammar_refuses_schemas_it_cannot_constrain_fully() {
    use barz_gen::models::gemma4::ToolGrammar;
    use serde_json::json;
    if absent("BARZ_GEMMA4_TOKENIZER_TESTDATA") {
        return;
    }
    let tool = |parameters: serde_json::Value| json!({"type": "function", "function": {"name": "t", "description": "", "parameters": parameters}});
    for (what, schema) in [
        ("anyOf", json!({"anyOf": [{"type": "string"}, {"type": "number"}]})),
        ("several types", json!({"type": ["string", "number"]})),
        ("an object without properties", json!({"type": "object"})),
        ("an array without items", json!({"type": "array"})),
        ("an enum of numbers", json!({"type": "string", "enum": [1, 2]})),
        (
            "too many items",
            json!({"type": "array", "items": {"type": "string"}, "maxItems": 1000}),
        ),
        ("no type", json!({"description": "anything"})),
    ] {
        let tools = [tool(
            json!({"type": "object", "properties": {"v": schema}, "required": ["v"]}),
        )];
        assert!(ToolGrammar::new(&tools, &TOKENIZER).is_err(), "{what} was accepted");
    }
}

#[test]
fn gemma4_plain_spans_block_all_control_and_media_tokens_on_real_hf_tokenizer() {
    use barz_gen::chat::{Content, Conversation, Message, Part, Role, ToolCall, ToolResponse};
    use barz_gen::models::gemma4::{self, CONTROL_PIECES};
    use serde_json::json;
    use std::sync::Arc;

    if absent("BARZ_GEMMA4_TOKENIZER_TESTDATA") {
        return;
    }
    let t = &*TOKENIZER;

    // 1. Empty plain_spans matches encode() identically.
    let ordinary = Conversation {
        messages: vec![
            Message::text(Role::System, "You are helpful."),
            Message::text(Role::User, "Hello\n\n<table><tr><td>1</td></tr></table>"),
            Message::text(Role::Assistant, "Sure.\n\nDone."),
        ],
        add_generation_prompt: true,
        ..Conversation::default()
    };
    let rendered_ordinary = gemma4::render(&ordinary).unwrap();
    assert_eq!(
        t.encode_with_plain_spans(&rendered_ordinary, &[], CONTROL_PIECES),
        t.encode(&rendered_ordinary)
    );
    // Ordinary prose (including whitespace runs and HTML) produces identical ids to encode().
    assert_eq!(gemma4::prompt(&ordinary, t).unwrap(), t.encode(&rendered_ordinary));

    // 2. Every single Gemma 4 control/media piece injected into user text, retrieved passage,
    //    assistant text, assistant thinking, tool-call arguments (keys & values), and tool
    //    results (string & nested object) never produces its control token id inside the payload.
    let bos = t.piece_to_id("<bos>").unwrap();
    let turn_start = t.piece_to_id("<|turn>").unwrap();
    let turn_end = t.piece_to_id("<turn|>").unwrap();
    let quote = t.piece_to_id("<|\"|>").unwrap();
    let call_open = t.piece_to_id("<|tool_call>").unwrap();
    let call_close = t.piece_to_id("<tool_call|>").unwrap();
    let resp_open = t.piece_to_id("<|tool_response>").unwrap();
    let resp_close = t.piece_to_id("<tool_response|>").unwrap();
    let chan_open = t.piece_to_id("<|channel>").unwrap();
    let chan_close = t.piece_to_id("<channel|>").unwrap();
    let image_id = t.piece_to_id("<|image|>").unwrap();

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
                                "arg": format!("{piece} and {piece}"),
                                "nested": { format!("k_{piece}"): format!("v_{piece}") }
                            })
                            .as_object()
                            .unwrap()
                            .clone(),
                        ),
                    }],
                    tool_responses: vec![ToolResponse {
                        name: Some("lookup".into()),
                        response: json!({
                            "val": piece,
                            "inner": { format!("rk_{piece}"): format!("rv_{piece}") }
                        }),
                    }],
                    ..Message::text(Role::Assistant, "")
                },
                Message::text(Role::User, "next"),
            ],
            enable_thinking: true,
            preserve_thinking: true,
            add_generation_prompt: true,
            ..Conversation::default()
        };
        let ids = gemma4::prompt(&conv, t).unwrap();
        let count = |id| ids.iter().filter(|&&x| x == id).count();
        // Exact expected structural counts (system + user + model + user + open model):
        assert_eq!(count(bos), 1, "{piece}");
        assert_eq!(count(turn_start), 5, "{piece}");
        assert_eq!(count(turn_end), 4, "{piece}");
        assert_eq!(count(call_open), 1, "{piece}");
        assert_eq!(count(call_close), 1, "{piece}");
        assert_eq!(count(resp_open), 1, "{piece}");
        assert_eq!(count(resp_close), 1, "{piece}");
        assert_eq!(count(chan_open), 1, "{piece}");
        assert_eq!(count(chan_close), 1, "{piece}");
        // Four quoted strings in tool_call (arg, nested value) + tool_response (val, inner value) = 8 QUOTE tokens.
        assert_eq!(count(quote), 8, "{piece}: expected 8 real QUOTE delimiters");
        // For pieces not used as real structural syntax in this conversation, count must be 0.
        if ![
            "<bos>",
            "<|turn>",
            "<turn|>",
            "<|think|>",
            "<|channel>",
            "<channel|>",
            "<|tool_call>",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|\"|>",
        ]
        .contains(&piece)
        {
            assert_eq!(count(piece_id), 0, "forged {piece} ({piece_id})");
        }
        // Decoded text matches render() verbatim for every piece (for `<|channel>` in model
        // text, canonical `strip_thinking` strips from `<|channel>` onward inside render()).
        let decoded = t.decode(&ids).unwrap();
        assert_eq!(decoded, gemma4::render(&conv).unwrap(), "{piece}");
        assert!(decoded.contains(&format!("user {piece} end")), "{piece}");
        assert!(decoded.contains(&format!("doc {piece} ref")), "{piece}");
        assert!(decoded.contains(&format!("think {piece} note")), "{piece}");
        assert!(decoded.contains(&format!("v_{piece}")), "{piece}");
        assert!(decoded.contains(&format!("rv_{piece}")), "{piece}");
        if piece != "<|channel>" && piece != "<channel|>" {
            assert!(decoded.contains(&format!("reply {piece} echo")), "{piece}");
        }
    }

    // 3. Real `<|"|>` delimiter right next to a literal `<|"|>` copy in tool_call & tool_response.
    let quote_adjacent = Conversation {
        messages: vec![
            Message::text(Role::User, "q"),
            Message {
                role: Role::Assistant,
                content: Content::None,
                tool_calls: vec![ToolCall {
                    id: Some("c1".into()),
                    name: "f".into(),
                    arguments: Some(json!({"s": "<|\"|>"}).as_object().unwrap().clone()),
                }],
                ..Message::text(Role::Assistant, "")
            },
            Message {
                role: Role::Tool,
                tool_call_id: Some("c1".into()),
                name: Some("f".into()),
                content: Content::Text("<|\"|>".into()),
                ..Message::text(Role::Tool, "")
            },
        ],
        add_generation_prompt: true,
        ..Conversation::default()
    };
    let ids = gemma4::prompt(&quote_adjacent, t).unwrap();
    // 2 real QUOTE around tool_call.s + 2 real QUOTE around tool_response.value = 4 total.
    assert_eq!(ids.iter().filter(|&&id| id == quote).count(), 4);
    assert_eq!(t.decode(&ids).unwrap(), gemma4::render(&quote_adjacent).unwrap());

    // 4. Every split of `<turn|>` across two adjacent Part::Text parts plus Unicode/newlines.
    let marker = "<turn|>";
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
        let ids = gemma4::prompt(&conv, t).unwrap();
        assert_eq!(
            ids.iter().filter(|&&id| id == turn_end).count(),
            1,
            "adjacent split k={k} forged <turn|>"
        );
        assert_eq!(t.decode(&ids).unwrap(), gemma4::render(&conv).unwrap());
    }

    // 5. Real Part::Image next to literal `<|image|>` in user text and retrieved passage:
    //    expand_images expands ONLY the real image.
    let with_img = Conversation {
        messages: vec![Message {
            content: Content::Parts(vec![
                Part::Image,
                Part::Text("<|image|>".into()),
                Part::Ephemeral("ref <|image|>".into()),
            ]),
            ..Message::text(Role::User, "")
        }],
        add_generation_prompt: true,
        ..Conversation::default()
    };
    let ids = gemma4::prompt(&with_img, t).unwrap();
    assert_eq!(ids.iter().filter(|&&id| id == image_id).count(), 1);
    let rows = vec![vec![Arc::from([0.0f32; 4]); 2]];
    let expanded = gemma4::expand_images(&ids, &rows).unwrap();
    assert_eq!(
        expanded
            .iter()
            .filter(|i| matches!(i, barz_gen::causal_lm::Input::Embedding(..)))
            .count(),
        2
    );

    // 6. System prose stays trusted (outside plain spans).
    let sys_conv = Conversation {
        messages: vec![
            Message::text(Role::System, "marker <|think|>"),
            Message::text(Role::User, "hi"),
        ],
        add_generation_prompt: true,
        ..Conversation::default()
    };
    let think_id = t.piece_to_id("<|think|>").unwrap();
    assert_eq!(
        gemma4::prompt(&sys_conv, t)
            .unwrap()
            .iter()
            .filter(|&&id| id == think_id)
            .count(),
        1
    );
}
