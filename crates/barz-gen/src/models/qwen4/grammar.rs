//! Qwen4's tool-call syntax as a [`Constraint`]: once the model starts a call, it can only
//! write a call to one of the offered tools, with arguments of the shapes their schemas
//! declare.
//!
//! The model writes freely until it emits `<tool_call>`: whether to call a tool is its
//! choice. Then, as [`super::render`] writes a call:
//!
//! - the tool: one of the offered tools' `\n<function={name}>\n`;
//! - its parameters, each `<parameter={key}>\n{value}\n</parameter>\n`, in the order the
//!   tool declares them, each required one present and each optional one present or not, as
//!   the model chooses;
//! - each value by its schema. A parameter's own value is text between its tags:
//!   - a `string`: anything, up to the closing `\n</parameter>`;
//!   - an `enum` of strings: one of its values, as it is;
//!   - anything else, as JSON (below);
//! - then `</function>\n` and `</tool_call>`, after which the model writes freely again, and
//!   another call is held to the same syntax.
//!
//! JSON is as Python's `json.dumps` writes it, which is how the model is shown its own past
//! calls: `, ` between items and `: ` after a key.
//!
//! - an `integer` or `number`: numeric characters, at least one;
//! - a `boolean`: `true` or `false`;
//! - a `string`: `"`, anything, `"` (a backslash taking the character after it); an `enum`
//!   of strings: one of its values, quoted;
//! - an `object` with `properties`: `{`, its `"key": value` pairs in declared order, `}`;
//! - an `array` with `items`: `[`, items, `]`, between `minItems` and `maxItems` of them
//!   when the schema says;
//! - `null` too, where the schema is `nullable` or its `type` includes `"null"`.
//!
//! What it cannot constrain fully it refuses when it is built, as Gemma 4's does: a value of
//! several types, an object without `properties`, an array without `items`, an enum of other
//! than strings, and `maxItems` past [`MAX_UNROLLED_ITEMS`].
//!
//! No token that is one of the model's own marks (the end of its turn, its thinking's
//! marks) is allowed inside a call. The syntax is built as a graph and walked by
//! `crate::grammar::CallGrammar`.

use super::Error;
use crate::chat::Tool;
use crate::constraint::{Allowed, Constraint};
use crate::grammar::{CallGrammar, Graph, MAX_UNROLLED_ITEMS, Node, TokenTexts, schema_type};
use crate::tokenizer::{TokenId, Tokenizer};
use serde_json::{Map, Value};
use std::sync::Arc;

const TOOL_CALL: &str = "<tool_call>";
const END_CALL: &str = "</tool_call>";
/// What ends a parameter's value.
const END_VALUE: &str = "\n</parameter>";

/// `tokenizer`'s tokens' texts as Qwen4's grammar reads them; an error if it lacks Qwen4's
/// tokens. Made once and shared by every grammar built over the tokenizer
/// ([`ToolGrammar::with_texts`]).
pub fn token_texts(tokenizer: &Tokenizer) -> Result<TokenTexts, Error> {
    // The call's own two, and the model's other marks, which no call may hold.
    let specials = [
        TOOL_CALL,
        END_CALL,
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_response>",
        "</tool_response>",
    ];
    TokenTexts::new(tokenizer, &specials, &['>', '"']).map_err(Error)
}

/// Qwen4's tool-call syntax for a set of tools, as a [`Constraint`].
#[derive(Debug, Clone)]
pub struct ToolGrammar(CallGrammar);

struct Builder {
    graph: Graph,
}

impl Builder {
    /// A parameter's value of `schema` after `from`, through its closing tag's line;
    /// returns the node it ends at.
    fn parameter(&mut self, from: usize, schema: &Value, at: &str) -> Result<usize, Error> {
        let (ty, _) = schema_type(schema, at).map_err(Error)?;
        let closed = match (ty.as_str(), schema["enum"].as_array()) {
            ("string", Some(values)) => {
                let end = self.graph.node(Node::Empty);
                for value in values {
                    let value = value
                        .as_str()
                        .ok_or_else(|| Error(format!("{at}: an enum of other than strings cannot be constrained")))?;
                    let node = self.graph.text(from, value);
                    self.graph.edge(node, end);
                }
                self.graph.text(end, END_VALUE)
            }
            // Its text runs to the closing tag: it is what ends it.
            ("string", None) => self.graph.then(from, Node::UntilText(END_VALUE.chars().collect())),
            _ => {
                let value = self.json(from, schema, at)?;
                self.graph.text(value, END_VALUE)
            }
        };
        Ok(self.graph.text(closed, "\n"))
    }

    /// A JSON value of `schema` after `from`; returns the node it ends at. `at` names it in
    /// errors.
    fn json(&mut self, from: usize, schema: &Value, at: &str) -> Result<usize, Error> {
        let (ty, nullable) = schema_type(schema, at).map_err(Error)?;
        let graph = &mut self.graph;
        let end = graph.node(Node::Empty);
        if nullable {
            let null = graph.text(from, "null");
            graph.edge(null, end);
        }
        let last = match (ty.as_str(), schema["enum"].as_array()) {
            ("string", Some(values)) => {
                let done = graph.node(Node::Empty);
                for value in values {
                    if !value.is_string() {
                        return Err(Error(format!(
                            "{at}: an enum of other than strings cannot be constrained"
                        )));
                    }
                    // Quoted and escaped as JSON writes it.
                    let node = graph.text(from, &value.to_string());
                    graph.edge(node, done);
                }
                done
            }
            ("string", None) => {
                let open = graph.text(from, "\"");
                graph.then(open, Node::Quoted)
            }
            ("integer" | "number", _) => graph.then(from, Node::Number),
            ("boolean", _) => {
                let done = graph.node(Node::Empty);
                for word in ["true", "false"] {
                    let node = graph.text(from, word);
                    graph.edge(node, done);
                }
                done
            }
            ("object", _) => {
                let properties = schema["properties"]
                    .as_object()
                    .filter(|p| !p.is_empty())
                    .ok_or_else(|| Error(format!("{at}: an object without properties cannot be constrained")))?;
                let open = graph.text(from, "{");
                let pairs = self.pairs(open, properties, &schema["required"], at)?;
                self.graph.text(pairs, "}")
            }
            ("array", _) => {
                let items = schema
                    .get("items")
                    .filter(|i| i.is_object())
                    .ok_or_else(|| Error(format!("{at}: an array without items cannot be constrained")))?;
                let count = |key: &str| schema[key].as_u64().map(|n| n as usize);
                let (min, max) = (count("minItems").unwrap_or(0), count("maxItems"));
                if max.is_some_and(|max| max > MAX_UNROLLED_ITEMS || max < min) {
                    return Err(Error(format!(
                        "{at}: maxItems {max:?} (with minItems {min}) cannot be constrained; at most {MAX_UNROLLED_ITEMS}"
                    )));
                }
                let open = graph.text(from, "[");
                let close = graph.node(Node::Literal(vec![']']));
                self.array(open, close, items, (min, max), at)?;
                close
            }
            (other, _) => {
                return Err(Error(format!("{at}: a value of type {other:?} cannot be constrained")));
            }
        };
        self.graph.edge(last, end);
        Ok(end)
    }

    /// An array's items after `open`, each joined by `, `, going on to `close`: at least
    /// `min`; at most `max`, else any number.
    fn array(
        &mut self,
        open: usize,
        close: usize,
        items: &Value,
        (min, max): (usize, Option<usize>),
        at: &str,
    ) -> Result<(), Error> {
        let item_at = format!("{at}[]");
        if min == 0 {
            self.graph.edge(open, close);
        }
        match max {
            // Each item a copy, so the count is known: past `min`, each may be the last.
            Some(max) => {
                let mut before = open;
                for n in 1..=max {
                    let from = if n == 1 { before } else { self.graph.text(before, ", ") };
                    before = self.json(from, items, &item_at)?;
                    if n >= min {
                        self.graph.edge(before, close);
                    }
                }
            }
            // The first `min` items copied, then one that may repeat.
            None => {
                let mut before = open;
                for n in 1..=min.max(1) {
                    let from = if n == 1 { before } else { self.graph.text(before, ", ") };
                    before = self.json(from, items, &item_at)?;
                }
                self.graph.edge(before, close);
                let comma = self.graph.text(before, ", ");
                let again = self.json(comma, items, &item_at)?;
                self.graph.edge(again, comma);
                self.graph.edge(again, close);
            }
        }
        Ok(())
    }

    /// A JSON object's `"key": value` pairs after `from`, keys in declared order, required
    /// ones present and optional ones as the model chooses, joined by `, `; returns the node
    /// they end at.
    fn pairs(
        &mut self,
        from: usize,
        properties: &Map<String, Value>,
        required: &Value,
        at: &str,
    ) -> Result<usize, Error> {
        let required = required_keys(required);
        // Two entries per key: before it with nothing yet written, and with something
        // written (so a `, ` comes first).
        let mut before: [usize; 2] = [from, self.graph.node(Node::Empty)];
        for (key, schema) in properties {
            let after = [self.graph.node(Node::Empty), self.graph.node(Node::Empty)];
            for written in [0, 1] {
                if !required.contains(&key.as_str()) {
                    self.graph.edge(before[written], after[written]);
                }
                let separator = if written == 1 { ", " } else { "" };
                let name = format!("{separator}{}: ", Value::String(key.clone()));
                let name = self.graph.text(before[written], &name);
                let value = self.json(name, schema, &format!("{at}.{key}"))?;
                self.graph.edge(value, after[1]);
            }
            before = after;
        }
        let end = self.graph.node(Node::Empty);
        self.graph.edge(before[0], end);
        self.graph.edge(before[1], end);
        Ok(end)
    }
}

fn required_keys(required: &Value) -> Vec<&str> {
    required
        .as_array()
        .map(|r| r.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

impl ToolGrammar {
    /// The grammar of calls to `tools` (OpenAI-style declarations, as [`super::render`]
    /// takes them), in `tokenizer`'s tokens.
    pub fn new(tools: &[Tool], tokenizer: &Tokenizer) -> Result<Self, Error> {
        Self::with_texts(tools, Arc::new(token_texts(tokenizer)?))
    }

    /// [`ToolGrammar::new`], over a tokenizer's texts made before ([`token_texts`]): what a
    /// caller building a grammar for every turn keeps.
    pub fn with_texts(tools: &[Tool], tokens: Arc<TokenTexts>) -> Result<Self, Error> {
        let end_call = tokens.special(END_CALL);
        let mut builder = Builder {
            graph: Graph::default(),
        };
        let root = builder.graph.node(Node::Empty);
        let mut names = Vec::new();
        for (index, tool) in tools.iter().enumerate() {
            let function = tool.get("function").unwrap_or(tool);
            let name = function["name"]
                .as_str()
                .ok_or_else(|| Error("a tool without a name".into()))?;
            builder.graph.tool = None;
            let call = builder.graph.text(root, &format!("\n<function={name}>\n"));
            builder.graph.tool = Some(index);
            let mut before = builder.graph.then(call, Node::Empty);
            let parameters = &function["parameters"];
            let required = required_keys(&parameters["required"]);
            for (key, schema) in parameters["properties"].as_object().into_iter().flatten() {
                let after = builder.graph.node(Node::Empty);
                if !required.contains(&key.as_str()) {
                    builder.graph.edge(before, after);
                }
                let open = builder.graph.text(before, &format!("<parameter={key}>\n"));
                let value = builder.parameter(open, schema, &format!("{name}.{key}"))?;
                builder.graph.edge(value, after);
                before = after;
            }
            let close = builder.graph.text(before, "</function>\n");
            let end = builder.graph.special(close, end_call);
            builder.graph.then(end, Node::Accept);
            names.push(name.to_string());
        }
        if names.is_empty() {
            return Err(Error("no tools to call".into()));
        }
        // A call written, the model may write another.
        let open = tokens.special(TOOL_CALL);
        Ok(ToolGrammar(CallGrammar::new(
            builder.graph,
            root,
            names,
            tokens,
            open,
            true,
        )))
    }

    /// The tool being called, once its name is written.
    pub fn tool(&self) -> Option<&str> {
        self.0.tool()
    }
}

impl Constraint for ToolGrammar {
    fn allowed(&self) -> Allowed<'_> {
        self.0.allowed()
    }

    fn advance(&mut self, token: TokenId) {
        self.0.advance(token)
    }
}
