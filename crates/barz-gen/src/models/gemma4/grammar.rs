//! Gemma 4's tool-call syntax as a [`Constraint`]: once the model starts a call, it can only
//! write a call to one of the offered tools, with arguments of the shapes their schemas
//! declare.
//!
//! The model writes freely until it emits `<|tool_call>`: whether to call a tool is its
//! choice. Then:
//!
//! - the tool: one of the offered tools' `call:{name}{`;
//! - its arguments, an object: `key:value` pairs joined by `,`, keys in the order
//!   [`super::render`] writes them (sorted, case ignored), each required key present and each
//!   optional one present or not, as the model chooses;
//! - each value by its schema:
//!   - an `enum` of strings: one of its values, quoted;
//!   - a `string`: `<|"|>`, anything, `<|"|>`;
//!   - an `integer` or `number`: numeric characters, at least one;
//!   - a `boolean`: `true` or `false`;
//!   - an `object` with `properties`: `{`, its pairs as above, `}`;
//!   - an `array` with `items`: `[`, items joined by `,`, `]`, between `minItems` and
//!     `maxItems` of them when the schema says;
//!   - `null` too, where the schema is `nullable` or its `type` includes `"null"`;
//! - then `}`, `<tool_call|>` and `<|tool_response>`, where the model waits for the result.
//!
//! What it cannot constrain fully it refuses when it is built, rather than half-constraining:
//! a value of several types (`anyOf`, `oneOf`, a `type` list of more than one besides
//! `"null"`), an object without `properties`, an array without `items`, an enum of other than
//! strings, and `maxItems` past [`MAX_UNROLLED_ITEMS`].
//!
//! The syntax is built as a graph and walked by `crate::grammar::CallGrammar`, which says
//! how text is matched against it.

use super::{Error, QUOTE};
use crate::chat::Tool;
use crate::constraint::{Allowed, Constraint};
use crate::grammar::{CallGrammar, Graph, Node, TokenTexts, schema_type};
use crate::models::py;
use crate::tokenizer::{TokenId, Tokenizer};
use serde_json::{Map, Value};
use std::sync::Arc;

pub use crate::grammar::MAX_UNROLLED_ITEMS;

const TOOL_CALL: &str = "<|tool_call>";
const END_CALL: &str = "<tool_call|>";
const RESPONSE: &str = "<|tool_response>";

/// `tokenizer`'s tokens' texts as Gemma 4's grammar reads them; an error if it lacks Gemma
/// 4's call tokens. Made once and shared by every grammar built over the tokenizer
/// ([`ToolGrammar::with_texts`]).
pub fn token_texts(tokenizer: &Tokenizer) -> Result<TokenTexts, Error> {
    TokenTexts::new(tokenizer, &[TOOL_CALL, END_CALL, RESPONSE, QUOTE], &[]).map_err(Error)
}

/// Gemma 4's tool-call syntax for a set of tools, as a [`Constraint`].
#[derive(Debug, Clone)]
pub struct ToolGrammar(CallGrammar);

/// What building the graph needs: the quote's token, and the graph so far.
struct Builder {
    quote: TokenId,
    graph: Graph,
}

impl Builder {
    /// A value of `schema` after `from`; returns the node it ends at. `at` names it in
    /// errors.
    fn value(&mut self, from: usize, schema: &Value, at: &str) -> Result<usize, Error> {
        let (ty, nullable) = schema_type(schema, at).map_err(Error)?;
        let graph = &mut self.graph;
        let end = graph.node(Node::Empty);
        if nullable {
            let null = graph.text(from, "null");
            graph.edge(null, end);
        }
        let last = match (ty.as_str(), schema["enum"].as_array()) {
            ("string", Some(values)) => {
                let open = graph.special(from, self.quote);
                let close = graph.node(Node::Special(self.quote));
                for value in values {
                    let value = value
                        .as_str()
                        .ok_or_else(|| Error(format!("{at}: an enum of other than strings cannot be constrained")))?;
                    let node = graph.text(open, value);
                    graph.edge(node, close);
                }
                close
            }
            ("string", None) => {
                let open = graph.special(from, self.quote);
                graph.then(open, Node::Until(self.quote))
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

    /// An array's items after `open`, each joined by `,`, going on to `close`: at least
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
                    let from = if n == 1 { before } else { self.graph.text(before, ",") };
                    before = self.value(from, items, &item_at)?;
                    if n >= min {
                        self.graph.edge(before, close);
                    }
                }
            }
            // The first `min` items copied, then one that may repeat.
            None => {
                let mut before = open;
                for n in 1..=min.max(1) {
                    let from = if n == 1 { before } else { self.graph.text(before, ",") };
                    before = self.value(from, items, &item_at)?;
                }
                self.graph.edge(before, close);
                let comma = self.graph.text(before, ",");
                let again = self.value(comma, items, &item_at)?;
                self.graph.edge(again, comma);
                self.graph.edge(again, close);
            }
        }
        Ok(())
    }

    /// An object's `key:value` pairs after `from`, keys in render order, required ones
    /// present and optional ones as the model chooses, joined by `,`; returns the node they
    /// end at.
    fn pairs(
        &mut self,
        from: usize,
        properties: &Map<String, Value>,
        required: &Value,
        at: &str,
    ) -> Result<usize, Error> {
        let required: Vec<&str> = required
            .as_array()
            .map(|r| r.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        // Two entries per key: before it with nothing yet written, and with something
        // written (so a `,` comes first).
        let mut before: [usize; 2] = [from, self.graph.node(Node::Empty)];
        for (key, schema) in py::dictsort(properties) {
            let after = [self.graph.node(Node::Empty), self.graph.node(Node::Empty)];
            for written in [0, 1] {
                if !required.contains(&key.as_str()) {
                    self.graph.edge(before[written], after[written]);
                }
                let separator = if written == 1 { "," } else { "" };
                let name = self.graph.text(before[written], &format!("{separator}{key}:"));
                let value = self.value(name, schema, &format!("{at}.{key}"))?;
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

impl ToolGrammar {
    /// The grammar of calls to `tools` (OpenAI-style declarations, as [`super::render`]
    /// takes them), in `tokenizer`'s tokens.
    pub fn new(tools: &[Tool], tokenizer: &Tokenizer) -> Result<Self, Error> {
        Self::with_texts(tools, Arc::new(token_texts(tokenizer)?))
    }

    /// [`ToolGrammar::new`], over a tokenizer's texts made before ([`token_texts`]): what a
    /// caller building a grammar for every turn keeps.
    pub fn with_texts(tools: &[Tool], tokens: Arc<TokenTexts>) -> Result<Self, Error> {
        let (end_call, response) = (tokens.special(END_CALL), tokens.special(RESPONSE));
        let mut builder = Builder {
            quote: tokens.special(QUOTE),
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
            let call = builder.graph.text(root, &format!("call:{name}{{"));
            builder.graph.tool = Some(index);
            let start = builder.graph.then(call, Node::Empty);
            let parameters = &function["parameters"];
            let properties = parameters["properties"].as_object().cloned().unwrap_or_default();
            let pairs = builder.pairs(start, &properties, &parameters["required"], name)?;
            let close = builder.graph.text(pairs, "}");
            let end = builder.graph.special(close, end_call);
            let waiting = builder.graph.special(end, response);
            builder.graph.then(waiting, Node::Accept);
            names.push(name.to_string());
        }
        if names.is_empty() {
            return Err(Error("no tools to call".into()));
        }
        // One call, then the model waits for its result.
        let open = tokens.special(TOOL_CALL);
        Ok(ToolGrammar(CallGrammar::new(
            builder.graph,
            root,
            names,
            tokens,
            open,
            false,
        )))
    }

    /// Whether a call has been written.
    pub fn done(&self) -> bool {
        self.0.done()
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
