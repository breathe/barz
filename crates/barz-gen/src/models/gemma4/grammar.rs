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
//! The syntax is a graph of [`Node`]s: literal text, the special tokens (`<|"|>` and the
//! call's close), a string up to its closing quote, a number, and empty nodes that only
//! branch. The grammar walks it as a set of positions, so alternatives that begin alike (two
//! keys, `,` or `]`) are followed together until the text tells them apart. Text is matched by
//! character, not by token: a token is allowed when its text reads through the graph from
//! where the grammar is, so the model may write `}]` or `0}` as one token where it would, and
//! is never pushed off its own tokenization by how the syntax happens to be split.

use super::{Error, QUOTE};
use crate::chat::Tool;
use crate::constraint::{Allowed, Constraint};
use crate::models::py;
use crate::tokenizer::{TokenId, Tokenizer};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::Arc;

/// The most items an array's `maxItems` may ask for: each item allowed is a copy of the
/// item's graph.
pub const MAX_UNROLLED_ITEMS: usize = 64;

/// One step of a call's syntax.
#[derive(Debug, Clone)]
enum Node {
    /// Nothing: goes on to the next nodes at once.
    Empty,
    /// This text, character by character.
    Literal(Vec<char>),
    /// This special token.
    Special(TokenId),
    /// Any tokens, up to and including this special one.
    Until(TokenId),
    /// Numeric characters, at least one; it may end after any of them.
    Number,
    /// The call is written.
    Accept,
}

/// Where the grammar is in one of its graph's nodes: the node, and how far in (characters of
/// a literal, of a number).
type Position = (usize, usize);

fn numeric(c: char) -> bool {
    c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')
}

/// Where the grammar is.
#[derive(Debug, Clone)]
enum State {
    /// Before a call: anything.
    Free,
    /// In a call, at these positions (closed over empty nodes and ended numbers).
    Call(Vec<Position>),
    /// The call is written.
    Done,
}

/// Gemma 4's tool-call syntax for a set of tools, as a [`Constraint`].
#[derive(Debug, Clone)]
pub struct ToolGrammar {
    names: Vec<String>,
    nodes: Vec<Node>,
    /// Each node's next nodes.
    edges: Vec<Vec<usize>>,
    /// The tool each node is part of the arguments of (not its name).
    owner: Vec<Option<usize>>,
    /// Where a call begins, after `<|tool_call>`.
    root: usize,
    tokens: Arc<TokenTexts>,
    tool_call: TokenId,
    state: State,
    /// The tokens allowed next, when a set.
    next: Vec<TokenId>,
    /// Whether any token is allowed next (in a string).
    any: bool,
}

/// Every token's text, indexed for the grammar: what it matches against the syntax. It
/// depends only on the tokenizer and takes tens of milliseconds to make (262,144 tokens for
/// Gemma 4), so it is made once and shared by every grammar built over that tokenizer
/// ([`ToolGrammar::with_texts`]).
#[derive(Debug)]
pub struct TokenTexts {
    /// Each token's text, as the tokenizer decodes it alone; None for the special tokens the
    /// syntax names, which are matched by id.
    texts: Vec<Option<String>>,
    /// The tokens of each text.
    exact: HashMap<String, Vec<TokenId>>,
    /// Every token's text, sorted, to find those beginning with a given text.
    sorted: Vec<(String, TokenId)>,
    /// The tokens whose text begins with a numeric character.
    numeric_led: Vec<TokenId>,
    /// `<|tool_call>`, `<tool_call|>`, `<|tool_response>` and `<|"|>`.
    specials: [TokenId; 4],
}

impl TokenTexts {
    /// `tokenizer`'s tokens' texts; an error if it lacks Gemma 4's call tokens.
    pub fn new(tokenizer: &Tokenizer) -> Result<Self, Error> {
        let id = |piece: &str| {
            tokenizer
                .piece_to_id(piece)
                .ok_or_else(|| Error(format!("the tokenizer has no {piece}")))
        };
        let specials = [
            id("<|tool_call>")?,
            id("<tool_call|>")?,
            id("<|tool_response>")?,
            id(QUOTE)?,
        ];
        let mut texts = Vec::with_capacity(tokenizer.vocab_size());
        let mut exact: HashMap<String, Vec<TokenId>> = HashMap::new();
        let (mut sorted, mut numeric_led) = (Vec::new(), Vec::new());
        for token in 0..tokenizer.vocab_size() as TokenId {
            let text = (!specials.contains(&token))
                .then(|| tokenizer.decode(&[token]).ok())
                .flatten()
                .filter(|t| !t.is_empty());
            if let Some(text) = &text {
                exact.entry(text.clone()).or_default().push(token);
                sorted.push((text.clone(), token));
                if text.chars().next().is_some_and(numeric) {
                    numeric_led.push(token);
                }
            }
            texts.push(text);
        }
        sorted.sort_unstable();
        Ok(TokenTexts {
            texts,
            exact,
            sorted,
            numeric_led,
            specials,
        })
    }
}

/// What building the graph needs: the special tokens, and the graph so far.
struct Builder {
    quote: TokenId,
    nodes: Vec<Node>,
    edges: Vec<Vec<usize>>,
    owner: Vec<Option<usize>>,
    /// The tool whose arguments are being built.
    tool: Option<usize>,
}

impl Builder {
    fn node(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.edges.push(Vec::new());
        self.owner.push(self.tool);
        self.nodes.len() - 1
    }

    fn edge(&mut self, from: usize, to: usize) {
        self.edges[from].push(to);
    }

    /// A node of `text` after `from`; returns it.
    fn text(&mut self, from: usize, text: &str) -> usize {
        let node = self.node(Node::Literal(text.chars().collect()));
        self.edge(from, node);
        node
    }

    /// A node of the special token `token` after `from`; returns it.
    fn special(&mut self, from: usize, token: TokenId) -> usize {
        let node = self.node(Node::Special(token));
        self.edge(from, node);
        node
    }

    /// A value of `schema` after `from`; returns the node it ends at. `at` names it in
    /// errors.
    fn value(&mut self, from: usize, schema: &Value, at: &str) -> Result<usize, Error> {
        if schema.get("anyOf").is_some() || schema.get("oneOf").is_some() {
            return Err(Error(format!(
                "{at}: a value of several shapes (anyOf, oneOf) cannot be constrained"
            )));
        }
        let (ty, nullable) = match &schema["type"] {
            Value::String(t) => (t.to_lowercase(), schema["nullable"] == Value::Bool(true)),
            Value::Array(types) => {
                let types: Vec<String> = types.iter().filter_map(Value::as_str).map(str::to_lowercase).collect();
                let others: Vec<&String> = types.iter().filter(|t| *t != "null").collect();
                match others.as_slice() {
                    [one] => ((*one).clone(), types.iter().any(|t| t == "null")),
                    _ => {
                        return Err(Error(format!(
                            "{at}: a value of the types {types:?} cannot be constrained"
                        )));
                    }
                }
            }
            _ => return Err(Error(format!("{at}: a value without a type cannot be constrained"))),
        };
        let end = self.node(Node::Empty);
        if nullable {
            let null = self.text(from, "null");
            self.edge(null, end);
        }
        let last = match (ty.as_str(), schema["enum"].as_array()) {
            ("string", Some(values)) => {
                let open = self.special(from, self.quote);
                let close = self.node(Node::Special(self.quote));
                for value in values {
                    let value = value
                        .as_str()
                        .ok_or_else(|| Error(format!("{at}: an enum of other than strings cannot be constrained")))?;
                    let node = self.text(open, value);
                    self.edge(node, close);
                }
                close
            }
            ("string", None) => {
                let open = self.special(from, self.quote);
                let body = self.node(Node::Until(self.quote));
                self.edge(open, body);
                body
            }
            ("integer" | "number", _) => {
                let number = self.node(Node::Number);
                self.edge(from, number);
                number
            }
            ("boolean", _) => {
                let done = self.node(Node::Empty);
                for word in ["true", "false"] {
                    let node = self.text(from, word);
                    self.edge(node, done);
                }
                done
            }
            ("object", _) => {
                let properties = schema["properties"]
                    .as_object()
                    .filter(|p| !p.is_empty())
                    .ok_or_else(|| Error(format!("{at}: an object without properties cannot be constrained")))?;
                let open = self.text(from, "{");
                let pairs = self.pairs(open, properties, &schema["required"], at)?;
                self.text(pairs, "}")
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
                let open = self.text(from, "[");
                let close = self.node(Node::Literal(vec![']']));
                self.array(open, close, items, (min, max), at)?;
                close
            }
            (other, _) => {
                return Err(Error(format!("{at}: a value of type {other:?} cannot be constrained")));
            }
        };
        self.edge(last, end);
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
            self.edge(open, close);
        }
        match max {
            // Each item a copy, so the count is known: past `min`, each may be the last.
            Some(max) => {
                let mut before = open;
                for n in 1..=max {
                    let from = if n == 1 { before } else { self.text(before, ",") };
                    before = self.value(from, items, &item_at)?;
                    if n >= min {
                        self.edge(before, close);
                    }
                }
            }
            // The first `min` items copied, then one that may repeat.
            None => {
                let mut before = open;
                for n in 1..=min.max(1) {
                    let from = if n == 1 { before } else { self.text(before, ",") };
                    before = self.value(from, items, &item_at)?;
                }
                self.edge(before, close);
                let comma = self.text(before, ",");
                let again = self.value(comma, items, &item_at)?;
                self.edge(again, comma);
                self.edge(again, close);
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
        let mut before: [usize; 2] = [from, self.node(Node::Empty)];
        for (key, schema) in py::dictsort(properties) {
            let after = [self.node(Node::Empty), self.node(Node::Empty)];
            for written in [0, 1] {
                if !required.contains(&key.as_str()) {
                    self.edge(before[written], after[written]);
                }
                let separator = if written == 1 { "," } else { "" };
                let name = self.text(before[written], &format!("{separator}{key}:"));
                let value = self.value(name, schema, &format!("{at}.{key}"))?;
                self.edge(value, after[1]);
            }
            before = after;
        }
        let end = self.node(Node::Empty);
        self.edge(before[0], end);
        self.edge(before[1], end);
        Ok(end)
    }
}

impl ToolGrammar {
    /// The grammar of calls to `tools` (OpenAI-style declarations, as [`super::render`]
    /// takes them), in `tokenizer`'s tokens.
    pub fn new(tools: &[Tool], tokenizer: &Tokenizer) -> Result<Self, Error> {
        Self::with_texts(tools, Arc::new(TokenTexts::new(tokenizer)?))
    }

    /// [`ToolGrammar::new`], over a tokenizer's [`TokenTexts`] made before: what a caller
    /// building a grammar for every turn keeps.
    pub fn with_texts(tools: &[Tool], tokens: Arc<TokenTexts>) -> Result<Self, Error> {
        let [tool_call, end_call, response, quote] = tokens.specials;
        let mut builder = Builder {
            quote,
            nodes: Vec::new(),
            edges: Vec::new(),
            owner: Vec::new(),
            tool: None,
        };
        let root = builder.node(Node::Empty);
        let mut names = Vec::new();
        for (index, tool) in tools.iter().enumerate() {
            let function = tool.get("function").unwrap_or(tool);
            let name = function["name"]
                .as_str()
                .ok_or_else(|| Error("a tool without a name".into()))?;
            builder.tool = None;
            let call = builder.text(root, &format!("call:{name}{{"));
            builder.tool = Some(index);
            let start = builder.node(Node::Empty);
            builder.edge(call, start);
            let parameters = &function["parameters"];
            let properties = parameters["properties"].as_object().cloned().unwrap_or_default();
            let pairs = builder.pairs(start, &properties, &parameters["required"], name)?;
            let close = builder.text(pairs, "}");
            let end = builder.special(close, end_call);
            let waiting = builder.special(end, response);
            let accept = builder.node(Node::Accept);
            builder.edge(waiting, accept);
            names.push(name.to_string());
        }
        if names.is_empty() {
            return Err(Error("no tools to call".into()));
        }
        Ok(ToolGrammar {
            names,
            nodes: builder.nodes,
            edges: builder.edges,
            owner: builder.owner,
            root,
            tokens,
            tool_call,
            state: State::Free,
            next: Vec::new(),
            any: false,
        })
    }

    /// Whether a call has been written.
    pub fn done(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// The tool being called, once its name is written.
    pub fn tool(&self) -> Option<&str> {
        let State::Call(positions) = &self.state else {
            return None;
        };
        let mut owners = positions.iter().map(|&(node, _)| self.owner[node]);
        let first = owners.next()??;
        owners.all(|o| o == Some(first)).then(|| self.names[first].as_str())
    }

    /// `positions` and every position reachable from them without a token: through empty
    /// nodes, and out of numbers that have a character. None when the call is complete.
    fn close(&self, positions: Vec<Position>) -> Option<Vec<Position>> {
        let mut out: Vec<Position> = Vec::new();
        let mut todo = positions;
        while let Some(position @ (node, at)) = todo.pop() {
            if out.contains(&position) {
                continue;
            }
            match self.nodes[node] {
                Node::Accept => return None,
                Node::Empty => {
                    out.push(position);
                    todo.extend(self.edges[node].iter().map(|&n| (n, 0)));
                }
                Node::Number if at > 0 => {
                    out.push(position);
                    todo.extend(self.edges[node].iter().map(|&n| (n, 0)));
                }
                _ => out.push(position),
            }
        }
        out.retain(|&(node, _)| !matches!(self.nodes[node], Node::Empty));
        Some(out)
    }

    /// The positions after `token` from `positions` (closed), or None when it completes the
    /// call; an empty set when it is not allowed.
    fn step(&self, positions: &[Position], token: TokenId) -> Option<Vec<Position>> {
        let onward = |node: usize, out: &mut Vec<Position>| out.extend(self.edges[node].iter().map(|&n| (n, 0)));
        let mut out = Vec::new();
        // Inside a string any token goes, its closing quote ending it.
        for &(node, at) in positions {
            match self.nodes[node] {
                Node::Until(end) if token == end => onward(node, &mut out),
                Node::Until(_) => out.push((node, at + 1)),
                Node::Special(special) if token == special => onward(node, &mut out),
                _ => {}
            }
        }
        // Text, character by character, through the literals and numbers.
        if let Some(text) = &self.tokens.texts[token as usize] {
            let mut current: Vec<Position> = positions
                .iter()
                .copied()
                .filter(|&(node, _)| matches!(self.nodes[node], Node::Literal(_) | Node::Number))
                .collect();
            for (i, c) in text.chars().enumerate() {
                if i > 0 {
                    // The positions after the previous character, closed; done mid-token is
                    // not a place the call can end (it ends on a special token).
                    current = self.close(current).unwrap_or_default();
                }
                let mut stepped = Vec::new();
                for &(node, at) in &current {
                    match &self.nodes[node] {
                        Node::Literal(chars) if chars[at] == c => {
                            if at + 1 == chars.len() {
                                onward(node, &mut stepped);
                            } else {
                                stepped.push((node, at + 1));
                            }
                        }
                        Node::Number if numeric(c) => stepped.push((node, at + 1)),
                        _ => {}
                    }
                }
                current = stepped;
                if current.is_empty() {
                    break;
                }
            }
            out.extend(current);
        }
        self.close(out)
    }

    /// Recomputes `next` and `any` for the state.
    fn refresh(&mut self) {
        self.next.clear();
        self.any = false;
        let State::Call(positions) = &self.state else {
            return;
        };
        let mut candidates: Vec<TokenId> = Vec::new();
        for &(node, at) in positions {
            match &self.nodes[node] {
                Node::Until(_) => self.any = true,
                Node::Special(token) => candidates.push(*token),
                // A token's text agrees with the literal's rest: it is a prefix of it, or it
                // begins with all of it (and reads on into what follows).
                Node::Literal(chars) => {
                    let rest: String = chars[at..].iter().collect();
                    for (end, _) in rest.char_indices().skip(1) {
                        candidates.extend(self.tokens.exact.get(&rest[..end]).into_iter().flatten());
                    }
                    let from = self
                        .tokens
                        .sorted
                        .partition_point(|(text, _)| text.as_str() < rest.as_str());
                    candidates.extend(
                        self.tokens.sorted[from..]
                            .iter()
                            .take_while(|(text, _)| text.starts_with(rest.as_str()))
                            .map(|&(_, token)| token),
                    );
                }
                Node::Number => candidates.extend(&self.tokens.numeric_led),
                Node::Empty | Node::Accept => {}
            }
        }
        if self.any {
            return;
        }
        candidates.sort_unstable();
        candidates.dedup();
        self.next = candidates
            .into_iter()
            .filter(|&token| self.step(positions, token).is_none_or(|p| !p.is_empty()))
            .collect();
    }
}

impl Constraint for ToolGrammar {
    fn allowed(&self) -> Allowed<'_> {
        match self.state {
            State::Free | State::Done => Allowed::Any,
            _ if self.any => Allowed::Any,
            _ => Allowed::Only(&self.next),
        }
    }

    fn advance(&mut self, token: TokenId) {
        self.state = match std::mem::replace(&mut self.state, State::Done) {
            State::Free if token == self.tool_call => match self.close(vec![(self.root, 0)]) {
                Some(positions) => State::Call(positions),
                None => State::Done,
            },
            State::Free => State::Free,
            State::Done => State::Done,
            State::Call(positions) => match self.step(&positions, token) {
                // A token the grammar did not allow ends the constraint.
                Some(positions) if positions.is_empty() => State::Done,
                Some(positions) => State::Call(positions),
                None => State::Done,
            },
        };
        self.refresh();
    }
}
