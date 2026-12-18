//! A tool call's syntax as a graph, and a [`Constraint`] that walks it: what a model family's
//! tool grammar is built of (`models::gemma4::ToolGrammar`, `models::qwen4::ToolGrammar`).
//!
//! The model writes freely until it emits the token that opens a call: whether to call a
//! tool is its choice. From there it can only write what the graph reads, to the call's end.
//!
//! The syntax is a graph of [`Node`]s: literal text, special tokens, text up to a token or
//! up to a closing text, a quoted string, a number, and empty nodes that only branch. The
//! grammar walks it as a set of positions, so alternatives that begin alike (two keys, `,`
//! or `]`) are followed together until the text tells them apart. Text is matched by
//! character, not by token: a token is allowed when its text reads through the graph from
//! where the grammar is, so the model may write `}]` or `0}` as one token where it would, and
//! is never pushed off its own tokenization by how the syntax happens to be split.

use crate::constraint::{Allowed, Constraint};
use crate::tokenizer::{TokenId, Tokenizer};
use std::collections::HashMap;
use std::sync::Arc;

/// One step of a call's syntax.
#[derive(Debug, Clone)]
pub(crate) enum Node {
    /// Nothing: goes on to the next nodes at once.
    Empty,
    /// This text, character by character.
    Literal(Vec<char>),
    /// This special token.
    Special(TokenId),
    /// Any tokens, up to and including this special one.
    Until(TokenId),
    /// Any text, up to and including this one (which the text before it cannot hold).
    UntilText(Vec<char>),
    /// A JSON string after its opening quote: any text up to and including the closing
    /// quote, a backslash taking the character after it.
    Quoted,
    /// Numeric characters, at least one; it may end after any of them.
    Number,
    /// The call is written.
    Accept,
}

/// The most items an array's `maxItems` may ask for: each item allowed is a copy of the
/// item's graph.
pub const MAX_UNROLLED_ITEMS: usize = 64;

/// The one type a JSON Schema's value has, in lower case, and whether it may be `null` too
/// (`nullable`, or `"null"` among its types); `at` names the value in the error for a value
/// of several types or of none, which no grammar here constrains.
pub(crate) fn schema_type(schema: &serde_json::Value, at: &str) -> Result<(String, bool), String> {
    use serde_json::Value;
    if schema.get("anyOf").is_some() || schema.get("oneOf").is_some() {
        return Err(format!(
            "{at}: a value of several shapes (anyOf, oneOf) cannot be constrained"
        ));
    }
    match &schema["type"] {
        Value::String(t) => Ok((t.to_lowercase(), schema["nullable"] == Value::Bool(true))),
        Value::Array(types) => {
            let types: Vec<String> = types.iter().filter_map(Value::as_str).map(str::to_lowercase).collect();
            let others: Vec<&String> = types.iter().filter(|t| *t != "null").collect();
            match others.as_slice() {
                [one] => Ok(((*one).clone(), types.iter().any(|t| t == "null"))),
                _ => Err(format!("{at}: a value of the types {types:?} cannot be constrained")),
            }
        }
        _ => Err(format!("{at}: a value without a type cannot be constrained")),
    }
}

/// Where the grammar is in one of its graph's nodes: the node, and how far in (characters of
/// a literal, of a number, of a closing text matched so far; 1 after a string's backslash).
type Position = (usize, usize);

fn numeric(c: char) -> bool {
    c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')
}

/// Every token's text, indexed for a grammar: what it matches against the syntax. It
/// depends only on the tokenizer and takes tens of milliseconds to make (a quarter of a
/// million tokens), so it is made once and shared by every grammar built over that
/// tokenizer.
#[derive(Debug)]
pub struct TokenTexts {
    /// Each token's text, as the tokenizer decodes it alone; None for the special tokens the
    /// syntax names, which are matched by id and are no text a call may hold.
    texts: Vec<Option<String>>,
    /// The tokens of each text.
    exact: HashMap<String, Vec<TokenId>>,
    /// Every token's text, sorted, to find those beginning with a given text.
    sorted: Vec<(String, TokenId)>,
    /// The tokens whose text begins with a numeric character.
    numeric_led: Vec<TokenId>,
    /// The special tokens, by their piece.
    specials: Vec<(String, TokenId)>,
    /// The tokens with no text: the specials, and any the tokenizer decodes to nothing.
    textless: Vec<TokenId>,
    /// For each character a free text may close on: the tokens whose text holds it, which
    /// alone can close one.
    holding: HashMap<char, Vec<TokenId>>,
}

impl TokenTexts {
    /// `tokenizer`'s tokens' texts. `specials` are the pieces matched by id (an error names
    /// one the tokenizer lacks); `closers` the characters a free text of the syntax ends on
    /// (the last of a closing text, a string's closing quote).
    pub fn new(tokenizer: &Tokenizer, specials: &[&str], closers: &[char]) -> Result<Self, String> {
        let specials: Vec<(String, TokenId)> = specials
            .iter()
            .map(|piece| {
                tokenizer
                    .piece_to_id(piece)
                    .map(|id| (piece.to_string(), id))
                    .ok_or_else(|| format!("the tokenizer has no {piece}"))
            })
            .collect::<Result<_, _>>()?;
        let mut texts = Vec::with_capacity(tokenizer.vocab_size());
        let mut exact: HashMap<String, Vec<TokenId>> = HashMap::new();
        let (mut sorted, mut numeric_led, mut textless) = (Vec::new(), Vec::new(), Vec::new());
        let mut holding: HashMap<char, Vec<TokenId>> = closers.iter().map(|&c| (c, Vec::new())).collect();
        for token in 0..tokenizer.vocab_size() as TokenId {
            let text = (!specials.iter().any(|(_, id)| *id == token))
                .then(|| tokenizer.decode(&[token]).ok())
                .flatten()
                .filter(|t| !t.is_empty());
            match &text {
                Some(text) => {
                    exact.entry(text.clone()).or_default().push(token);
                    sorted.push((text.clone(), token));
                    if text.chars().next().is_some_and(numeric) {
                        numeric_led.push(token);
                    }
                    for (closer, tokens) in &mut holding {
                        if text.contains(*closer) {
                            tokens.push(token);
                        }
                    }
                }
                None => textless.push(token),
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
            textless,
            holding,
        })
    }

    /// The id of the special token `piece`, one of those this was made with.
    pub(crate) fn special(&self, piece: &str) -> TokenId {
        self.specials
            .iter()
            .find(|(name, _)| name == piece)
            .map(|(_, id)| *id)
            .unwrap_or_else(|| panic!("{piece} is not one of this grammar's special tokens"))
    }
}

/// A call's syntax being built: the graph so far.
#[derive(Debug, Default)]
pub(crate) struct Graph {
    nodes: Vec<Node>,
    edges: Vec<Vec<usize>>,
    owner: Vec<Option<usize>>,
    /// The tool whose arguments are being built: its nodes are marked as its own.
    pub(crate) tool: Option<usize>,
}

impl Graph {
    pub(crate) fn node(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.edges.push(Vec::new());
        self.owner.push(self.tool);
        self.nodes.len() - 1
    }

    pub(crate) fn edge(&mut self, from: usize, to: usize) {
        self.edges[from].push(to);
    }

    /// A node `node` after `from`; returns it.
    pub(crate) fn then(&mut self, from: usize, node: Node) -> usize {
        let node = self.node(node);
        self.edge(from, node);
        node
    }

    /// A node of `text` after `from`; returns it.
    pub(crate) fn text(&mut self, from: usize, text: &str) -> usize {
        self.then(from, Node::Literal(text.chars().collect()))
    }

    /// A node of the special token `token` after `from`; returns it.
    pub(crate) fn special(&mut self, from: usize, token: TokenId) -> usize {
        self.then(from, Node::Special(token))
    }
}

/// Where the grammar is.
#[derive(Debug, Clone)]
enum State {
    /// Outside a call: anything.
    Free,
    /// In a call, at these positions (closed over empty nodes and ended numbers).
    Call(Vec<Position>),
    /// The call is written, and no other will be read.
    Done,
}

/// A graph of calls to a set of tools, walked as a [`Constraint`].
#[derive(Debug, Clone)]
pub struct CallGrammar {
    names: Vec<String>,
    nodes: Vec<Node>,
    /// Each node's next nodes.
    edges: Vec<Vec<usize>>,
    /// The tool each node is part of the arguments of (not its name).
    owner: Vec<Option<usize>>,
    /// Where a call begins, after the token that opens it.
    root: usize,
    tokens: Arc<TokenTexts>,
    /// The token that opens a call.
    open: TokenId,
    /// Whether, a call written, the model may write another, held to the graph too; else the
    /// constraint ends with the first.
    again: bool,
    state: State,
    /// The tokens allowed next, when a set (`limit` is `Only`), or those not allowed, when
    /// all others are (`limit` is `AllBut`).
    next: Vec<TokenId>,
    limit: Limit,
}

/// What `next` holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Limit {
    /// Any token: outside a call, or in text ended by a token.
    None,
    Only,
    AllBut,
}

impl CallGrammar {
    /// The grammar of `graph`, whose calls begin at `root` after the token `open`, to the
    /// tools `names` (in the order their nodes are marked). With `again`, each call written
    /// is followed by free text and maybe another call.
    pub(crate) fn new(
        graph: Graph,
        root: usize,
        names: Vec<String>,
        tokens: Arc<TokenTexts>,
        open: TokenId,
        again: bool,
    ) -> Self {
        CallGrammar {
            names,
            nodes: graph.nodes,
            edges: graph.edges,
            owner: graph.owner,
            root,
            tokens,
            open,
            again,
            state: State::Free,
            next: Vec::new(),
            limit: Limit::None,
        }
    }

    /// Whether a call has been written and no other will be read.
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
        // Text ended by a token takes any token, that one ending it; a special token is
        // itself.
        for &(node, at) in positions {
            match self.nodes[node] {
                Node::Until(end) if token == end => onward(node, &mut out),
                Node::Until(_) => out.push((node, at + 1)),
                Node::Special(special) if token == special => onward(node, &mut out),
                _ => {}
            }
        }
        // Text, character by character, through the literals, numbers and free texts.
        if let Some(text) = &self.tokens.texts[token as usize] {
            let mut current: Vec<Position> = positions
                .iter()
                .copied()
                .filter(|&(node, _)| {
                    matches!(
                        self.nodes[node],
                        Node::Literal(_) | Node::Number | Node::UntilText(_) | Node::Quoted
                    )
                })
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
                        // As much of the closing text as the text so far ends with.
                        Node::UntilText(end) => {
                            let matched = if end[at] == c {
                                at + 1
                            } else {
                                // The longest start of the closing text that what was
                                // matched, with this character, ends with.
                                let mut seen: Vec<char> = end[..at].to_vec();
                                seen.push(c);
                                (0..seen.len()).rev().find(|&n| seen.ends_with(&end[..n])).unwrap_or(0)
                            };
                            if matched == end.len() {
                                onward(node, &mut stepped);
                            } else {
                                stepped.push((node, matched));
                            }
                        }
                        Node::Quoted => match (at, c) {
                            (1, _) => stepped.push((node, 0)),
                            (_, '\\') => stepped.push((node, 1)),
                            (_, '"') => onward(node, &mut stepped),
                            _ => stepped.push((node, 0)),
                        },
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

    /// Whether `token` may come next from `positions`.
    fn takes(&self, positions: &[Position], token: TokenId) -> bool {
        self.step(positions, token).is_none_or(|p| !p.is_empty())
    }

    /// Recomputes `next` and `limit` for the state.
    fn refresh(&mut self) {
        self.next.clear();
        self.limit = Limit::None;
        let State::Call(positions) = &self.state else {
            return;
        };
        // Tokens that may be allowed, and, in a free text, those that may not be: the ones
        // that could close it (and must then read on rightly), and those that are no text.
        let mut candidates: Vec<TokenId> = Vec::new();
        let mut doubtful: Vec<TokenId> = Vec::new();
        let mut free = false;
        for &(node, at) in positions {
            match &self.nodes[node] {
                // Text ended by a token: any token.
                Node::Until(_) => return,
                Node::UntilText(end) => {
                    free = true;
                    doubtful.extend(
                        self.tokens
                            .holding
                            .get(end.last().expect("not empty"))
                            .into_iter()
                            .flatten(),
                    );
                }
                Node::Quoted => {
                    free = true;
                    doubtful.extend(self.tokens.holding.get(&'"').into_iter().flatten());
                }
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
        if free {
            // Every token but those that read wrongly: of the doubtful ones, which are few.
            doubtful.extend(&self.tokens.textless);
            doubtful.sort_unstable();
            doubtful.dedup();
            self.next = doubtful
                .into_iter()
                .filter(|&token| !self.takes(positions, token))
                .collect();
            self.limit = Limit::AllBut;
            return;
        }
        candidates.sort_unstable();
        candidates.dedup();
        self.next = candidates
            .into_iter()
            .filter(|&token| self.takes(positions, token))
            .collect();
        self.limit = Limit::Only;
    }
}

impl Constraint for CallGrammar {
    fn allowed(&self) -> Allowed<'_> {
        match self.limit {
            Limit::None => Allowed::Any,
            Limit::Only => Allowed::Only(&self.next),
            Limit::AllBut => Allowed::AllBut(&self.next),
        }
    }

    fn advance(&mut self, token: TokenId) {
        let written = if self.again { State::Free } else { State::Done };
        self.state = match std::mem::replace(&mut self.state, State::Done) {
            State::Free if token == self.open => match self.close(vec![(self.root, 0)]) {
                Some(positions) => State::Call(positions),
                None => written,
            },
            State::Free => State::Free,
            State::Done => State::Done,
            State::Call(positions) => match self.step(&positions, token) {
                // A token the grammar did not allow ends the constraint.
                Some(positions) if positions.is_empty() => State::Done,
                Some(positions) => State::Call(positions),
                None => written,
            },
        };
        self.refresh();
    }
}
