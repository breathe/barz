//! Gemma 4's tool-call syntax as a [`Constraint`]: once the model starts a call, it can only
//! write a call to one of the offered tools, with each required argument of the type its
//! schema declares.
//!
//! The model writes freely until it emits `<|tool_call>`: whether to call a tool is its
//! choice. Then:
//!
//! - the tool: one of the offered tools' `call:{name}{`, token by token (a trie over their
//!   tokenizations);
//! - each required parameter, in the order [`super::render`] writes keys (sorted, case
//!   ignored), as `key:` (after a `,` past the first), then its value by its schema:
//!   - an `enum`: one of its values, quoted, token by token;
//!   - a `string`: `<|"|>`, anything, `<|"|>`;
//!   - an `integer` or `number`: numeric tokens, at least one;
//!   - a `boolean`: `true` or `false`;
//! - then `}`, `<tool_call|>` and `<|tool_response>`, where the model waits for the result.
//!
//! Optional parameters, and values that are objects or arrays, are not constrained: a tool
//! declaring them is refused when the grammar is built, rather than half-constrained.

use super::{Error, QUOTE};
use crate::chat::Tool;
use crate::constraint::{Allowed, Constraint};
use crate::tokenizer::{TokenId, Tokenizer};
use serde_json::Value;

/// One stretch of a call's syntax.
#[derive(Debug, Clone)]
enum Segment {
    /// These tokens, in order.
    Force(Vec<TokenId>),
    /// One of these token sequences.
    Choice(Vec<Vec<TokenId>>),
    /// Any tokens, up to and including this one.
    Until(TokenId),
    /// Numeric tokens, at least one; the next segment (a `Force`) begins when its first token
    /// is chosen.
    Number,
}

/// Where the grammar is.
#[derive(Debug, Clone)]
enum State {
    /// Before a call: anything.
    Free,
    /// In the tool's name: the tools whose `call:{name}{` still matches, and how far.
    Name { candidates: Vec<usize>, at: usize },
    /// In tool `tool`'s arguments: at `segment`, `at` tokens in (for a `Choice`, the
    /// candidates still matching).
    Arguments {
        tool: usize,
        segment: usize,
        at: usize,
        candidates: Vec<usize>,
    },
    /// The call is written.
    Done,
}

/// Gemma 4's tool-call syntax for a set of tools, as a [`Constraint`].
#[derive(Debug, Clone)]
pub struct ToolGrammar {
    names: Vec<String>,
    /// Each tool's `call:{name}{`, tokenized.
    calls: Vec<Vec<TokenId>>,
    /// Each tool's arguments and close.
    segments: Vec<Vec<Segment>>,
    numeric: Vec<TokenId>,
    tool_call: TokenId,
    state: State,
    /// The tokens allowed next, when a set.
    next: Vec<TokenId>,
}

impl ToolGrammar {
    /// The grammar of calls to `tools` (OpenAI-style declarations, as [`super::render`]
    /// takes them), in `tokenizer`'s tokens.
    pub fn new(tools: &[Tool], tokenizer: &Tokenizer) -> Result<Self, Error> {
        let id = |piece: &str| {
            tokenizer
                .piece_to_id(piece)
                .ok_or_else(|| Error(format!("the tokenizer has no {piece}")))
        };
        let (tool_call, end_call, response, quote) = (
            id("<|tool_call>")?,
            id("<tool_call|>")?,
            id("<|tool_response>")?,
            id(QUOTE)?,
        );
        let numeric: Vec<TokenId> = (0..tokenizer.vocab_size() as TokenId)
            .filter(|&t| {
                tokenizer.id_to_piece(t).is_ok_and(|p| {
                    !p.is_empty()
                        && p.chars()
                            .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
                })
            })
            .collect();
        let (mut names, mut calls, mut segments) = (Vec::new(), Vec::new(), Vec::new());
        for tool in tools {
            let function = tool.get("function").unwrap_or(tool);
            let name = function["name"]
                .as_str()
                .ok_or_else(|| Error("a tool without a name".into()))?;
            let parameters = &function["parameters"];
            let properties = parameters["properties"].as_object().cloned().unwrap_or_default();
            let required: Vec<&str> = parameters["required"]
                .as_array()
                .map(|r| r.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            if let Some(optional) = properties.keys().find(|k| !required.contains(&k.as_str())) {
                return Err(Error(format!(
                    "{name}: the optional parameter {optional:?} cannot be constrained"
                )));
            }
            let mut keys: Vec<&String> = properties.keys().collect();
            keys.sort_by_key(|k| k.to_lowercase());
            let mut parts = Vec::new();
            for (i, key) in keys.into_iter().enumerate() {
                let schema = &properties[key];
                let separator = if i == 0 { "" } else { "," };
                parts.push(Segment::Force(tokenizer.encode(&format!("{separator}{key}:"))));
                let ty = schema["type"].as_str().unwrap_or("").to_lowercase();
                match (ty.as_str(), schema["enum"].as_array()) {
                    ("string", Some(values)) => {
                        let values: Vec<Vec<TokenId>> = values
                            .iter()
                            .map(|v| v.as_str().map(|s| tokenizer.encode(s)))
                            .collect::<Option<_>>()
                            .ok_or_else(|| Error(format!("{name}.{key}: an enum of non-strings")))?;
                        parts.push(Segment::Force(vec![quote]));
                        parts.push(Segment::Choice(values));
                        parts.push(Segment::Force(vec![quote]));
                    }
                    ("string", None) => {
                        parts.push(Segment::Force(vec![quote]));
                        parts.push(Segment::Until(quote));
                    }
                    ("integer" | "number", _) => parts.push(Segment::Number),
                    ("boolean", _) => parts.push(Segment::Choice(vec![
                        tokenizer.encode("true"),
                        tokenizer.encode("false"),
                    ])),
                    (other, _) => {
                        return Err(Error(format!(
                            "{name}.{key}: a parameter of type {other:?} cannot be constrained"
                        )));
                    }
                }
            }
            let mut close = tokenizer.encode("}");
            close.extend([end_call, response]);
            parts.push(Segment::Force(close));
            names.push(name.to_string());
            calls.push(tokenizer.encode(&format!("call:{name}{{")));
            segments.push(merge(parts));
        }
        if names.is_empty() {
            return Err(Error("no tools to call".into()));
        }
        Ok(ToolGrammar {
            names,
            calls,
            segments,
            numeric,
            tool_call,
            state: State::Free,
            next: Vec::new(),
        })
    }

    /// Whether a call has been written.
    pub fn done(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// The tool being called, once its name is written.
    pub fn tool(&self) -> Option<&str> {
        match self.state {
            State::Arguments { tool, .. } => Some(&self.names[tool]),
            _ => None,
        }
    }

    /// Recomputes `next` for the state.
    fn refresh(&mut self) {
        self.next.clear();
        match &self.state {
            State::Free | State::Done => {}
            State::Name { candidates, at } => {
                self.next = candidates
                    .iter()
                    .filter_map(|&c| self.calls[c].get(*at).copied())
                    .collect();
            }
            State::Arguments {
                tool,
                segment,
                at,
                candidates,
            } => match &self.segments[*tool][*segment] {
                Segment::Force(tokens) => self.next.push(tokens[*at]),
                Segment::Choice(values) => {
                    self.next = candidates.iter().filter_map(|&c| values[c].get(*at).copied()).collect();
                }
                Segment::Until(_) => {}
                Segment::Number => {
                    self.next = self.numeric.clone();
                    if *at > 0
                        && let Some(Segment::Force(after)) = self.segments[*tool].get(segment + 1)
                    {
                        self.next.push(after[0]);
                    }
                }
            },
        }
        self.next.sort_unstable();
        self.next.dedup();
    }

    /// State at the start of `segment` of `tool`'s arguments (or done, past the last).
    fn enter(&self, tool: usize, segment: usize) -> State {
        match self.segments[tool].get(segment) {
            None => State::Done,
            Some(Segment::Choice(values)) => State::Arguments {
                tool,
                segment,
                at: 0,
                candidates: (0..values.len()).collect(),
            },
            Some(_) => State::Arguments {
                tool,
                segment,
                at: 0,
                candidates: Vec::new(),
            },
        }
    }
}

impl Constraint for ToolGrammar {
    fn allowed(&self) -> Allowed<'_> {
        match self.state {
            State::Free | State::Done => Allowed::Any,
            State::Arguments { tool, segment, .. } if matches!(self.segments[tool][segment], Segment::Until(_)) => {
                Allowed::Any
            }
            _ => Allowed::Only(&self.next),
        }
    }

    fn advance(&mut self, token: TokenId) {
        self.state = match std::mem::replace(&mut self.state, State::Done) {
            State::Free if token == self.tool_call => State::Name {
                candidates: (0..self.calls.len()).collect(),
                at: 0,
            },
            State::Free => State::Free,
            State::Done => State::Done,
            State::Name { candidates, at } => {
                let candidates: Vec<usize> = candidates
                    .into_iter()
                    .filter(|&c| self.calls[c].get(at) == Some(&token))
                    .collect();
                match candidates.iter().find(|&&c| self.calls[c].len() == at + 1) {
                    Some(&tool) => self.enter(tool, 0),
                    // A token the grammar did not allow ends the constraint.
                    None if candidates.is_empty() => State::Done,
                    None => State::Name { candidates, at: at + 1 },
                }
            }
            State::Arguments {
                tool,
                segment,
                at,
                candidates,
            } => match &self.segments[tool][segment] {
                Segment::Force(tokens) if at + 1 == tokens.len() => self.enter(tool, segment + 1),
                Segment::Force(_) => State::Arguments {
                    tool,
                    segment,
                    at: at + 1,
                    candidates,
                },
                Segment::Choice(values) => {
                    let candidates: Vec<usize> = candidates
                        .into_iter()
                        .filter(|&c| values[c].get(at) == Some(&token))
                        .collect();
                    if candidates.iter().any(|&c| values[c].len() == at + 1) {
                        self.enter(tool, segment + 1)
                    } else if candidates.is_empty() {
                        State::Done
                    } else {
                        State::Arguments {
                            tool,
                            segment,
                            at: at + 1,
                            candidates,
                        }
                    }
                }
                Segment::Until(end) if token == *end => self.enter(tool, segment + 1),
                Segment::Until(_) => State::Arguments {
                    tool,
                    segment,
                    at: at + 1,
                    candidates,
                },
                Segment::Number => match self.segments[tool].get(segment + 1) {
                    // The number ended: the next segment's first token was chosen.
                    Some(Segment::Force(after)) if at > 0 && token == after[0] => {
                        if after.len() == 1 {
                            self.enter(tool, segment + 2)
                        } else {
                            State::Arguments {
                                tool,
                                segment: segment + 1,
                                at: 1,
                                candidates: Vec::new(),
                            }
                        }
                    }
                    _ => State::Arguments {
                        tool,
                        segment,
                        at: at + 1,
                        candidates,
                    },
                },
            },
        };
        self.refresh();
    }
}

/// `parts` with neighbouring `Force` segments joined.
fn merge(parts: Vec<Segment>) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    for part in parts {
        match (out.last_mut(), part) {
            (Some(Segment::Force(a)), Segment::Force(b)) => a.extend(b),
            (_, part) => out.push(part),
        }
    }
    out
}
