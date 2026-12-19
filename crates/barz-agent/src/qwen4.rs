//! Qwen4 as an agent's [`Format`]: its chat format, its tool grammar, and reading its turns.
//! Text only: its images are not built (docs/design.md, TODO).

use crate::{Error, Format, Image, Response};
use barz_gen::causal_lm::Input;
use barz_gen::chat::{Conversation, Tool};
use barz_gen::constraint::Constraint;
use barz_gen::grammar::TokenTexts;
use barz_gen::models::qwen4::{self, ToolGrammar};
use barz_gen::tokenizer::{TokenId, Tokenizer};
use std::sync::{Arc, OnceLock};

/// Qwen4's part of an agent.
#[derive(Debug)]
pub struct Qwen4 {
    tokenizer: Tokenizer,
    stop: Vec<TokenId>,
    /// Of the last prompt: whether it left the model's thinking open, and the tools it
    /// offered, by whose declarations a call's parameters are read.
    thinking: bool,
    tools: Vec<Tool>,
    /// The tokenizer's texts for the tool grammar, made at the first turn that needs one
    /// and kept: the grammar is built anew each round, its index is not.
    texts: OnceLock<Arc<TokenTexts>>,
}

impl Qwen4 {
    /// Qwen4 with `tokenizer` (the bundle's).
    pub fn new(tokenizer: Tokenizer) -> Result<Self, Error> {
        let stop = qwen4::STOP
            .iter()
            .map(|piece| {
                tokenizer
                    .piece_to_id(piece)
                    .ok_or_else(|| Error::Format(format!("the tokenizer has no {piece}: it is not Qwen4's")))
            })
            .collect::<Result<_, _>>()?;
        Ok(Qwen4 {
            tokenizer,
            stop,
            thinking: false,
            tools: Vec::new(),
            texts: OnceLock::new(),
        })
    }

    /// What the model wrote in `tokens`, up to where it stopped, as (its thinking, what
    /// follows it up to a tool call).
    fn split(&self, tokens: &[TokenId]) -> (String, String) {
        let end = tokens
            .iter()
            .position(|t| self.stop.contains(t))
            .unwrap_or(tokens.len());
        let written = self.tokenizer.decode(&tokens[..end]).unwrap_or_default();
        let (thinking, after) = match (written.split_once("</think>"), self.thinking) {
            (Some((thinking, after)), _) => (thinking.to_owned(), after),
            (None, true) => return (written, String::new()),
            (None, false) => (String::new(), written.as_str()),
        };
        let text = after.split("<tool_call>").next().unwrap_or_default();
        // Not the start of a call's fence as far as it has come.
        let held = (1.."<tool_call>".len())
            .rev()
            .find(|&n| text.ends_with(&"<tool_call>"[..n]))
            .unwrap_or(0);
        (thinking, text[..text.len() - held].to_owned())
    }
}

impl Format for Qwen4 {
    fn prompt(&mut self, conversation: &Conversation, images: &[Image]) -> Result<Vec<Input>, Error> {
        if !images.is_empty() {
            return Err(Error::Format("an image; barz does not yet give Qwen4 images".into()));
        }
        let conversation = Conversation {
            add_generation_prompt: true,
            ..conversation.clone()
        };
        let tokens = qwen4::prompt(&conversation, &self.tokenizer).map_err(|e| Error::Format(e.to_string()))?;
        self.thinking = conversation.enable_thinking;
        self.tools = conversation.tools.clone();
        Ok(Input::tokens(&tokens))
    }

    // A past turn goes back into the prompt as the model wrote it, thinking and all: its
    // cache cannot be cut back, so it is never to be shown another rendering of a turn.
    fn written(&self, tokens: &[TokenId]) -> Result<Option<Vec<TokenId>>, Error> {
        qwen4::written(tokens, self.thinking, &self.tokenizer)
            .map(Some)
            .map_err(|e| Error::Format(e.to_string()))
    }

    fn stop(&self) -> &[TokenId] {
        &self.stop
    }

    fn grammar(&self, tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
        let format = |e: qwen4::Error| Error::Format(e.to_string());
        let texts = match self.texts.get() {
            Some(texts) => texts.clone(),
            None => {
                let texts = Arc::new(qwen4::grammar::token_texts(&self.tokenizer).map_err(format)?);
                self.texts.get_or_init(|| texts).clone()
            }
        };
        Ok(Some(Box::new(ToolGrammar::with_texts(tools, texts).map_err(format)?)))
    }

    fn text(&self, tokens: &[TokenId]) -> String {
        self.split(tokens).1
    }

    fn thinking(&self, tokens: &[TokenId]) -> String {
        self.split(tokens).0
    }

    fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
        let written = self
            .tokenizer
            .decode(tokens)
            .map_err(|e| Error::Format(e.to_string()))?;
        let r =
            qwen4::parse_response(&written, &self.tools, self.thinking).map_err(|e| Error::Format(e.to_string()))?;
        Ok(Response {
            content: r.content,
            reasoning: r.reasoning,
            tool_calls: r.tool_calls,
        })
    }
}
