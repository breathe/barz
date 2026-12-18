//! Qwen4 as an agent's [`Format`]: its chat format and reading its turns. Text only: its
//! images are not built, and its tool calls are not yet held to their schemas by a grammar
//! (docs/design.md, TODO), so a call the model writes wrongly is an error of the turn.

use crate::{Error, Format, Image, Response};
use barz_gen::causal_lm::Input;
use barz_gen::chat::{Conversation, Tool};
use barz_gen::constraint::Constraint;
use barz_gen::models::qwen4;
use barz_gen::tokenizer::{TokenId, Tokenizer};

/// Qwen4's part of an agent.
#[derive(Debug)]
pub struct Qwen4 {
    tokenizer: Tokenizer,
    stop: Vec<TokenId>,
    /// Of the last prompt: whether it left the model's thinking open, and the tools it
    /// offered, by whose declarations a call's parameters are read.
    thinking: bool,
    tools: Vec<Tool>,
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
        let text = qwen4::render(&Conversation {
            add_generation_prompt: true,
            ..conversation.clone()
        })
        .map_err(|e| Error::Format(e.to_string()))?;
        self.thinking = conversation.enable_thinking;
        self.tools = conversation.tools.clone();
        Ok(Input::tokens(&self.tokenizer.encode(&text)))
    }

    fn stop(&self) -> &[TokenId] {
        &self.stop
    }

    fn grammar(&self, _tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
        Ok(None)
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
