//! Gemma 4 as an agent's [`Format`]: its chat format, its images (preprocessed and encoded
//! by the bundle's vision models, once per image), its tool grammar, and reading its turns.

use crate::{Error, Format, Image, LabelledBox, Media, Response};
use barz_gen::causal_lm::Input;
use barz_gen::chat::{Conversation, Tool};
use barz_gen::constraint::{Bounded, Constraint, Unconstrained};
use barz_gen::grammar::TokenTexts;
use barz_gen::models::gemma4::litert::vision::Gemma4Vision;
use barz_gen::models::gemma4::{self, ToolGrammar, detection, image};
use barz_gen::tokenizer::{TokenId, Tokenizer};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// Gemma 4's stop tokens: `<eos>`, `<turn|>`, and `<|tool_response>` (a call awaiting its
/// result).
const STOP: [TokenId; 3] = [1, 106, 50];

/// Gemma 4's part of an agent.
pub struct Gemma4 {
    tokenizer: Tokenizer,
    vision: Option<Gemma4Vision>,
    /// The soft-token budget images are encoded at.
    budget: usize,
    /// Images encoded, by their pixels' address and size: an image is encoded once for as
    /// long as its pixels are shared.
    encoded: HashMap<(usize, usize), Vec<Arc<[f32]>>>,
    tool_call: Option<TokenId>,
    /// The tokenizer's texts for the tool grammar, made at the first turn that needs one
    /// and kept: the grammar is built anew each round, its index is not.
    texts: OnceLock<Arc<TokenTexts>>,
    /// Whether the last prompt ended inside the model's thinking: with thinking on, the
    /// prompt after a tool's result opens the thought channel itself, and what the model
    /// writes then begins as thought with no opening of its own.
    open_thought: bool,
    /// The most tokens the model may think before each answer or call, if it is bound.
    thinking_tokens: Option<usize>,
}

/// How Gemma 4 opens its thinking.
const THOUGHT: &str = "<|channel>thought\n";

/// What a thought cut at its bound ends with, written for the model before the thought's
/// close: without it the model, cut where it had more to think, goes on thinking as its
/// answer (with a bound of 4 to 16 tokens, 8 answers of 15; with these words, none).
pub const LAST_WORDS: &str = "...\n\nThat is enough thinking; now the answer.";

impl std::fmt::Debug for Gemma4 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4")
            .field("vision", &self.vision.is_some())
            .field("budget", &self.budget)
            .field("images_encoded", &self.encoded.len())
            .finish()
    }
}

impl Gemma4 {
    /// Gemma 4 with `tokenizer` (the bundle's), and `vision` to take images (at `budget` soft
    /// tokens each, one the bundle exports) or none to refuse them.
    pub fn new(tokenizer: Tokenizer, vision: Option<Gemma4Vision>, budget: usize) -> Self {
        let tool_call = tokenizer.piece_to_id("<|tool_call>");
        Gemma4 {
            tokenizer,
            vision,
            budget,
            encoded: HashMap::new(),
            tool_call,
            texts: OnceLock::new(),
            open_thought: false,
            thinking_tokens: None,
        }
    }

    /// Holds the model's thinking to `tokens` before each answer or tool call: past that its
    /// thought is closed for it, after [`LAST_WORDS`], and it must go on. Gemma 4 has thinking on or off and no
    /// degrees of it; this is the degree. With tools or without.
    pub fn thinking_tokens(mut self, tokens: Option<usize>) -> Self {
        self.thinking_tokens = tokens;
        self
    }

    /// What the model wrote in `tokens`, as its whole turn reads: with the opening of its
    /// thinking, when the prompt had opened it.
    fn written(&self, tokens: &[TokenId]) -> String {
        let text = self.tokenizer.decode(tokens).unwrap_or_default();
        if self.open_thought {
            format!("{THOUGHT}{text}")
        } else {
            text
        }
    }

    /// `written` text as (its thinking, what follows it): the thinking without its markers,
    /// to its end if it is not yet closed.
    fn split(written: &str) -> (&str, &str) {
        match written.strip_prefix(THOUGHT) {
            // The opening itself, as far as it has come, is neither thinking nor answer.
            None if THOUGHT.starts_with(written) => ("", ""),
            None => ("", written),
            Some(body) => match body.split_once("<channel|>") {
                Some((thinking, after)) => (thinking, after),
                None => (body, ""),
            },
        }
    }

    fn encode(&mut self, image: &Image) -> Result<Vec<Arc<[f32]>>, Error> {
        let key = (image.pixels.as_ptr() as usize, image.pixels.len());
        if let Some(rows) = self.encoded.get(&key) {
            return Ok(rows.clone());
        }
        let vision = self
            .vision
            .as_mut()
            .ok_or_else(|| Error::Format("an image, but no vision models were given".into()))?;
        let patches = image::preprocess(
            image::Rgb8 {
                width: image.width,
                height: image.height,
                pixels: &image.pixels,
            },
            self.budget,
        )
        .map_err(|e| Error::Format(e.to_string()))?;
        let encoded = vision
            .encode(self.budget, &patches.patches, &patches.positions)
            .map_err(|e| Error::Format(e.to_string()))?;
        let rows: Vec<Arc<[f32]>> = encoded.valid_embeddings().map(Arc::from).collect();
        self.encoded.insert(key, rows.clone());
        Ok(rows)
    }
}

impl Format for Gemma4 {
    fn prompt(&mut self, conversation: &Conversation, media: &[Media]) -> Result<Vec<Input>, Error> {
        let images = media
            .iter()
            .map(|m| match m {
                Media::Image(image) => Ok(image),
                Media::Video(_) => Err(Error::Format("Gemma 4 takes no video".into())),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let text = gemma4::render(&Conversation {
            add_generation_prompt: true,
            ..conversation.clone()
        })
        .map_err(|e| Error::Format(e.to_string()))?;
        self.open_thought = text.ends_with(THOUGHT);
        let rows = images
            .into_iter()
            .map(|i| self.encode(i))
            .collect::<Result<Vec<_>, _>>()?;
        gemma4::expand_images(&self.tokenizer.encode(&text), &rows).map_err(|e| Error::Format(e.to_string()))
    }

    fn stop(&self) -> &[TokenId] {
        &STOP
    }

    fn grammar(&self, tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
        let format = |e: gemma4::Error| Error::Format(e.to_string());
        let grammar: Option<Box<dyn Constraint>> = match tools.is_empty() {
            true => None,
            false => {
                let texts = match self.texts.get() {
                    Some(texts) => texts.clone(),
                    None => {
                        let texts = Arc::new(gemma4::grammar::token_texts(&self.tokenizer).map_err(format)?);
                        self.texts.get_or_init(|| texts).clone()
                    }
                };
                Some(Box::new(ToolGrammar::with_texts(tools, texts).map_err(format)?))
            }
        };
        let channel = |piece: &str| self.tokenizer.piece_to_id(piece);
        Ok(
            match (self.thinking_tokens, channel("<|channel>"), channel("<channel|>")) {
                (Some(budget), Some(open), Some(close)) => Some(Box::new(
                    Bounded::new(
                        grammar.unwrap_or_else(|| Box::new(Unconstrained)),
                        open,
                        close,
                        budget,
                        self.open_thought,
                    )
                    .last_words(&self.tokenizer.encode(LAST_WORDS)),
                )),
                _ => grammar,
            },
        )
    }

    fn text(&self, tokens: &[TokenId]) -> String {
        // The answer up to a tool call, without the stop tokens or the thinking before it.
        let end = tokens
            .iter()
            .position(|t| Some(*t) == self.tool_call || STOP.contains(t))
            .unwrap_or(tokens.len());
        let written = self.written(&tokens[..end]);
        Self::split(&written).1.to_string()
    }

    fn thinking(&self, tokens: &[TokenId]) -> String {
        let end = tokens
            .iter()
            .position(|t| Some(*t) == self.tool_call || STOP.contains(t))
            .unwrap_or(tokens.len());
        let written = self.written(&tokens[..end]);
        Self::split(&written).0.to_string()
    }

    fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
        self.tokenizer
            .decode(tokens)
            .map_err(|e| Error::Format(e.to_string()))?;
        let written = self.written(tokens);
        let r = gemma4::parse_response(&written).map_err(|e| Error::Format(e.to_string()))?;
        Ok(Response {
            content: r.content,
            reasoning: r.reasoning,
            tool_calls: r.tool_calls,
        })
    }

    fn detection_question(&self, what: &str) -> Option<String> {
        Some(detection::question(what))
    }

    fn detected(&self, answer: &str) -> Vec<LabelledBox> {
        detection::boxes(answer)
            .into_iter()
            .map(|found| LabelledBox {
                label: found.label,
                x0: found.x0,
                y0: found.y0,
                x1: found.x1,
                y1: found.y1,
            })
            .collect()
    }
}
