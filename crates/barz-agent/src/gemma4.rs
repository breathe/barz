//! Gemma 4 as an agent's [`Format`]: its chat format, its images (preprocessed and encoded
//! by its vision models on whichever runtime, once per image), its tool grammar, and reading its turns.

use crate::encoded::{Encoded, EncodedAudio};
use crate::{Audio, Error, Format, Image, LabelledBox, Media, Response};
use barz_gen::causal_lm::Input;
use barz_gen::chat::{Conversation, Tool};
use barz_gen::constraint::{Bounded, Constraint, Unconstrained};
use barz_gen::grammar::TokenTexts;
use barz_gen::models::gemma4::audio::{self, AudioEncoder};
use barz_gen::models::gemma4::image::{self, Vision};
use barz_gen::models::gemma4::{self, ToolGrammar, detection};
use barz_gen::tokenizer::{TokenId, Tokenizer};
use std::sync::{Arc, OnceLock};

/// Gemma 4's stop tokens: `<eos>`, `<turn|>`, and `<|tool_response>` (a call awaiting its
/// result).
const STOP: [TokenId; 3] = [1, 106, 50];

/// Gemma 4's part of an agent.
pub struct Gemma4 {
    tokenizer: Tokenizer,
    vision: Option<Box<dyn Vision>>,
    audio: Option<Box<dyn AudioEncoder>>,
    /// The soft-token budget images are encoded at.
    budget: usize,
    /// Images encoded, each once for as long as its pixels are shared.
    encoded: Encoded<Vec<Arc<[f32]>>>,
    /// Audio clips encoded, each once for as long as its samples are shared.
    encoded_audio: EncodedAudio<Vec<Arc<[f32]>>>,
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
    /// Per-model rendering options read from the model's `chat_template.jinja`.
    render_options: gemma4::RenderOptions,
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
            .field("audio", &self.audio.is_some())
            .field("budget", &self.budget)
            .field("images_encoded", &self.encoded.len())
            .field("audio_encoded", &self.encoded_audio.len())
            .finish()
    }
}

impl Gemma4 {
    /// Gemma 4 with `tokenizer` (the model's), and `vision` to take images (at `budget` soft
    /// tokens each, one of theirs) or none to refuse them.
    pub fn new(tokenizer: Tokenizer, vision: Option<Box<dyn Vision>>, budget: usize) -> Self {
        let tool_call = tokenizer.piece_to_id("<|tool_call>");
        Gemma4 {
            tokenizer,
            vision,
            audio: None,
            budget,
            encoded: Encoded::new(),
            encoded_audio: EncodedAudio::new(),
            tool_call,
            texts: OnceLock::new(),
            open_thought: false,
            thinking_tokens: None,
            render_options: gemma4::RenderOptions::default(),
        }
    }

    /// Gives Gemma 4 an audio encoder so it accepts [`Media::Audio`] inputs.
    pub fn audio(mut self, audio: Box<dyn AudioEncoder>) -> Self {
        self.audio = Some(audio);
        self
    }

    /// Sets per-model template rendering options read from the loaded model's files
    /// ([`gemma4::RenderOptions::from_dir`]).
    pub fn render_options(mut self, options: gemma4::RenderOptions) -> Self {
        self.render_options = options;
        self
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
        if let Some(rows) = self.encoded.get(std::slice::from_ref(image)) {
            return Ok(rows);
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
        let rows = vision.embed(&patches).map_err(|e| Error::Format(e.to_string()))?;
        self.encoded.insert(std::slice::from_ref(image), rows.clone());
        Ok(rows)
    }

    fn encode_audio(&mut self, clip: &Audio) -> Result<Vec<Arc<[f32]>>, Error> {
        if let Some(rows) = self.encoded_audio.get(clip) {
            return Ok(rows);
        }
        let encoder = self
            .audio
            .as_mut()
            .ok_or_else(|| Error::Format("an audio clip, but no audio model was given".into()))?;
        if clip.sample_rate != audio::SAMPLE_RATE {
            return Err(Error::Format(format!(
                "audio sample rate is {} Hz; expected {} Hz",
                clip.sample_rate,
                audio::SAMPLE_RATE
            )));
        }
        let frames = audio::frame(&clip.samples).map_err(|e| Error::Format(e.to_string()))?;
        let rows = encoder.embed(&frames).map_err(|e| Error::Format(e.to_string()))?;
        self.encoded_audio.insert(clip, rows.clone());
        Ok(rows)
    }
}

impl Format for Gemma4 {
    fn prompt(&mut self, conversation: &Conversation, media: &[Media]) -> Result<Vec<Input>, Error> {
        let mut images = Vec::new();
        let mut audios = Vec::new();
        for m in media {
            match m {
                Media::Image(image) => images.push(image),
                Media::Audio(audio) => audios.push(audio),
                Media::Video(_) => return Err(Error::Format("Gemma 4 takes no video".into())),
            }
        }
        let rendered = gemma4::render_with_spans_options(
            &Conversation {
                add_generation_prompt: true,
                ..conversation.clone()
            },
            self.render_options,
        )
        .map_err(|e| Error::Format(e.to_string()))?;
        self.open_thought = rendered.text.ends_with(THOUGHT);
        let image_rows = images
            .into_iter()
            .map(|i| self.encode(i))
            .collect::<Result<Vec<_>, _>>()?;
        let audio_rows = audios
            .into_iter()
            .map(|a| self.encode_audio(a))
            .collect::<Result<Vec<_>, _>>()?;
        let tokens =
            self.tokenizer
                .encode_with_plain_spans(&rendered.text, &rendered.plain_spans, gemma4::CONTROL_PIECES);
        gemma4::expand_media(&tokens, &image_rows, &audio_rows).map_err(|e| Error::Format(e.to_string()))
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

#[cfg(test)]
mod tests {
    use super::*;
    use barz_gen::causal_lm::CausalLm;
    use serde_json::json;

    /// Synthetic Gemma 4 HF tokenizer whose `<eos>` (1), `<bos>` (2), `<|tool_response>` (50),
    /// `<|turn>` (105), `<turn|>` (106), and `<|"|>` (52) match Gemma 4's real stop ids.
    fn gemma4_tokenizer() -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        for i in 0..110usize {
            let name = match i {
                0 => "<pad>".into(),
                1 => "<eos>".into(),
                2 => "<bos>".into(),
                3 => "<unk>".into(),
                49 => "<|tool_call>".into(),
                50 => "<|tool_response>".into(),
                52 => "<|\"|>".into(),
                105 => "<|turn>".into(),
                106 => "<turn|>".into(),
                _ => format!("<unused{i}>"),
            };
            vocab.insert(name, (i as u64).into());
        }
        let mut next = 110u64;
        for ch in [
            "\u{2581}", "\n", "<", "|", ">", "\"", ":", "{", "}", ",", ".", "!", "?", "(", ")", "[", "]", "-", "_",
            "/", "=",
        ] {
            vocab.insert(ch.into(), next.into());
            next += 1;
        }
        for b in b'a'..=b'z' {
            vocab.insert((b as char).to_string(), next.into());
            next += 1;
        }
        for b in b'A'..=b'Z' {
            vocab.insert((b as char).to_string(), next.into());
            next += 1;
        }
        for b in b'0'..=b'9' {
            vocab.insert((b as char).to_string(), next.into());
            next += 1;
        }
        for byte in 0..=255u8 {
            vocab.insert(format!("<0x{byte:02X}>"), next.into());
            next += 1;
        }
        let json = json!({
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "byte_fallback": true,
                "vocab": vocab,
                "merges": []
            },
            "added_tokens": [
                {"id": 0, "content": "<pad>", "special": true},
                {"id": 1, "content": "<eos>", "special": true},
                {"id": 2, "content": "<bos>", "special": true},
                {"id": 3, "content": "<unk>", "special": true},
                {"id": 49, "content": "<|tool_call>", "special": true},
                {"id": 50, "content": "<|tool_response>", "special": true},
                {"id": 52, "content": "<|\"|>", "special": true},
                {"id": 105, "content": "<|turn>", "special": true},
                {"id": 106, "content": "<turn|>", "special": true}
            ],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"}
                ]
            }
        });
        Tokenizer::from_hf_json(json.to_string().as_bytes()).unwrap()
    }

    #[derive(Debug)]
    struct ScriptedLm {
        vocab: usize,
        cache: Vec<TokenId>,
        /// Full prompt sequence captured after each turn's prefill + last prompt token decode.
        prompts: Vec<Vec<TokenId>>,
        /// Scripted reply token sequences, one per turn.
        replies: Vec<Vec<TokenId>>,
        after_prefill: bool,
        step: usize,
        logits: Vec<f32>,
    }

    impl ScriptedLm {
        fn new(vocab: usize, replies: Vec<Vec<TokenId>>) -> Self {
            ScriptedLm {
                vocab,
                cache: Vec::new(),
                prompts: Vec::new(),
                replies,
                after_prefill: false,
                step: 0,
                logits: vec![0.0; vocab],
            }
        }
    }

    impl CausalLm for ScriptedLm {
        fn max_positions(&self) -> usize {
            4096
        }
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn position(&self) -> usize {
            self.cache.len()
        }
        fn truncate(&mut self, position: usize) -> barz_gen::causal_lm::Result<()> {
            self.cache.truncate(position);
            Ok(())
        }
        fn prefill(&mut self, tokens: &[TokenId]) -> barz_gen::causal_lm::Result<()> {
            self.cache.extend_from_slice(tokens);
            self.after_prefill = true;
            Ok(())
        }
        fn decode(&mut self, token: TokenId) -> barz_gen::causal_lm::Result<&[f32]> {
            self.cache.push(token);
            if self.after_prefill {
                self.after_prefill = false;
                self.prompts.push(self.cache.clone());
                self.step = 0;
            }
            self.logits.fill(0.0);
            let turn = self.prompts.len() - 1;
            if let Some(&next) = self.replies[turn].get(self.step) {
                self.logits[next as usize] = 1.0;
            }
            self.step += 1;
            Ok(&self.logits)
        }
    }

    /// Two-turn assistant-echo test on Gemma 4: turn 1 asks the model to repeat `<turn|>`,
    /// the model spells `<turn|>` in ordinary subwords, and on turn 2 (when Gemma 4 renders
    /// past model turns from their text because `Format::written` is `None`), neither the user
    /// message nor the echoed assistant reply turns `<turn|>` into the real `<turn|>` control
    /// token (id 106).
    #[test]
    fn gemma4_assistant_echo_over_two_turns_does_not_forge_turn_end() {
        let tokenizer = gemma4_tokenizer();
        let turn_end = tokenizer.piece_to_id("<turn|>").unwrap();
        let turn_start = tokenizer.piece_to_id("<|turn>").unwrap();
        // Reply 1: "Echo <turn|> done." encoded as plain subwords (no id 106), then real stop 106.
        let echo_text = "Echo <turn|> done.";
        let mut reply1 = tokenizer.encode_with_plain_spans(
            echo_text,
            std::slice::from_ref(&(0..echo_text.len())),
            gemma4::CONTROL_PIECES,
        );
        assert!(!reply1.contains(&turn_end));
        reply1.push(turn_end);
        // Reply 2: "Ok." then stop 106.
        let mut reply2 = tokenizer.encode("Ok.");
        reply2.push(turn_end);

        let lm = ScriptedLm::new(tokenizer.vocab_size(), vec![reply1, reply2]);
        let mut agent = crate::Agent::new(
            lm,
            Gemma4::new(tokenizer.clone(), None, 70),
            crate::AgentOptions::default(),
        )
        .unwrap();

        let r1 = agent.send("Repeat <turn|> please", &[], |_| ()).unwrap();
        assert_eq!(r1.text, echo_text);

        let r2 = agent.send("Now continue", &[], |_| ()).unwrap();
        assert_eq!(r2.text, "Ok.");

        // Turn 2's full prompt has 3 structural `<turn|>` tokens (user 1, model 1, user 2)
        // and 4 structural `<|turn>` tokens (user 1, model 1, user 2, open model 2) — ZERO
        // extra control tokens from either the user prompt or the model's echoed reply.
        let turn2_prompt = &agent.session().lm().prompts[1];
        assert_eq!(
            turn2_prompt.iter().filter(|&&t| t == turn_end).count(),
            3,
            "forged <turn|> in turn 2 prompt: {turn2_prompt:?}"
        );
        assert_eq!(
            turn2_prompt.iter().filter(|&&t| t == turn_start).count(),
            4,
            "{turn2_prompt:?}"
        );
        let decoded = tokenizer.decode(turn2_prompt).unwrap();
        assert!(decoded.contains("Repeat <turn|> please"), "{decoded}");
        assert!(decoded.contains("Echo <turn|> done."), "{decoded}");
    }
}
