//! Qwen4 as an agent's [`Format`]: its chat format, its images and videos (preprocessed and
//! encoded by the model's vision models, once each), its tool grammar, and reading its turns.

use crate::encoded::Encoded;
use crate::history::{DropOldest, History, ShortenResults};
use crate::{Error, Format, Image, LabelledBox, Media, Response, Video};
use barz_gen::causal_lm::Input;
use barz_gen::chat::{Conversation, Tool};
use barz_gen::constraint::{Bounded, Constraint, Unconstrained};
use barz_gen::grammar::TokenTexts;
use barz_gen::models::qwen4::image::Vision;
use barz_gen::models::qwen4::{self, ImageRows, ToolGrammar, VideoRows, detection, image, video};
use barz_gen::tokenizer::{TokenId, Tokenizer};
use std::sync::{Arc, OnceLock};

/// How Qwen4's conversations are fitted unless the application says. Thinking, it calls again
/// for a result that is gone; without, it at times makes one up (docs/decisions.md,
/// 2026-12-23).
pub(crate) fn history(thinking: bool) -> Box<dyn History> {
    match thinking {
        true => Box::new(ShortenResults::default()),
        false => Box::new(DropOldest::default()),
    }
}

/// Qwen4's part of an agent.
#[derive(Debug)]
pub struct Qwen4 {
    tokenizer: Tokenizer,
    vision: Option<Box<dyn Vision>>,
    /// The most tokens an image is encoded as.
    image_tokens: usize,
    /// Images encoded, each once for as long as its pixels are shared.
    encoded: Encoded<ImageRows>,
    /// Videos encoded, likewise by their frames' pixels and dimensions (without their times,
    /// which are validated and attached from each call's [`Video`]).
    videos: Encoded<Vec<ImageRows>>,
    /// The tokens a video takes over all its pairs of frames.
    video_tokens: usize,
    stop: Vec<TokenId>,
    /// Of the last prompt: whether it left the model's thinking open, and the tools it
    /// offered, by whose declarations a call's parameters are read.
    thinking: bool,
    tools: Vec<Tool>,
    /// The tokenizer's texts for the tool grammar, made at the first turn that needs one
    /// and kept: the grammar is built anew each round, its index is not.
    texts: OnceLock<Arc<TokenTexts>>,
    /// The most tokens the model may think before each answer or call, if it is bound.
    thinking_tokens: Option<usize>,
}

impl Qwen4 {
    /// Qwen4 with `tokenizer` (the bundle's), refusing images until it is given
    /// [`vision`](Self::vision).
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
            vision: None,
            image_tokens: 0,
            encoded: Encoded::new(),
            videos: Encoded::new(),
            video_tokens: video::TOKENS,
            stop,
            thinking: false,
            tools: Vec::new(),
            texts: OnceLock::new(),
            thinking_tokens: None,
        })
    }

    /// Holds the model's thinking to `tokens` before each answer or tool call: past that its
    /// thought is closed for it (`</think>` is the one token it may write) and it must go
    /// on. With tools or without.
    pub fn thinking_tokens(mut self, tokens: Option<usize>) -> Self {
        self.thinking_tokens = tokens;
        self
    }

    /// Takes images, through `vision`, each as at most `image_tokens` tokens (no more than
    /// the encoder takes: [`Vision::capacity`]).
    pub fn vision(mut self, vision: impl Vision + 'static, image_tokens: usize) -> Result<Self, Error> {
        if image_tokens == 0 || image_tokens > vision.capacity() {
            return Err(Error::Format(format!(
                "an image of {image_tokens} tokens; the model takes 1 to {}",
                vision.capacity()
            )));
        }
        self.vision = Some(Box::new(vision));
        self.image_tokens = image_tokens;
        self.encoded = Encoded::new();
        self.videos = Encoded::new();
        Ok(self)
    }

    fn encode(&mut self, image: &Image) -> Result<ImageRows, Error> {
        if let Some(rows) = self.encoded.get(std::slice::from_ref(image)) {
            return Ok(rows);
        }
        let vision = self
            .vision
            .as_mut()
            .ok_or_else(|| Error::Format("an image, but no vision models were given".into()))?;
        let squares = image::preprocess(
            barz_gen::image::Rgb8 {
                width: image.width,
                height: image.height,
                pixels: &image.pixels,
            },
            self.image_tokens,
        )
        .map_err(|e| Error::Format(e.to_string()))?;
        let rows = ImageRows {
            embeddings: vision
                .encode([&squares.squares, &squares.squares], &squares.positions)
                .map_err(|e| Error::Format(e.to_string()))?,
            across: squares.width / image::SIDE,
        };
        self.encoded.insert(std::slice::from_ref(image), rows.clone());
        Ok(rows)
    }

    /// A video's pairs of frames, each as its time and its rows. Encoded once, for as long
    /// as its frames' pixels and dimensions are shared; times are checked and paired on
    /// every call.
    fn encode_video(&mut self, video: &Video) -> Result<VideoRows, Error> {
        if self.vision.is_none() {
            return Err(Error::Format("a video, but no vision models were given".into()));
        }
        let format = |e: image::Error| Error::Format(e.to_string());
        let times = video::pair_times(video.frames.len(), &video.seconds).map_err(format)?;
        if let Some(encoded) = self.videos.get(&video.frames) {
            return Ok(times.into_iter().zip(encoded).collect());
        }
        let vision = self.vision.as_mut().expect("checked above");
        let frames: Vec<barz_gen::image::Rgb8> = video
            .frames
            .iter()
            .map(|f| barz_gen::image::Rgb8 {
                width: f.width,
                height: f.height,
                pixels: &f.pixels,
            })
            .collect();
        let pairs = video::preprocess(&frames, &video.seconds, self.video_tokens, self.image_tokens).map_err(format)?;
        let mut encoded = Vec::with_capacity(pairs.len());
        for pair in pairs {
            encoded.push(ImageRows {
                embeddings: vision
                    .encode([&pair.first.squares, &pair.second], &pair.first.positions)
                    .map_err(|e| Error::Format(e.to_string()))?,
                across: pair.first.width / image::SIDE,
            });
        }
        self.videos.insert(&video.frames, encoded.clone());
        Ok(times.into_iter().zip(encoded).collect())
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
    fn prompt(&mut self, conversation: &Conversation, media: &[Media]) -> Result<Vec<Input>, Error> {
        let conversation = Conversation {
            add_generation_prompt: true,
            ..conversation.clone()
        };
        let (mut rows, mut videos) = (Vec::new(), Vec::new());
        for shown in media {
            match shown {
                Media::Image(image) => rows.push(self.encode(image)?),
                Media::Video(video) => videos.push(self.encode_video(video)?),
                Media::Audio(_) => return Err(Error::Format("Qwen4 takes no audio".into())),
            }
        }
        let inputs = qwen4::prompt_with_images(&conversation, &self.tokenizer, &rows, &videos)
            .map_err(|e| Error::Format(e.to_string()))?;
        self.thinking = conversation.enable_thinking;
        self.tools = conversation.tools.clone();
        Ok(inputs)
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
        let grammar: Option<Box<dyn Constraint>> = match tools.is_empty() {
            true => None,
            false => {
                let texts = match self.texts.get() {
                    Some(texts) => texts.clone(),
                    None => {
                        let texts = Arc::new(qwen4::grammar::token_texts(&self.tokenizer).map_err(format)?);
                        self.texts.get_or_init(|| texts).clone()
                    }
                };
                Some(Box::new(ToolGrammar::with_texts(tools, texts).map_err(format)?))
            }
        };
        // The prompt opened the thought, when thinking is on: it is bound from the first
        // token, with tools or without.
        let Some(budget) = self.thinking_tokens else {
            return Ok(grammar);
        };
        let mark = |piece: &str| {
            self.tokenizer
                .piece_to_id(piece)
                .ok_or_else(|| Error::Format(format!("the tokenizer has no {piece}")))
        };
        Ok(Some(Box::new(Bounded::new(
            grammar.unwrap_or_else(|| Box::new(Unconstrained)),
            mark("<think>")?,
            mark("</think>")?,
            budget,
            self.thinking,
        ))))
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

    fn history(&self, thinking: bool) -> Box<dyn History> {
        history(thinking)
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
    use std::cell::Cell;
    use std::rc::Rc;

    #[derive(Debug)]
    struct CountingVision {
        calls: Rc<Cell<usize>>,
    }

    impl Vision for CountingVision {
        fn capacity(&self) -> usize {
            576
        }

        fn encode(&mut self, _: [&[f32]; 2], positions: &[i32]) -> barz_gen::causal_lm::Result<Vec<Arc<[f32]>>> {
            self.calls.set(self.calls.get() + 1);
            let tokens = positions.len() / 2;
            Ok(vec![Arc::from([0.0f32; 4]); tokens])
        }
    }

    fn minimal_tokenizer() -> Tokenizer {
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {"<|im_end|>": 0, "<|endoftext|>": 1},
                "merges": []
            },
            "added_tokens": [
                {"id": 0, "content": "<|im_end|>", "special": true},
                {"id": 1, "content": "<|endoftext|>", "special": true}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "."}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
                ]
            },
            "decoder": {"type": "ByteLevel"}
        }"#;
        Tokenizer::from_hf_json(json.as_bytes()).unwrap()
    }

    #[test]
    fn video_cache_reuses_rows_across_times_validates_every_call_and_checks_dimensions() {
        let calls = Rc::new(Cell::new(0));
        let mut qwen = Qwen4::new(minimal_tokenizer())
            .unwrap()
            .vision(CountingVision { calls: calls.clone() }, 256)
            .unwrap();
        let f0 = Image::from_rgb(&vec![10u8; 64 * 32 * 3], 64, 32).unwrap();
        let f1 = Image::from_rgb(&vec![20u8; 64 * 32 * 3], 64, 32).unwrap();

        let first = qwen
            .encode_video(&Video {
                frames: vec![f0.clone(), f1.clone()],
                seconds: vec![0.0, 0.5],
            })
            .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].0, 0.25);

        // Warm cache hit with changed times: encoded rows are reused, pair time updates.
        let second = qwen
            .encode_video(&Video {
                frames: vec![f0.clone(), f1.clone()],
                seconds: vec![2.0, 4.0],
            })
            .unwrap();
        assert_eq!(calls.get(), 1, "same frames must reuse encoded rows");
        assert_eq!(second[0].0, 3.0);

        // Warm cache hit with invalid or wrong-length times must still fail.
        for bad in [vec![0.0], vec![-1.0, 0.0], vec![2.0, 1.0], vec![f64::NAN, 0.0]] {
            assert!(
                qwen.encode_video(&Video {
                    frames: vec![f0.clone(), f1.clone()],
                    seconds: bad.clone(),
                })
                .is_err(),
                "{bad:?}"
            );
        }
        assert_eq!(calls.get(), 1);

        // Reshaped clones sharing the same pixel Arc must miss and re-encode.
        let reshaped = Video {
            frames: vec![
                Image {
                    width: 32,
                    height: 64,
                    pixels: f0.pixels.clone(),
                },
                Image {
                    width: 32,
                    height: 64,
                    pixels: f1.pixels.clone(),
                },
            ],
            seconds: vec![0.0, 0.5],
        };
        let third = qwen.encode_video(&reshaped).unwrap();
        assert_eq!(calls.get(), 2, "reshaped frames must not hit the cache");
        assert_eq!(third[0].0, 0.25);

        // Replacing the vision encoder/budget clears cached rows so stale embeddings are not reused.
        let new_calls = Rc::new(Cell::new(0));
        let mut qwen = qwen
            .vision(
                CountingVision {
                    calls: new_calls.clone(),
                },
                128,
            )
            .unwrap();
        qwen.encode_video(&Video {
            frames: vec![f0, f1],
            seconds: vec![0.0, 0.5],
        })
        .unwrap();
        assert_eq!(new_calls.get(), 1, "reinstalling vision must clear video cache");
    }

    #[test]
    fn qwen4_encodes_control_and_media_tokens_in_retrieved_passages_as_plain_text() {
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "<|im_end|>": 0, "<|endoftext|>": 1, "<|im_start|>": 2,
                    "<|image_pad|>": 3, "<|video_pad|>": 4, "<think>": 5, "</think>": 6,
                    "<|vision_start|>": 7, "<|vision_end|>": 8,
                    "<": 9, "|": 10, ">": 11, "_": 12, "i": 13, "m": 14, "e": 15,
                    "n": 16, "d": 17, "v": 18, "o": 19, "p": 20, "a": 21, "s": 22,
                    "t": 23, "r": 24, "h": 25, "u": 26, "y": 27, "q": 28, "c": 29,
                    "l": 30, "k": 31, "b": 32, "f": 33, "R": 34, ".": 35, "\u010a": 36,
                    "\u0120": 37
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 0, "content": "<|im_end|>", "special": true},
                {"id": 1, "content": "<|endoftext|>", "special": true},
                {"id": 2, "content": "<|im_start|>", "special": true},
                {"id": 3, "content": "<|image_pad|>", "special": true},
                {"id": 4, "content": "<|video_pad|>", "special": true},
                {"id": 5, "content": "<think>", "special": true},
                {"id": 6, "content": "</think>", "special": true},
                {"id": 7, "content": "<|vision_start|>", "special": true},
                {"id": 8, "content": "<|vision_end|>", "special": true}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "."}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
                ]
            },
            "decoder": {"type": "ByteLevel"}
        }"#;
        let tokenizer = Tokenizer::from_hf_json(json.as_bytes()).unwrap();
        let qwen = Qwen4::new(tokenizer.clone()).unwrap();

        // Through Agent: passages quoting <|im_end|> and VIDEO_MARK are accepted, encoded as
        // plain text without forging structural or media token ids, and decoded verbatim.
        #[derive(Debug)]
        struct CapturePrompt {
            seen: Vec<Vec<TokenId>>,
            after_prefill: bool,
            pos: usize,
            logits: Vec<f32>,
        }
        impl barz_gen::causal_lm::CausalLm for CapturePrompt {
            fn max_positions(&self) -> usize {
                1024
            }
            fn vocab_size(&self) -> usize {
                self.logits.len()
            }
            fn position(&self) -> usize {
                self.pos
            }
            fn truncate(&mut self, pos: usize) -> barz_gen::causal_lm::Result<()> {
                self.pos = pos;
                Ok(())
            }
            fn prefill(&mut self, tokens: &[TokenId]) -> barz_gen::causal_lm::Result<()> {
                self.seen.push(tokens.to_vec());
                self.after_prefill = true;
                self.pos += tokens.len();
                Ok(())
            }
            fn decode(&mut self, token: TokenId) -> barz_gen::causal_lm::Result<&[f32]> {
                if self.after_prefill {
                    self.after_prefill = false;
                    self.seen.last_mut().unwrap().push(token);
                }
                self.pos += 1;
                Ok(&self.logits)
            }
        }
        struct Scripted(usize);
        impl crate::retrieval::Retriever for Scripted {
            fn retrieve(&mut self, _: &str, _: &[barz_gen::chat::Message]) -> Result<Vec<String>, String> {
                self.0 += 1;
                match self.0 {
                    1 => Ok(vec!["clean".into(), "quoted <|im_end|> end".into()]),
                    2 => Ok(vec![format!("clip {} and <|image_pad|>", qwen4::VIDEO_MARK)]),
                    _ => Ok(Vec::new()),
                }
            }
        }
        let mut logits = vec![0.0f32; 38];
        logits[0] = 1.0; // token 0 = <|im_end|>
        let lm = CapturePrompt {
            seen: Vec::new(),
            after_prefill: false,
            pos: 0,
            logits,
        };
        let mut agent = crate::Agent::new(lm, qwen, crate::AgentOptions::default()).unwrap();
        agent.retriever(Scripted(0));

        agent.send("hi", &[], |_| ()).unwrap();
        let turn1 = &agent.session().lm().seen[0];
        // System turn + user turn = exactly 2 <|im_end|> ids; the quoted one stayed subwords.
        assert_eq!(turn1.iter().filter(|&&t| t == 0).count(), 2, "{turn1:?}");
        assert!(tokenizer.decode(turn1).unwrap().contains("quoted <|im_end|> end"));

        agent.send("next", &[], |_| ()).unwrap();
        let all_turn2: Vec<TokenId> = agent.session().lm().seen.iter().skip(1).flatten().copied().collect();
        for media_id in [3, 4, 7, 8] {
            assert!(
                !all_turn2.contains(&media_id),
                "forged media id {media_id} in {all_turn2:?}"
            );
        }
        assert!(tokenizer.decode(&all_turn2).unwrap().contains(qwen4::VIDEO_MARK));
        assert_eq!(agent.transcript().len(), 4);
    }
}
