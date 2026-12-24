//! An agent: a conversation with a model that can call tools, kept on one session.
//!
//! [`Agent::send`] runs a user's turn to its end:
//! - it renders the conversation and feeds the session, which runs only what its cache lacks;
//! - it generates, tool calls constrained by the model family's grammar;
//! - it runs the tools the model calls, appends their results, and continues;
//! - it stops when the model answers.
//!
//! What happens streams out as [`Event`]s. What is model-specific (the chat format, images,
//! the tool grammar, reading a turn back) is a [`Format`]: [`gemma4::Gemma4`] for Gemma 4.
//!
//! Every message is kept in the agent's transcript. What the model is shown of it, once not all
//! fits, is a [`history::History`]'s to say, by default the family's ([`Format::history`]): the
//! oldest turns go, or old tool results are shortened first, never the system prompt or the
//! tools, down to about 65% of the context, so the turns after are incremental again. The rebuild is an event (docs/how_it_works.md, "From a conversation to model
//! inputs").

#[cfg(feature = "litert")]
pub mod assistant;
#[cfg(feature = "litert")]
mod encoded;
#[cfg(feature = "litert")]
pub mod gemma4;
pub mod history;
#[cfg(feature = "litert")]
pub mod qwen4;
pub mod record;
pub mod retrieval;

use barz_gen::causal_lm::{self, CausalLm, Input};
use barz_gen::chat::{Content, Conversation, Effort, Message, Part, Role, Tool, ToolCall};
use barz_gen::constraint::Constraint;
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::{Session, Stop};
use barz_gen::tokenizer::TokenId;
use history::{DropOldest, Entry, History, Room};
use retrieval::{Expiry, Retriever};
use serde_json::{Map, Value};
use std::fmt;
use std::sync::Arc;

/// An image in a message: `height` rows of `width` RGB pixels, a byte a channel. Cloning
/// shares the pixels, and an image is the same image (encoded once) for as long as they are
/// shared.
#[derive(Debug, Clone)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Arc<[u8]>,
}

impl Image {
    /// An image from `height` rows of `width` RGB pixels, copied.
    pub fn from_rgb(rgb: &[u8], width: usize, height: usize) -> Result<Image, String> {
        if width == 0 || height == 0 || Some(rgb.len()) != width.checked_mul(height).and_then(|n| n.checked_mul(3)) {
            return Err(format!(
                "an image of {} bytes is not {width} by {height} RGB",
                rgb.len()
            ));
        }
        Ok(Image {
            width,
            height,
            pixels: Arc::from(rgb),
        })
    }
}

/// A box on an image, in fractions of it: 0 at its left and top, 1 at its right and bottom,
/// so a caller draws it on whatever size it shows the image at.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelledBox {
    pub label: String,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl LabelledBox {
    /// As an event tells it.
    pub fn json(&self) -> Value {
        serde_json::json!({"label": self.label, "x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1})
    }
}

/// The model asked to find a thing in an image ([`Ask::detect`]): what it was asked, what
/// it wrote, and the boxes read from that.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub question: String,
    pub answer: String,
    pub boxes: Vec<LabelledBox>,
}

/// What the model wrote in one turn, read back by its format.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Response {
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// A model family's part of an agent.
pub trait Format: fmt::Debug {
    /// The prompt for the model's next turn in `conversation` (its turn opened): rendered,
    /// tokenized, and each image and video (`media`, in the order of the conversation's
    /// image and video parts) in place.
    fn prompt(&mut self, conversation: &Conversation, media: &[Media]) -> Result<Vec<Input>, Error>;
    /// The tokens a turn stops at.
    fn stop(&self) -> &[TokenId];
    /// What the model's turn is held to, if anything: a grammar keeping its tool calls to
    /// `tools` (none are given when calls are not to be held), and what the format itself
    /// bounds (its thinking).
    fn grammar(&self, tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error>;
    /// The text of `tokens` as a user sees it, for streaming: none of the turn's markup.
    fn text(&self, tokens: &[TokenId]) -> String;
    /// The thinking in `tokens`, for streaming, without its markers. A family that does not
    /// think has none (the default).
    fn thinking(&self, _tokens: &[TokenId]) -> String {
        String::new()
    }
    /// What the model wrote in a turn.
    fn read(&self, tokens: &[TokenId]) -> Result<Response, Error>;
    /// The turn the model wrote as `tokens`, as its message keeps it (`Message::written`),
    /// for a family whose prompt puts a past turn back as it was written; none (the default)
    /// for one that renders every turn from what was read of it.
    fn written(&self, _tokens: &[TokenId]) -> Result<Option<Vec<TokenId>>, Error> {
        Ok(None)
    }
    /// How a conversation is fitted to the context when the application has not said
    /// ([`Agent::history`]), for a model that is `thinking` or not: what the family answers
    /// best with, as measured. The oldest turns go, by default.
    fn history(&self, _thinking: bool) -> Box<dyn History> {
        Box::new(DropOldest::default())
    }
    /// The question that has the model place boxes around `what` in an image, in the form
    /// the family was trained to answer; none (the default) for a family with no such form.
    fn detection_question(&self, _what: &str) -> Option<String> {
        None
    }
    /// The boxes in the model's answer to [`Format::detection_question`].
    fn detected(&self, _answer: &str) -> Vec<LabelledBox> {
        Vec::new()
    }
    /// The first reserved control or media token piece appearing in a retrieved `passage`, if
    /// any, so retrieved documents cannot end a turn or inject media placeholders.
    fn forbidden_in_passage(&self, _passage: &str) -> Option<String> {
        None
    }
}

/// A format behind a pointer is that format: what an agent whose family is chosen as it
/// opens holds (`assistant::Assistant`).
impl<F: Format + ?Sized> Format for Box<F> {
    fn prompt(&mut self, conversation: &Conversation, media: &[Media]) -> Result<Vec<Input>, Error> {
        (**self).prompt(conversation, media)
    }
    fn stop(&self) -> &[TokenId] {
        (**self).stop()
    }
    fn grammar(&self, tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
        (**self).grammar(tools)
    }
    fn text(&self, tokens: &[TokenId]) -> String {
        (**self).text(tokens)
    }
    fn thinking(&self, tokens: &[TokenId]) -> String {
        (**self).thinking(tokens)
    }
    fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
        (**self).read(tokens)
    }
    fn written(&self, tokens: &[TokenId]) -> Result<Option<Vec<TokenId>>, Error> {
        (**self).written(tokens)
    }
    fn history(&self, thinking: bool) -> Box<dyn History> {
        (**self).history(thinking)
    }
    fn detection_question(&self, what: &str) -> Option<String> {
        (**self).detection_question(what)
    }
    fn detected(&self, answer: &str) -> Vec<LabelledBox> {
        (**self).detected(answer)
    }
    fn forbidden_in_passage(&self, passage: &str) -> Option<String> {
        (**self).forbidden_in_passage(passage)
    }
}

/// What happens in a turn, as it happens.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// Passages returned by the retriever for this turn (empty if none were found).
    Retrieved { passages: Vec<String> },
    /// A round's prompt is made, of `inputs` positions: the conversation rendered and
    /// tokenized, any new image encoded. The model runs what of it the cache lacks next.
    Prompt { round: usize, inputs: usize },
    /// The model has read the round's prompt and written its first token.
    FirstToken { round: usize },
    /// More of the model's thinking, before its answer or its tool calls.
    Thinking(String),
    /// More of the model's answer.
    TextDelta(String),
    /// The model called a tool.
    ToolCall { name: String, arguments: Value },
    /// The tool's result, as it goes back to the model.
    ToolResult { name: String, result: Value },
    /// The cache could not be kept as it was: it kept `kept` inputs and ran `prefilled`.
    ContextRebuilt {
        reason: Rebuild,
        kept: usize,
        prefilled: usize,
    },
    /// A round is over: what it reused and ran of its prompt and how many tokens it wrote,
    /// with the time each took, from which the model's two speeds follow (inputs run a
    /// second reading the prompt, tokens a second writing).
    Round {
        round: usize,
        kept: usize,
        prefilled: usize,
        generated: usize,
        /// From the prompt handed to the model to its first token.
        prefill: std::time::Duration,
        /// From its first token to its last.
        decode: std::time::Duration,
    },
    /// The turn is over.
    TurnEnd { usage: Usage },
}

/// Why the cache was rebuilt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rebuild {
    /// The history was changed to fit the context: turns dropped, or old results shortened.
    Trimmed,
    /// The rendered conversation differs from what the cache holds (an earlier part changed).
    Changed,
}

/// What a turn cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Usage {
    /// Inputs the model saw again from its cache.
    pub kept: usize,
    /// Inputs it ran: the prompt's new part, over every round of the turn.
    pub prefilled: usize,
    /// Tokens it generated.
    pub generated: usize,
    /// Rounds: one, plus one for each time it called tools.
    pub rounds: usize,
}

/// The model's answer to a turn.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    pub text: String,
    pub tool_calls: usize,
    pub usage: Usage,
}

/// What can go wrong in a turn.
#[derive(Debug)]
pub enum Error {
    Model(causal_lm::Error),
    /// The format could not render the conversation or read the model's turn.
    Format(String),
    /// The model called a tool nobody registered.
    UnknownTool(String),
    /// The model kept calling tools for more rounds than allowed.
    TooManyRounds(usize),
    /// The conversation does not fit the context, whatever its history left out.
    DoesNotFit {
        needed: usize,
        max: usize,
    },
    /// The history left a window the model cannot be shown, or failed.
    History(String),
    /// The retriever failed to supply context for a turn.
    Retrieval(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Model(e) => write!(f, "{e}"),
            Error::Format(what) => write!(f, "format: {what}"),
            Error::UnknownTool(name) => write!(f, "the model called {name:?}, which no one registered"),
            Error::TooManyRounds(n) => write!(f, "the model called tools in {n} rounds without answering"),
            Error::DoesNotFit { needed, max } => {
                write!(f, "the conversation needs {needed} positions; the context has {max}")
            }
            Error::History(what) => write!(f, "history: {what}"),
            Error::Retrieval(what) => write!(f, "retrieval: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<causal_lm::Error> for Error {
    fn from(e: causal_lm::Error) -> Self {
        Error::Model(e)
    }
}

/// The model, for a tool to ask something of on the side: a question of its own, apart from
/// the conversation, answered in full before the tool returns. It is how a tool uses what
/// the model can do when asked in the model's own terms (Gemma 4 asked to "detect" a thing
/// answers with its box, in a form it was trained on) without the conversation having to be
/// in those terms.
pub trait Ask {
    /// The model's answer to `text` about `images`, as a conversation of that one message:
    /// no system prompt, no tools, no thinking, at most `max_tokens`.
    fn ask(&mut self, text: &str, images: &[Image], max_tokens: usize) -> Result<String, Error>;
    /// Has the model find `what` in `image`, asked and read in its family's own form for
    /// boxes ([`Format::detection_question`]). An error for a family that has none.
    fn detect(&mut self, what: &str, image: &Image) -> Result<Detection, Error>;
    /// The newest image the model is still shown, if any: what a tool that was handed
    /// no image of its own asks about.
    fn last_image(&self) -> Option<Image>;
}

/// The most tokens an answer to [`Ask::detect`] may take.
const DETECT_TOKENS: usize = 256;

/// A video in a message: its frames, all one size, and when each is, in seconds.
#[derive(Debug, Clone)]
pub struct Video {
    pub frames: Vec<Image>,
    pub seconds: Vec<f64>,
}

impl Video {
    /// `frames` taken evenly at the default rate (two a second, starting at 0), for callers
    /// without per-frame times.
    pub fn at_default_rate(frames: Vec<Image>) -> Self {
        let seconds =
            barz_gen::models::qwen4::video::times(frames.len(), barz_gen::models::qwen4::video::FRAMES_A_SECOND);
        Video { frames, seconds }
    }
}

/// What a message shows the model beside its text.
#[derive(Debug, Clone)]
pub enum Media {
    Image(Image),
    Video(Video),
}

impl Media {
    fn part(&self) -> Part {
        match self {
            Media::Image(_) => Part::Image,
            Media::Video(_) => Part::Video,
        }
    }

    /// Whether it is `other`, sharing its pixels, and not one that looks like it.
    fn is(&self, other: &Media) -> bool {
        let same =
            |a: &Image, b: &Image| (a.width, a.height) == (b.width, b.height) && Arc::ptr_eq(&a.pixels, &b.pixels);
        match (self, other) {
            (Media::Image(a), Media::Image(b)) => same(a, b),
            (Media::Video(a), Media::Video(b)) => {
                a.seconds == b.seconds
                    && a.frames.len() == b.frames.len()
                    && a.frames.iter().zip(&b.frames).all(|(a, b)| same(a, b))
            }
            _ => false,
        }
    }
}

/// An agent's model and format, lent to a tool while it runs.
struct Aside<'a, M, F> {
    session: &'a mut Session<M>,
    format: &'a mut F,
    /// What the model is shown of the conversation.
    window: &'a [Entry],
}

impl<M: CausalLm, F: Format> Ask for Aside<'_, M, F> {
    fn ask(&mut self, text: &str, images: &[Image], max_tokens: usize) -> Result<String, Error> {
        let mut parts: Vec<Part> = images.iter().map(|_| Part::Image).collect();
        parts.push(Part::Text(text.into()));
        let mut message = Message::text(Role::User, text);
        message.content = Content::Parts(parts);
        let conversation = Conversation {
            messages: vec![message],
            ..Conversation::default()
        };
        let media: Vec<Media> = images.iter().cloned().map(Media::Image).collect();
        let prompt = self.format.prompt(&conversation, &media)?;
        // Greedy, whatever the conversation samples with: a tool's question has one answer.
        let mut sampler = SamplerState::new(Sampler::Greedy);
        let stop = self.format.stop();
        // On a cache that cannot be cut back the conversation's is saved and put back, so
        // the question costs only itself.
        let (out, _) = self
            .session
            .aside(|session| session.generate(&prompt, max_tokens, stop, &mut sampler, |_| true))?;
        Ok(self.format.text(&out))
    }

    fn detect(&mut self, what: &str, image: &Image) -> Result<Detection, Error> {
        let question = self
            .format
            .detection_question(what)
            .ok_or_else(|| Error::Format("this model family has no form for boxes".into()))?;
        let answer = self.ask(&question, std::slice::from_ref(image), DETECT_TOKENS)?;
        let boxes = self.format.detected(&answer);
        Ok(Detection {
            question,
            answer,
            boxes,
        })
    }

    fn last_image(&self) -> Option<Image> {
        self.window.iter().flat_map(|e| &e.media).rev().find_map(|m| match m {
            Media::Image(image) => Some(image.clone()),
            Media::Video(_) => None,
        })
    }
}

/// What runs a tool: its call's arguments to its result, with the model to ask on the side.
type RunTool = Box<dyn FnMut(&Map<String, Value>, &mut dyn Ask) -> Value>;

/// A registered tool, by name (its declaration is in the conversation's tools).
struct RegisteredTool {
    name: String,
    run: RunTool,
}

/// How an agent generates.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentOptions {
    pub sampler: Sampler,
    /// The most tokens a round may generate.
    pub max_tokens: usize,
    /// The most rounds a turn may take (the model answering after tool calls).
    pub max_rounds: usize,
    /// Whether tool calls are held to the tools' schemas by the family's grammar.
    pub constrain_tools: bool,
}

impl Default for AgentOptions {
    fn default() -> Self {
        AgentOptions {
            sampler: Sampler::Greedy,
            max_tokens: 512,
            max_rounds: 8,
            constrain_tools: true,
        }
    }
}

/// A conversation with a model that can call tools.
pub struct Agent<M, F> {
    session: Session<M>,
    format: F,
    system: Option<Message>,
    /// The tools and the settings every prompt has; its messages are none.
    settings: Conversation,
    /// Every message since the system prompt, without what it showed.
    transcript: Vec<Message>,
    /// What the model is shown of them.
    window: Vec<Entry>,
    /// The application's; without one the family's, as the model thinks or not that round.
    history: Option<Box<dyn History>>,
    /// Supplies ephemeral context passages for each user turn, if registered.
    retriever: Option<Box<dyn Retriever>>,
    tools: Vec<RegisteredTool>,
    options: AgentOptions,
    sampler: SamplerState,
}

impl<M: fmt::Debug, F: fmt::Debug> fmt::Debug for Agent<M, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Agent")
            .field("session", &self.session)
            .field("format", &self.format)
            .field("messages", &self.transcript.len())
            .field("shown", &self.window.len())
            .field("retriever", &self.retriever.is_some())
            .field("tools", &self.tools.iter().map(|t| &t.name).collect::<Vec<_>>())
            .finish()
    }
}

impl<M: CausalLm, F: Format> Agent<M, F> {
    pub fn new(lm: M, format: F, options: AgentOptions) -> Result<Self, Error> {
        Ok(Agent {
            session: Session::new(lm)?,
            format,
            system: None,
            settings: Conversation::default(),
            transcript: Vec::new(),
            window: Vec::new(),
            history: None,
            retriever: None,
            tools: Vec::new(),
            sampler: SamplerState::new(options.sampler.clone()),
            options,
        })
    }

    /// Sets the system prompt, shown before every message.
    pub fn system(&mut self, text: impl Into<String>) {
        self.system = Some(Message::text(Role::System, text));
    }

    /// Sets how the conversation is fitted to the context ([`history`]), whether the model
    /// thinks or not. Without it the family's own way is taken ([`Format::history`]).
    pub fn history(&mut self, history: impl History + 'static) {
        self.history = Some(Box::new(history));
    }

    /// Sets the retriever that supplies ephemeral context passages for each user turn
    /// ([`retrieval`]).
    pub fn retriever(&mut self, retriever: impl Retriever + 'static) {
        self.retriever = Some(Box::new(retriever));
    }

    /// Registers a tool: its declaration (an OpenAI-style function, as the model sees it) and
    /// what runs it, given the call's arguments and returning its result.
    pub fn tool(&mut self, declaration: Tool, mut run: impl FnMut(&Map<String, Value>) -> Value + 'static) {
        self.tool_asking(declaration, move |arguments, _| run(arguments));
    }

    /// Registers a tool that may ask the model something on the side while it runs
    /// ([`Ask`]). The question and its answer are no part of the conversation; the cache is
    /// theirs while they last, and the conversation's is rebuilt after.
    pub fn tool_asking(
        &mut self,
        declaration: Tool,
        run: impl FnMut(&Map<String, Value>, &mut dyn Ask) -> Value + 'static,
    ) {
        let function = declaration.get("function").unwrap_or(&declaration);
        let name = function["name"].as_str().unwrap_or_default().to_string();
        self.settings.tools.push(declaration);
        self.tools.push(RegisteredTool {
            name,
            run: Box::new(run),
        });
    }

    /// Every message since the system prompt, whatever the model is still shown of them. An
    /// image or a video is a part here and its pixels are not kept: the window has those.
    pub fn transcript(&self) -> &[Message] {
        &self.transcript
    }

    /// The conversation as the model is shown it now.
    pub fn conversation(&self) -> Conversation {
        shown(&self.system, &self.settings, &self.window)
    }

    /// Whether the model is asked to think before it answers or calls a tool, where its
    /// family can. With it a model plans across tool calls: Gemma 4 E2B asked to track a
    /// thing not yet found calls the tracker, reads that nothing is boxed, and stops;
    /// thinking, it reasons that it must find the thing first, and does.
    pub fn thinking(&mut self, on: bool) {
        self.settings.enable_thinking = on;
    }

    /// How hard the model thinks, when it does, where its family has degrees of it (Qwen4).
    pub fn effort(&mut self, effort: Effort) {
        self.settings.effort = effort;
    }

    pub fn session(&self) -> &Session<M> {
        &self.session
    }

    /// The session back, its cache as the agent left it.
    pub fn into_session(self) -> Session<M> {
        self.session
    }

    /// Runs the user's turn: `text` and `images` (placed before the text), to the model's
    /// answer, calling tools on the way. `on_event` sees each [`Event`] as it happens.
    pub fn send(&mut self, text: &str, images: &[Image], on_event: impl FnMut(&Event)) -> Result<Reply, Error> {
        let media: Vec<Media> = images.iter().cloned().map(Media::Image).collect();
        self.send_with(text, &media, on_event)
    }

    /// [`send`](Self::send), the turn showing `media`: images and videos, in that order
    /// before the text. A model family that takes no video refuses one.
    pub fn send_with(&mut self, text: &str, media: &[Media], mut on_event: impl FnMut(&Event)) -> Result<Reply, Error> {
        let (passages, expiry): (Vec<String>, Expiry) = match &mut self.retriever {
            Some(retriever) => {
                // Capture expiry once for the supplying turn; tool rounds and later retriever
                // replacements must not retroactively change this turn's retention policy.
                let found: Vec<String> = retriever
                    .retrieve(text, &self.transcript)
                    .map_err(Error::Retrieval)?
                    .into_iter()
                    .filter(|p| !p.is_empty())
                    .collect();
                let expiry = retriever.expiry();
                on_event(&Event::Retrieved {
                    passages: found.clone(),
                });
                for (i, passage) in found.iter().enumerate() {
                    if let Some(piece) = self.format.forbidden_in_passage(passage) {
                        return Err(Error::Retrieval(format!(
                            "passage {} contains reserved token {piece:?}",
                            i + 1
                        )));
                    }
                }
                (found, expiry)
            }
            None => (Vec::new(), Expiry::default()),
        };
        let mut message = Message::text(Role::User, text);
        if !media.is_empty() || !passages.is_empty() {
            let mut parts: Vec<Part> = media.iter().map(Media::part).collect();
            parts.push(Part::Text(text.into()));
            parts.extend(passages.into_iter().map(Part::Ephemeral));
            message.content = Content::Parts(parts);
        }
        self.push_with_expiry(message, media.to_vec(), expiry);

        let mut usage = Usage::default();
        let mut calls = 0;
        for round in 0..self.options.max_rounds {
            let (prompt, trimmed) = match self.fit() {
                Ok(fitted) => fitted,
                Err(error) => {
                    // A turn the format refuses (such as a video on a family that takes
                    // none, or malformed frames) cannot stay in the window or every later
                    // turn will fail trying to render it.
                    if round == 0 && matches!(error, Error::Format(_)) {
                        self.transcript.pop();
                        self.window.pop();
                    }
                    return Err(error);
                }
            };
            on_event(&Event::Prompt {
                round,
                inputs: prompt.len(),
            });
            // On round 0 of a turn carrying `NextTurn` ephemeral passages on a non-rewindable
            // model with cheap checkpoints (Qwen4 on MLX), compute the common prefix `K`
            // before the passages from the settled window so the next turn restores `K`
            // instead of rebuilding the whole conversation from position 0.
            let checkpoint_at = if round == 0 && !self.session.lm().rewindable() && self.session.lm().can_checkpoint() {
                self.pre_passage_prefix(&prompt)?
            } else {
                None
            };
            // The tools' grammar, if their calls are held to it, and whatever else the
            // format holds a turn to (a bound on its thinking), with tools or without.
            let constrained: &[Tool] = match self.options.constrain_tools {
                true => &self.settings.tools,
                false => &[],
            };
            let mut grammar = self.format.grammar(constrained)?;
            let mut unconstrained = barz_gen::constraint::Unconstrained;
            let constraint: &mut dyn Constraint = match grammar.as_deref_mut() {
                Some(g) => g,
                None => &mut unconstrained,
            };

            // Stream the answer's text as it grows, until a tool call starts.
            let format = &self.format;
            let mut generated = Vec::new();
            let mut shown = String::new();
            let mut thought = String::new();
            let begun = std::time::Instant::now();
            let mut first = None;
            let (out, stop) = self.session.generate_with_checkpoint(
                &prompt,
                checkpoint_at,
                self.options.max_tokens,
                format.stop(),
                &mut self.sampler,
                constraint,
                |token| {
                    if generated.is_empty() {
                        first = Some(std::time::Instant::now());
                        on_event(&Event::FirstToken { round });
                    }
                    generated.push(token);
                    let thinking = format.thinking(&generated);
                    if let Some(delta) = thinking.strip_prefix(thought.as_str())
                        && !delta.is_empty()
                        && !delta.ends_with('\u{fffd}')
                    {
                        on_event(&Event::Thinking(delta.to_string()));
                        thought = thinking;
                    }
                    let text = format.text(&generated);
                    if let Some(delta) = text.strip_prefix(shown.as_str())
                        && !delta.is_empty()
                        && !delta.ends_with('\u{fffd}')
                    {
                        on_event(&Event::TextDelta(delta.to_string()));
                        shown = text;
                    }
                    true
                },
            )?;
            let plan = *self.session.last_plan().expect("generate fed the session");
            if plan.rewind > 0 || trimmed {
                on_event(&Event::ContextRebuilt {
                    reason: if trimmed { Rebuild::Trimmed } else { Rebuild::Changed },
                    kept: plan.keep,
                    prefilled: plan.prefill,
                });
            }
            let first = first.unwrap_or(begun);
            on_event(&Event::Round {
                round,
                kept: plan.keep,
                prefilled: plan.prefill,
                generated: out.len(),
                prefill: first - begun,
                decode: first.elapsed(),
            });
            usage.kept += plan.keep;
            usage.prefilled += plan.prefill;
            usage.generated += out.len();
            usage.rounds = round + 1;

            let response = self.format.read(&out)?;
            let mut reply = Message::text(Role::Assistant, response.content.clone());
            reply.reasoning = response.reasoning.clone();
            reply.tool_calls = response.tool_calls.clone();
            reply.written = self.format.written(&out)?;
            if response.tool_calls.is_empty() || stop == Stop::Length {
                self.push(reply, Vec::new());
                on_event(&Event::TurnEnd { usage });
                return Ok(Reply {
                    text: response.content,
                    tool_calls: calls,
                    usage,
                });
            }

            // Every call is one that can be run, before any is: a tool may do something.
            for call in &reply.tool_calls {
                if !self.tools.iter().any(|t| t.name == call.name) {
                    return Err(Error::UnknownTool(call.name.clone()));
                }
            }
            // Run each call; its result answers it by id.
            for (i, call) in reply.tool_calls.iter_mut().enumerate() {
                call.id = Some(format!("call-{}-{i}", self.transcript.len()));
            }
            let results: Vec<(String, String, Value)> = reply
                .tool_calls
                .iter()
                .map(|call| {
                    let arguments = call.arguments.clone().unwrap_or_default();
                    on_event(&Event::ToolCall {
                        name: call.name.clone(),
                        arguments: Value::Object(arguments.clone()),
                    });
                    let tool = self
                        .tools
                        .iter_mut()
                        .find(|t| t.name == call.name)
                        .ok_or_else(|| Error::UnknownTool(call.name.clone()))?;
                    let mut aside = Aside {
                        session: &mut self.session,
                        format: &mut self.format,
                        window: &self.window,
                    };
                    let result = (tool.run)(&arguments, &mut aside);
                    on_event(&Event::ToolResult {
                        name: call.name.clone(),
                        result: result.clone(),
                    });
                    Ok((call.id.clone().expect("set"), call.name.clone(), result))
                })
                .collect::<Result<_, Error>>()?;
            calls += results.len();
            self.push(reply, Vec::new());
            for (id, name, result) in results {
                let mut message = Message::text(Role::Tool, result.to_string());
                message.tool_call_id = Some(id);
                message.name = Some(name);
                self.push(message, Vec::new());
            }
        }
        Err(Error::TooManyRounds(self.options.max_rounds))
    }

    fn push(&mut self, message: Message, media: Vec<Media>) {
        self.push_with_expiry(message, media, Expiry::default());
    }

    fn push_with_expiry(&mut self, message: Message, media: Vec<Media>, expiry: Expiry) {
        self.transcript.push(message.clone());
        self.window.push(Entry { message, media, expiry });
    }

    /// The next round's prompt, the window fitted to the context by the history, and whether
    /// that changed it. On an error the window is as it was.
    fn fit(&mut self) -> Result<(Vec<Input>, bool), Error> {
        let before = self.window.clone();
        let fitted = self.fitted(&before);
        if fitted.is_err() {
            self.window = before;
        }
        fitted
    }

    fn fitted(&mut self, before: &[Entry]) -> Result<(Vec<Input>, bool), Error> {
        let max = self.session.lm().max_positions();
        let answer = self.options.max_tokens;
        let rewindable = self.session.lm().rewindable();
        // Drop past turns' ephemeral passages whose supplying turn chose Expiry::NextTurn;
        // the prefix change reports Rebuild::Changed, not Trimmed. Past Expiry::WhenFull
        // passages stay until overflow.
        history::drop_next_turn_ephemeral(&mut self.window);
        let mut familys = self.format.history(self.settings.enable_thinking);
        let history = self.history.as_mut().unwrap_or(&mut familys);
        let (system, settings, format) = (&self.system, &self.settings, &mut self.format);
        let mut prompt = |window: &[Entry]| {
            let media: Vec<Media> = window.iter().flat_map(|e| &e.media).cloned().collect();
            format.prompt(&shown(system, settings, window), &media)
        };
        let mut changed = history.fit(
            &mut self.window,
            &mut Room {
                transcript: &self.transcript,
                positions: max,
                rewindable,
                needed: &mut |window| Ok(prompt(window)?.len() + answer),
            },
        )?;
        history::check(&self.window, before, &self.transcript)?;
        let mut inputs = prompt(&self.window)?;
        if inputs.len() + answer > max && history::drop_ephemeral(&mut self.window) {
            changed = true;
            history::check(&self.window, before, &self.transcript)?;
            inputs = prompt(&self.window)?;
        }
        let needed = inputs.len() + answer;
        match needed <= max {
            true => Ok((inputs, changed)),
            false => Err(Error::DoesNotFit { needed, max }),
        }
    }

    /// Common prefix length between the settled window with and without the turn in
    /// progress's `NextTurn` ephemeral passages (`None` when there are none). Vision
    /// embeddings are already cached inside `self.format` from `fit()`, so the extra render
    /// reuses them without re-encoding.
    fn pre_passage_prefix(&mut self, prompt: &[Input]) -> Result<Option<usize>, Error> {
        let Some(last) = self.window.last() else {
            return Ok(None);
        };
        if last.expiry != Expiry::NextTurn {
            return Ok(None);
        }
        let has_ephemeral = match &last.message.content {
            Content::Parts(parts) => parts.iter().any(|p| matches!(p, Part::Ephemeral(_))),
            Content::Text(_) | Content::None => false,
        };
        if !has_ephemeral {
            return Ok(None);
        }
        let mut without = self.window.clone();
        if let Some(entry) = without.last_mut()
            && let Content::Parts(parts) = &mut entry.message.content
        {
            parts.retain(|p| !matches!(p, Part::Ephemeral(_)));
        }
        let media: Vec<Media> = without.iter().flat_map(|e| &e.media).cloned().collect();
        let plain = self
            .format
            .prompt(&shown(&self.system, &self.settings, &without), &media)?;
        let k = plain.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        Ok((k > 0 && k < prompt.len()).then_some(k))
    }
}

/// The conversation of `window`'s messages after the system prompt.
fn shown(system: &Option<Message>, settings: &Conversation, window: &[Entry]) -> Conversation {
    Conversation {
        messages: system
            .iter()
            .chain(window.iter().map(|e| &e.message))
            .cloned()
            .collect(),
        ..settings.clone()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use barz_gen::causal_lm::Result as LmResult;

    /// A toy model that always answers with the same tokens, to check the agent's loop.
    #[derive(Debug)]
    struct Echo {
        cache: Vec<Input>,
        checkpoint: Option<Vec<Input>>,
        max: usize,
        script: Vec<TokenId>,
        logits: Vec<f32>,
        rewindable: bool,
        checkpoints: bool,
        checkpoint_calls: usize,
        decode_input_calls: usize,
    }

    impl Echo {
        fn new(max: usize, script: Vec<TokenId>) -> Self {
            Echo {
                cache: Vec::new(),
                checkpoint: None,
                max,
                script,
                logits: Vec::new(),
                rewindable: true,
                checkpoints: false,
                checkpoint_calls: 0,
                decode_input_calls: 0,
            }
        }
    }

    impl CausalLm for Echo {
        fn max_positions(&self) -> usize {
            self.max
        }
        fn vocab_size(&self) -> usize {
            16
        }
        fn position(&self) -> usize {
            self.cache.len()
        }
        fn rewindable(&self) -> bool {
            self.rewindable
        }
        fn can_checkpoint(&self) -> bool {
            self.checkpoints
        }
        fn checkpoint(&mut self) -> LmResult<bool> {
            self.checkpoint_calls += 1;
            if !self.checkpoints || self.cache.is_empty() {
                return Ok(false);
            }
            self.checkpoint = None;
            self.checkpoint = Some(self.cache.clone());
            Ok(true)
        }
        fn checkpoint_position(&self) -> Option<usize> {
            self.checkpoint.as_ref().map(Vec::len)
        }
        fn save(&mut self) -> LmResult<Option<causal_lm::Saved>> {
            Ok(self
                .checkpoints
                .then(|| causal_lm::Saved(Box::new((self.cache.clone(), self.checkpoint.clone())))))
        }
        fn restore(&mut self, saved: &causal_lm::Saved) -> LmResult<()> {
            let (cache, checkpoint) = saved
                .0
                .downcast_ref::<(Vec<Input>, Option<Vec<Input>>)>()
                .expect("Echo saved");
            self.cache = cache.clone();
            self.checkpoint = checkpoint.clone();
            Ok(())
        }
        fn truncate(&mut self, position: usize) -> LmResult<()> {
            if position == self.cache.len() {
                return Ok(());
            }
            if !self.rewindable {
                if position == 0 {
                    self.cache.clear();
                    self.checkpoint = None;
                    return Ok(());
                }
                if self.checkpoint.as_ref().is_some_and(|cp| cp.len() == position) {
                    self.cache = self.checkpoint.take().expect("checked");
                    return Ok(());
                }
                return Err(causal_lm::Error::Invalid("cache cannot be cut back".into()));
            }
            self.cache.truncate(position);
            Ok(())
        }
        fn prefill(&mut self, tokens: &[TokenId]) -> LmResult<()> {
            self.cache.extend(Input::tokens(tokens));
            Ok(())
        }
        fn prefill_inputs(&mut self, inputs: &[Input]) -> LmResult<()> {
            self.cache.extend_from_slice(inputs);
            Ok(())
        }
        fn decode(&mut self, token: TokenId) -> LmResult<&[f32]> {
            self.decode_input(&Input::Token(token))
        }
        fn decode_input(&mut self, input: &Input) -> LmResult<&[f32]> {
            self.decode_input_calls += 1;
            self.cache.push(input.clone());
            // The next scripted token: the count of tokens past the last 1 (a turn's start).
            let since = self.cache.iter().rev().take_while(|i| i.token() != Some(1)).count();
            let next = self.script.get(since).copied().unwrap_or(15);
            self.logits = (0..16).map(|t| if t == next { 1.0 } else { 0.0 }).collect();
            Ok(&self.logits)
        }
    }

    /// A toy format: each message is `1` then its text's bytes mod 7, plus 8 (ephemeral parts
    /// rendered last after a `7` separator); the model's turn opens with `1`; 15 stops.
    #[derive(Debug)]
    struct Bytes;

    impl Format for Bytes {
        fn prompt(&mut self, conversation: &Conversation, _: &[Media]) -> Result<Vec<Input>, Error> {
            let mut out = Vec::new();
            let push_bytes = |out: &mut Vec<Input>, text: &str| {
                out.extend(text.bytes().map(|b| Input::Token(8 + (b % 7) as u32)));
            };
            for m in &conversation.messages {
                out.push(Input::Token(1));
                match &m.content {
                    Content::Text(t) => push_bytes(&mut out, t),
                    Content::Parts(parts) => {
                        let start = out.len();
                        for p in parts {
                            if let Part::Text(t) = p {
                                push_bytes(&mut out, t);
                            }
                        }
                        for p in parts {
                            if let Part::Ephemeral(t) = p
                                && !t.is_empty()
                            {
                                if out.len() > start {
                                    out.push(Input::Token(7));
                                }
                                push_bytes(&mut out, t);
                            }
                        }
                    }
                    Content::None => {}
                }
            }
            out.push(Input::Token(1));
            Ok(out)
        }
        fn stop(&self) -> &[TokenId] {
            &[15]
        }
        fn grammar(&self, _: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
            Ok(None)
        }
        fn text(&self, tokens: &[TokenId]) -> String {
            tokens
                .iter()
                .filter(|&&t| t != 15)
                .map(|t| char::from(b'a' + *t as u8))
                .collect()
        }
        fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
            Ok(Response {
                content: self.text(tokens),
                ..Response::default()
            })
        }
    }

    #[test]
    fn streams_answers_and_trims_the_oldest_turns_to_fit() {
        let lm = Echo::new(40, vec![2, 3, 4]);
        let options = AgentOptions {
            max_tokens: 8,
            ..AgentOptions::default()
        };
        let mut agent = Agent::new(lm, Bytes, options).unwrap();
        agent.system("sys");
        let mut events = Vec::new();
        let reply = agent.send("hello", &[], |e| events.push(e.clone())).unwrap();
        assert_eq!(reply.text, "cde");
        let streamed: String = events
            .iter()
            .filter_map(|e| match e {
                Event::TextDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(streamed, "cde");
        assert!(matches!(events.last(), Some(Event::TurnEnd { .. })));

        // Turns until the context is full: then the oldest go, and the rebuild shows.
        let mut rebuilt = false;
        for _ in 0..6 {
            agent
                .send("a longer question", &[], |e| {
                    rebuilt |= matches!(
                        e,
                        Event::ContextRebuilt {
                            reason: Rebuild::Trimmed,
                            ..
                        }
                    )
                })
                .unwrap();
        }
        assert!(rebuilt, "the context never filled");
        assert_eq!(
            agent.conversation().messages[0].role,
            Role::System,
            "the system prompt stays"
        );
        assert_eq!(agent.transcript().len(), 14, "every message is kept");
        assert!(agent.conversation().messages.len() < 14);
    }

    fn toy(max: usize) -> Agent<Echo, Bytes> {
        let lm = Echo::new(max, vec![2, 3, 4]);
        let options = AgentOptions {
            max_tokens: 8,
            ..AgentOptions::default()
        };
        Agent::new(lm, Bytes, options).unwrap()
    }

    /// The toy format with Qwen4's history.
    #[derive(Debug)]
    struct AsQwen4;

    impl Format for AsQwen4 {
        fn prompt(&mut self, conversation: &Conversation, media: &[Media]) -> Result<Vec<Input>, Error> {
            Bytes.prompt(conversation, media)
        }
        fn stop(&self) -> &[TokenId] {
            &[15]
        }
        fn grammar(&self, _: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
            Ok(None)
        }
        fn text(&self, tokens: &[TokenId]) -> String {
            Bytes.text(tokens)
        }
        fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
            Bytes.read(tokens)
        }
        fn history(&self, thinking: bool) -> Box<dyn History> {
            qwen4::history(thinking)
        }
    }

    #[test]
    fn qwen4s_old_results_are_shortened_while_it_thinks_unless_the_application_says() {
        // Behind a pointer, as the assistant holds it.
        let format: Box<dyn Format> = Box::new(AsQwen4);
        let lm = Echo::new(600, vec![2, 3, 4]);
        let mut agent = Agent::new(
            lm,
            format,
            AgentOptions {
                max_tokens: 8,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        agent.push(Message::text(Role::User, "a report"), Vec::new());
        let call = ToolCall {
            id: Some("1".into()),
            name: "report".into(),
            arguments: Some(Map::new()),
        };
        let mut called = Message::text(Role::Assistant, "");
        called.tool_calls.push(call);
        agent.push(called, Vec::new());
        let mut result = Message::text(Role::Tool, "x".repeat(700));
        result.tool_call_id = Some("1".into());
        agent.push(result, Vec::new());
        agent.push(Message::text(Role::Assistant, "so"), Vec::new());
        agent.push(Message::text(Role::User, "and now?"), Vec::new());
        let full = agent.window.clone();
        let left = |agent: &mut Agent<_, _>| {
            agent.window = full.clone();
            assert!(agent.fit().unwrap().1, "it did not fit");
            agent
                .window
                .iter()
                .map(|e| e.message.content.clone())
                .collect::<Vec<_>>()
        };

        let dropped = vec![Content::Text("and now?".into())];
        assert_eq!(left(&mut agent), dropped);
        agent.thinking(true);
        let shortened = left(&mut agent);
        assert_eq!(shortened.len(), 5);
        assert_eq!(shortened[2], Content::Text(history::REMOVED.into()));
        agent.thinking(false);
        assert_eq!(left(&mut agent), dropped, "turned off, it is the other again");
        agent.thinking(true);
        agent.history(DropOldest::default());
        assert_eq!(left(&mut agent), dropped, "the application's own stays");
    }

    /// An application's history: the first turn is what matters, and stays.
    struct KeepFirst;

    impl History for KeepFirst {
        fn fit(&mut self, window: &mut Vec<Entry>, room: &mut Room<'_>) -> Result<bool, Error> {
            if room.needed(window)? <= room.positions() {
                return Ok(false);
            }
            window.drain(2..window.len() - 1);
            Ok(true)
        }
    }

    #[test]
    fn an_applications_history_says_what_the_model_is_shown() {
        let mut agent = toy(50);
        agent.history(KeepFirst);
        let mut rebuilt = 0;
        agent.send("my name is Ada", &[], |_| ()).unwrap();
        for _ in 0..6 {
            agent
                .send("a longer question", &[], |e| {
                    rebuilt += usize::from(matches!(e, Event::ContextRebuilt { .. }))
                })
                .unwrap();
        }
        assert!(rebuilt > 0, "the context never filled");
        assert_eq!(
            agent.conversation().messages[0].content,
            Content::Text("my name is Ada".into())
        );
        assert_eq!(agent.transcript().len(), 14);
    }

    /// A history that forgets the question asked.
    struct ForgetAll;

    impl History for ForgetAll {
        fn fit(&mut self, window: &mut Vec<Entry>, _: &mut Room<'_>) -> Result<bool, Error> {
            window.clear();
            Ok(true)
        }
    }

    #[test]
    fn a_window_refused_or_too_long_is_put_back_and_the_conversation_goes_on() {
        let mut agent = toy(40);
        agent.send("hello", &[], |_| ()).unwrap();
        agent.history(ForgetAll);
        assert!(matches!(agent.send("again", &[], |_| ()), Err(Error::History(_))));
        assert_eq!(agent.conversation().messages.len(), 3);
        agent.history(DropOldest::default());
        let long = "x".repeat(60);
        assert!(matches!(agent.send(&long, &[], |_| ()), Err(Error::DoesNotFit { .. })));
        assert_eq!(agent.conversation().messages.len(), 4);
        agent.send("hello", &[], |_| ()).unwrap();
        assert_eq!(agent.transcript().len(), 6);
    }

    /// A toy format that refuses video, as Gemma 4 does.
    #[derive(Debug)]
    struct NoVideo;

    impl Format for NoVideo {
        fn prompt(&mut self, conversation: &Conversation, media: &[Media]) -> Result<Vec<Input>, Error> {
            if media.iter().any(|m| matches!(m, Media::Video(_))) {
                return Err(Error::Format("this family takes no video".into()));
            }
            Bytes.prompt(conversation, media)
        }
        fn stop(&self) -> &[TokenId] {
            Bytes.stop()
        }
        fn grammar(&self, tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
            Bytes.grammar(tools)
        }
        fn text(&self, tokens: &[TokenId]) -> String {
            Bytes.text(tokens)
        }
        fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
            Bytes.read(tokens)
        }
    }

    #[test]
    fn a_format_refusal_does_not_keep_the_turn_and_the_conversation_goes_on() {
        let lm = Echo::new(60, vec![2, 3, 4]);
        let mut agent = Agent::new(
            lm,
            NoVideo,
            AgentOptions {
                max_tokens: 8,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        agent.send("hello", &[], |_| ()).unwrap();
        assert_eq!(agent.transcript().len(), 2);
        let frame = Image::from_rgb(&[0u8; 12], 2, 2).unwrap();
        let video = Media::Video(Video {
            frames: vec![frame],
            seconds: vec![0.0],
        });
        assert!(matches!(
            agent.send_with("watch", &[video], |_| ()),
            Err(Error::Format(_))
        ));
        assert_eq!(agent.transcript().len(), 2, "refused turn is not kept");
        assert_eq!(agent.conversation().messages.len(), 2);
        let reply = agent.send("still here", &[], |_| ()).unwrap();
        assert_eq!(reply.text, "cde");
        assert_eq!(agent.transcript().len(), 4);
    }

    #[test]
    fn last_image_ignores_videos_and_returns_the_newest_photo() {
        let mut agent = toy(60);
        let frame = Image::from_rgb(&[1u8; 12], 2, 2).unwrap();
        let photo = Image::from_rgb(&[2u8; 12], 2, 2).unwrap();
        let video = Media::Video(Video {
            frames: vec![frame],
            seconds: vec![0.0],
        });
        // Video only: no image.
        agent.push(Message::text(Role::User, "video"), vec![video.clone()]);
        let aside = Aside {
            session: &mut agent.session,
            format: &mut agent.format,
            window: &agent.window,
        };
        assert!(aside.last_image().is_none());
        // Photo followed by another video: last_image still sees the photo.
        agent.push(Message::text(Role::User, "photo"), vec![Media::Image(photo.clone())]);
        agent.push(Message::text(Role::User, "video 2"), vec![video]);
        let aside = Aside {
            session: &mut agent.session,
            format: &mut agent.format,
            window: &agent.window,
        };
        let found = aside.last_image().expect("the earlier photo");
        assert!(Arc::ptr_eq(&found.pixels, &photo.pixels));
    }

    struct FnRetriever<F>(F);
    fn retriever_fn<F: FnMut(&str, &[Message]) -> Result<Vec<String>, String>>(f: F) -> FnRetriever<F> {
        FnRetriever(f)
    }
    impl<F: FnMut(&str, &[Message]) -> Result<Vec<String>, String>> Retriever for FnRetriever<F> {
        fn retrieve(&mut self, query: &str, transcript: &[Message]) -> Result<Vec<String>, String> {
            (self.0)(query, transcript)
        }
    }

    struct NextTurnRetriever<F>(F);
    fn next_turn_retriever<F: FnMut(&str, &[Message]) -> Result<Vec<String>, String>>(f: F) -> NextTurnRetriever<F> {
        NextTurnRetriever(f)
    }
    impl<F: FnMut(&str, &[Message]) -> Result<Vec<String>, String>> Retriever for NextTurnRetriever<F> {
        fn retrieve(&mut self, query: &str, transcript: &[Message]) -> Result<Vec<String>, String> {
            (self.0)(query, transcript)
        }
        fn expiry(&self) -> Expiry {
            Expiry::NextTurn
        }
    }

    /// Toy format like `Bytes` that also puts past assistant messages back as the exact
    /// tokens `Echo` wrote (`Format::written`), as Qwen4 does on a non-rewindable cache.
    #[derive(Debug)]
    struct WrittenBytes;

    impl Format for WrittenBytes {
        fn prompt(&mut self, conversation: &Conversation, _: &[Media]) -> Result<Vec<Input>, Error> {
            let mut out = Vec::new();
            let push_bytes = |out: &mut Vec<Input>, text: &str| {
                out.extend(text.bytes().map(|b| Input::Token(8 + (b % 7) as u32)));
            };
            for m in &conversation.messages {
                out.push(Input::Token(1));
                if let Some(written) = &m.written {
                    out.extend(written.iter().copied().map(Input::Token));
                    continue;
                }
                match &m.content {
                    Content::Text(t) => push_bytes(&mut out, t),
                    Content::Parts(parts) => {
                        let start = out.len();
                        for p in parts {
                            if let Part::Text(t) = p {
                                push_bytes(&mut out, t);
                            }
                        }
                        for p in parts {
                            if let Part::Ephemeral(t) = p
                                && !t.is_empty()
                            {
                                if out.len() > start {
                                    out.push(Input::Token(7));
                                }
                                push_bytes(&mut out, t);
                            }
                        }
                    }
                    Content::None => {}
                }
            }
            out.push(Input::Token(1));
            Ok(out)
        }
        fn written(&self, tokens: &[TokenId]) -> Result<Option<Vec<TokenId>>, Error> {
            Ok(Some(tokens.to_vec()))
        }
        fn stop(&self) -> &[TokenId] {
            Bytes.stop()
        }
        fn grammar(&self, tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
            Bytes.grammar(tools)
        }
        fn text(&self, tokens: &[TokenId]) -> String {
            Bytes.text(tokens)
        }
        fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
            Bytes.read(tokens)
        }
    }

    #[test]
    fn rewindable_retrieval_rebuilds_only_the_tail_and_preserves_transcript() {
        let mut agent = Agent::new(
            Echo::new(200, vec![2, 3, 4]),
            WrittenBytes,
            AgentOptions {
                max_tokens: 8,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        agent.system("system prompt");
        let mut turn_idx = 0usize;
        agent.retriever(next_turn_retriever(move |_query, transcript| {
            turn_idx += 1;
            if turn_idx == 1 {
                assert!(transcript.is_empty());
                Ok(vec!["retrieved passage one".into(), String::new(), "passage two".into()])
            } else {
                // Transcript keeps past ephemeral parts verbatim.
                assert!(
                    matches!(&transcript[0].content, Content::Parts(parts) if parts.iter().any(|p| matches!(p, Part::Ephemeral(_)))),
                    "{:?}",
                    transcript[0]
                );
                Ok(Vec::new())
            }
        }));

        // Turn 1: retrieved passages emitted and present in prompt.
        let mut t1_events = Vec::new();
        agent
            .send("first question", &[], |e| t1_events.push(e.clone()))
            .unwrap();
        assert_eq!(
            t1_events[0],
            Event::Retrieved {
                passages: vec!["retrieved passage one".into(), "passage two".into()]
            }
        );
        // Compute exact expected common prefix before the ephemeral separator `7`:
        // system ("system prompt": 1 + 13 = 14) + user ("first question": 1 + 14 = 15) = 29 tokens.
        let expected_prefix = Bytes
            .prompt(
                &Conversation {
                    messages: vec![
                        Message::text(Role::System, "system prompt"),
                        Message::text(Role::User, "first question"),
                    ],
                    ..Conversation::default()
                },
                &[],
            )
            .unwrap();
        // Exclude the trailing model-opening `1`.
        let common_prefix_len = expected_prefix.len() - 1;

        // Turn 2: empty retrieval; turn 1's ephemeral passages are dropped from window,
        // kept in transcript, and cache rewinds only past the ephemeral tail.
        let mut t2_events = Vec::new();
        agent.send("second", &[], |e| t2_events.push(e.clone())).unwrap();
        assert_eq!(t2_events[0], Event::Retrieved { passages: Vec::new() });
        let rebuilt: Vec<_> = t2_events
            .iter()
            .filter_map(|e| match e {
                Event::ContextRebuilt {
                    reason,
                    kept,
                    prefilled,
                } => Some((*reason, *kept, *prefilled)),
                _ => None,
            })
            .collect();
        assert_eq!(rebuilt.len(), 1, "{rebuilt:?}");
        assert_eq!(rebuilt[0].0, Rebuild::Changed);
        assert_eq!(
            rebuilt[0].1, common_prefix_len,
            "cache must keep exact prefix through system + turn 1 user text"
        );
        assert!(rebuilt[0].2 < common_prefix_len, "only the tail is rebuilt");
        // Window no longer holds turn 1's ephemeral passages, while transcript does.
        assert!(
            matches!(&agent.conversation().messages[1].content, Content::Parts(parts) if !parts.iter().any(|p| matches!(p, Part::Ephemeral(_))))
        );
        assert!(
            matches!(&agent.transcript()[0].content, Content::Parts(parts) if parts.iter().any(|p| matches!(p, Part::Ephemeral(_))))
        );
        // Fresh-replay equivalence: cache equals a fresh prompt of the window (up to the
        // model opening `1` of turn 3, which fresh adds at the end).
        let fresh = WrittenBytes.prompt(&agent.conversation(), &[]).unwrap();
        let cache = &agent.session().lm().cache;
        assert_eq!(cache.as_slice(), &fresh[..fresh.len() - 1]);
    }

    struct WhenFullRetriever<F>(F);
    fn when_full_retriever<F: FnMut(&str, &[Message]) -> Result<Vec<String>, String>>(f: F) -> WhenFullRetriever<F> {
        WhenFullRetriever(f)
    }
    impl<F: FnMut(&str, &[Message]) -> Result<Vec<String>, String>> Retriever for WhenFullRetriever<F> {
        fn retrieve(&mut self, query: &str, transcript: &[Message]) -> Result<Vec<String>, String> {
            (self.0)(query, transcript)
        }
        fn expiry(&self) -> Expiry {
            Expiry::WhenFull
        }
    }

    #[test]
    fn default_retriever_keeps_passages_until_overflow_and_drops_them_first() {
        for rewindable in [true, false] {
            let mut lm = Echo::new(80, vec![2, 3, 4]);
            lm.rewindable = rewindable;
            let mut agent = Agent::new(
                lm,
                WrittenBytes,
                AgentOptions {
                    max_tokens: 8,
                    ..AgentOptions::default()
                },
            )
            .unwrap();
            let passage = "p".repeat(45);
            let mut turn = 0;
            // Uses plain Retriever::expiry() default (WhenFull).
            agent.retriever(retriever_fn(move |_, _| {
                turn += 1;
                Ok(if turn == 1 { vec![passage.clone()] } else { Vec::new() })
            }));

            agent.send("first", &[], |_| ()).unwrap();
            let mut t2_rebuilt = false;
            agent
                .send("second", &[], |e| {
                    t2_rebuilt |= matches!(e, Event::ContextRebuilt { .. });
                })
                .unwrap();
            assert!(
                !t2_rebuilt,
                "default retriever must not rebuild while fitting (rewindable={rewindable})"
            );
            assert!(
                matches!(
                    &agent.conversation().messages[0].content,
                    Content::Parts(parts) if parts.iter().any(|p| matches!(p, Part::Ephemeral(t) if t.len() == 45))
                ),
                "default retriever must keep turn 1's passage on turn 2 (rewindable={rewindable})"
            );

            // Turn 3 overflows 80 positions: dropping only the 45-byte passage brings the
            // prompt well under DropOldest's 65% target (52), so turn 1's user text stays.
            let mut t3_reason = None;
            agent
                .send("third turn", &[], |e| {
                    if let Event::ContextRebuilt { reason, .. } = e {
                        t3_reason = Some(*reason);
                    }
                })
                .unwrap();
            assert_eq!(t3_reason, Some(Rebuild::Trimmed));
            assert_eq!(
                agent.conversation().messages[0].content,
                Content::Parts(vec![Part::Text("first".into())]),
                "overflow must drop earlier passage first while keeping turn 1's user text (rewindable={rewindable})"
            );
        }
    }

    #[test]
    fn next_turn_expiry_drops_passages_on_non_rewindable_too() {
        let mut lm = Echo::new(140, vec![2, 3, 4]);
        lm.rewindable = false;
        let mut agent = Agent::new(
            lm,
            WrittenBytes,
            AgentOptions {
                max_tokens: 8,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        let mut turn = 0;
        agent.retriever(next_turn_retriever(move |_, _| {
            turn += 1;
            Ok(if turn == 1 {
                vec!["secret fact".into()]
            } else {
                Vec::new()
            })
        }));
        agent.send("first", &[], |_| ()).unwrap();
        let mut rebuilt = None;
        agent
            .send("second", &[], |e| {
                if let Event::ContextRebuilt { reason, kept, .. } = e {
                    rebuilt = Some((*reason, *kept));
                }
            })
            .unwrap();
        // Explicit Expiry::NextTurn drops turn 1's passage on a non-rewindable cache too,
        // triggering a full rebuild (kept = 0, Rebuild::Changed).
        assert_eq!(rebuilt, Some((Rebuild::Changed, 0)));
        assert!(
            matches!(&agent.conversation().messages[0].content, Content::Parts(parts) if !parts.iter().any(|p| matches!(p, Part::Ephemeral(_))))
        );
    }

    #[test]
    fn when_full_retrieval_keeps_passages_until_overflow_without_oscillating() {
        let mut lm = Echo::new(140, vec![2, 3, 4]);
        lm.rewindable = false;
        let mut agent = Agent::new(
            lm,
            WrittenBytes,
            AgentOptions {
                max_tokens: 8,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        agent.retriever(when_full_retriever(|q, _| Ok(vec![format!("ctx for {q}")])));

        // First 3 turns fit comfortably: zero rebuilds, past passages stay in window.
        let mut early_rebuilds = 0;
        for i in 0..3 {
            agent
                .send(&format!("q{i}"), &[], |e| {
                    if matches!(e, Event::ContextRebuilt { .. }) {
                        early_rebuilds += 1;
                    }
                })
                .unwrap();
        }
        assert_eq!(early_rebuilds, 0, "must not rebuild while conversation fits");
        assert!(
            matches!(&agent.conversation().messages[0].content, Content::Parts(parts) if parts.iter().any(|p| matches!(p, Part::Ephemeral(_)))),
            "past passages stay in window under Expiry::WhenFull while fitting"
        );

        // Ten consecutive retrieval turns across the context limit: DropOldest drops past
        // passages first against its 65% target, avoiding every-turn rebuild oscillation.
        let mut trimmed_rebuilds = 0;
        let mut other_rebuilds = 0;
        for i in 3..13 {
            agent
                .send(&format!("question {i:02}"), &[], |e| match e {
                    Event::ContextRebuilt {
                        reason: Rebuild::Trimmed,
                        ..
                    } => trimmed_rebuilds += 1,
                    Event::ContextRebuilt { .. } => other_rebuilds += 1,
                    _ => {}
                })
                .unwrap();
        }
        assert_eq!(other_rebuilds, 0, "size-forced drops report Trimmed");
        assert!(
            (1..=4).contains(&trimmed_rebuilds),
            "expected bounded hysteresis rebuilds over 10 turns, got {trimmed_rebuilds}"
        );
    }

    #[test]
    fn when_full_custom_history_fallback_and_check_before_prompt() {
        // Custom history that does nothing: fitted's fallback drops past ephemeral passages
        // on overflow under Expiry::WhenFull and reports Trimmed.
        struct NoOpHistory;
        impl History for NoOpHistory {
            fn fit(&mut self, _: &mut Vec<Entry>, _: &mut Room<'_>) -> Result<bool, Error> {
                Ok(false)
            }
        }
        let mut lm = Echo::new(55, vec![2, 3, 4]);
        lm.rewindable = false;
        let mut agent = Agent::new(
            lm,
            WrittenBytes,
            AgentOptions {
                max_tokens: 8,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        agent.history(NoOpHistory);
        let mut n = 0;
        agent.retriever(when_full_retriever(move |_, _| {
            n += 1;
            Ok(if n == 1 { vec!["x".repeat(35)] } else { Vec::new() })
        }));
        agent.send("turn1", &[], |_| ()).unwrap();
        let mut trimmed = false;
        agent
            .send("turn2", &[], |e| {
                trimmed |= matches!(
                    e,
                    Event::ContextRebuilt {
                        reason: Rebuild::Trimmed,
                        ..
                    }
                )
            })
            .unwrap();
        assert!(trimmed, "fallback drop must report Trimmed");
        assert!(
            matches!(&agent.conversation().messages[0].content, Content::Parts(parts) if !parts.iter().any(|p| matches!(p, Part::Ephemeral(_))))
        );

        // Malformed custom history output must be rejected by history::check BEFORE prompt()
        // is invoked on the broken window.
        #[derive(Debug)]
        struct PanicOnEmptyWindow;
        impl Format for PanicOnEmptyWindow {
            fn prompt(&mut self, c: &Conversation, m: &[Media]) -> Result<Vec<Input>, Error> {
                assert!(!c.messages.is_empty(), "prompt called before history::check");
                Bytes.prompt(c, m)
            }
            fn stop(&self) -> &[TokenId] {
                Bytes.stop()
            }
            fn grammar(&self, tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
                Bytes.grammar(tools)
            }
            fn text(&self, tokens: &[TokenId]) -> String {
                Bytes.text(tokens)
            }
            fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
                Bytes.read(tokens)
            }
        }
        let mut agent = Agent::new(
            Echo::new(60, vec![2, 3, 4]),
            PanicOnEmptyWindow,
            AgentOptions {
                max_tokens: 8,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        agent.history(ForgetAll);
        assert!(matches!(agent.send("hello", &[], |_| ()), Err(Error::History(_))));
    }

    #[test]
    fn retrieval_errors_control_token_refusal_and_oversized_passages_recover_cleanly() {
        // 1. Retriever error leaves transcript and window untouched.
        let mut agent = toy(60);
        agent.retriever(retriever_fn(|_, _| Err("index offline".into())));
        assert!(matches!(agent.send("hello", &[], |_| ()), Err(Error::Retrieval(_))));
        assert!(agent.transcript().is_empty());
        assert!(agent.conversation().messages.is_empty());

        // 2. Passage with a reserved control/media token emits `Retrieved` first, then fails
        // before push with an error naming the passage position and piece, leaving history clean.
        #[derive(Debug)]
        struct RefuseControl;
        impl Format for RefuseControl {
            fn prompt(&mut self, c: &Conversation, m: &[Media]) -> Result<Vec<Input>, Error> {
                Bytes.prompt(c, m)
            }
            fn stop(&self) -> &[TokenId] {
                Bytes.stop()
            }
            fn grammar(&self, tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
                Bytes.grammar(tools)
            }
            fn text(&self, tokens: &[TokenId]) -> String {
                Bytes.text(tokens)
            }
            fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
                Bytes.read(tokens)
            }
            fn forbidden_in_passage(&self, passage: &str) -> Option<String> {
                ["<|im_end|>", "<|image|>"]
                    .into_iter()
                    .find(|m| passage.contains(m))
                    .map(str::to_owned)
            }
        }
        let mut agent = Agent::new(
            Echo::new(80, vec![2, 3, 4]),
            RefuseControl,
            AgentOptions {
                max_tokens: 8,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        let mut step = 0;
        agent.retriever(retriever_fn(move |_, _| {
            step += 1;
            Ok(if step == 1 {
                vec!["clean passage".into(), "doc quoting <|im_end|>".into()]
            } else {
                Vec::new()
            })
        }));
        let mut seen = Vec::new();
        let err = agent.send("first", &[], |e| seen.push(e.clone())).unwrap_err();
        assert_eq!(
            seen,
            vec![Event::Retrieved {
                passages: vec!["clean passage".into(), "doc quoting <|im_end|>".into()]
            }],
            "retrieved event must be emitted even on a refused turn"
        );
        let msg = err.to_string();
        assert!(
            matches!(err, Error::Retrieval(_)) && msg.contains("passage 2") && msg.contains("<|im_end|>"),
            "{msg}"
        );
        assert!(agent.transcript().is_empty());
        assert!(agent.conversation().messages.is_empty());
        assert!(agent.send("second", &[], |_| ()).is_ok());

        // 3. Oversized passages fail with DoesNotFit and the next ordinary turn succeeds
        // under both NextTurn and WhenFull (and on both rewindable and non-rewindable caches).
        for (rewindable, when_full) in [(true, false), (false, false), (false, true)] {
            let mut lm = Echo::new(40, vec![2, 3, 4]);
            lm.rewindable = rewindable;
            let mut agent = Agent::new(
                lm,
                Bytes,
                AgentOptions {
                    max_tokens: 8,
                    ..AgentOptions::default()
                },
            )
            .unwrap();
            let mut call = 0;
            if when_full {
                agent.retriever(when_full_retriever(move |_, _| {
                    call += 1;
                    Ok(if call == 1 { vec!["z".repeat(60)] } else { Vec::new() })
                }));
            } else {
                agent.retriever(next_turn_retriever(move |_, _| {
                    call += 1;
                    Ok(if call == 1 { vec!["z".repeat(60)] } else { Vec::new() })
                }));
            }
            assert!(
                matches!(agent.send("big", &[], |_| ()), Err(Error::DoesNotFit { .. })),
                "rewindable={rewindable} when_full={when_full}"
            );
            let reply = agent.send("ok", &[], |_| ()).unwrap();
            assert_eq!(reply.text, "cde", "rewindable={rewindable} when_full={when_full}");
            let messages = &agent.conversation().messages;
            assert!(
                !messages.iter().any(|m| matches!(&m.content, Content::Parts(parts) if parts.iter().any(|p| matches!(p, Part::Ephemeral(_))))),
                "rewindable={rewindable} when_full={when_full}: {messages:?}"
            );
            assert_eq!(
                messages[0].content,
                Content::Parts(vec![Part::Text("big".into())]),
                "prior user text stays without its oversized passage: {messages:?}"
            );
            assert_eq!(messages[1].content, Content::Text("ok".into()));
            assert_eq!(messages[2].content, Content::Text("cde".into()));
        }
    }

    #[test]
    fn expiry_is_bound_to_the_supplying_turn_across_retriever_switches_and_stateful_changes() {
        // 1. Turn 1 supplied with NextTurn; replacing the retriever with WhenFull (returning
        // nothing) on turn 2 must still drop turn 1's passage (room to spare, no echo).
        let mut lm = Echo::new(200, vec![2, 3, 4]);
        lm.rewindable = false;
        let mut agent = Agent::new(
            lm,
            WrittenBytes,
            AgentOptions {
                max_tokens: 8,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        agent.retriever(next_turn_retriever(|_, _| Ok(vec!["turn1 ephemeral".into()])));
        agent.send("first", &[], |_| ()).unwrap();
        // Switch to WhenFull returning nothing.
        agent.retriever(when_full_retriever(|_, _| Ok(Vec::new())));
        agent.send("second", &[], |_| ()).unwrap();
        assert_eq!(
            agent.conversation().messages[0].content,
            Content::Parts(vec![Part::Text("first".into())]),
            "turn 1's NextTurn passage must expire even after switching to WhenFull"
        );

        // 2. Turn 3 supplied with WhenFull; switching back to NextTurn on turn 4 must NOT
        // drop turn 3's passage while room remains.
        agent.retriever(when_full_retriever(|_, _| Ok(vec!["turn3 retained".into()])));
        agent.send("third", &[], |_| ()).unwrap();
        agent.retriever(next_turn_retriever(|_, _| Ok(Vec::new())));
        agent.send("fourth", &[], |_| ()).unwrap();
        assert!(
            matches!(
                &agent.conversation().messages[4].content,
                Content::Parts(parts) if parts.iter().any(|p| matches!(p, Part::Ephemeral(t) if t == "turn3 retained"))
            ),
            "turn 3's WhenFull passage must stay even after switching back to NextTurn: {:?}",
            agent.conversation().messages
        );

        // 3. Stateful retriever whose expiry() changes from NextTurn on turn 1 to WhenFull on
        // turn 2: turn 1's passage must still expire on turn 2.
        struct StatefulRetriever(usize);
        impl Retriever for StatefulRetriever {
            fn retrieve(&mut self, _: &str, _: &[Message]) -> Result<Vec<String>, String> {
                self.0 += 1;
                Ok(if self.0 == 1 {
                    vec!["stateful secret".into()]
                } else {
                    Vec::new()
                })
            }
            fn expiry(&self) -> Expiry {
                if self.0 <= 1 {
                    Expiry::NextTurn
                } else {
                    Expiry::WhenFull
                }
            }
        }
        let mut agent = toy(200);
        agent.retriever(StatefulRetriever(0));
        agent.send("one", &[], |_| ()).unwrap();
        agent.send("two", &[], |_| ()).unwrap();
        assert_eq!(
            agent.conversation().messages[0].content,
            Content::Parts(vec![Part::Text("one".into())]),
            "stateful switch to WhenFull on turn 2 must not preserve turn 1's NextTurn passage"
        );
    }

    #[test]
    fn agent_checkpoints_pre_passage_prefix_reuses_media_and_survives_tool_aside() {
        use std::cell::Cell;
        use std::collections::HashMap;
        use std::rc::Rc;
        use std::sync::Arc;

        // Format placing cached image embeddings before text and ephemeral parts, counting
        // both prompt renders and vision encoder invocations.
        #[derive(Debug)]
        struct MediaFormat {
            prompt_calls: Rc<Cell<usize>>,
            encoder_calls: Rc<Cell<usize>>,
            cache: HashMap<usize, Arc<[f32]>>,
            call_once: Cell<bool>,
        }
        impl Format for MediaFormat {
            fn prompt(&mut self, conversation: &Conversation, media: &[Media]) -> Result<Vec<Input>, Error> {
                self.prompt_calls.set(self.prompt_calls.get() + 1);
                let mut out = Vec::new();
                let mut m_idx = 0;
                for m in &conversation.messages {
                    out.push(Input::Token(1));
                    if let Some(written) = &m.written {
                        out.extend(Input::tokens(written));
                        continue;
                    }
                    match &m.content {
                        Content::None => {}
                        Content::Text(t) => out.extend(t.bytes().map(|b| Input::Token(8 + u32::from(b % 7)))),
                        Content::Parts(parts) => {
                            let mut first_eph = true;
                            for p in parts {
                                match p {
                                    Part::Image => {
                                        let Media::Image(img) = &media[m_idx] else {
                                            panic!("expected image");
                                        };
                                        m_idx += 1;
                                        let key = img.pixels.as_ptr() as usize;
                                        let emb = self.cache.entry(key).or_insert_with(|| {
                                            self.encoder_calls.set(self.encoder_calls.get() + 1);
                                            Arc::from([img.width as f32, img.height as f32])
                                        });
                                        out.push(Input::Embedding(emb.clone(), None));
                                    }
                                    Part::Video | Part::Audio => unreachable!(),
                                    Part::Text(t) => {
                                        out.extend(t.bytes().map(|b| Input::Token(8 + u32::from(b % 7))));
                                    }
                                    Part::Ephemeral(t) => {
                                        if first_eph {
                                            out.push(Input::Token(7));
                                            first_eph = false;
                                        }
                                        out.extend(t.bytes().map(|b| Input::Token(8 + u32::from(b % 7))));
                                    }
                                }
                            }
                        }
                    }
                }
                out.push(Input::Token(1));
                Ok(out)
            }
            fn stop(&self) -> &[TokenId] {
                Bytes.stop()
            }
            fn grammar(&self, tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
                Bytes.grammar(tools)
            }
            fn text(&self, tokens: &[TokenId]) -> String {
                Bytes.text(tokens)
            }
            fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
                if self.call_once.replace(false) {
                    return Ok(Response {
                        content: String::new(),
                        reasoning: None,
                        tool_calls: vec![barz_gen::chat::ToolCall {
                            id: None,
                            name: "ping".into(),
                            arguments: Some(serde_json::Map::new()),
                        }],
                    });
                }
                Bytes.read(tokens)
            }
            fn written(&self, tokens: &[TokenId]) -> Result<Option<Vec<TokenId>>, Error> {
                Ok(Some(tokens.to_vec()))
            }
        }

        let prompt_calls = Rc::new(Cell::new(0));
        let encoder_calls = Rc::new(Cell::new(0));
        let mut lm = Echo::new(200, vec![2, 3, 4]);
        lm.rewindable = false;
        lm.checkpoints = true;
        let mut agent = Agent::new(
            lm,
            MediaFormat {
                prompt_calls: prompt_calls.clone(),
                encoder_calls: encoder_calls.clone(),
                cache: HashMap::new(),
                call_once: Cell::new(true),
            },
            AgentOptions {
                max_tokens: 8,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        agent.tool_asking(
            serde_json::json!({"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}),
            |_, ask| {
                // Run a side question through Session::aside; outer checkpoint must survive.
                let _ = ask.ask("side", &[], 2).unwrap();
                serde_json::json!({"ok": true})
            },
        );
        let mut turn_num = 0usize;
        agent.retriever(next_turn_retriever(move |_, _| {
            turn_num += 1;
            Ok(if turn_num == 1 {
                vec!["ephemeral passage one".into()]
            } else {
                Vec::new()
            })
        }));

        let photo = Media::Image(Image {
            width: 2,
            height: 2,
            pixels: Arc::from(vec![0u8; 12]),
        });
        let decodes_before = agent.session().lm().decode_input_calls;
        let reply1 = agent.send_with("look", &[photo], |_| ()).unwrap();
        assert_eq!(reply1.tool_calls, 1);
        // Vision encoder ran once across fit + pre_passage_prefix + tool round.
        assert_eq!(encoder_calls.get(), 1, "extra render must reuse cached image rows");
        // Round 0 prompt was decoded once (1 for round-0 prompt + 4 generated tokens,
        // + 3 for ask.ask("side", 2), + 1 for round-1 prompt + 4 generated tokens = 13 total;
        // a double feed on round 0 would add an extra decode_input).
        assert_eq!(agent.session().lm().decode_input_calls - decodes_before, 13);
        assert_eq!(agent.session().lm().checkpoint_calls, 1);
        let k1 = agent
            .session()
            .lm()
            .checkpoint_position()
            .expect("checkpoint survived tool round and aside");
        // Media sits strictly before K: [Token(1), Embedding, 'l', 'o', 'o', 'k'] => len 6.
        assert!(
            matches!(agent.session().inputs()[1], Input::Embedding(..)) && k1 >= 6,
            "media must precede K={k1}"
        );

        // Turn 2 (no passages): restores K1 instead of rebuilding from 0.
        let mut rebuilt = None;
        agent
            .send("follow up", &[], |ev| {
                if let Event::ContextRebuilt {
                    reason,
                    kept,
                    prefilled,
                } = ev
                {
                    rebuilt = Some((*reason, *kept, *prefilled));
                }
            })
            .unwrap();
        assert_eq!(rebuilt.map(|(r, k, _)| (r, k)), Some((Rebuild::Changed, k1)));
        assert_eq!(agent.session().lm().checkpoint_position(), None, "consumed on turn 2");

        // Turn 3 with Expiry::WhenFull: must NOT checkpoint or do an extra render.
        let cp_before = agent.session().lm().checkpoint_calls;
        agent.retriever(when_full_retriever(|_, _| Ok(vec!["retained note".into()])));
        agent.send("when full", &[], |_| ()).unwrap();
        assert_eq!(agent.session().lm().checkpoint_calls, cp_before);

        // Turn 4 after system change: falls back cleanly to kept == 0 full rebuild.
        agent.retriever(next_turn_retriever(|_, _| Ok(vec!["short note".into()])));
        agent.send("save again", &[], |_| ()).unwrap();
        assert!(agent.session().lm().checkpoint_position().is_some());
        agent.retriever(next_turn_retriever(|_, _| Ok(Vec::new())));
        agent.system("new system prompt");
        let mut rebuilt4 = None;
        agent
            .send("after system change", &[], |ev| {
                if let Event::ContextRebuilt { kept, .. } = ev {
                    rebuilt4 = Some(*kept);
                }
            })
            .unwrap();
        assert_eq!(rebuilt4, Some(0));
        assert_eq!(agent.session().lm().checkpoint_position(), None);
    }

    #[test]
    fn agent_skips_checkpoint_and_extra_render_on_rewindable_and_non_checkpointing_models() {
        use std::cell::Cell;
        use std::rc::Rc;

        #[derive(Debug)]
        struct CountingBytes(Rc<Cell<usize>>);
        impl Format for CountingBytes {
            fn prompt(&mut self, conversation: &Conversation, media: &[Media]) -> Result<Vec<Input>, Error> {
                self.0.set(self.0.get() + 1);
                Bytes.prompt(conversation, media)
            }
            fn stop(&self) -> &[TokenId] {
                Bytes.stop()
            }
            fn grammar(&self, tools: &[Tool]) -> Result<Option<Box<dyn Constraint>>, Error> {
                Bytes.grammar(tools)
            }
            fn text(&self, tokens: &[TokenId]) -> String {
                Bytes.text(tokens)
            }
            fn read(&self, tokens: &[TokenId]) -> Result<Response, Error> {
                Bytes.read(tokens)
            }
        }

        // Compare prompt call counts against a plain non-retrieval turn on rewindable (Gemma 4)
        // and non-rewindable without can_checkpoint (LiteRT BundleLm).
        for (rewindable, checkpoints) in [(true, false), (false, false)] {
            let count_plain = Rc::new(Cell::new(0));
            let mut lm1 = Echo::new(200, vec![2, 3, 4]);
            lm1.rewindable = rewindable;
            lm1.checkpoints = checkpoints;
            let mut a1 = Agent::new(
                lm1,
                CountingBytes(count_plain.clone()),
                AgentOptions {
                    max_tokens: 8,
                    ..AgentOptions::default()
                },
            )
            .unwrap();
            a1.send("hello", &[], |_| ()).unwrap();

            let count_ret = Rc::new(Cell::new(0));
            let mut lm2 = Echo::new(200, vec![2, 3, 4]);
            lm2.rewindable = rewindable;
            lm2.checkpoints = checkpoints;
            let mut a2 = Agent::new(
                lm2,
                CountingBytes(count_ret.clone()),
                AgentOptions {
                    max_tokens: 8,
                    ..AgentOptions::default()
                },
            )
            .unwrap();
            a2.retriever(next_turn_retriever(|_, _| Ok(vec!["passage".into()])));
            a2.send("hello", &[], |_| ()).unwrap();

            assert_eq!(a2.session().lm().checkpoint_calls, 0);
            assert_eq!(
                count_ret.get(),
                count_plain.get(),
                "no extra render when can_checkpoint is false (rewindable={rewindable})"
            );
        }
    }

    #[test]
    fn agent_withdrawn_passage_ab_restores_identical_cache_state() {
        let run = |passage: &'static str| -> (usize, Vec<Input>) {
            let mut lm = Echo::new(200, vec![2, 3, 4]);
            lm.rewindable = false;
            lm.checkpoints = true;
            let mut agent = Agent::new(
                lm,
                WrittenBytes,
                AgentOptions {
                    max_tokens: 8,
                    ..AgentOptions::default()
                },
            )
            .unwrap();
            let mut step = 0;
            agent.retriever(next_turn_retriever(move |_, _| {
                step += 1;
                Ok(if step == 1 { vec![passage.into()] } else { Vec::new() })
            }));
            agent.send("first question", &[], |_| ()).unwrap();
            let mut kept = 0;
            agent
                .send("second question", &[], |ev| {
                    if let Event::ContextRebuilt { kept: k, .. } = ev {
                        kept = *k;
                    }
                })
                .unwrap();
            (kept, agent.session().lm().cache.clone())
        };
        let (ka, cache_a) = run("secret alpha 1111");
        let (kb, cache_b) = run("completely different secret beta 9999999");
        assert!(
            ka > 0 && ka == kb,
            "both must restore the same pre-passage K ({ka} vs {kb})"
        );
        assert_eq!(cache_a, cache_b, "restored cache holds no trace of withdrawn passage");
    }
}
