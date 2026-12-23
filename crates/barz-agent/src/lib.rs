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

use barz_gen::causal_lm::{self, CausalLm, Input};
use barz_gen::chat::{Content, Conversation, Effort, Message, Part, Role, Tool, ToolCall};
use barz_gen::constraint::Constraint;
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::{Session, Stop};
use barz_gen::tokenizer::TokenId;
use history::{DropOldest, Entry, History, Room};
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
}

/// What happens in a turn, as it happens.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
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

    /// Runs the user's turn: `text` and `images` (placed before the text), to the model's
    /// answer, calling tools on the way. `on_event` sees each [`Event`] as it happens.
    pub fn send(&mut self, text: &str, images: &[Image], on_event: impl FnMut(&Event)) -> Result<Reply, Error> {
        let media: Vec<Media> = images.iter().cloned().map(Media::Image).collect();
        self.send_with(text, &media, on_event)
    }

    /// [`send`](Self::send), the turn showing `media`: images and videos, in that order
    /// before the text. A model family that takes no video refuses one.
    pub fn send_with(&mut self, text: &str, media: &[Media], mut on_event: impl FnMut(&Event)) -> Result<Reply, Error> {
        let mut message = Message::text(Role::User, text);
        if !media.is_empty() {
            let mut parts: Vec<Part> = media.iter().map(Media::part).collect();
            parts.push(Part::Text(text.into()));
            message.content = Content::Parts(parts);
        }
        self.push(message, media.to_vec());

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
            let (out, stop) = self.session.generate_with(
                &prompt,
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
        self.transcript.push(message.clone());
        self.window.push(Entry { message, media });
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
        let mut familys = self.format.history(self.settings.enable_thinking);
        let history = self.history.as_mut().unwrap_or(&mut familys);
        let (system, settings, format) = (&self.system, &self.settings, &mut self.format);
        let mut prompt = |window: &[Entry]| {
            let media: Vec<Media> = window.iter().flat_map(|e| &e.media).cloned().collect();
            format.prompt(&shown(system, settings, window), &media)
        };
        let changed = history.fit(
            &mut self.window,
            &mut Room {
                transcript: &self.transcript,
                positions: max,
                rewindable: self.session.lm().rewindable(),
                needed: &mut |window| Ok(prompt(window)?.len() + answer),
            },
        )?;
        history::check(&self.window, before, &self.transcript)?;
        let prompt = prompt(&self.window)?;
        let needed = prompt.len() + answer;
        match needed <= max {
            true => Ok((prompt, changed)),
            false => Err(Error::DoesNotFit { needed, max }),
        }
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
        max: usize,
        script: Vec<TokenId>,
        logits: Vec<f32>,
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
        fn truncate(&mut self, position: usize) -> LmResult<()> {
            self.cache.truncate(position);
            Ok(())
        }
        fn prefill(&mut self, tokens: &[TokenId]) -> LmResult<()> {
            self.cache.extend(Input::tokens(tokens));
            Ok(())
        }
        fn decode(&mut self, token: TokenId) -> LmResult<&[f32]> {
            self.cache.push(Input::Token(token));
            // The next scripted token: the count of tokens past the last 1 (a turn's start).
            let since = self.cache.iter().rev().take_while(|i| i.token() != Some(1)).count();
            let next = self.script.get(since).copied().unwrap_or(15);
            self.logits = (0..16).map(|t| if t == next { 1.0 } else { 0.0 }).collect();
            Ok(&self.logits)
        }
    }

    /// A toy format: each message is `1` then its text's bytes mod 8, plus 8; the model's
    /// turn opens with `1`; 15 stops.
    #[derive(Debug)]
    struct Bytes;

    impl Format for Bytes {
        fn prompt(&mut self, conversation: &Conversation, _: &[Media]) -> Result<Vec<Input>, Error> {
            let mut out = Vec::new();
            for m in &conversation.messages {
                out.push(Input::Token(1));
                if let Content::Text(t) = &m.content {
                    out.extend(t.bytes().map(|b| Input::Token(8 + (b % 7) as u32)));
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
        let lm = Echo {
            cache: Vec::new(),
            max: 40,
            script: vec![2, 3, 4],
            logits: Vec::new(),
        };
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
        let lm = Echo {
            cache: Vec::new(),
            max,
            script: vec![2, 3, 4],
            logits: Vec::new(),
        };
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
        let lm = Echo {
            cache: Vec::new(),
            max: 600,
            script: vec![2, 3, 4],
            logits: Vec::new(),
        };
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
        let lm = Echo {
            cache: Vec::new(),
            max: 60,
            script: vec![2, 3, 4],
            logits: Vec::new(),
        };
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
}
