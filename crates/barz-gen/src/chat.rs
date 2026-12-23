//! A conversation as chat templates see it, the same for every model family: messages with
//! roles, content (text and media parts), reasoning, tool calls and tool results, and the
//! tools on offer. Each family renders it in its own format (`crate::models`).
//!
//! Tool schemas and tool-call arguments stay JSON values: their shape is the caller's, and
//! a renderer formats whatever they hold.

use serde_json::{Map, Value};

/// Who a message is from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    /// A tool's result, answering a call in the assistant message before it.
    Tool,
}

impl Role {
    /// The name chat templates compare against.
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::System => "system",
            Role::Developer => "developer",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// A message's content.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Content {
    #[default]
    None,
    Text(String),
    Parts(Vec<Part>),
}

/// One part of multi-part content.
#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    Text(String),
    /// Context attached to a message for its turn (such as retrieved passages), rendered
    /// last in the message after its other parts and dropped from the window once no longer
    /// needed (while kept verbatim in the transcript).
    Ephemeral(String),
    Image,
    Audio,
    Video,
}

/// A call the assistant made.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    /// The arguments, by name; `None` for a call written with none.
    pub arguments: Option<Map<String, Value>>,
}

/// A tool result carried on the assistant message itself (Gemma's native form), rather than
/// in a following `Tool` message.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolResponse {
    pub name: Option<String>,
    pub response: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: Content,
    /// The model's thinking for this message, when it is an assistant's.
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_responses: Vec<ToolResponse>,
    /// For a `Tool` message: the call it answers, and the tool's name.
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
    /// For an assistant's message the model wrote: the tokens it wrote it as, from where its
    /// turn opened through where it ended, if whoever kept the message kept them. A family
    /// whose renderer puts them back as they are shows the model its own turn exactly, and
    /// a cache that holds that turn is never asked for another rendering of it.
    pub written: Option<Vec<crate::tokenizer::TokenId>>,
}

impl Message {
    /// A message with text content and nothing else.
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Message {
            role,
            content: Content::Text(text.into()),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_responses: Vec::new(),
            tool_call_id: None,
            name: None,
            written: None,
        }
    }
}

/// A tool on offer: an OpenAI-style declaration, `{"type": "function", "function": {name,
/// description, parameters (a JSON schema), response?}}`.
pub type Tool = Value;

/// How hard a model that has degrees of thinking is asked to think, when it thinks at all
/// ([`Conversation::enable_thinking`]). Qwen4 has these three; a family with thinking only
/// on or off (Gemma 4) takes no notice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    Low,
    #[default]
    High,
    XHigh,
}

impl Effort {
    /// The effort a setting names: `low`, `high` or `xhigh`.
    pub fn named(name: &str) -> Option<Effort> {
        match name {
            "low" => Some(Effort::Low),
            "high" => Some(Effort::High),
            "xhigh" => Some(Effort::XHigh),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Effort::Low => "low",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
        }
    }
}

/// What to render.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Conversation {
    pub messages: Vec<Message>,
    pub tools: Vec<Tool>,
    /// End with the start of the model's turn, for it to continue.
    pub add_generation_prompt: bool,
    /// Ask the model to think before answering.
    pub enable_thinking: bool,
    /// How hard, for a family that has degrees of it.
    pub effort: Effort,
    /// Keep the thinking of earlier assistant messages that made tool calls.
    pub preserve_thinking: bool,
}
