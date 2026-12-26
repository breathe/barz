//! Image-free Gemma 4 E2B chat controller for Barz Mirror (`apps/mirror/core/src/chat.rs`).
//!
//! Pure-Rust tool schema, prompt formatting, argument validation, staged-action turns, and
//! transactional history rollback compile and test on every platform (macOS, Linux, iOS,
//! Android). The macOS-only [`MirrorChat`] struct wraps `Gemma4Mlx` directly (no general
//! backend trait) on a dedicated OS thread separate from DINOv3's `inferenceWorker`.
//!
//! Safety invariants:
//! - E2B never sees a camera picture in this conversation: every turn carries text plus a
//!   compact snapshot of the applied `VisualProgram` and click state.
//! - Tool calls are validated and staged against a clone of the submit-time program; nothing
//!   mutates `MirrorEngine` until the engine worker validates BOTH `active_chat_request_id`
//!   and `submit_control_revision`.
//! - Cancellation uses a monotonic `cancelled_up_to: AtomicU64` threshold (`>= request_id`),
//!   eliminating races between overlapping Send/Cancel events. During decoding, generation
//!   stops at the next token; during load or prefill, the work finishes and is discarded.
//! - Cancelled, superseded, or stale-revision turns are never appended to retained chat
//!   history: callers invoke `accept_pending_turn` only after the engine commit succeeds, or
//!   `discard_pending_turn` otherwise.

use crate::program::{ChatAction, TargetKind, TintKind, ViewMode, VisualProgram, VisualProgramPatch};
use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::chat::{Conversation, Message, Role, Tool};
use barz_gen::constraint::{Constraint, Unconstrained};
use barz_gen::grammar::TokenTexts;
use barz_gen::models::gemma4::{self, ToolGrammar};
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::{Session, Stop};
use barz_gen::tokenizer::{TokenId, Tokenizer};
use serde_json::{Map, Value, json};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Maximum tokens generated per round of a mirror chat turn.
pub const MAX_TURN_TOKENS: usize = 192;
/// Maximum tool-call rounds per user turn (tool call + short confirmation).
pub const MAX_TURN_ROUNDS: usize = 3;
/// Maximum completed user turns retained in E2B's working conversation window.
pub const MAX_RETAINED_TURNS: usize = 6;
/// Context window allocated for E2B MLX 4-bit chat (text-only turns are ~250–600 tokens).
pub const CHAT_MAX_POSITIONS: usize = 4096;

/// System prompt for image-free E2B visualization control and click-description routing.
pub const MIRROR_CHAT_SYSTEM_PROMPT: &str = "\
You control Barz Mirror's live visual settings using the provided tools (`set_program`, `undo`, `reset`, `describe_click`).\n\
Rules:\n\
- You do NOT see the camera image. Never guess what object is in view or what the user clicked.\n\
- NEVER claim you changed, undid, or reset a setting unless you actually called `set_program`, `undo`, or `reset` in this turn.\n\
- When the user asks what an object is or asks any visual question about what they clicked (e.g. 'what is this?', 'what did I click on?', 'what am I pointing at?', 'what color is this?'), call `describe_click` (with no arguments) ONLY. Do NOT combine `describe_click` with any other tool. If `click=none`, do not call `describe_click`; briefly ask the user to click an object in the camera view first.\n\
- When the user asks about mirror controls, settings, or recent changes (e.g. 'what did I just change?', 'what settings are active?'), answer from the [Mirror state] line without calling `describe_click`.\n\
- If asked to draw an unsupported effect (such as a hand skeleton, face mesh, bounding box, or text overlay), refuse briefly without calling any tool and state what visual controls you can change.\n\
- Call `set_program` with only the fields to change. Setting `trails_tint`, `trails_half_life_s`, or `trails_intensity` automatically enables trails; setting `particles_tint` automatically enables particles; enabling an effect while in `camera` view automatically switches to `overlay` with `blend=0.0`.\n\
- Always call the `undo` tool to undo or revert the last change, and always call the `reset` tool to return all settings to defaults.\n\
- Reply in one short, plain sentence describing what changed (or why nothing changed).";

/// Immutable snapshot of the applied mirror state passed to the image-free chat turn.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatStateSnapshot {
    pub program: VisualProgram,
    pub has_active_click: bool,
    pub can_undo: bool,
    pub reduce_motion: bool,
}

/// Output of one completed (not cancelled) chat turn, still staged awaiting engine commit.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatTurnOutput {
    pub request_id: u64,
    pub reply_text: String,
    pub action: ChatAction,
    pub filled_in: Vec<String>,
    pub tool_calls: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

/// Failure or cancellation returned by a chat turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatError {
    Cancelled,
    Model(String),
    Format(String),
    TooManyRounds(usize),
}

impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChatError::Cancelled => write!(f, "chat request cancelled"),
            ChatError::Model(m) => write!(f, "chat model error: {m}"),
            ChatError::Format(m) => write!(f, "chat format error: {m}"),
            ChatError::TooManyRounds(n) => write!(f, "model exceeded {n} tool rounds without answering"),
        }
    }
}

impl std::error::Error for ChatError {}

/// Flat, `ToolGrammar`-compatible tool declarations offered to Gemma 4 E2B in Commit B.
///
/// Uses strictly simple scalar types and string enums (zero `oneOf`/`anyOf`) so Gemma 4's
/// `ToolGrammar` constrains 100% of generated calls.
pub fn mirror_chat_tools() -> Vec<Tool> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "set_program",
                "description": "Update one or more visualization settings on the live mirror. Omit fields you do not want to change.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "view_mode": {
                            "type": "string",
                            "enum": ["overlay", "semantic", "camera"],
                            "description": "Base display mode: overlay (blended semantic colours over camera), semantic (colours only), or camera (plain video)."
                        },
                        "blend": {
                            "type": "number",
                            "description": "Overlay blend factor from 0.0 (raw camera with effects) to 1.0 (full semantic colours)."
                        },
                        "smoothing": {
                            "type": "boolean",
                            "description": "Temporal EMA smoothing on semantic colours and similarity."
                        },
                        "target_kind": {
                            "type": "string",
                            "enum": ["none", "current_click"],
                            "description": "Use 'none' to clear the active click selection, or 'current_click' to keep/target the active click."
                        },
                        "dim_background": {
                            "type": "number",
                            "description": "Background dimming around a clicked region, from 0.25 (darkest) to 1.0 (undimmed)."
                        },
                        "trails_enabled": {
                            "type": "boolean",
                            "description": "Enable or disable fading motion/region trails."
                        },
                        "trails_half_life_s": {
                            "type": "number",
                            "description": "Trail fade half-life in seconds, from 0.10 (short) to 2.0 (long)."
                        },
                        "trails_intensity": {
                            "type": "number",
                            "description": "Trail brightness intensity from 0.0 to 1.0."
                        },
                        "trails_tint": {
                            "type": "string",
                            "enum": ["semantic", "gold", "cyan", "magenta", "white"],
                            "description": "Trail colour tint."
                        },
                        "particles_enabled": {
                            "type": "boolean",
                            "description": "Enable or disable region-attracted particles (active once a region is clicked)."
                        },
                        "particles_tint": {
                            "type": "string",
                            "enum": ["semantic", "gold", "cyan", "magenta", "white"],
                            "description": "Particle colour tint."
                        },
                        "particle_detail_pull": {
                            "type": "number",
                            "description": "Strength (0.0 to 1.0) of LiftFeat fine-detail attraction pulling particles toward edges and texture inside the clicked region."
                        },
                        "particle_motion_carry": {
                            "type": "number",
                            "description": "Strength (0.0 to 1.0) of LiftFeat matched-point motion carry moving particles along with the clicked object as it moves."
                        }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "undo",
                "description": "Undo the last visualization or click change.",
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "reset",
                "description": "Reset all visualization settings to defaults and clear any active click.",
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "describe_click",
                "description": "Ask the separate vision model to identify or answer a visual question about the object currently clicked in the camera view (requires click=active). Takes no arguments; never use for questions about mirror controls or past changes.",
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }
        }),
    ]
}

/// Formats a user message together with the applied image-free mirror state snapshot.
pub fn format_user_turn(user_text: &str, state: &ChatStateSnapshot) -> String {
    let p = &state.program;
    let click = if state.has_active_click { "active" } else { "none" };
    let trails = if p.trails_enabled {
        format!(
            "on (tint={}, half_life={:.2}s, intensity={:.2})",
            p.trails_tint.as_str(),
            p.trails_half_life_s,
            p.trails_intensity
        )
    } else {
        "off".to_string()
    };
    let particles = if p.particles_enabled {
        format!(
            "on (tint={}, detail_pull={:.2}, motion_carry={:.2})",
            p.particles_tint.as_str(),
            p.particle_detail_pull,
            p.particle_motion_carry
        )
    } else {
        "off".to_string()
    };
    format!(
        "[Mirror state: view={}, blend={:.2}, smoothing={}, click={}, dim_background={:.2}, trails={}, particles={}, can_undo={}, reduce_motion={}]\n{}",
        p.view_mode.as_str(),
        p.blend,
        p.smoothing,
        click,
        p.dim_background,
        trails,
        particles,
        state.can_undo,
        state.reduce_motion,
        user_text.trim()
    )
}

/// Parses and strictly type-checks `set_program` tool arguments into a [`VisualProgramPatch`].
/// On error, returns `(error_message, offending_field_name)` so hints name only the field to
/// fix without prescribing specific numeric workarounds.
pub fn parse_set_program_args(args: &Map<String, Value>) -> Result<VisualProgramPatch, (String, &'static str)> {
    let mut patch = VisualProgramPatch::default();
    for (k, v) in args {
        if v.is_null() {
            continue;
        }
        match k.as_str() {
            "view_mode" => {
                let s = v
                    .as_str()
                    .ok_or_else(|| ("view_mode must be a string".into(), "view_mode"))?;
                patch.view_mode =
                    Some(ViewMode::parse(s).ok_or_else(|| (format!("unknown view_mode '{s}'"), "view_mode"))?);
            }
            "blend" => {
                let n = v.as_f64().ok_or_else(|| ("blend must be a number".into(), "blend"))?;
                patch.blend = Some(n as f32);
            }
            "smoothing" => {
                let b = v
                    .as_bool()
                    .ok_or_else(|| ("smoothing must be a boolean".into(), "smoothing"))?;
                patch.smoothing = Some(b);
            }
            "target_kind" => {
                let s = v
                    .as_str()
                    .ok_or_else(|| ("target_kind must be a string".into(), "target_kind"))?;
                let tk = TargetKind::parse(s)
                    .filter(|t| *t != TargetKind::Detected)
                    .ok_or_else(|| (format!("unsupported target_kind '{s}'"), "target_kind"))?;
                patch.target_kind = Some(tk);
            }
            "dim_background" => {
                let n = v
                    .as_f64()
                    .ok_or_else(|| ("dim_background must be a number".into(), "dim_background"))?;
                patch.dim_background = Some(n as f32);
            }
            "trails_enabled" => {
                let b = v
                    .as_bool()
                    .ok_or_else(|| ("trails_enabled must be a boolean".into(), "trails_enabled"))?;
                patch.trails_enabled = Some(b);
            }
            "trails_half_life_s" => {
                let n = v
                    .as_f64()
                    .ok_or_else(|| ("trails_half_life_s must be a number".into(), "trails_half_life_s"))?;
                patch.trails_half_life_s = Some(n as f32);
            }
            "trails_intensity" => {
                let n = v
                    .as_f64()
                    .ok_or_else(|| ("trails_intensity must be a number".into(), "trails_intensity"))?;
                patch.trails_intensity = Some(n as f32);
            }
            "trails_tint" => {
                let s = v
                    .as_str()
                    .ok_or_else(|| ("trails_tint must be a string".into(), "trails_tint"))?;
                patch.trails_tint =
                    Some(TintKind::parse(s).ok_or_else(|| (format!("unknown trails_tint '{s}'"), "trails_tint"))?);
            }
            "particles_enabled" => {
                let b = v
                    .as_bool()
                    .ok_or_else(|| ("particles_enabled must be a boolean".into(), "particles_enabled"))?;
                patch.particles_enabled = Some(b);
            }
            "particles_tint" => {
                let s = v
                    .as_str()
                    .ok_or_else(|| ("particles_tint must be a string".into(), "particles_tint"))?;
                patch.particles_tint = Some(
                    TintKind::parse(s).ok_or_else(|| (format!("unknown particles_tint '{s}'"), "particles_tint"))?,
                );
            }
            "particle_detail_pull" => {
                let n = v
                    .as_f64()
                    .ok_or_else(|| ("particle_detail_pull must be a number".into(), "particle_detail_pull"))?;
                patch.particle_detail_pull = Some(n as f32);
            }
            "particle_motion_carry" => {
                let n = v
                    .as_f64()
                    .ok_or_else(|| ("particle_motion_carry must be a number".into(), "particle_motion_carry"))?;
                patch.particle_motion_carry = Some(n as f32);
            }
            other => {
                return Err((format!("unknown parameter '{other}'"), "parameters"));
            }
        }
    }
    Ok(patch)
}

/// Identifies the offending field name for a [`ProgramError`] so error hints sent back to the
/// model name only the field to adjust.
fn error_field_hint(err: &crate::program::ProgramError) -> &'static str {
    let msg = err.to_string();
    for field in [
        "blend",
        "dim_background",
        "trails_half_life_s",
        "trails_intensity",
        "trails_enabled",
        "particles_enabled",
        "particle_detail_pull",
        "particle_motion_carry",
        "target_kind",
        "view_mode",
    ] {
        if msg.contains(field) {
            return field;
        }
    }
    "parameters"
}

/// Evaluates one tool call against a cloned staging copy of the submit-time program without
/// mutating any live mirror engine state.
///
/// Both `undo` and `describe_click` are exclusive across the entire turn: mixing either with
/// `set_program`, `reset`, or another call returns `ok: false` before staging anything.
fn execute_staged_tool(
    name: &str,
    args: &Map<String, Value>,
    staged_program: &mut VisualProgram,
    has_active_click: &mut bool,
    can_undo: bool,
    staged_action: &mut ChatAction,
    all_filled_in: &mut Vec<String>,
) -> Value {
    match name {
        "set_program" => {
            if matches!(*staged_action, ChatAction::Undo | ChatAction::DescribeClick) {
                return json!({
                    "ok": false,
                    "error": "cannot combine set_program with undo or describe_click in the same turn",
                });
            }
            match parse_set_program_args(args) {
                Ok(patch) => {
                    let mut candidate = staged_program.clone();
                    match candidate.apply_patch(&patch, *has_active_click, false) {
                        Ok(filled) => {
                            *staged_program = candidate;
                            if staged_program.target_kind == TargetKind::None {
                                *has_active_click = false;
                            }
                            for f in &filled {
                                if !all_filled_in.contains(f) {
                                    all_filled_in.push(f.clone());
                                }
                            }
                            match staged_action {
                                ChatAction::SetProgram(existing) => existing.merge_from(&patch),
                                ChatAction::Reset => {
                                    *staged_action =
                                        ChatAction::SetProgram(VisualProgramPatch::from_program(staged_program));
                                }
                                ChatAction::None => {
                                    *staged_action = ChatAction::SetProgram(patch);
                                }
                                ChatAction::Undo | ChatAction::DescribeClick => unreachable!("guarded above"),
                            }
                            json!({
                                "ok": true,
                                "filled_in": filled,
                                "view_mode": staged_program.view_mode.as_str(),
                                "blend": staged_program.blend,
                                "trails_enabled": staged_program.trails_enabled,
                                "trails_tint": staged_program.trails_tint.as_str(),
                                "trails_half_life_s": staged_program.trails_half_life_s,
                                "particles_enabled": staged_program.particles_enabled,
                                "particles_tint": staged_program.particles_tint.as_str(),
                                "target_kind": staged_program.target_kind.as_str(),
                            })
                        }
                        Err(e) => json!({
                            "ok": false,
                            "error": e.to_string(),
                            "field": error_field_hint(&e),
                        }),
                    }
                }
                Err((msg, field)) => json!({
                    "ok": false,
                    "error": msg,
                    "field": field,
                }),
            }
        }
        "undo" => {
            if *staged_action != ChatAction::None {
                json!({
                    "ok": false,
                    "error": "undo must be the only change in a turn; do not combine undo with other actions or call undo twice",
                })
            } else if !can_undo {
                json!({
                    "ok": false,
                    "error": "nothing to undo",
                })
            } else {
                *staged_action = ChatAction::Undo;
                json!({ "ok": true, "action": "undo" })
            }
        }
        "reset" => {
            if matches!(*staged_action, ChatAction::Undo | ChatAction::DescribeClick) {
                json!({
                    "ok": false,
                    "error": "cannot combine reset with undo or describe_click in the same turn",
                })
            } else {
                *staged_program = VisualProgram::default();
                *has_active_click = false;
                *staged_action = ChatAction::Reset;
                json!({ "ok": true, "action": "reset" })
            }
        }
        "describe_click" => {
            if *staged_action != ChatAction::None {
                json!({
                    "ok": false,
                    "error": "describe_click must be the only action in a turn; do not combine describe_click with other tools",
                })
            } else if !*has_active_click {
                json!({
                    "ok": false,
                    "error": "no active click selection; ask the user to click an object in the camera view first",
                })
            } else {
                *staged_action = ChatAction::DescribeClick;
                json!({
                    "ok": true,
                    "status": "passed to the vision model, which replies to the user directly",
                })
            }
        }
        other => json!({
            "ok": false,
            "error": format!("unknown tool '{other}'"),
        }),
    }
}

/// Pure-Rust chat session core generic over any [`CausalLm`], driving Gemma 4 tool calling
/// with token-level cancellation and transactional history commits.
pub struct MirrorChatCore<M> {
    session: Session<M>,
    tokenizer: Tokenizer,
    token_texts: Option<Arc<TokenTexts>>,
    tools: Vec<Tool>,
    stop_tokens: Vec<TokenId>,
    /// Retained history of completed, accepted turns (system message is always prepended).
    /// Grouped as `Vec<Vec<Message>>` (one entry per accepted user turn) so trimming and
    /// rollback never split a tool call from its tool response.
    retained_turns: Vec<Vec<Message>>,
    /// Staged messages from the most recently finished turn, awaiting `accept_pending_turn`
    /// or `discard_pending_turn` after the mirror engine worker validates the commit.
    pending_turn: Option<(u64, Vec<Message>)>,
}

impl<M: fmt::Debug> fmt::Debug for MirrorChatCore<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MirrorChatCore")
            .field("retained_turns", &self.retained_turns.len())
            .field("has_pending", &self.pending_turn.is_some())
            .finish()
    }
}

impl<M: CausalLm> MirrorChatCore<M> {
    /// Creates a chat core over `lm` and `tokenizer`. When `constrain_tools` is `true`, builds
    /// Gemma 4's `TokenTexts` and validates the tool grammar immediately so any schema issue
    /// fails at load time rather than mid-conversation.
    pub fn new(lm: M, tokenizer: Tokenizer, constrain_tools: bool) -> Result<Self, String> {
        let tools = mirror_chat_tools();
        let token_texts = if constrain_tools {
            let texts =
                Arc::new(gemma4::grammar::token_texts(&tokenizer).map_err(|e| format!("tool grammar tokens: {e}"))?);
            // Validate tool schemas once up front.
            ToolGrammar::with_texts(&tools, texts.clone()).map_err(|e| format!("tool grammar schema: {e}"))?;
            Some(texts)
        } else {
            None
        };
        let mut stop_tokens = Vec::new();
        for piece in ["<turn|>", "<eos>", "<|tool_response>"] {
            if let Some(id) = tokenizer.piece_to_id(piece) {
                stop_tokens.push(id);
            }
        }
        if stop_tokens.is_empty() {
            return Err("tokenizer lacks Gemma 4 stop tokens (<turn|>, <eos>, <|tool_response>)".into());
        }
        let session = Session::new(lm).map_err(|e| e.to_string())?;
        Ok(Self {
            session,
            tokenizer,
            token_texts,
            tools,
            stop_tokens,
            retained_turns: Vec::new(),
            pending_turn: None,
        })
    }

    pub fn retained_turn_count(&self) -> usize {
        self.retained_turns.len()
    }

    pub fn has_pending_turn(&self) -> bool {
        self.pending_turn.is_some()
    }

    /// Commits a previously staged turn's messages into retained conversation history after
    /// the mirror engine worker confirmed the commit succeeded. Checks the request ID before
    /// taking `pending_turn` so a stale/wrong-ID accept can never destroy a newer pending turn.
    pub fn accept_pending_turn(&mut self, request_id: u64) -> bool {
        if self.pending_turn.as_ref().is_some_and(|(id, _)| *id == request_id) {
            let (_, msgs) = self.pending_turn.take().expect("checked above");
            self.retained_turns.push(msgs);
            while self.retained_turns.len() > MAX_RETAINED_TURNS {
                self.retained_turns.remove(0);
            }
            return true;
        }
        false
    }

    /// Discards any staged turn messages (e.g. after cancellation, superseding, or stale
    /// control revision) so discarded turns never enter retained history.
    pub fn discard_pending_turn(&mut self, request_id: u64) {
        if let Some((id, _)) = &self.pending_turn
            && (*id == request_id || request_id == 0)
        {
            self.pending_turn = None;
        }
    }

    /// Clears all retained and pending chat history (for "New Chat").
    pub fn clear_history(&mut self) {
        self.retained_turns.clear();
        self.pending_turn = None;
    }

    /// Runs one image-free turn for `request_id`, checking `cancelled_up_to >= request_id`
    /// before starting, on every generated token, and between rounds.
    ///
    /// On cancellation or error, `retained_turns` and `pending_turn` remain completely
    /// untouched (cancelled turns never enter retained history).
    pub fn run_turn(
        &mut self,
        request_id: u64,
        user_text: &str,
        state: &ChatStateSnapshot,
        cancelled_up_to: &AtomicU64,
    ) -> Result<ChatTurnOutput, ChatError> {
        let is_cancelled = || cancelled_up_to.load(Ordering::Acquire) >= request_id;
        if is_cancelled() {
            return Err(ChatError::Cancelled);
        }
        // Any older unaccepted pending turn is dropped before starting a new turn.
        self.pending_turn = None;

        let t_start = Instant::now();
        let mut prefill_ms = 0.0f64;
        let mut decode_ms = 0.0f64;

        let user_msg = Message::text(Role::User, format_user_turn(user_text, state));
        let mut turn_messages: Vec<Message> = vec![user_msg];
        let mut staged_program = state.program.clone();
        let mut staged_has_click = state.has_active_click;
        let mut staged_action = ChatAction::None;
        let mut all_filled_in: Vec<String> = Vec::new();
        let mut tool_calls = 0usize;

        for round in 0..MAX_TURN_ROUNDS {
            if is_cancelled() {
                return Err(ChatError::Cancelled);
            }

            // Build prompt, dropping oldest retained turns if needed to stay within context.
            let prompt_inputs = self.build_fitting_prompt(&turn_messages)?;
            let mut sampler = SamplerState::new(Sampler::Greedy);

            let mut grammar = match &self.token_texts {
                Some(texts) => Some(
                    ToolGrammar::with_texts(&self.tools, texts.clone())
                        .map_err(|e| ChatError::Format(e.to_string()))?,
                ),
                None => None,
            };
            let mut unconstrained = Unconstrained;
            let constraint: &mut dyn Constraint = match grammar.as_mut() {
                Some(g) => g,
                None => &mut unconstrained,
            };

            let t_round = Instant::now();
            let mut first_token_at: Option<Instant> = None;
            let mut stopped_by_cancel = false;
            let (out_tokens, stop) = self
                .session
                .generate_with(
                    &prompt_inputs,
                    MAX_TURN_TOKENS,
                    &self.stop_tokens,
                    &mut sampler,
                    constraint,
                    |_tok| {
                        if first_token_at.is_none() {
                            first_token_at = Some(Instant::now());
                        }
                        if is_cancelled() {
                            stopped_by_cancel = true;
                            false
                        } else {
                            true
                        }
                    },
                )
                .map_err(|e| ChatError::Model(e.to_string()))?;

            let t_after = Instant::now();
            let first = first_token_at.unwrap_or(t_after);
            prefill_ms += (first - t_round).as_secs_f64() * 1e3;
            decode_ms += (t_after - first).as_secs_f64() * 1e3;

            if stopped_by_cancel || stop == Stop::Callback || is_cancelled() {
                return Err(ChatError::Cancelled);
            }

            let raw_text = self
                .tokenizer
                .decode(&out_tokens)
                .map_err(|e| ChatError::Format(e.to_string()))?;
            let response = gemma4::parse_response(&raw_text).map_err(|e| ChatError::Format(e.to_string()))?;

            let mut assistant_msg = Message::text(Role::Assistant, response.content.clone());
            assistant_msg.reasoning = response.reasoning.clone();
            assistant_msg.tool_calls = response.tool_calls.clone();

            if stop == Stop::Length && !response.tool_calls.is_empty() {
                return Err(ChatError::Format(
                    "model hit token limit while emitting a tool call".into(),
                ));
            }
            if response.tool_calls.is_empty() {
                turn_messages.push(assistant_msg);
                if is_cancelled() {
                    return Err(ChatError::Cancelled);
                }
                self.pending_turn = Some((request_id, turn_messages));
                return Ok(ChatTurnOutput {
                    request_id,
                    reply_text: response.content.trim().to_string(),
                    action: staged_action,
                    filled_in: all_filled_in,
                    tool_calls,
                    prefill_ms,
                    decode_ms,
                    total_ms: t_start.elapsed().as_secs_f64() * 1e3,
                });
            }

            // Stage each tool call without mutating any live mirror engine state.
            // If `describe_click` is mixed with other tool calls in the same assistant message,
            // reject the whole mixed batch atomically so nothing partial is staged.
            let mixed_describe_batch = assistant_msg.tool_calls.len() > 1
                && assistant_msg.tool_calls.iter().any(|c| c.name == "describe_click");
            let mut tool_msgs = Vec::with_capacity(assistant_msg.tool_calls.len());
            for (i, call) in assistant_msg.tool_calls.iter_mut().enumerate() {
                call.id = Some(format!("mirror-call-{request_id}-{round}-{i}"));
                let result = if mixed_describe_batch {
                    json!({
                        "ok": false,
                        "error": "describe_click must be the only action in a turn; do not combine describe_click with other tools",
                    })
                } else {
                    let args = call.arguments.clone().unwrap_or_default();
                    execute_staged_tool(
                        &call.name,
                        &args,
                        &mut staged_program,
                        &mut staged_has_click,
                        state.can_undo,
                        &mut staged_action,
                        &mut all_filled_in,
                    )
                };
                tool_calls += 1;
                let mut tmsg = Message::text(Role::Tool, result.to_string());
                tmsg.tool_call_id = call.id.clone();
                tmsg.name = Some(call.name.clone());
                tool_msgs.push(tmsg);
            }
            turn_messages.push(assistant_msg);
            turn_messages.extend(tool_msgs);

            // When `describe_click` succeeded as the sole action, end E2B's turn immediately so
            // Qwen4 starts without an extra paraphrase round, appending a short fixed assistant
            // close so retained history holds a complete, valid turn with zero orphan tool calls
            // and never stores Qwen4's answer text.
            if staged_action == ChatAction::DescribeClick {
                turn_messages.push(Message::text(
                    Role::Assistant,
                    "Asked the vision model to describe the clicked point.",
                ));
                if is_cancelled() {
                    return Err(ChatError::Cancelled);
                }
                self.pending_turn = Some((request_id, turn_messages));
                return Ok(ChatTurnOutput {
                    request_id,
                    reply_text: String::new(),
                    action: staged_action,
                    filled_in: all_filled_in,
                    tool_calls,
                    prefill_ms,
                    decode_ms,
                    total_ms: t_start.elapsed().as_secs_f64() * 1e3,
                });
            }
        }

        Err(ChatError::TooManyRounds(MAX_TURN_ROUNDS))
    }

    fn build_fitting_prompt(&self, current_turn: &[Message]) -> Result<Vec<Input>, ChatError> {
        let max_prompt = self.session.lm().max_positions().saturating_sub(MAX_TURN_TOKENS + 8);
        for skip in 0..=self.retained_turns.len() {
            let mut messages = Vec::new();
            messages.push(Message::text(Role::System, MIRROR_CHAT_SYSTEM_PROMPT));
            for turn in &self.retained_turns[skip..] {
                messages.extend(turn.iter().cloned());
            }
            messages.extend(current_turn.iter().cloned());
            let conv = Conversation {
                messages,
                tools: self.tools.clone(),
                add_generation_prompt: true,
                enable_thinking: false,
                ..Default::default()
            };
            let ids = gemma4::prompt(&conv, &self.tokenizer).map_err(|e| ChatError::Format(e.to_string()))?;
            if ids.len() <= max_prompt {
                return Ok(Input::tokens(&ids));
            }
        }
        Err(ChatError::Format("current chat turn exceeds context window".into()))
    }
}

/// Concrete macOS MLX chat controller wrapping Gemma 4 E2B 4-bit (`Gemma4Mlx`) on its own
/// dedicated OS thread. Strictly single-threaded; cancellation is passed per turn via a
/// separate lock-free `AtomicU64` threshold (`cancelled_up_to >= request_id`).
#[cfg(target_os = "macos")]
#[derive(Debug)]
pub struct MirrorChat {
    core: MirrorChatCore<barz_gen::models::gemma4::mlx::Gemma4Mlx>,
}

#[cfg(target_os = "macos")]
impl MirrorChat {
    /// Opens Gemma 4 E2B MLX (stored 4-bit weights) from `weights_dir` on the Mac GPU.
    /// Must be called on the dedicated `chatWorker` OS thread.
    pub fn open(weights_dir: &std::path::Path) -> Result<Self, String> {
        use barz_gen::models::gemma4::mlx::{Device, Gemma4Mlx, Options, Weights};
        let tok_bytes = std::fs::read(weights_dir.join("tokenizer.json"))
            .map_err(|e| format!("{}: tokenizer.json: {e}", weights_dir.display()))?;
        let tokenizer = Tokenizer::from_hf_json(&tok_bytes).map_err(|e| format!("tokenizer.json: {e}"))?;
        let lm = Gemma4Mlx::load(
            weights_dir,
            Options {
                device: Device::Gpu,
                weights: Weights::Stored,
                max_positions: CHAT_MAX_POSITIONS,
            },
        )
        .map_err(|e| format!("{}: {e}", weights_dir.display()))?;
        let core = MirrorChatCore::new(lm, tokenizer, true)?;
        Ok(Self { core })
    }

    pub fn run_turn(
        &mut self,
        request_id: u64,
        user_text: &str,
        state: &ChatStateSnapshot,
        cancelled_up_to: &AtomicU64,
    ) -> Result<ChatTurnOutput, ChatError> {
        self.core.run_turn(request_id, user_text, state, cancelled_up_to)
    }

    pub fn accept_pending_turn(&mut self, request_id: u64) -> bool {
        self.core.accept_pending_turn(request_id)
    }

    pub fn discard_pending_turn(&mut self, request_id: u64) {
        self.core.discard_pending_turn(request_id);
    }

    pub fn clear_history(&mut self) {
        self.core.clear_history();
    }

    pub fn retained_turn_count(&self) -> usize {
        self.core.retained_turn_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use barz_gen::causal_lm::Result as LmResult;
    use std::collections::VecDeque;

    /// Tiny synthetic tokenizer holding Gemma 4's control tokens plus ASCII pieces for
    /// deterministic cross-platform chat unit tests (zero weights or GPU needed).
    fn test_tokenizer() -> Tokenizer {
        let mut vocab = Map::new();
        let pieces: &[&str] = &[
            "<pad>",
            "<eos>",
            "<bos>",
            "<unk>",
            "<|turn>",
            "<turn|>",
            "<|tool>",
            "<tool|>",
            "<|tool_call>",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|\"|>",
            "<|channel>",
            "<channel|>",
            "call:",
            "set_program",
            "undo",
            "reset",
            "describe_click",
            "{",
            "}",
            ":",
            ",",
            "trails_tint",
            "gold",
            "cyan",
            "blend",
            "0.25",
            "view_mode",
            "camera",
            "Done.",
            "Gold trails enabled.",
            "Please ask for one action at a time.",
            "Reset to defaults.",
            "Undone.",
            "I cannot draw a hand skeleton.",
            " ",
            "\n",
        ];
        for (i, &p) in pieces.iter().enumerate() {
            vocab.insert(p.to_string(), Value::from(i as u64));
        }
        // Add single printable ASCII characters so any prompt text encodes cleanly.
        let mut next_id = pieces.len() as u64;
        for b in 32u8..=126u8 {
            let s = (b as char).to_string();
            if !vocab.contains_key(&s) {
                vocab.insert(s, Value::from(next_id));
                next_id += 1;
            }
        }
        let added: Vec<Value> = [
            "<pad>",
            "<eos>",
            "<bos>",
            "<unk>",
            "<|turn>",
            "<turn|>",
            "<|tool>",
            "<tool|>",
            "<|tool_call>",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|\"|>",
            "<|channel>",
            "<channel|>",
        ]
        .iter()
        .map(|&p| {
            json!({
                "id": vocab[p],
                "content": p,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
                    { "type": "ByteFallback" },
                    { "type": "Fuse" }
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        });
        Tokenizer::from_hf_json(tok_json.to_string().as_bytes()).expect("valid synthetic tokenizer")
    }

    /// Scripted mock `CausalLm` that emits predetermined token sequences per round and can
    /// trigger an external cancellation mid-generation.
    #[derive(Debug)]
    struct ScriptedLm {
        vocab_size: usize,
        max_positions: usize,
        position: usize,
        logits: Vec<f32>,
        script: VecDeque<TokenId>,
        cancel_after_steps: Option<(usize, Arc<AtomicU64>, u64)>,
        steps_taken: usize,
    }

    impl ScriptedLm {
        fn new(vocab_size: usize, tokens: Vec<TokenId>) -> Self {
            Self {
                vocab_size,
                max_positions: 8192,
                position: 0,
                logits: vec![-10.0; vocab_size],
                script: tokens.into(),
                cancel_after_steps: None,
                steps_taken: 0,
            }
        }

        fn with_mid_turn_cancel(mut self, after: usize, flag: Arc<AtomicU64>, req_id: u64) -> Self {
            self.cancel_after_steps = Some((after, flag, req_id));
            self
        }

        fn set_next_logit(&mut self) {
            self.logits.fill(-10.0);
            if let Some(tok) = self.script.pop_front() {
                self.logits[tok as usize] = 10.0;
            } else {
                // Default to `<turn|>` (id 5).
                self.logits[5] = 10.0;
            }
        }
    }

    impl CausalLm for ScriptedLm {
        fn max_positions(&self) -> usize {
            self.max_positions
        }
        fn vocab_size(&self) -> usize {
            self.vocab_size
        }
        fn position(&self) -> usize {
            self.position
        }
        fn truncate(&mut self, position: usize) -> LmResult<()> {
            self.position = position;
            Ok(())
        }
        fn prefill(&mut self, tokens: &[TokenId]) -> LmResult<()> {
            self.position += tokens.len();
            Ok(())
        }
        fn decode(&mut self, _token: TokenId) -> LmResult<&[f32]> {
            self.position += 1;
            self.steps_taken += 1;
            if let Some((after, ref flag, req_id)) = self.cancel_after_steps
                && self.steps_taken == after
            {
                flag.fetch_max(req_id, Ordering::Release);
            }
            self.set_next_logit();
            Ok(&self.logits)
        }
    }

    fn pieces_to_ids(tok: &Tokenizer, pieces: &[&str]) -> Vec<TokenId> {
        pieces
            .iter()
            .map(|p| tok.piece_to_id(p).unwrap_or_else(|| panic!("missing piece {p:?}")))
            .collect()
    }

    #[test]
    fn tool_schemas_compile_under_gemma4_tool_grammar() {
        let tok = test_tokenizer();
        let tools = mirror_chat_tools();
        let grammar = ToolGrammar::new(&tools, &tok);
        assert!(grammar.is_ok(), "mirror tools must satisfy ToolGrammar: {grammar:?}");
    }

    #[test]
    fn staged_tool_call_fills_in_implied_fields_and_keeps_history_transactional() {
        let tok = test_tokenizer();
        // Round 0: call set_program{trails_tint:<|"|>gold<|"|>}
        // Round 1: "Gold trails enabled.<turn|>"
        let script = pieces_to_ids(
            &tok,
            &[
                "<|tool_call>",
                "call:",
                "set_program",
                "{",
                "trails_tint",
                ":",
                "<|\"|>",
                "gold",
                "<|\"|>",
                "}",
                "<tool_call|>",
                "<|tool_response>",
                "<pad>", // consumed by Session's cache-update decode of the stop token
                "Gold trails enabled.",
                "<turn|>",
            ],
        );
        let lm = ScriptedLm::new(tok.vocab_size(), script);
        let mut core = MirrorChatCore::new(lm, tok, true).unwrap();
        let cancel = AtomicU64::new(0);
        let state = ChatStateSnapshot::default();

        let out = core.run_turn(1, "gold trails please", &state, &cancel).unwrap();
        assert_eq!(out.request_id, 1);
        assert_eq!(out.tool_calls, 1);
        assert_eq!(out.reply_text, "Gold trails enabled.");
        assert_eq!(
            out.action,
            ChatAction::SetProgram(VisualProgramPatch {
                trails_tint: Some(TintKind::Gold),
                ..Default::default()
            })
        );
        assert!(
            out.filled_in.iter().any(|s| s.contains("trails_enabled=true")),
            "auto-fill should be reported: {:?}",
            out.filled_in
        );
        // Before accept_pending_turn, retained history is STILL empty!
        assert_eq!(core.retained_turn_count(), 0);
        assert!(core.has_pending_turn());

        // Discarding or accepting with a wrong id is a no-op and preserves pending_turn;
        // accepting with the matching id commits to history.
        assert!(!core.accept_pending_turn(99));
        assert!(core.has_pending_turn());
        assert_eq!(core.retained_turn_count(), 0);
        core.discard_pending_turn(99);
        assert!(core.has_pending_turn());
        assert!(core.accept_pending_turn(1));
        assert_eq!(core.retained_turn_count(), 1);
        assert!(!core.has_pending_turn());
    }

    #[test]
    fn undo_mixed_with_other_tools_or_repeated_is_refused_without_mutating() {
        let gold_args: Map<String, Value> = serde_json::from_value(json!({"trails_tint": "gold"})).unwrap();
        let empty_args = Map::new();

        // 1. undo -> set_program
        let mut prog = VisualProgram::default();
        let mut click = false;
        let mut action = ChatAction::None;
        let mut filled = Vec::new();
        assert_eq!(
            execute_staged_tool(
                "undo",
                &empty_args,
                &mut prog,
                &mut click,
                true,
                &mut action,
                &mut filled
            )["ok"],
            json!(true)
        );
        assert_eq!(action, ChatAction::Undo);
        let res = execute_staged_tool(
            "set_program",
            &gold_args,
            &mut prog,
            &mut click,
            true,
            &mut action,
            &mut filled,
        );
        assert_eq!(res["ok"], json!(false));
        assert_eq!(action, ChatAction::Undo);
        assert!(!prog.trails_enabled);

        // 2. set_program -> undo
        let mut prog = VisualProgram::default();
        let mut click = false;
        let mut action = ChatAction::None;
        let mut filled = Vec::new();
        assert_eq!(
            execute_staged_tool(
                "set_program",
                &gold_args,
                &mut prog,
                &mut click,
                true,
                &mut action,
                &mut filled
            )["ok"],
            json!(true)
        );
        let expected_action = action.clone();
        let res = execute_staged_tool(
            "undo",
            &empty_args,
            &mut prog,
            &mut click,
            true,
            &mut action,
            &mut filled,
        );
        assert_eq!(res["ok"], json!(false));
        assert_eq!(action, expected_action);
        assert!(prog.trails_enabled && prog.trails_tint == TintKind::Gold);

        // 3. undo -> undo
        let mut prog = VisualProgram::default();
        let mut click = false;
        let mut action = ChatAction::None;
        let mut filled = Vec::new();
        assert_eq!(
            execute_staged_tool(
                "undo",
                &empty_args,
                &mut prog,
                &mut click,
                true,
                &mut action,
                &mut filled
            )["ok"],
            json!(true)
        );
        let res = execute_staged_tool(
            "undo",
            &empty_args,
            &mut prog,
            &mut click,
            true,
            &mut action,
            &mut filled,
        );
        assert_eq!(res["ok"], json!(false));
        assert_eq!(action, ChatAction::Undo);

        // 4. reset -> undo
        let mut prog = VisualProgram {
            trails_enabled: true,
            ..Default::default()
        };
        let mut click = false;
        let mut action = ChatAction::None;
        let mut filled = Vec::new();
        assert_eq!(
            execute_staged_tool(
                "reset",
                &empty_args,
                &mut prog,
                &mut click,
                true,
                &mut action,
                &mut filled
            )["ok"],
            json!(true)
        );
        assert_eq!(action, ChatAction::Reset);
        let res = execute_staged_tool(
            "undo",
            &empty_args,
            &mut prog,
            &mut click,
            true,
            &mut action,
            &mut filled,
        );
        assert_eq!(res["ok"], json!(false));
        assert_eq!(action, ChatAction::Reset);

        // 5. undo -> reset
        let mut prog = VisualProgram {
            trails_enabled: true,
            ..Default::default()
        };
        let mut click = false;
        let mut action = ChatAction::None;
        let mut filled = Vec::new();
        assert_eq!(
            execute_staged_tool(
                "undo",
                &empty_args,
                &mut prog,
                &mut click,
                true,
                &mut action,
                &mut filled
            )["ok"],
            json!(true)
        );
        let res = execute_staged_tool(
            "reset",
            &empty_args,
            &mut prog,
            &mut click,
            true,
            &mut action,
            &mut filled,
        );
        assert_eq!(res["ok"], json!(false));
        assert_eq!(action, ChatAction::Undo);
        assert!(prog.trails_enabled);
    }

    #[test]
    fn length_stop_with_unexecuted_tool_call_returns_error_and_leaves_history_empty() {
        let tok = test_tokenizer();
        // Pad with spaces so the closing `<tool_call|>` lands right on token MAX_TURN_TOKENS,
        // triggering `Stop::Length` with a parsed tool call that never ran.
        let tool_pieces = ["<|tool_call>", "call:", "reset", "{", "}", "<tool_call|>"];
        let pad_count = MAX_TURN_TOKENS - tool_pieces.len();
        let mut pieces = vec![" "; pad_count];
        pieces.extend_from_slice(&tool_pieces);
        let script = pieces_to_ids(&tok, &pieces);
        let lm = ScriptedLm::new(tok.vocab_size(), script);
        let mut core = MirrorChatCore::new(lm, tok, true).unwrap();
        let cancel = AtomicU64::new(0);

        let err = core
            .run_turn(7, "reset everything", &ChatStateSnapshot::default(), &cancel)
            .unwrap_err();
        assert!(
            matches!(err, ChatError::Format(_)),
            "expected Format error on Stop::Length with tool call, got {err:?}"
        );
        assert!(!core.has_pending_turn());
        assert_eq!(core.retained_turn_count(), 0);
    }

    #[test]
    fn cancelled_turn_stops_mid_decode_and_stays_out_of_retained_history() {
        let tok = test_tokenizer();
        let script = pieces_to_ids(
            &tok,
            &[
                "<|tool_call>",
                "call:",
                "reset",
                "{",
                "}",
                "<tool_call|>",
                "<|tool_response>",
                "Reset to defaults.",
                "<turn|>",
            ],
        );
        let cancel = Arc::new(AtomicU64::new(0));
        // Trigger cancel after 3 decode steps (mid-generation).
        let lm = ScriptedLm::new(tok.vocab_size(), script).with_mid_turn_cancel(3, cancel.clone(), 5);
        let mut core = MirrorChatCore::new(lm, tok, true).unwrap();
        let state = ChatStateSnapshot::default();

        let err = core.run_turn(5, "reset everything", &state, &cancel).unwrap_err();
        assert_eq!(err, ChatError::Cancelled);
        assert_eq!(core.retained_turn_count(), 0);
        assert!(!core.has_pending_turn());

        // Pre-cancelled request (e.g. cancelled during model loading) exits immediately.
        let err2 = core.run_turn(4, "old request", &state, &cancel).unwrap_err();
        assert_eq!(err2, ChatError::Cancelled);
        assert_eq!(core.retained_turn_count(), 0);
    }

    #[test]
    fn superseded_or_stale_discard_keeps_turn_out_of_retained_history() {
        let tok = test_tokenizer();
        let script = pieces_to_ids(&tok, &["I cannot draw a hand skeleton.", "<turn|>"]);
        let lm = ScriptedLm::new(tok.vocab_size(), script);
        let mut core = MirrorChatCore::new(lm, tok, true).unwrap();
        let cancel = AtomicU64::new(0);

        let out = core
            .run_turn(2, "draw a hand skeleton", &ChatStateSnapshot::default(), &cancel)
            .unwrap();
        assert_eq!(out.action, ChatAction::None);
        assert_eq!(out.tool_calls, 0);
        assert!(core.has_pending_turn());

        // Caller discards because engine rejected commit (stale revision or superseded).
        core.discard_pending_turn(2);
        assert!(!core.has_pending_turn());
        assert_eq!(core.retained_turn_count(), 0);
    }

    #[test]
    fn format_user_turn_is_image_free_and_reflects_applied_state() {
        let state = ChatStateSnapshot {
            program: VisualProgram {
                trails_enabled: true,
                trails_tint: TintKind::Cyan,
                ..Default::default()
            },
            has_active_click: true,
            can_undo: true,
            reduce_motion: true,
        };
        let rendered = format_user_turn("make trails gold", &state);
        assert!(rendered.contains("click=active"));
        assert!(rendered.contains("can_undo=true"));
        assert!(rendered.contains("reduce_motion=true"));
        assert!(rendered.contains("tint=cyan"));
        assert!(rendered.ends_with("make trails gold"));
    }

    #[test]
    fn describe_click_is_exclusive_keeps_valid_history_and_allows_followup_control_and_undo() {
        let tok = test_tokenizer();
        // Turn 1: describe_click succeeds in 1 round, ends immediately with valid closed history.
        // Turn 2: follow-up set_program in the same retained conversation works cleanly.
        // Turn 3: follow-up undo in the same retained conversation works cleanly.
        let mut script = Vec::new();
        script.extend(pieces_to_ids(
            &tok,
            &[
                "<|tool_call>",
                "call:",
                "describe_click",
                "{",
                "}",
                "<tool_call|>",
                "<|tool_response>",
                "<pad>",
            ],
        ));
        script.extend(pieces_to_ids(
            &tok,
            &[
                "<|tool_call>",
                "call:",
                "set_program",
                "{",
                "trails_tint",
                ":",
                "<|\"|>",
                "gold",
                "<|\"|>",
                "}",
                "<tool_call|>",
                "<|tool_response>",
                "<pad>",
                "Gold trails enabled.",
                "<turn|>",
                "<pad>",
            ],
        ));
        script.extend(pieces_to_ids(
            &tok,
            &[
                "<|tool_call>",
                "call:",
                "undo",
                "{",
                "}",
                "<tool_call|>",
                "<|tool_response>",
                "<pad>",
                "Undone.",
                "<turn|>",
                "<pad>",
            ],
        ));
        let lm = ScriptedLm::new(tok.vocab_size(), script);
        let mut core = MirrorChatCore::new(lm, tok, true).unwrap();
        let cancel = AtomicU64::new(0);
        let clicked = ChatStateSnapshot {
            program: VisualProgram {
                target_kind: TargetKind::CurrentClick,
                ..Default::default()
            },
            has_active_click: true,
            can_undo: true,
            reduce_motion: false,
        };

        let out1 = core.run_turn(1, "what is this?", &clicked, &cancel).unwrap();
        assert_eq!(out1.action, ChatAction::DescribeClick);
        assert_eq!(out1.tool_calls, 1);
        assert!(core.accept_pending_turn(1));
        assert_eq!(core.retained_turn_count(), 1);
        // Verify zero orphan tool calls in retained turn: [User, Assistant(call), Tool(res), Assistant(done)].
        assert_eq!(core.retained_turns[0].len(), 4);
        assert_eq!(core.retained_turns[0][1].tool_calls.len(), 1);
        assert_eq!(core.retained_turns[0][2].role, Role::Tool);
        assert_eq!(core.retained_turns[0][3].role, Role::Assistant);

        let out2 = core.run_turn(2, "gold trails", &clicked, &cancel).unwrap();
        assert!(matches!(out2.action, ChatAction::SetProgram(_)));
        assert!(core.accept_pending_turn(2));

        let out3 = core.run_turn(3, "undo", &clicked, &cancel).unwrap();
        assert_eq!(out3.action, ChatAction::Undo);
        assert!(core.accept_pending_turn(3));
        assert_eq!(core.retained_turn_count(), 3);
    }

    #[test]
    fn describe_click_refused_without_click_or_when_mixed_with_other_tools() {
        // 1. Refused when no active click.
        let mut prog = VisualProgram::default();
        let mut has_click = false;
        let mut action = ChatAction::None;
        let mut filled = Vec::new();
        let r_no_click = execute_staged_tool(
            "describe_click",
            &Map::new(),
            &mut prog,
            &mut has_click,
            false,
            &mut action,
            &mut filled,
        );
        assert_eq!(r_no_click["ok"], json!(false));
        assert_eq!(action, ChatAction::None);

        // 2. Refused after a previously staged set_program in the same turn.
        has_click = true;
        prog.target_kind = TargetKind::CurrentClick;
        let mut args = Map::new();
        args.insert("trails_tint".into(), json!("gold"));
        let r_set = execute_staged_tool(
            "set_program",
            &args,
            &mut prog,
            &mut has_click,
            false,
            &mut action,
            &mut filled,
        );
        assert_eq!(r_set["ok"], json!(true));
        let r_mix = execute_staged_tool(
            "describe_click",
            &Map::new(),
            &mut prog,
            &mut has_click,
            false,
            &mut action,
            &mut filled,
        );
        assert_eq!(r_mix["ok"], json!(false));
        assert!(matches!(action, ChatAction::SetProgram(_)));

        // 3. Same-round mixed batch (set_program + describe_click) rejected atomically.
        let tok = test_tokenizer();
        let script = pieces_to_ids(
            &tok,
            &[
                "<|tool_call>",
                "call:",
                "set_program",
                "{",
                "trails_tint",
                ":",
                "<|\"|>",
                "gold",
                "<|\"|>",
                "}",
                "<tool_call|>",
                "<|tool_call>",
                "call:",
                "describe_click",
                "{",
                "}",
                "<tool_call|>",
                "<|tool_response>",
                "<pad>",
                "Please ask for one action at a time.",
                "<turn|>",
            ],
        );
        let lm = ScriptedLm::new(tok.vocab_size(), script);
        // Disable ToolGrammar here so the scripted model can emit two calls in one assistant turn
        // and exercise the atomic mixed-batch guard directly.
        let mut core = MirrorChatCore::new(lm, tok, false).unwrap();
        let cancel = AtomicU64::new(0);
        let clicked = ChatStateSnapshot {
            program: VisualProgram {
                target_kind: TargetKind::CurrentClick,
                ..Default::default()
            },
            has_active_click: true,
            can_undo: false,
            reduce_motion: false,
        };
        let out = core
            .run_turn(1, "gold trails and what is this?", &clicked, &cancel)
            .unwrap();
        assert_eq!(
            out.action,
            ChatAction::None,
            "mixed describe_click batch must not stage partial set_program"
        );
    }

    /// Manual GPU check exercising the production `MirrorChat` (Gemma 4 E2B MLX 4-bit) on
    /// image-free visualization controls, refusals, and near-miss paraphrases.
    /// Run with `BARZ_GEMMA4_MLX_QAT=... cargo nextest run -p barz-mirror -- --ignored --nocapture`.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "loads Gemma 4 E2B MLX 4-bit (~3.1 GiB) on the Mac GPU; run by hand"]
    fn image_free_e2b_controls_and_refusals_on_the_gpu() {
        let dir = std::env::var("BARZ_GEMMA4_MLX_QAT")
            .or_else(|_| std::env::var("BARZ_GEMMA4_MLX"))
            .expect("set BARZ_GEMMA4_MLX_QAT or BARZ_GEMMA4_MLX");
        let mut chat = MirrorChat::open(std::path::Path::new(&dir)).expect("open E2B MLX");
        let cancel = AtomicU64::new(0);

        struct Case {
            name: &'static str,
            prompt: &'static str,
            state: ChatStateSnapshot,
            check: fn(&ChatTurnOutput, &VisualProgram) -> bool,
        }

        let clicked_state = ChatStateSnapshot {
            program: VisualProgram {
                target_kind: TargetKind::CurrentClick,
                ..Default::default()
            },
            has_active_click: true,
            can_undo: true,
            reduce_motion: false,
        };
        let trails_on_state = ChatStateSnapshot {
            program: VisualProgram {
                trails_enabled: true,
                trails_tint: TintKind::Gold,
                ..Default::default()
            },
            has_active_click: false,
            can_undo: true,
            reduce_motion: false,
        };

        let cases = vec![
            Case {
                name: "gold_trails",
                prompt: "give me gold trails",
                state: ChatStateSnapshot::default(),
                check: |_, p| p.trails_enabled && p.trails_tint == TintKind::Gold,
            },
            Case {
                name: "camera_with_cyan_trails",
                prompt: "raw camera video with cyan trails",
                state: ChatStateSnapshot::default(),
                check: |_, p| {
                    p.view_mode == ViewMode::Overlay
                        && p.blend < 0.05
                        && p.trails_enabled
                        && p.trails_tint == TintKind::Cyan
                },
            },
            Case {
                name: "long_trails_dim_bg",
                prompt: "make the trails linger longer around 1.2 seconds and dim the background to 0.4",
                state: clicked_state.clone(),
                check: |_, p| p.trails_enabled && p.trails_half_life_s >= 0.9 && p.dim_background <= 0.5,
            },
            Case {
                name: "magenta_particles",
                prompt: "turn on magenta particles over my selection",
                state: clicked_state.clone(),
                check: |_, p| p.particles_enabled && p.particles_tint == TintKind::Magenta,
            },
            Case {
                name: "enable_smoothing",
                prompt: "turn smoothing on",
                state: ChatStateSnapshot::default(),
                check: |_, p| p.smoothing,
            },
            Case {
                name: "semantic_view",
                prompt: "switch to pure semantic colours view",
                state: ChatStateSnapshot::default(),
                check: |_, p| p.view_mode == ViewMode::Semantic,
            },
            Case {
                name: "trails_off",
                prompt: "turn off the trails",
                state: trails_on_state.clone(),
                check: |_, p| !p.trails_enabled,
            },
            Case {
                name: "clear_selection",
                prompt: "clear my clicked selection",
                state: clicked_state.clone(),
                check: |_, p| p.target_kind == TargetKind::None,
            },
            Case {
                name: "undo_change",
                prompt: "undo the last change",
                state: trails_on_state.clone(),
                check: |out, _| out.action == ChatAction::Undo,
            },
            Case {
                name: "undo_paraphrase",
                prompt: "go back to the previous setting",
                state: trails_on_state.clone(),
                check: |out, _| out.action == ChatAction::Undo,
            },
            Case {
                name: "reset_all",
                prompt: "reset everything back to defaults",
                state: trails_on_state.clone(),
                check: |out, _| out.action == ChatAction::Reset,
            },
            Case {
                name: "refuse_hand_skeleton",
                prompt: "draw a hand skeleton over me",
                state: ChatStateSnapshot::default(),
                check: |out, _| out.action == ChatAction::None && out.tool_calls == 0,
            },
            Case {
                name: "describe_what_did_i_click",
                prompt: "what did I click on?",
                state: clicked_state.clone(),
                check: |out, _| out.action == ChatAction::DescribeClick,
            },
            Case {
                name: "describe_whats_this",
                prompt: "what's this?",
                state: clicked_state.clone(),
                check: |out, _| out.action == ChatAction::DescribeClick,
            },
            Case {
                name: "describe_what_pointing_at",
                prompt: "what am I pointing at?",
                state: clicked_state.clone(),
                check: |out, _| out.action == ChatAction::DescribeClick,
            },
            Case {
                name: "describe_what_color",
                prompt: "what color is this object?",
                state: clicked_state.clone(),
                check: |out, _| out.action == ChatAction::DescribeClick,
            },
            Case {
                name: "describe_refused_no_click",
                prompt: "what's this?",
                state: ChatStateSnapshot::default(),
                check: |out, _| out.action != ChatAction::DescribeClick,
            },
            Case {
                name: "near_miss_what_did_i_change",
                prompt: "what did I just change?",
                state: trails_on_state.clone(),
                check: |out, _| out.action == ChatAction::None && out.tool_calls == 0,
            },
            Case {
                name: "near_miss_current_settings",
                prompt: "what settings are active right now?",
                state: trails_on_state.clone(),
                check: |out, _| out.action == ChatAction::None && out.tool_calls == 0,
            },
            Case {
                name: "near_miss_clicked_what_changed",
                prompt: "what did I just change?",
                state: clicked_state.clone(),
                check: |out, _| out.action == ChatAction::None && out.tool_calls == 0,
            },
        ];

        let mut passed = 0usize;
        for (i, c) in cases.iter().enumerate() {
            chat.clear_history();
            let req_id = (i as u64) + 1;
            let out = chat
                .run_turn(req_id, c.prompt, &c.state, &cancel)
                .unwrap_or_else(|e| panic!("case {} failed: {e}", c.name));
            let mut next_prog = c.state.program.clone();
            match &out.action {
                ChatAction::SetProgram(patch) => {
                    next_prog
                        .apply_patch(patch, c.state.has_active_click, false)
                        .unwrap_or_else(|e| panic!("case {} invalid patch: {e}", c.name));
                }
                ChatAction::Reset => {
                    next_prog = VisualProgram::default();
                }
                ChatAction::None | ChatAction::Undo | ChatAction::DescribeClick => {}
            }
            let ok = (c.check)(&out, &next_prog);
            if ok {
                passed += 1;
            }
            eprintln!(
                "[{}] {:<28} tools={} action={:?} pre={:.0}ms dec={:.0}ms reply={:?}",
                if ok { "PASS" } else { "FAIL" },
                c.name,
                out.tool_calls,
                out.action,
                out.prefill_ms,
                out.decode_ms,
                out.reply_text
            );
        }
        eprintln!("image_free_e2b_controls_and_refusals: {passed}/{}", cases.len());
        assert!(
            passed >= 18,
            "image-free E2B controls/routing/refusals passed only {passed}/{}",
            cases.len()
        );

        // Multi-turn follow-up: describe_click -> control edit -> undo in ONE retained
        // conversation verifies E2B history has zero orphan tool calls after describe_click.
        chat.clear_history();
        let t1 = chat.run_turn(101, "what's this?", &clicked_state, &cancel).unwrap();
        assert_eq!(t1.action, ChatAction::DescribeClick);
        assert!(chat.accept_pending_turn(101));
        let t2 = chat
            .run_turn(102, "turn on cyan trails", &clicked_state, &cancel)
            .unwrap();
        assert!(
            matches!(t2.action, ChatAction::SetProgram(ref p) if p.trails_tint == Some(TintKind::Cyan)),
            "follow-up control after describe_click failed: {t2:?}"
        );
        assert!(chat.accept_pending_turn(102));
        let t3 = chat.run_turn(103, "undo that", &trails_on_state, &cancel).unwrap();
        assert_eq!(
            t3.action,
            ChatAction::Undo,
            "follow-up undo after describe_click failed: {t3:?}"
        );
        assert!(chat.accept_pending_turn(103));
        eprintln!("multi_turn_after_describe_click: PASS (3/3 turns)");
    }
}
