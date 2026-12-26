//! Typed visualization program state, patch validation, and undo history
//! (`apps/mirror/core/src/program.rs`).
//!
//! Pure Rust with zero MLX, LiteRT, or camera dependencies so it compiles and tests on every
//! platform (macOS, Linux, iOS, Android). Acts as the mirror application's single source of
//! truth for all visual settings (view mode, blend, smoothing, target, background dim, trails,
//! and particles); both hand controls and future chat tools mutate it exclusively through
//! [`VisualProgram::apply_patch`].

use std::fmt;

/// Maximum number of undo entries retained in memory.
pub const MAX_UNDO_HISTORY: usize = 10;

/// Base view mode of the mirror display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum ViewMode {
    #[default]
    Overlay = 0,
    Semantic = 1,
    Camera = 2,
}

impl ViewMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ViewMode::Overlay => "overlay",
            ViewMode::Semantic => "semantic",
            ViewMode::Camera => "camera",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "overlay" => Some(ViewMode::Overlay),
            "semantic" => Some(ViewMode::Semantic),
            "camera" => Some(ViewMode::Camera),
            _ => None,
        }
    }

    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(ViewMode::Overlay),
            1 => Some(ViewMode::Semantic),
            2 => Some(ViewMode::Camera),
            _ => None,
        }
    }
}

/// How the active similarity target (if any) is selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum TargetKind {
    #[default]
    None = 0,
    CurrentClick = 1,
    Detected = 2,
}

impl TargetKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TargetKind::None => "none",
            TargetKind::CurrentClick => "current_click",
            TargetKind::Detected => "detected",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "none" => Some(TargetKind::None),
            "current_click" => Some(TargetKind::CurrentClick),
            "detected" => Some(TargetKind::Detected),
            _ => None,
        }
    }

    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(TargetKind::None),
            1 => Some(TargetKind::CurrentClick),
            2 => Some(TargetKind::Detected),
            _ => None,
        }
    }
}

/// Effect tint palette shared by Trails and Particles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum TintKind {
    #[default]
    Semantic = 0,
    Gold = 1,
    Cyan = 2,
    Magenta = 3,
    White = 4,
}

impl TintKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TintKind::Semantic => "semantic",
            TintKind::Gold => "gold",
            TintKind::Cyan => "cyan",
            TintKind::Magenta => "magenta",
            TintKind::White => "white",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "semantic" => Some(TintKind::Semantic),
            "gold" => Some(TintKind::Gold),
            "cyan" => Some(TintKind::Cyan),
            "magenta" => Some(TintKind::Magenta),
            "white" => Some(TintKind::White),
            _ => None,
        }
    }

    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(TintKind::Semantic),
            1 => Some(TintKind::Gold),
            2 => Some(TintKind::Cyan),
            3 => Some(TintKind::Magenta),
            4 => Some(TintKind::White),
            _ => None,
        }
    }

    /// RGB colour in `[0, 1]^3`, or `None` for `Semantic` (use each patch's own PCA colour).
    pub fn rgb(self) -> Option<[f32; 3]> {
        match self {
            TintKind::Semantic => None,
            TintKind::Gold => Some([1.0, 0.84, 0.30]),
            TintKind::Cyan => Some([0.32, 0.90, 1.0]),
            TintKind::Magenta => Some([1.0, 0.36, 0.84]),
            TintKind::White => Some([0.96, 0.96, 0.94]),
        }
    }
}

/// Typed visualization program: the mirror's single source of truth for display settings.
#[derive(Debug, Clone, PartialEq)]
pub struct VisualProgram {
    pub view_mode: ViewMode,
    pub blend: f32,
    pub smoothing: bool,
    pub target_kind: TargetKind,
    pub dim_background: f32,
    pub trails_enabled: bool,
    pub trails_half_life_s: f32,
    pub trails_intensity: f32,
    pub trails_tint: TintKind,
    pub particles_enabled: bool,
    pub particles_tint: TintKind,
    /// LiftFeat fine-detail gradient pull strength inside the clicked DINOv3 region (`0.0..=1.0`,
    /// default `0.0`). When `0.0`, LiftFeat detail does not run and particles behave identically
    /// to region-only mode.
    pub particle_detail_pull: f32,
    /// LiftFeat in-region motion carry strength (`0.0..=1.0`, default `0.0`). When `0.0`,
    /// LiftFeat keypoint matching does not run and particles behave identically to today.
    pub particle_motion_carry: f32,
}

impl Default for VisualProgram {
    fn default() -> Self {
        Self {
            view_mode: ViewMode::Overlay,
            blend: 0.55,
            smoothing: false,
            target_kind: TargetKind::None,
            dim_background: 0.70,
            trails_enabled: false,
            trails_half_life_s: 0.35,
            trails_intensity: 0.88,
            trails_tint: TintKind::Semantic,
            particles_enabled: false,
            particles_tint: TintKind::Semantic,
            particle_detail_pull: 0.0,
            particle_motion_carry: 0.0,
        }
    }
}

impl VisualProgram {
    /// Validates and applies `patch` onto a copy of `self`, auto-filling implied companion
    /// settings:
    /// - setting `trails_tint`, `trails_half_life_s`, or `trails_intensity` turns `trails_enabled`
    ///   on (unless `trails_enabled` was explicitly set to `false` with default trail values);
    /// - setting `particles_tint` turns `particles_enabled` on (with the same rule);
    /// - requesting `ViewMode::Camera` while enabling or configuring trails or particles
    ///   switches to `ViewMode::Overlay` at `blend = 0.0` so effects render over raw camera video.
    ///
    /// Returns descriptions of any auto-filled fields. On error, `self` is left untouched.
    pub fn apply_patch(
        &mut self,
        patch: &VisualProgramPatch,
        has_active_query: bool,
        has_detected_box: bool,
    ) -> Result<Vec<String>, ProgramError> {
        let mut next = self.clone();
        let mut filled_in: Vec<String> = Vec::new();

        if let Some(vm) = patch.view_mode {
            next.view_mode = vm;
        }
        if let Some(b) = patch.blend {
            if !b.is_finite() || !(0.0..=1.0).contains(&b) {
                return Err(ProgramError::InvalidValue(format!(
                    "blend must be within 0.0..=1.0, got {b}"
                )));
            }
            next.blend = b;
        }
        if let Some(sm) = patch.smoothing {
            next.smoothing = sm;
        }
        if let Some(tk) = patch.target_kind {
            next.target_kind = tk;
        }
        if let Some(dim) = patch.dim_background {
            if !dim.is_finite() || !(0.25..=1.0).contains(&dim) {
                return Err(ProgramError::InvalidValue(format!(
                    "dim_background must be within 0.25..=1.0, got {dim}"
                )));
            }
            next.dim_background = dim;
        }
        if let Some(te) = patch.trails_enabled {
            next.trails_enabled = te;
        }
        if let Some(hl) = patch.trails_half_life_s {
            if !hl.is_finite() || !(0.10..=2.0).contains(&hl) {
                return Err(ProgramError::InvalidValue(format!(
                    "trails_half_life_s must be within 0.10..=2.0 seconds, got {hl}"
                )));
            }
            next.trails_half_life_s = hl;
        }
        if let Some(ti) = patch.trails_intensity {
            if !ti.is_finite() || !(0.0..=1.0).contains(&ti) {
                return Err(ProgramError::InvalidValue(format!(
                    "trails_intensity must be within 0.0..=1.0, got {ti}"
                )));
            }
            next.trails_intensity = ti;
        }
        if let Some(tt) = patch.trails_tint {
            next.trails_tint = tt;
        }
        if let Some(pe) = patch.particles_enabled {
            next.particles_enabled = pe;
        }
        if let Some(pt) = patch.particles_tint {
            next.particles_tint = pt;
        }
        if let Some(dp) = patch.particle_detail_pull {
            if !dp.is_finite() || !(0.0..=1.0).contains(&dp) {
                return Err(ProgramError::InvalidValue(format!(
                    "particle_detail_pull must be within 0.0..=1.0, got {dp}"
                )));
            }
            next.particle_detail_pull = dp;
        }
        if let Some(mc) = patch.particle_motion_carry {
            if !mc.is_finite() || !(0.0..=1.0).contains(&mc) {
                return Err(ProgramError::InvalidValue(format!(
                    "particle_motion_carry must be within 0.0..=1.0, got {mc}"
                )));
            }
            next.particle_motion_carry = mc;
        }

        // Auto-fill implied companion fields instead of refusing recoverable omissions.
        let configures_trails =
            patch.trails_tint.is_some() || patch.trails_half_life_s.is_some() || patch.trails_intensity.is_some();
        let trails_reset_to_default = patch.trails_enabled == Some(false)
            && patch.trails_tint.is_none_or(|t| t == TintKind::Semantic)
            && patch.trails_half_life_s.is_none_or(|h| (h - 0.35).abs() < 1e-4)
            && patch.trails_intensity.is_none_or(|i| (i - 0.88).abs() < 1e-4);
        if configures_trails && !next.trails_enabled {
            if patch.trails_enabled == Some(false) {
                if !trails_reset_to_default {
                    return Err(ProgramError::InvalidCombination(
                        "trails_enabled=false conflicts with non-default trail settings".into(),
                    ));
                }
            } else {
                next.trails_enabled = true;
                filled_in.push("trails_enabled=true".into());
            }
        }

        let configures_particles = patch.particles_tint.is_some()
            || patch.particle_detail_pull.is_some_and(|v| v > 0.0)
            || patch.particle_motion_carry.is_some_and(|v| v > 0.0);
        let particles_reset_to_default = patch.particles_enabled == Some(false)
            && patch.particles_tint.is_none_or(|t| t == TintKind::Semantic)
            && patch.particle_detail_pull.is_none_or(|v| v.abs() < 1e-4)
            && patch.particle_motion_carry.is_none_or(|v| v.abs() < 1e-4);
        if configures_particles && !next.particles_enabled {
            if patch.particles_enabled == Some(false) {
                if !particles_reset_to_default {
                    return Err(ProgramError::InvalidCombination(
                        "particles_enabled=false conflicts with non-default particle settings".into(),
                    ));
                }
            } else {
                next.particles_enabled = true;
                filled_in.push("particles_enabled=true".into());
            }
        }

        // Convert Camera mode into Overlay(blend=0.0) ONLY when this patch itself turns an
        // effect on or configures one of its values — never on unrelated edits (like Smooth,
        // Blend, or turning an effect off) while Camera is selected.
        let enables_or_configures_effect = patch.trails_enabled == Some(true)
            || patch.particles_enabled == Some(true)
            || configures_trails
            || configures_particles;
        if next.view_mode == ViewMode::Camera
            && (next.trails_enabled || next.particles_enabled)
            && enables_or_configures_effect
        {
            next.view_mode = ViewMode::Overlay;
            next.blend = 0.0;
            filled_in.push("view_mode='overlay', blend=0.0 (effects over raw camera)".into());
        }

        match next.target_kind {
            TargetKind::None => {
                // Particles stay armed as a mode waiting for a click; nothing auto-disables them.
            }
            TargetKind::CurrentClick => {
                if !has_active_query {
                    return Err(ProgramError::InvalidCombination(
                        "target_kind='current_click' requires an active click selection".into(),
                    ));
                }
            }
            TargetKind::Detected => {
                if !has_detected_box && !has_active_query {
                    return Err(ProgramError::InvalidCombination(
                        "target_kind='detected' requires a detected region".into(),
                    ));
                }
            }
        }

        *self = next;
        Ok(filled_in)
    }
}

/// Identifies a single continuous scalar control for time-windowed undo coalescing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoalesceField {
    Blend,
    DimBackground,
    TrailsHalfLife,
    TrailsIntensity,
    ParticleDetailPull,
    ParticleMotionCarry,
}

/// Origin of a program mutation: controls whether consecutive edits to the same scalar slider
/// within `UNDO_COALESCE_WINDOW` coalesce into one undo entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditOrigin {
    /// Direct hand interaction (slider drag, toggle, picker). Single-scalar edits within
    /// `UNDO_COALESCE_WINDOW` coalesce into one undo step.
    Hand,
    /// Discrete chat/model command. Always creates its own undo entry and never coalesces with
    /// adjacent hand edits in either direction.
    Chat,
}

/// Validated, staged action emitted by a chat turn, committed atomically on the mirror engine
/// worker only if both the active request ID and submit-time `control_revision` still match.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum ChatAction {
    #[default]
    None,
    SetProgram(VisualProgramPatch),
    Undo,
    Reset,
    /// Explicit click-description handoff routed by E2B (`describe_click`), forwarding the
    /// user's verbatim question to the separate click describer worker on the pinned still.
    DescribeClick,
}

/// Optional flat patch applied to [`VisualProgram`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VisualProgramPatch {
    pub view_mode: Option<ViewMode>,
    pub blend: Option<f32>,
    pub smoothing: Option<bool>,
    pub target_kind: Option<TargetKind>,
    pub dim_background: Option<f32>,
    pub trails_enabled: Option<bool>,
    pub trails_half_life_s: Option<f32>,
    pub trails_intensity: Option<f32>,
    pub trails_tint: Option<TintKind>,
    pub particles_enabled: Option<bool>,
    pub particles_tint: Option<TintKind>,
    pub particle_detail_pull: Option<f32>,
    pub particle_motion_carry: Option<f32>,
}

impl VisualProgramPatch {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Merges any `Some(_)` fields from `other` into `self` (used when a single chat turn
    /// issues more than one `set_program` call so earlier fields are preserved).
    pub fn merge_from(&mut self, other: &VisualProgramPatch) {
        if other.view_mode.is_some() {
            self.view_mode = other.view_mode;
        }
        if other.blend.is_some() {
            self.blend = other.blend;
        }
        if other.smoothing.is_some() {
            self.smoothing = other.smoothing;
        }
        if other.target_kind.is_some() {
            self.target_kind = other.target_kind;
        }
        if other.dim_background.is_some() {
            self.dim_background = other.dim_background;
        }
        if other.trails_enabled.is_some() {
            self.trails_enabled = other.trails_enabled;
        }
        if other.trails_half_life_s.is_some() {
            self.trails_half_life_s = other.trails_half_life_s;
        }
        if other.trails_intensity.is_some() {
            self.trails_intensity = other.trails_intensity;
        }
        if other.trails_tint.is_some() {
            self.trails_tint = other.trails_tint;
        }
        if other.particles_enabled.is_some() {
            self.particles_enabled = other.particles_enabled;
        }
        if other.particles_tint.is_some() {
            self.particles_tint = other.particles_tint;
        }
        if other.particle_detail_pull.is_some() {
            self.particle_detail_pull = other.particle_detail_pull;
        }
        if other.particle_motion_carry.is_some() {
            self.particle_motion_carry = other.particle_motion_carry;
        }
    }

    /// Builds a patch setting every field explicitly to match `program`.
    pub fn from_program(program: &VisualProgram) -> Self {
        Self {
            view_mode: Some(program.view_mode),
            blend: Some(program.blend),
            smoothing: Some(program.smoothing),
            target_kind: Some(program.target_kind),
            dim_background: Some(program.dim_background),
            trails_enabled: Some(program.trails_enabled),
            trails_half_life_s: Some(program.trails_half_life_s),
            trails_intensity: Some(program.trails_intensity),
            trails_tint: Some(program.trails_tint),
            particles_enabled: Some(program.particles_enabled),
            particles_tint: Some(program.particles_tint),
            particle_detail_pull: Some(program.particle_detail_pull),
            particle_motion_carry: Some(program.particle_motion_carry),
        }
    }

    /// Returns `Some(field)` iff this patch sets strictly one continuous scalar field and
    /// leaves every other field `None` (eligible for Rust-side undo coalescing during drags or
    /// keyboard slider adjustments).
    pub fn single_scalar_field(&self) -> Option<CoalesceField> {
        if self.view_mode.is_some()
            || self.smoothing.is_some()
            || self.target_kind.is_some()
            || self.trails_enabled.is_some()
            || self.trails_tint.is_some()
            || self.particles_enabled.is_some()
            || self.particles_tint.is_some()
        {
            return None;
        }
        match (
            self.blend.is_some(),
            self.dim_background.is_some(),
            self.trails_half_life_s.is_some(),
            self.trails_intensity.is_some(),
            self.particle_detail_pull.is_some(),
            self.particle_motion_carry.is_some(),
        ) {
            (true, false, false, false, false, false) => Some(CoalesceField::Blend),
            (false, true, false, false, false, false) => Some(CoalesceField::DimBackground),
            (false, false, true, false, false, false) => Some(CoalesceField::TrailsHalfLife),
            (false, false, false, true, false, false) => Some(CoalesceField::TrailsIntensity),
            (false, false, false, false, true, false) => Some(CoalesceField::ParticleDetailPull),
            (false, false, false, false, false, true) => Some(CoalesceField::ParticleMotionCarry),
            _ => None,
        }
    }
}

/// Validation or commit failure returned to callers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProgramError {
    InvalidValue(String),
    InvalidCombination(String),
    StaleControlRevision { expected: u64, current: u64 },
    SupersededRequest { request_id: u64, active_request_id: u64 },
    Runtime(String),
}

impl fmt::Display for ProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProgramError::InvalidValue(m) | ProgramError::InvalidCombination(m) | ProgramError::Runtime(m) => {
                write!(f, "{m}")
            }
            ProgramError::StaleControlRevision { expected, current } => write!(
                f,
                "mirror state changed while request was running (expected revision {expected}, current {current})"
            ),
            ProgramError::SupersededRequest {
                request_id,
                active_request_id,
            } => write!(
                f,
                "chat request {request_id} was cancelled or superseded (active request {active_request_id})"
            ),
        }
    }
}

impl std::error::Error for ProgramError {}

/// One Undo snapshot restoring both the prior [`VisualProgram`] and the exact prior query
/// vector and click metadata.
#[derive(Debug, Clone)]
pub struct ProgramUndoEntry<Q> {
    pub program: VisualProgram,
    pub query: Option<Q>,
    pub selected_patch: Option<(usize, usize)>,
    pub selected_uv: Option<(f32, f32)>,
    pub click_id: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_v2_mirror_behavior() {
        let p = VisualProgram::default();
        assert_eq!(p.view_mode, ViewMode::Overlay);
        assert!((p.blend - 0.55).abs() < 1e-6);
        assert!(!p.smoothing);
        assert_eq!(p.target_kind, TargetKind::None);
        assert!((p.dim_background - 0.70).abs() < 1e-6);
        assert!(!p.trails_enabled);
        assert!((p.trails_half_life_s - 0.35).abs() < 1e-6);
        assert!((p.trails_intensity - 0.88).abs() < 1e-6);
        assert_eq!(p.trails_tint, TintKind::Semantic);
        assert!(!p.particles_enabled);
        assert_eq!(p.particles_tint, TintKind::Semantic);
    }

    #[test]
    fn patch_validation_autofill_and_range_rejection() {
        let mut p = VisualProgram::default();

        // Setting trails_tint auto-enables trails.
        let filled = p
            .apply_patch(
                &VisualProgramPatch {
                    trails_tint: Some(TintKind::Gold),
                    trails_half_life_s: Some(0.9),
                    ..Default::default()
                },
                false,
                false,
            )
            .unwrap();
        assert!(p.trails_enabled);
        assert_eq!(p.trails_tint, TintKind::Gold);
        assert!((p.trails_half_life_s - 0.9).abs() < 1e-6);
        assert!(!filled.is_empty());

        // Switching to Camera explicitly keeps Camera view mode (shader hides effects cleanly).
        p.apply_patch(
            &VisualProgramPatch {
                view_mode: Some(ViewMode::Camera),
                ..Default::default()
            },
            false,
            false,
        )
        .unwrap();
        assert_eq!(p.view_mode, ViewMode::Camera);

        // Requesting effects while in Camera mode converts to Overlay blend=0.0.
        let filled2 = p
            .apply_patch(
                &VisualProgramPatch {
                    trails_tint: Some(TintKind::Cyan),
                    ..Default::default()
                },
                false,
                false,
            )
            .unwrap();
        assert_eq!(p.view_mode, ViewMode::Overlay);
        assert!((p.blend - 0.0).abs() < 1e-6);
        assert_eq!(p.trails_tint, TintKind::Cyan);
        assert!(filled2.iter().any(|s| s.contains("blend=0.0")));

        // Out-of-range values leave state completely untouched.
        let snapshot = p.clone();
        assert!(matches!(
            p.apply_patch(
                &VisualProgramPatch {
                    blend: Some(1.5),
                    ..Default::default()
                },
                false,
                false,
            ),
            Err(ProgramError::InvalidValue(_))
        ));
        assert!(matches!(
            p.apply_patch(
                &VisualProgramPatch {
                    trails_half_life_s: Some(0.05),
                    ..Default::default()
                },
                false,
                false,
            ),
            Err(ProgramError::InvalidValue(_))
        ));
        assert!(matches!(
            p.apply_patch(
                &VisualProgramPatch {
                    dim_background: Some(0.10),
                    ..Default::default()
                },
                false,
                false,
            ),
            Err(ProgramError::InvalidValue(_))
        ));
        assert!(matches!(
            p.apply_patch(
                &VisualProgramPatch {
                    target_kind: Some(TargetKind::CurrentClick),
                    ..Default::default()
                },
                false,
                false,
            ),
            Err(ProgramError::InvalidCombination(_))
        ));
        assert_eq!(p, snapshot);
    }

    #[test]
    fn enum_u32_and_tint_rgb_roundtrip() {
        for (i, vm) in [ViewMode::Overlay, ViewMode::Semantic, ViewMode::Camera]
            .into_iter()
            .enumerate()
        {
            assert_eq!(ViewMode::from_u32(i as u32), Some(vm));
            assert_eq!(ViewMode::parse(vm.as_str()), Some(vm));
        }
        assert_eq!(ViewMode::from_u32(99), None);

        for (i, tk) in [TargetKind::None, TargetKind::CurrentClick, TargetKind::Detected]
            .into_iter()
            .enumerate()
        {
            assert_eq!(TargetKind::from_u32(i as u32), Some(tk));
            assert_eq!(TargetKind::parse(tk.as_str()), Some(tk));
        }
        assert_eq!(TargetKind::from_u32(99), None);

        for (i, t) in [
            TintKind::Semantic,
            TintKind::Gold,
            TintKind::Cyan,
            TintKind::Magenta,
            TintKind::White,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(TintKind::from_u32(i as u32), Some(t));
            assert_eq!(TintKind::parse(t.as_str()), Some(t));
            assert_eq!(t.rgb().is_some(), t != TintKind::Semantic);
        }
        assert_eq!(TintKind::from_u32(99), None);
    }

    #[test]
    fn hand_control_sequences_change_only_named_fields_and_explicit_fill_ins() {
        struct Step {
            label: &'static str,
            patch: VisualProgramPatch,
            expect_fill_ins: usize,
            expected: fn(&VisualProgram) -> VisualProgram,
        }

        // Sequence 1: Particles armed before clicking must survive Trails, Blend, Smooth, and Tint edits.
        let seq_particles_before_click = [
            Step {
                label: "tick Particles before click",
                patch: VisualProgramPatch {
                    particles_enabled: Some(true),
                    ..Default::default()
                },
                expect_fill_ins: 0,
                expected: |p| VisualProgram {
                    particles_enabled: true,
                    ..p.clone()
                },
            },
            Step {
                label: "pick Particle tint while Particles armed with no click",
                patch: VisualProgramPatch {
                    particles_tint: Some(TintKind::Cyan),
                    ..Default::default()
                },
                expect_fill_ins: 0,
                expected: |p| VisualProgram {
                    particles_tint: TintKind::Cyan,
                    ..p.clone()
                },
            },
            Step {
                label: "toggle Smooth while Particles armed with no click",
                patch: VisualProgramPatch {
                    smoothing: Some(true),
                    ..Default::default()
                },
                expect_fill_ins: 0,
                expected: |p| VisualProgram {
                    smoothing: true,
                    ..p.clone()
                },
            },
            Step {
                label: "tick Trails while Particles armed with no click",
                patch: VisualProgramPatch {
                    trails_enabled: Some(true),
                    ..Default::default()
                },
                expect_fill_ins: 0,
                expected: |p| VisualProgram {
                    trails_enabled: true,
                    ..p.clone()
                },
            },
            Step {
                label: "move Blend while Particles armed with no click",
                patch: VisualProgramPatch {
                    blend: Some(0.30),
                    ..Default::default()
                },
                expect_fill_ins: 0,
                expected: |p| VisualProgram {
                    blend: 0.30,
                    ..p.clone()
                },
            },
            Step {
                label: "explicitly clear target_kind=None still keeps Particles armed",
                patch: VisualProgramPatch {
                    target_kind: Some(TargetKind::None),
                    ..Default::default()
                },
                expect_fill_ins: 0,
                expected: |p| p.clone(),
            },
            Step {
                label: "explicit particles_enabled=false turns Particles off",
                patch: VisualProgramPatch {
                    particles_enabled: Some(false),
                    ..Default::default()
                },
                expect_fill_ins: 0,
                expected: |p| VisualProgram {
                    particles_enabled: false,
                    ..p.clone()
                },
            },
            Step {
                label: "pick Gold particle tint fills in particles_enabled=true and keeps it on",
                patch: VisualProgramPatch {
                    particles_tint: Some(TintKind::Gold),
                    ..Default::default()
                },
                expect_fill_ins: 1,
                expected: |p| VisualProgram {
                    particles_enabled: true,
                    particles_tint: TintKind::Gold,
                    ..p.clone()
                },
            },
        ];

        let mut prog = VisualProgram::default();
        for step in seq_particles_before_click {
            let expected = (step.expected)(&prog);
            let filled = prog.apply_patch(&step.patch, false, false).unwrap();
            assert_eq!(
                filled.len(),
                step.expect_fill_ins,
                "step {:?}: filled={filled:?}",
                step.label
            );
            assert_eq!(prog, expected, "step {:?} mutated unexpected fields", step.label);
        }

        // Sequence 2: Camera mode stays Camera on no-op patches, unrelated edits (Smooth), and
        // turning off one of two effects; preserves Blend; converts to Overlay(blend=0.0) ONLY
        // when enabling/configuring an effect.
        let seq_camera_mode = [
            Step {
                label: "switch to Camera with Trails and Particles on (keeps blend 0.30)",
                patch: VisualProgramPatch {
                    view_mode: Some(ViewMode::Camera),
                    ..Default::default()
                },
                expect_fill_ins: 0,
                expected: |p| VisualProgram {
                    view_mode: ViewMode::Camera,
                    ..p.clone()
                },
            },
            Step {
                label: "no-op empty patch in Camera mode stays Camera and keeps blend 0.30",
                patch: VisualProgramPatch::default(),
                expect_fill_ins: 0,
                expected: |p| p.clone(),
            },
            Step {
                label: "toggle Smooth off in Camera mode stays Camera and keeps blend 0.30",
                patch: VisualProgramPatch {
                    smoothing: Some(false),
                    ..Default::default()
                },
                expect_fill_ins: 0,
                expected: |p| VisualProgram {
                    smoothing: false,
                    ..p.clone()
                },
            },
            Step {
                label: "untick Trails while Particles on in Camera mode stays Camera and keeps blend",
                patch: VisualProgramPatch {
                    trails_enabled: Some(false),
                    ..Default::default()
                },
                expect_fill_ins: 0,
                expected: |p| VisualProgram {
                    trails_enabled: false,
                    ..p.clone()
                },
            },
            Step {
                label: "re-tick Trails in Camera mode converts to Overlay blend=0.0",
                patch: VisualProgramPatch {
                    trails_enabled: Some(true),
                    ..Default::default()
                },
                expect_fill_ins: 1,
                expected: |p| VisualProgram {
                    view_mode: ViewMode::Overlay,
                    blend: 0.0,
                    trails_enabled: true,
                    ..p.clone()
                },
            },
        ];

        for step in seq_camera_mode {
            let expected = (step.expected)(&prog);
            let filled = prog.apply_patch(&step.patch, false, false).unwrap();
            assert_eq!(
                filled.len(),
                step.expect_fill_ins,
                "step {:?}: filled={filled:?}",
                step.label
            );
            assert_eq!(prog, expected, "step {:?} mutated unexpected fields", step.label);
        }
    }

    #[test]
    fn particle_detail_pull_validation_autofill_and_coalescing() {
        let mut prog = VisualProgram::default();
        assert_eq!(prog.particle_detail_pull, 0.0);

        // Out-of-range and non-finite values fail without mutating state.
        for bad in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
            let patch = VisualProgramPatch {
                particle_detail_pull: Some(bad),
                ..Default::default()
            };
            assert!(prog.apply_patch(&patch, false, false).is_err());
            assert_eq!(prog, VisualProgram::default());
        }

        // Single scalar patch reports ParticleDetailPull for undo coalescing.
        let scalar = VisualProgramPatch {
            particle_detail_pull: Some(0.5),
            ..Default::default()
        };
        assert_eq!(scalar.single_scalar_field(), Some(CoalesceField::ParticleDetailPull));

        // Setting detail pull > 0 auto-enables particles; in Camera mode also switches to Overlay(0).
        prog.view_mode = ViewMode::Camera;
        let filled = prog.apply_patch(&scalar, false, false).unwrap();
        assert!(prog.particles_enabled);
        assert_eq!(prog.particle_detail_pull, 0.5);
        assert_eq!(prog.view_mode, ViewMode::Overlay);
        assert_eq!(prog.blend, 0.0);
        assert_eq!(filled.len(), 2);

        // Setting detail pull back to 0.0 keeps particles enabled and does not conflict with disabling particles.
        let zero_off = VisualProgramPatch {
            particles_enabled: Some(false),
            particle_detail_pull: Some(0.0),
            ..Default::default()
        };
        assert!(prog.apply_patch(&zero_off, false, false).unwrap().is_empty());
        assert!(!prog.particles_enabled);
        assert_eq!(prog.particle_detail_pull, 0.0);

        // Explicitly disabling particles while requesting non-zero detail pull is rejected.
        let conflict = VisualProgramPatch {
            particles_enabled: Some(false),
            particle_detail_pull: Some(0.4),
            ..Default::default()
        };
        assert!(matches!(
            prog.apply_patch(&conflict, false, false),
            Err(ProgramError::InvalidCombination(_))
        ));
    }
}
