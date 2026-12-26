//! C ABI for the Mac front-camera DINOv3 mirror (`include/barz_mirror.h`).
//!
//! Single-threaded per handle; catches panics at the boundary so no unwind ever crosses into
//! Swift. Compiles cleanly on non-macOS targets (returning NULL on `barz_mirror_open`) so the
//! whole workspace builds on Linux, iOS, and Android without pulling in MLX.

use crate::describe::DescribeModelKind;
use crate::memory;
use crate::program::{TargetKind, TintKind, ViewMode};
use crate::state::{DisplayTransform, FitMode, PATCH_SIZE, TARGET_PATCHES, target_pixel_size};
use std::ffi::{CStr, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_os = "macos")]
use crate::chat::{ChatError, ChatStateSnapshot, MirrorChat};
#[cfg(target_os = "macos")]
use crate::describe::{DescribeError, MirrorDescriber};
#[cfg(target_os = "macos")]
use crate::detail::LiftFeatDetailEngine;
#[cfg(target_os = "macos")]
use crate::engine::MirrorEngine;
#[cfg(target_os = "macos")]
use crate::motion::SimMaskRef;
#[cfg(target_os = "macos")]
use crate::program::{ChatAction, ProgramError, VisualProgram, VisualProgramPatch};
#[cfg(target_os = "macos")]
use crate::state::{Overlay, SelectOutcome};

pub const BARZ_MIRROR_SELECT_APPLIED: i32 = 0;
pub const BARZ_MIRROR_SELECT_STALE_FRAME: i32 = 1;
pub const BARZ_MIRROR_SELECT_NO_FRAME: i32 = 2;
pub const BARZ_MIRROR_SELECT_OUT_OF_BOUNDS: i32 = 3;
pub const BARZ_MIRROR_SELECT_ERROR: i32 = -1;

pub const BARZ_MIRROR_FIT: i32 = 0;
pub const BARZ_MIRROR_FILL: i32 = 1;

pub const BARZ_MIRROR_VIEW_OVERLAY: u32 = ViewMode::Overlay as u32;
pub const BARZ_MIRROR_VIEW_SEMANTIC: u32 = ViewMode::Semantic as u32;
pub const BARZ_MIRROR_VIEW_CAMERA: u32 = ViewMode::Camera as u32;

pub const BARZ_MIRROR_TARGET_NONE: u32 = TargetKind::None as u32;
pub const BARZ_MIRROR_TARGET_CURRENT_CLICK: u32 = TargetKind::CurrentClick as u32;
pub const BARZ_MIRROR_TARGET_DETECTED: u32 = TargetKind::Detected as u32;

pub const BARZ_MIRROR_TINT_SEMANTIC: u32 = TintKind::Semantic as u32;
pub const BARZ_MIRROR_TINT_GOLD: u32 = TintKind::Gold as u32;
pub const BARZ_MIRROR_TINT_CYAN: u32 = TintKind::Cyan as u32;
pub const BARZ_MIRROR_TINT_MAGENTA: u32 = TintKind::Magenta as u32;
pub const BARZ_MIRROR_TINT_WHITE: u32 = TintKind::White as u32;

pub const BARZ_MIRROR_CHAT_ACTION_NONE: u32 = 0;
pub const BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM: u32 = 1;
pub const BARZ_MIRROR_CHAT_ACTION_UNDO: u32 = 2;
pub const BARZ_MIRROR_CHAT_ACTION_RESET: u32 = 3;
pub const BARZ_MIRROR_CHAT_ACTION_DESCRIBE_CLICK: u32 = 4;

pub const BARZ_MIRROR_DESCRIBE_MODEL_OFF: u32 = 0;
pub const BARZ_MIRROR_DESCRIBE_MODEL_QWEN4_4BIT: u32 = 1;
pub const BARZ_MIRROR_DESCRIBE_MODEL_GEMMA4_12B_8BIT: u32 = 2;

pub const BARZ_MIRROR_DESCRIBE_OK: i32 = 0;
pub const BARZ_MIRROR_DESCRIBE_CANCELLED: i32 = 1;
pub const BARZ_MIRROR_DESCRIBE_QUESTION_TOO_LONG: i32 = 2;
pub const BARZ_MIRROR_DESCRIBE_ERROR: i32 = -1;

pub const BARZ_MIRROR_CHAT_COMMIT_APPLIED: i32 = 0;
pub const BARZ_MIRROR_CHAT_COMMIT_SUPERSEDED: i32 = 1;
pub const BARZ_MIRROR_CHAT_COMMIT_STALE_REVISION: i32 = 2;
pub const BARZ_MIRROR_CHAT_COMMIT_ERROR: i32 = -1;

pub const BARZ_MIRROR_CHAT_TURN_OK: i32 = 0;
pub const BARZ_MIRROR_CHAT_TURN_CANCELLED: i32 = 1;
pub const BARZ_MIRROR_CHAT_TURN_ERROR: i32 = -1;

/// C-layout program snapshot matching `BarzMirrorProgram` in `include/barz_mirror.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BarzMirrorProgram {
    pub control_revision: u64,
    pub view_mode: u32,
    pub blend: f32,
    pub smoothing: bool,
    pub target_kind: u32,
    pub dim_background: f32,
    pub trails_enabled: bool,
    pub trails_half_life_s: f32,
    pub trails_intensity: f32,
    pub trails_tint: u32,
    pub particles_enabled: bool,
    pub particles_tint: u32,
    pub particle_detail_pull: f32,
    pub particle_motion_carry: f32,
    pub can_undo: bool,
    pub undo_depth: u32,
}

/// C-layout optional patch matching `BarzMirrorProgramPatch` in `include/barz_mirror.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarzMirrorProgramPatch {
    pub has_view_mode: bool,
    pub view_mode: u32,
    pub has_blend: bool,
    pub blend: f32,
    pub has_smoothing: bool,
    pub smoothing: bool,
    pub has_target_kind: bool,
    pub target_kind: u32,
    pub has_dim_background: bool,
    pub dim_background: f32,
    pub has_trails_enabled: bool,
    pub trails_enabled: bool,
    pub has_trails_half_life_s: bool,
    pub trails_half_life_s: f32,
    pub has_trails_intensity: bool,
    pub trails_intensity: f32,
    pub has_trails_tint: bool,
    pub trails_tint: u32,
    pub has_particles_enabled: bool,
    pub particles_enabled: bool,
    pub has_particles_tint: bool,
    pub particles_tint: u32,
    pub has_particle_detail_pull: bool,
    pub particle_detail_pull: f32,
    pub has_particle_motion_carry: bool,
    pub particle_motion_carry: f32,
}

#[cfg(target_os = "macos")]
impl BarzMirrorProgramPatch {
    fn from_rust(patch: &VisualProgramPatch) -> Self {
        Self {
            has_view_mode: patch.view_mode.is_some(),
            view_mode: patch.view_mode.map_or(0, |v| v as u32),
            has_blend: patch.blend.is_some(),
            blend: patch.blend.unwrap_or(0.0),
            has_smoothing: patch.smoothing.is_some(),
            smoothing: patch.smoothing.unwrap_or(false),
            has_target_kind: patch.target_kind.is_some(),
            target_kind: patch.target_kind.map_or(0, |t| t as u32),
            has_dim_background: patch.dim_background.is_some(),
            dim_background: patch.dim_background.unwrap_or(0.0),
            has_trails_enabled: patch.trails_enabled.is_some(),
            trails_enabled: patch.trails_enabled.unwrap_or(false),
            has_trails_half_life_s: patch.trails_half_life_s.is_some(),
            trails_half_life_s: patch.trails_half_life_s.unwrap_or(0.0),
            has_trails_intensity: patch.trails_intensity.is_some(),
            trails_intensity: patch.trails_intensity.unwrap_or(0.0),
            has_trails_tint: patch.trails_tint.is_some(),
            trails_tint: patch.trails_tint.map_or(0, |t| t as u32),
            has_particles_enabled: patch.particles_enabled.is_some(),
            particles_enabled: patch.particles_enabled.unwrap_or(false),
            has_particles_tint: patch.particles_tint.is_some(),
            particles_tint: patch.particles_tint.map_or(0, |t| t as u32),
            has_particle_detail_pull: patch.particle_detail_pull.is_some(),
            particle_detail_pull: patch.particle_detail_pull.unwrap_or(0.0),
            has_particle_motion_carry: patch.particle_motion_carry.is_some(),
            particle_motion_carry: patch.particle_motion_carry.unwrap_or(0.0),
        }
    }

    fn to_rust(self) -> Result<VisualProgramPatch, String> {
        let view_mode = if self.has_view_mode {
            Some(ViewMode::from_u32(self.view_mode).ok_or_else(|| format!("invalid view_mode {}", self.view_mode))?)
        } else {
            None
        };
        let target_kind = if self.has_target_kind {
            Some(
                TargetKind::from_u32(self.target_kind)
                    .ok_or_else(|| format!("invalid target_kind {}", self.target_kind))?,
            )
        } else {
            None
        };
        let trails_tint = if self.has_trails_tint {
            Some(
                TintKind::from_u32(self.trails_tint)
                    .ok_or_else(|| format!("invalid trails_tint {}", self.trails_tint))?,
            )
        } else {
            None
        };
        let particles_tint = if self.has_particles_tint {
            Some(
                TintKind::from_u32(self.particles_tint)
                    .ok_or_else(|| format!("invalid particles_tint {}", self.particles_tint))?,
            )
        } else {
            None
        };
        Ok(VisualProgramPatch {
            view_mode,
            blend: self.has_blend.then_some(self.blend),
            smoothing: self.has_smoothing.then_some(self.smoothing),
            target_kind,
            dim_background: self.has_dim_background.then_some(self.dim_background),
            trails_enabled: self.has_trails_enabled.then_some(self.trails_enabled),
            trails_half_life_s: self.has_trails_half_life_s.then_some(self.trails_half_life_s),
            trails_intensity: self.has_trails_intensity.then_some(self.trails_intensity),
            trails_tint,
            particles_enabled: self.has_particles_enabled.then_some(self.particles_enabled),
            particles_tint,
            particle_detail_pull: self.has_particle_detail_pull.then_some(self.particle_detail_pull),
            particle_motion_carry: self.has_particle_motion_carry.then_some(self.particle_motion_carry),
        })
    }
}

/// C-layout chat request snapshot matching `BarzMirrorChatSnapshot` in `include/barz_mirror.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BarzMirrorChatSnapshot {
    pub request_id: u64,
    pub submit_revision: u64,
    pub active_click_id: u64,
    pub program: BarzMirrorProgram,
    pub has_active_click: bool,
    pub can_undo: bool,
    pub reduce_motion: bool,
}

/// C-layout staged chat action matching `BarzMirrorChatAction` in `include/barz_mirror.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarzMirrorChatAction {
    pub kind: u32,
    pub patch: BarzMirrorProgramPatch,
}

#[cfg(target_os = "macos")]
impl BarzMirrorChatAction {
    fn from_rust(action: &ChatAction) -> Self {
        match action {
            ChatAction::None => Self {
                kind: BARZ_MIRROR_CHAT_ACTION_NONE,
                patch: BarzMirrorProgramPatch::default(),
            },
            ChatAction::SetProgram(p) => Self {
                kind: BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM,
                patch: BarzMirrorProgramPatch::from_rust(p),
            },
            ChatAction::Undo => Self {
                kind: BARZ_MIRROR_CHAT_ACTION_UNDO,
                patch: BarzMirrorProgramPatch::default(),
            },
            ChatAction::Reset => Self {
                kind: BARZ_MIRROR_CHAT_ACTION_RESET,
                patch: BarzMirrorProgramPatch::default(),
            },
            ChatAction::DescribeClick => Self {
                kind: BARZ_MIRROR_CHAT_ACTION_DESCRIBE_CLICK,
                patch: BarzMirrorProgramPatch::default(),
            },
        }
    }

    fn to_rust(self) -> Result<ChatAction, String> {
        match self.kind {
            BARZ_MIRROR_CHAT_ACTION_NONE => Ok(ChatAction::None),
            BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM => Ok(ChatAction::SetProgram(self.patch.to_rust()?)),
            BARZ_MIRROR_CHAT_ACTION_UNDO => Ok(ChatAction::Undo),
            BARZ_MIRROR_CHAT_ACTION_RESET => Ok(ChatAction::Reset),
            BARZ_MIRROR_CHAT_ACTION_DESCRIBE_CLICK => Ok(ChatAction::DescribeClick),
            other => Err(format!("invalid chat action kind {other}")),
        }
    }
}

/// C-layout chat turn result matching `BarzMirrorChatTurnResult` in `include/barz_mirror.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarzMirrorChatTurnResult {
    pub request_id: u64,
    pub action: BarzMirrorChatAction,
    pub tool_calls: u32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

#[cfg(target_os = "macos")]
impl BarzMirrorProgram {
    fn to_rust_program(self) -> Result<VisualProgram, String> {
        Ok(VisualProgram {
            view_mode: ViewMode::from_u32(self.view_mode)
                .ok_or_else(|| format!("invalid view_mode {}", self.view_mode))?,
            blend: self.blend,
            smoothing: self.smoothing,
            target_kind: TargetKind::from_u32(self.target_kind)
                .ok_or_else(|| format!("invalid target_kind {}", self.target_kind))?,
            dim_background: self.dim_background,
            trails_enabled: self.trails_enabled,
            trails_half_life_s: self.trails_half_life_s,
            trails_intensity: self.trails_intensity,
            trails_tint: TintKind::from_u32(self.trails_tint)
                .ok_or_else(|| format!("invalid trails_tint {}", self.trails_tint))?,
            particles_enabled: self.particles_enabled,
            particles_tint: TintKind::from_u32(self.particles_tint)
                .ok_or_else(|| format!("invalid particles_tint {}", self.particles_tint))?,
            particle_detail_pull: self.particle_detail_pull,
            particle_motion_carry: self.particle_motion_carry,
        })
    }
}

/// C-layout overlay descriptor matching `BarzMirrorOverlay` in `include/barz_mirror.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BarzMirrorOverlay {
    pub frame_id: u64,
    pub capture_ns: u64,
    pub effect_generation: u64,
    pub src_width: usize,
    pub src_height: usize,
    pub height_patches: usize,
    pub width_patches: usize,
    pub mirrored: bool,
    pub basis_ready: bool,
    pub has_query: bool,
    pub has_feature_change: bool,
    pub selected_py: usize,
    pub selected_px: usize,
    pub selected_u: f32,
    pub selected_v: f32,
    pub peak_py: usize,
    pub peak_px: usize,
    pub peak_sim: f32,
    pub model_ms: f64,
    pub rgb: *const u8,
    pub rgb_len: usize,
    pub similarity: *const u8,
    pub similarity_len: usize,
    pub feature_change: *const u8,
    pub feature_change_len: usize,
}

/// Opaque handle exposed to Swift/C for the DINOv3 mirror engine.
#[derive(Debug)]
pub struct BarzMirror {
    #[cfg(target_os = "macos")]
    engine: MirrorEngine,
}

/// C-layout detail field descriptor matching `BarzMirrorDetailField` in `include/barz_mirror.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BarzMirrorDetailField {
    pub frame_id: u64,
    pub capture_ns: u64,
    pub src_width: usize,
    pub src_height: usize,
    pub field_w: usize,
    pub field_h: usize,
    pub model_ms: f64,
    pub grad_xy: *const f32,
    pub grad_xy_len: usize,
}

/// C-layout borrowed DINOv3 similarity mask matching `BarzMirrorSimMask` in `include/barz_mirror.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BarzMirrorSimMask {
    pub width_patches: usize,
    pub height_patches: usize,
    pub capture_ns: u64,
    pub effect_generation: u64,
    pub similarity: *const u8,
    pub similarity_len: usize,
}

/// C-layout composable motion step matching `BarzMirrorMotionStep` in `include/barz_mirror.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarzMirrorMotionStep {
    pub frame_id: u64,
    pub prev_capture_ns: u64,
    pub capture_ns: u64,
    pub effect_generation: u64,
    pub track_id: u64,
    pub motion_seq: u64,
    pub step_du: f32,
    pub step_dv: f32,
    pub cum_du: f64,
    pub cum_dv: f64,
    pub inliers: u32,
    pub region_matches: u32,
    pub emitted: bool,
    pub motion_ms: f64,
}

/// Opaque handle exposed to Swift/C for the LiftFeat detail worker (single OS thread).
#[derive(Debug)]
pub struct BarzMirrorDetail {
    #[cfg(target_os = "macos")]
    engine: LiftFeatDetailEngine,
}

/// C-layout pinned click still descriptor matching `BarzMirrorPinnedStill` in
/// `include/barz_mirror.h`. `rgb` borrows the engine's buffer until the next call on `mirror`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BarzMirrorPinnedStill {
    pub click_id: u64,
    pub frame_id: u64,
    pub u: f32,
    pub v: f32,
    pub width: usize,
    pub height: usize,
    pub rgb: *const u8,
    pub rgb_len: usize,
}

/// C-layout click description timing & metadata matching `BarzMirrorDescribeResult` in
/// `include/barz_mirror.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarzMirrorDescribeResult {
    pub model_kind: u32,
    pub truncated: bool,
    pub vision_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub image_tokens: u32,
    pub answer_tokens: u32,
}

/// Opaque handle exposed to Swift/C for the dedicated click describer worker (single OS thread).
#[derive(Debug)]
pub struct BarzMirrorDescribe {
    #[cfg(target_os = "macos")]
    describer: MirrorDescriber,
}

/// Opaque handle exposed to Swift/C for the Gemma 4 E2B chat worker (single OS thread).
#[derive(Debug)]
pub struct BarzMirrorChat {
    #[cfg(target_os = "macos")]
    chat: MirrorChat,
}

/// Thread-safe monotonic cancellation threshold exposed to Swift/C.
#[derive(Debug)]
pub struct BarzMirrorChatCancel {
    cancelled_up_to: AtomicU64,
}

fn write_error(err_buf: *mut c_char, err_cap: usize, msg: &str) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_cap - 1);
    // SAFETY: caller guarantees `err_buf` is writable for `err_cap` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf.cast::<u8>(), n);
        *err_buf.add(n) = 0;
    }
}

#[cfg(target_os = "macos")]
fn fill_program(engine: &MirrorEngine, out: *mut BarzMirrorProgram) {
    if out.is_null() {
        return;
    }
    let p = engine.program();
    let val = BarzMirrorProgram {
        control_revision: engine.control_revision(),
        view_mode: p.view_mode as u32,
        blend: p.blend,
        smoothing: p.smoothing,
        target_kind: p.target_kind as u32,
        dim_background: p.dim_background,
        trails_enabled: p.trails_enabled,
        trails_half_life_s: p.trails_half_life_s,
        trails_intensity: p.trails_intensity,
        trails_tint: p.trails_tint as u32,
        particles_enabled: p.particles_enabled,
        particles_tint: p.particles_tint as u32,
        particle_detail_pull: p.particle_detail_pull,
        particle_motion_carry: p.particle_motion_carry,
        can_undo: engine.can_undo(),
        undo_depth: engine.undo_depth() as u32,
    };
    // SAFETY: caller guarantees `out` is valid and aligned.
    unsafe { out.write(val) };
}

#[cfg(target_os = "macos")]
fn fill_overlay(ov: &Overlay, out: *mut BarzMirrorOverlay) {
    if out.is_null() {
        return;
    }
    let (selected_py, selected_px) = ov.selected_patch.unwrap_or((0, 0));
    let (selected_u, selected_v) = ov.selected_uv.unwrap_or((0.5, 0.5));
    let (peak_py, peak_px) = ov.peak_patch.unwrap_or((0, 0));
    let (sim_ptr, sim_len) = if ov.similarity.is_empty() {
        (ptr::null(), 0)
    } else {
        (ov.similarity.as_ptr(), ov.similarity.len())
    };
    let (change_ptr, change_len) = if ov.feature_change.is_empty() {
        (ptr::null(), 0)
    } else {
        (ov.feature_change.as_ptr(), ov.feature_change.len())
    };
    let val = BarzMirrorOverlay {
        frame_id: ov.frame_id,
        capture_ns: ov.capture_ns,
        effect_generation: ov.effect_generation,
        src_width: ov.src_width,
        src_height: ov.src_height,
        height_patches: ov.height_patches,
        width_patches: ov.width_patches,
        mirrored: ov.mirrored,
        basis_ready: ov.basis_ready,
        has_query: ov.has_query,
        has_feature_change: ov.has_feature_change,
        selected_py,
        selected_px,
        selected_u,
        selected_v,
        peak_py,
        peak_px,
        peak_sim: ov.peak_sim,
        model_ms: ov.model_ms,
        rgb: ov.rgb.as_ptr(),
        rgb_len: ov.rgb.len(),
        similarity: sim_ptr,
        similarity_len: sim_len,
        feature_change: change_ptr,
        feature_change_len: change_len,
    };
    // SAFETY: caller guarantees `out` is valid and aligned.
    unsafe { out.write(val) };
}

/// Opens a `BarzMirror` from `weights_dir` (macOS MLX).
///
/// # Safety
/// `weights_dir` is a NUL-terminated UTF-8 path; `err_buf`, if non-null, is writable for
/// `err_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_open(
    weights_dir: *const c_char,
    use_fp16: bool,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut BarzMirror {
    catch_unwind(AssertUnwindSafe(|| {
        if weights_dir.is_null() {
            write_error(err_buf, err_cap, "weights_dir is null");
            return ptr::null_mut();
        }
        // SAFETY: caller guarantees NUL-terminated string.
        let Ok(path) = unsafe { CStr::from_ptr(weights_dir) }.to_str() else {
            write_error(err_buf, err_cap, "weights_dir is not valid UTF-8");
            return ptr::null_mut();
        };
        #[cfg(target_os = "macos")]
        {
            match MirrorEngine::open(std::path::Path::new(path), use_fp16) {
                Ok(engine) => Box::into_raw(Box::new(BarzMirror { engine })),
                Err(e) => {
                    write_error(err_buf, err_cap, &e.to_string());
                    ptr::null_mut()
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (path, use_fp16);
            write_error(err_buf, err_cap, "BarzMirror requires MLX on macOS");
            ptr::null_mut()
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_open");
        ptr::null_mut()
    })
}

/// Closes a handle returned by [`barz_mirror_open`].
///
/// # Safety
/// `mirror` must be null or a live handle not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_close(mirror: *mut BarzMirror) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !mirror.is_null() {
            // SAFETY: caller relinquishes ownership of the boxed handle.
            drop(unsafe { Box::from_raw(mirror) });
        }
    }));
}

/// Writes the aspect-preserving target `(width, height)` in pixels (~1,024 patches).
///
/// # Safety
/// `out_width` and `out_height` must be null or valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_target_size(
    src_width: usize,
    src_height: usize,
    out_width: *mut usize,
    out_height: *mut usize,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let (h, w) = target_pixel_size(src_height, src_width, PATCH_SIZE, TARGET_PATCHES);
        if !out_width.is_null() {
            // SAFETY: checked non-null; caller guarantees writable.
            unsafe { *out_width = w };
        }
        if !out_height.is_null() {
            // SAFETY: checked non-null; caller guarantees writable.
            unsafe { *out_height = h };
        }
    }));
}

/// Maps a view point `(x, y)` to normalized source-image `(u, v)`.
///
/// # Safety
/// `out_u` and `out_v` must be non-null writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn barz_mirror_view_to_uv(
    view_width: f64,
    view_height: f64,
    img_width: f64,
    img_height: f64,
    mirrored: bool,
    fit_mode: i32,
    x: f64,
    y: f64,
    out_u: *mut f32,
    out_v: *mut f32,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if out_u.is_null() || out_v.is_null() {
            return false;
        }
        let fit_mode = match fit_mode {
            BARZ_MIRROR_FILL => FitMode::Fill,
            _ => FitMode::Fit,
        };
        let t = DisplayTransform {
            view_width,
            view_height,
            img_width,
            img_height,
            mirrored,
            fit_mode,
        };
        match t.view_to_uv(x, y) {
            Some((u, v)) => {
                // SAFETY: checked non-null; caller guarantees writable.
                unsafe {
                    *out_u = u;
                    *out_v = v;
                }
                true
            }
            None => false,
        }
    }))
    .unwrap_or(false)
}

/// Processes one RGB8 frame on the engine's serial worker thread.
///
/// # Safety
/// `mirror` is a live handle; `rgb` points to `width * height * 3` readable bytes;
/// `out_overlay` is a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn barz_mirror_step(
    mirror: *mut BarzMirror,
    frame_id: u64,
    capture_ns: u64,
    rgb: *const u8,
    width: usize,
    height: usize,
    src_width: usize,
    src_height: usize,
    mirrored: bool,
    out_overlay: *mut BarzMirrorOverlay,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_mut() }) else {
                return false;
            };
            if rgb.is_null() || out_overlay.is_null() {
                return false;
            }
            let Some(len) = width.checked_mul(height).and_then(|n| n.checked_mul(3)) else {
                return false;
            };
            // SAFETY: caller guarantees `rgb` holds `len` readable bytes.
            let pixels = unsafe { std::slice::from_raw_parts(rgb, len) };
            match mirror.engine.step(
                frame_id, capture_ns, pixels, width, height, src_width, src_height, mirrored,
            ) {
                Ok(ov) => {
                    fill_overlay(ov, out_overlay);
                    true
                }
                Err(_) => false,
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (
                mirror,
                frame_id,
                capture_ns,
                rgb,
                width,
                height,
                src_width,
                src_height,
                mirrored,
                out_overlay,
            );
            false
        }
    }))
    .unwrap_or(false)
}

/// Selects the patch at normalized `(u, v)` on `expected_frame_id`.
///
/// # Safety
/// `mirror` is a live handle; `out_overlay` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_select(
    mirror: *mut BarzMirror,
    expected_frame_id: u64,
    u: f32,
    v: f32,
    out_overlay: *mut BarzMirrorOverlay,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_mut() }) else {
                return BARZ_MIRROR_SELECT_ERROR;
            };
            match mirror.engine.select(expected_frame_id, u, v) {
                Ok(SelectOutcome::Applied(_)) => {
                    if let Some(ov) = mirror.engine.last_overlay() {
                        fill_overlay(ov, out_overlay);
                    }
                    BARZ_MIRROR_SELECT_APPLIED
                }
                Ok(SelectOutcome::StaleFrame { .. }) => BARZ_MIRROR_SELECT_STALE_FRAME,
                Ok(SelectOutcome::NoFrame) => BARZ_MIRROR_SELECT_NO_FRAME,
                Ok(SelectOutcome::OutOfBounds) => BARZ_MIRROR_SELECT_OUT_OF_BOUNDS,
                Err(_) => BARZ_MIRROR_SELECT_ERROR,
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mirror, expected_frame_id, u, v, out_overlay);
            BARZ_MIRROR_SELECT_ERROR
        }
    }))
    .unwrap_or(BARZ_MIRROR_SELECT_ERROR)
}

/// Clears any active click selection.
///
/// # Safety
/// `mirror` is a live handle; `out_overlay` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_clear_selection(
    mirror: *mut BarzMirror,
    out_overlay: *mut BarzMirrorOverlay,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_mut() }) else {
                return false;
            };
            if let Some(ov) = mirror.engine.clear_selection() {
                fill_overlay(ov, out_overlay);
                true
            } else {
                false
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mirror, out_overlay);
            false
        }
    }))
    .unwrap_or(false)
}

/// Resets the locked semantic colour basis (and colour EMA history).
///
/// # Safety
/// `mirror` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_reset_basis(mirror: *mut BarzMirror) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        if let Some(mirror) = unsafe { mirror.as_mut() } {
            mirror.engine.reset_basis();
        }
        #[cfg(not(target_os = "macos"))]
        let _ = mirror;
    }));
}

/// Writes the RGB colour in `[0, 1]^3` for `tint_kind` and returns `true` for named tints,
/// or `false` for `BARZ_MIRROR_TINT_SEMANTIC` / unknown values.
///
/// # Safety
/// `out_r`, `out_g`, and `out_b` must be null or valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_tint_rgb(
    tint_kind: u32,
    out_r: *mut f32,
    out_g: *mut f32,
    out_b: *mut f32,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        let Some([r, g, b]) = TintKind::from_u32(tint_kind).and_then(TintKind::rgb) else {
            return false;
        };
        if !out_r.is_null() {
            unsafe { *out_r = r };
        }
        if !out_g.is_null() {
            unsafe { *out_g = g };
        }
        if !out_b.is_null() {
            unsafe { *out_b = b };
        }
        true
    }))
    .unwrap_or(false)
}

/// Reads the currently applied [`VisualProgram`](crate::program::VisualProgram) snapshot.
///
/// # Safety
/// `mirror` is a live handle; `out_program` is a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_get_program(
    mirror: *const BarzMirror,
    out_program: *mut BarzMirrorProgram,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_ref() }) else {
                return false;
            };
            if out_program.is_null() {
                return false;
            }
            fill_program(&mirror.engine, out_program);
            true
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mirror, out_program);
            false
        }
    }))
    .unwrap_or(false)
}

/// Atomically validates and applies `patch` onto the engine's `VisualProgram`.
///
/// # Safety
/// `mirror` is a live handle; `patch` is non-null; output pointers are null or valid writable
/// pointers; `err_buf` (if non-null) is writable for `err_cap` bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn barz_mirror_apply_program_patch(
    mirror: *mut BarzMirror,
    patch: *const BarzMirrorProgramPatch,
    record_undo: bool,
    out_program: *mut BarzMirrorProgram,
    out_overlay: *mut BarzMirrorOverlay,
    out_has_overlay: *mut bool,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_has_overlay.is_null() {
            unsafe { *out_has_overlay = false };
        }
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_mut() }) else {
                write_error(err_buf, err_cap, "mirror handle is null");
                return false;
            };
            let Some(raw_patch) = (unsafe { patch.as_ref() }) else {
                write_error(err_buf, err_cap, "patch pointer is null");
                return false;
            };
            let rust_patch = match raw_patch.to_rust() {
                Ok(p) => p,
                Err(e) => {
                    write_error(err_buf, err_cap, &e);
                    return false;
                }
            };
            match mirror.engine.apply_program_patch(&rust_patch, record_undo) {
                Ok((_rev, ov_opt)) => {
                    fill_program(&mirror.engine, out_program);
                    if ov_opt.is_some()
                        && let Some(ov) = mirror.engine.last_overlay()
                    {
                        fill_overlay(ov, out_overlay);
                        if !out_has_overlay.is_null() {
                            unsafe { *out_has_overlay = true };
                        }
                    }
                    true
                }
                Err(e) => {
                    write_error(err_buf, err_cap, &e.to_string());
                    false
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mirror, patch, record_undo, out_program, out_overlay);
            write_error(err_buf, err_cap, "BarzMirror requires MLX on macOS");
            false
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_apply_program_patch");
        false
    })
}

/// Atomically undoes the last program or selection change.
///
/// # Safety
/// `mirror` is a live handle; output pointers are null or valid writable pointers; `err_buf`
/// (if non-null) is writable for `err_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_undo_program(
    mirror: *mut BarzMirror,
    out_program: *mut BarzMirrorProgram,
    out_overlay: *mut BarzMirrorOverlay,
    out_has_overlay: *mut bool,
    out_did_undo: *mut bool,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_has_overlay.is_null() {
            unsafe { *out_has_overlay = false };
        }
        if !out_did_undo.is_null() {
            unsafe { *out_did_undo = false };
        }
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_mut() }) else {
                write_error(err_buf, err_cap, "mirror handle is null");
                return false;
            };
            match mirror.engine.undo_program() {
                Ok(Some((_rev, ov_opt))) => {
                    fill_program(&mirror.engine, out_program);
                    if !out_did_undo.is_null() {
                        unsafe { *out_did_undo = true };
                    }
                    if ov_opt.is_some()
                        && let Some(ov) = mirror.engine.last_overlay()
                    {
                        fill_overlay(ov, out_overlay);
                        if !out_has_overlay.is_null() {
                            unsafe { *out_has_overlay = true };
                        }
                    }
                    true
                }
                Ok(None) => {
                    fill_program(&mirror.engine, out_program);
                    true
                }
                Err(e) => {
                    write_error(err_buf, err_cap, &e.to_string());
                    false
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mirror, out_program, out_overlay);
            write_error(err_buf, err_cap, "BarzMirror requires MLX on macOS");
            false
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_undo_program");
        false
    })
}

/// Atomically resets `VisualProgram` back to defaults and clears any active selection.
///
/// # Safety
/// `mirror` is a live handle; output pointers are null or valid writable pointers; `err_buf`
/// (if non-null) is writable for `err_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_reset_program(
    mirror: *mut BarzMirror,
    out_program: *mut BarzMirrorProgram,
    out_overlay: *mut BarzMirrorOverlay,
    out_has_overlay: *mut bool,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_has_overlay.is_null() {
            unsafe { *out_has_overlay = false };
        }
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_mut() }) else {
                write_error(err_buf, err_cap, "mirror handle is null");
                return false;
            };
            match mirror.engine.reset_program() {
                Ok((_rev, ov_opt)) => {
                    fill_program(&mirror.engine, out_program);
                    if ov_opt.is_some()
                        && let Some(ov) = mirror.engine.last_overlay()
                    {
                        fill_overlay(ov, out_overlay);
                        if !out_has_overlay.is_null() {
                            unsafe { *out_has_overlay = true };
                        }
                    }
                    true
                }
                Err(e) => {
                    write_error(err_buf, err_cap, &e.to_string());
                    false
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mirror, out_program, out_overlay);
            write_error(err_buf, err_cap, "BarzMirror requires MLX on macOS");
            false
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_reset_program");
        false
    })
}

/// Informs the engine whether macOS Reduce Motion is active so unselected feature-change
/// compute is skipped while paused without mutating `program.trails_enabled`.
///
/// # Safety
/// `mirror` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_set_reduce_motion(mirror: *mut BarzMirror, reduce_motion: bool) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        if let Some(mirror) = unsafe { mirror.as_mut() } {
            mirror.engine.set_reduce_motion(reduce_motion);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (mirror, reduce_motion);
    }));
}

/// Begins a new chat request on the mirror engine worker, superseding any earlier in-flight
/// request even when `control_revision` has not changed.
///
/// # Safety
/// `mirror` is a live handle; `out_snapshot` is a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_begin_request(
    mirror: *mut BarzMirror,
    out_snapshot: *mut BarzMirrorChatSnapshot,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_mut() }) else {
                return false;
            };
            if out_snapshot.is_null() {
                return false;
            }
            let snap = mirror.engine.begin_chat_request();
            let mut raw_prog = BarzMirrorProgram {
                control_revision: snap.submit_revision,
                view_mode: snap.program.view_mode as u32,
                blend: snap.program.blend,
                smoothing: snap.program.smoothing,
                target_kind: snap.program.target_kind as u32,
                dim_background: snap.program.dim_background,
                trails_enabled: snap.program.trails_enabled,
                trails_half_life_s: snap.program.trails_half_life_s,
                trails_intensity: snap.program.trails_intensity,
                trails_tint: snap.program.trails_tint as u32,
                particles_enabled: snap.program.particles_enabled,
                particles_tint: snap.program.particles_tint as u32,
                particle_detail_pull: snap.program.particle_detail_pull,
                particle_motion_carry: snap.program.particle_motion_carry,
                can_undo: snap.can_undo,
                undo_depth: mirror.engine.undo_depth() as u32,
            };
            fill_program(&mirror.engine, &mut raw_prog);
            let out = BarzMirrorChatSnapshot {
                request_id: snap.request_id,
                submit_revision: snap.submit_revision,
                active_click_id: snap.active_click_id,
                program: raw_prog,
                has_active_click: snap.has_active_click,
                can_undo: snap.can_undo,
                reduce_motion: snap.reduce_motion,
            };
            unsafe { out_snapshot.write(out) };
            true
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mirror, out_snapshot);
            false
        }
    }))
    .unwrap_or(false)
}

/// Cancels `request_id` on the mirror engine worker (`0` cancels whichever request is active).
///
/// # Safety
/// `mirror` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_cancel_request(mirror: *mut BarzMirror, request_id: u64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        if let Some(mirror) = unsafe { mirror.as_mut() } {
            mirror.engine.cancel_chat_request(request_id);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (mirror, request_id);
    }));
}

/// Atomically validates active request ID and submit revision on the mirror engine worker and
/// commits `action` as a discrete `EditOrigin::Chat` command.
///
/// # Safety
/// `mirror` is a live handle; `action` is non-null; output pointers are null or valid writable
/// pointers; `err_buf` (if non-null) is writable for `err_cap` bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn barz_mirror_chat_commit_action(
    mirror: *mut BarzMirror,
    request_id: u64,
    submit_revision: u64,
    action: *const BarzMirrorChatAction,
    out_program: *mut BarzMirrorProgram,
    out_overlay: *mut BarzMirrorOverlay,
    out_has_overlay: *mut bool,
    out_status: *mut i32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_has_overlay.is_null() {
            unsafe { *out_has_overlay = false };
        }
        if !out_status.is_null() {
            unsafe { *out_status = BARZ_MIRROR_CHAT_COMMIT_ERROR };
        }
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_mut() }) else {
                write_error(err_buf, err_cap, "mirror handle is null");
                return false;
            };
            let Some(raw_action) = (unsafe { action.as_ref() }) else {
                write_error(err_buf, err_cap, "action pointer is null");
                return false;
            };
            let rust_action = match raw_action.to_rust() {
                Ok(a) => a,
                Err(e) => {
                    write_error(err_buf, err_cap, &e);
                    return false;
                }
            };
            match mirror
                .engine
                .commit_chat_action(request_id, submit_revision, &rust_action)
            {
                Ok((_applied_rev, ov_opt)) => {
                    if !out_status.is_null() {
                        unsafe { *out_status = BARZ_MIRROR_CHAT_COMMIT_APPLIED };
                    }
                    fill_program(&mirror.engine, out_program);
                    if ov_opt.is_some()
                        && let Some(ov) = mirror.engine.last_overlay()
                    {
                        fill_overlay(ov, out_overlay);
                        if !out_has_overlay.is_null() {
                            unsafe { *out_has_overlay = true };
                        }
                    }
                    true
                }
                Err(ProgramError::SupersededRequest { .. }) => {
                    if !out_status.is_null() {
                        unsafe { *out_status = BARZ_MIRROR_CHAT_COMMIT_SUPERSEDED };
                    }
                    write_error(err_buf, err_cap, "request cancelled or superseded");
                    false
                }
                Err(ProgramError::StaleControlRevision { expected, current }) => {
                    if !out_status.is_null() {
                        unsafe { *out_status = BARZ_MIRROR_CHAT_COMMIT_STALE_REVISION };
                    }
                    write_error(
                        err_buf,
                        err_cap,
                        &format!("mirror state changed while replying (expected rev {expected}, current {current})"),
                    );
                    false
                }
                Err(e) => {
                    if !out_status.is_null() {
                        unsafe { *out_status = BARZ_MIRROR_CHAT_COMMIT_ERROR };
                    }
                    write_error(err_buf, err_cap, &e.to_string());
                    false
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mirror, request_id, submit_revision, action, out_program, out_overlay);
            write_error(err_buf, err_cap, "BarzMirror requires MLX on macOS");
            false
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_chat_commit_action");
        false
    })
}

/// Creates a new lock-free monotonic cancellation threshold for chat requests.
#[unsafe(no_mangle)]
pub extern "C" fn barz_mirror_chat_cancel_new() -> *mut BarzMirrorChatCancel {
    Box::into_raw(Box::new(BarzMirrorChatCancel {
        cancelled_up_to: AtomicU64::new(0),
    }))
}

/// Frees a cancellation handle returned by [`barz_mirror_chat_cancel_new`].
///
/// # Safety
/// `cancel` must be null or a live handle not yet freed, with no concurrent readers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_cancel_free(cancel: *mut BarzMirrorChatCancel) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !cancel.is_null() {
            drop(unsafe { Box::from_raw(cancel) });
        }
    }));
}

/// Marks every chat request with `id <= request_id` cancelled immediately (thread-safe).
///
/// # Safety
/// `cancel` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_cancel_up_to(cancel: *const BarzMirrorChatCancel, request_id: u64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(cancel) = unsafe { cancel.as_ref() } {
            cancel.cancelled_up_to.fetch_max(request_id, Ordering::Release);
        }
    }));
}

/// Returns `true` if `request_id` has been cancelled (`cancelled_up_to >= request_id`).
///
/// # Safety
/// `cancel` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_cancel_is_cancelled(
    cancel: *const BarzMirrorChatCancel,
    request_id: u64,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if let Some(cancel) = unsafe { cancel.as_ref() } {
            cancel.cancelled_up_to.load(Ordering::Acquire) >= request_id
        } else {
            false
        }
    }))
    .unwrap_or(false)
}

/// Opens the macOS Gemma 4 E2B MLX 4-bit chat worker from `weights_dir`.
///
/// # Safety
/// `weights_dir` is a NUL-terminated UTF-8 path; `err_buf` (if non-null) is writable for
/// `err_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_open(
    weights_dir: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut BarzMirrorChat {
    catch_unwind(AssertUnwindSafe(|| {
        if weights_dir.is_null() {
            write_error(err_buf, err_cap, "weights_dir is null");
            return ptr::null_mut();
        }
        let Ok(path) = unsafe { CStr::from_ptr(weights_dir) }.to_str() else {
            write_error(err_buf, err_cap, "weights_dir is not valid UTF-8");
            return ptr::null_mut();
        };
        #[cfg(target_os = "macos")]
        {
            match MirrorChat::open(std::path::Path::new(path)) {
                Ok(chat) => Box::into_raw(Box::new(BarzMirrorChat { chat })),
                Err(e) => {
                    write_error(err_buf, err_cap, &e);
                    ptr::null_mut()
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = path;
            write_error(err_buf, err_cap, "BarzMirrorChat requires MLX on macOS");
            ptr::null_mut()
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_chat_open");
        ptr::null_mut()
    })
}

/// Closes a handle returned by [`barz_mirror_chat_open`].
///
/// # Safety
/// `chat` must be null or a live handle not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_close(chat: *mut BarzMirrorChat) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !chat.is_null() {
            drop(unsafe { Box::from_raw(chat) });
            #[cfg(target_os = "macos")]
            barz_mlx::clear_cache();
        }
    }));
}

/// Runs one image-free chat turn on the chat worker's dedicated OS thread.
///
/// # Safety
/// `chat`, `cancel`, `snapshot`, and `user_text` must be valid live pointers; output pointers
/// and buffers must be null or writable for their stated capacities.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn barz_mirror_chat_run_turn(
    chat: *mut BarzMirrorChat,
    cancel: *const BarzMirrorChatCancel,
    snapshot: *const BarzMirrorChatSnapshot,
    user_text: *const c_char,
    out_result: *mut BarzMirrorChatTurnResult,
    reply_buf: *mut c_char,
    reply_cap: usize,
    filled_buf: *mut c_char,
    filled_cap: usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        write_error(reply_buf, reply_cap, "");
        write_error(filled_buf, filled_cap, "");
        #[cfg(target_os = "macos")]
        {
            let Some(chat) = (unsafe { chat.as_mut() }) else {
                write_error(err_buf, err_cap, "chat handle is null");
                return BARZ_MIRROR_CHAT_TURN_ERROR;
            };
            let Some(snap) = (unsafe { snapshot.as_ref() }) else {
                write_error(err_buf, err_cap, "snapshot pointer is null");
                return BARZ_MIRROR_CHAT_TURN_ERROR;
            };
            if user_text.is_null() {
                write_error(err_buf, err_cap, "user_text is null");
                return BARZ_MIRROR_CHAT_TURN_ERROR;
            }
            let Ok(prompt) = unsafe { CStr::from_ptr(user_text) }.to_str() else {
                write_error(err_buf, err_cap, "user_text is not valid UTF-8");
                return BARZ_MIRROR_CHAT_TURN_ERROR;
            };
            let program = match snap.program.to_rust_program() {
                Ok(p) => p,
                Err(e) => {
                    write_error(err_buf, err_cap, &e);
                    return BARZ_MIRROR_CHAT_TURN_ERROR;
                }
            };
            let state = ChatStateSnapshot {
                program,
                has_active_click: snap.has_active_click,
                can_undo: snap.can_undo,
                reduce_motion: snap.reduce_motion,
            };
            let fallback_cancel = AtomicU64::new(0);
            let cancel_atomic = unsafe { cancel.as_ref() }.map_or(&fallback_cancel, |c| &c.cancelled_up_to);
            match chat.chat.run_turn(snap.request_id, prompt, &state, cancel_atomic) {
                Ok(out) => {
                    write_error(reply_buf, reply_cap, &out.reply_text);
                    write_error(filled_buf, filled_cap, &out.filled_in.join("; "));
                    if !out_result.is_null() {
                        unsafe {
                            out_result.write(BarzMirrorChatTurnResult {
                                request_id: out.request_id,
                                action: BarzMirrorChatAction::from_rust(&out.action),
                                tool_calls: out.tool_calls as u32,
                                prefill_ms: out.prefill_ms,
                                decode_ms: out.decode_ms,
                                total_ms: out.total_ms,
                            });
                        }
                    }
                    BARZ_MIRROR_CHAT_TURN_OK
                }
                Err(ChatError::Cancelled) => {
                    write_error(err_buf, err_cap, "cancelled");
                    BARZ_MIRROR_CHAT_TURN_CANCELLED
                }
                Err(e) => {
                    write_error(err_buf, err_cap, &e.to_string());
                    BARZ_MIRROR_CHAT_TURN_ERROR
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (chat, cancel, snapshot, user_text, out_result);
            write_error(err_buf, err_cap, "BarzMirrorChat requires MLX on macOS");
            BARZ_MIRROR_CHAT_TURN_ERROR
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_chat_run_turn");
        BARZ_MIRROR_CHAT_TURN_ERROR
    })
}

/// Accepts the staged turn for `request_id` into retained history.
///
/// # Safety
/// `chat` is null or a live handle on the chat worker thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_accept_turn(chat: *mut BarzMirrorChat, request_id: u64) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            let Some(chat) = (unsafe { chat.as_mut() }) else {
                return false;
            };
            chat.chat.accept_pending_turn(request_id)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (chat, request_id);
            false
        }
    }))
    .unwrap_or(false)
}

/// Discards any staged turn for `request_id` (`0` discards any pending turn).
///
/// # Safety
/// `chat` is null or a live handle on the chat worker thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_discard_turn(chat: *mut BarzMirrorChat, request_id: u64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        if let Some(chat) = unsafe { chat.as_mut() } {
            chat.chat.discard_pending_turn(request_id);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (chat, request_id);
    }));
}

/// Clears all retained and pending chat history (for "New Chat").
///
/// # Safety
/// `chat` is null or a live handle on the chat worker thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_clear_history(chat: *mut BarzMirrorChat) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        if let Some(chat) = unsafe { chat.as_mut() } {
            chat.chat.clear_history();
        }
        #[cfg(not(target_os = "macos"))]
        let _ = chat;
    }));
}

/// Returns the number of completed turns retained in E2B's working history.
///
/// # Safety
/// `chat` is null or a live handle on the chat worker thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_chat_retained_turns(chat: *const BarzMirrorChat) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            let Some(chat) = (unsafe { chat.as_ref() }) else {
                return 0;
            };
            chat.chat.retained_turn_count() as u32
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = chat;
            0
        }
    }))
    .unwrap_or(0)
}

/// Current process physical memory footprint in bytes.
#[unsafe(no_mangle)]
pub extern "C" fn barz_mirror_memory_bytes() -> u64 {
    memory::current_bytes()
}

/// Reports MLX active and cache memory in bytes (0 on non-macOS).
///
/// # Safety
/// Output pointers may be NULL or valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_mlx_memory_bytes(out_active: *mut usize, out_cache: *mut usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        let (active, cache) = (barz_mlx::active_memory(), barz_mlx::kept_memory());
        #[cfg(not(target_os = "macos"))]
        let (active, cache) = (0usize, 0usize);
        if !out_active.is_null() {
            unsafe { *out_active = active };
        }
        if !out_cache.is_null() {
            unsafe { *out_cache = cache };
        }
    }));
}

/// Reads the unmirrored source RGB still pinned when the active click was applied on
/// `expected_frame_id`. Returns `false` if no click still is currently pinned.
///
/// # Safety
/// `mirror` is a live handle owned by the calling thread; `out_still` is valid and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_get_pinned_still(
    mirror: *const BarzMirror,
    out_still: *mut BarzMirrorPinnedStill,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_ref() }) else {
                return false;
            };
            if out_still.is_null() {
                return false;
            }
            let Some(still) = mirror.engine.pinned_click_still() else {
                return false;
            };
            let out = BarzMirrorPinnedStill {
                click_id: still.click_id,
                frame_id: still.frame_id,
                u: still.u,
                v: still.v,
                width: still.width,
                height: still.height,
                rgb: still.rgb.as_ptr(),
                rgb_len: still.rgb.len(),
            };
            unsafe { out_still.write(out) };
            true
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mirror, out_still);
            false
        }
    }))
    .unwrap_or(false)
}

/// Opens a click describer model (`BARZ_MIRROR_DESCRIBE_MODEL_QWEN4_4BIT` or
/// `BARZ_MIRROR_DESCRIBE_MODEL_GEMMA4_12B_8BIT`) from `weights_dir` on its own dedicated OS
/// thread. Validates `config.json` model type and stored quantization before allocating weights.
///
/// # Safety
/// `weights_dir` is a NUL-terminated UTF-8 path; `err_buf` may be NULL or writable for `err_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_describe_open(
    model_kind: u32,
    weights_dir: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut BarzMirrorDescribe {
    catch_unwind(AssertUnwindSafe(|| {
        if weights_dir.is_null() {
            write_error(err_buf, err_cap, "weights_dir is null");
            return ptr::null_mut();
        }
        let Ok(path) = (unsafe { CStr::from_ptr(weights_dir) }).to_str() else {
            write_error(err_buf, err_cap, "weights_dir is not valid UTF-8");
            return ptr::null_mut();
        };
        #[cfg(target_os = "macos")]
        {
            let res = match DescribeModelKind::from_u32(model_kind) {
                Some(DescribeModelKind::Qwen4Mlx4Bit) => MirrorDescriber::open_qwen4(std::path::Path::new(path)),
                Some(DescribeModelKind::Gemma412BMlx8Bit) => {
                    MirrorDescriber::open_gemma4_12b(std::path::Path::new(path))
                }
                Some(DescribeModelKind::Off) | None => Err(format!("unsupported describer model kind {model_kind}")),
            };
            match res {
                Ok(describer) => Box::into_raw(Box::new(BarzMirrorDescribe { describer })),
                Err(e) => {
                    write_error(err_buf, err_cap, &e);
                    ptr::null_mut()
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (model_kind, path);
            write_error(err_buf, err_cap, "BarzMirror describer requires MLX on macOS");
            ptr::null_mut()
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_describe_open");
        ptr::null_mut()
    })
}

/// Validates that `weights_dir` holds the expected model type, stored quantization, and required
/// files for `model_kind` without loading any MLX weights.
///
/// # Safety
/// `weights_dir` is a NUL-terminated UTF-8 path; `err_buf` may be NULL or writable for `err_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_describe_validate_dir(
    model_kind: u32,
    weights_dir: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if weights_dir.is_null() {
            write_error(err_buf, err_cap, "weights_dir is null");
            return false;
        }
        let Ok(path) = (unsafe { CStr::from_ptr(weights_dir) }).to_str() else {
            write_error(err_buf, err_cap, "weights_dir is not valid UTF-8");
            return false;
        };
        let Some(kind) = DescribeModelKind::from_u32(model_kind) else {
            write_error(
                err_buf,
                err_cap,
                &format!("unsupported describer model kind {model_kind}"),
            );
            return false;
        };
        match crate::describe::validate_weights_dir(kind, std::path::Path::new(path)) {
            Ok(()) => {
                write_error(err_buf, err_cap, "");
                true
            }
            Err(e) => {
                write_error(err_buf, err_cap, &e);
                false
            }
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_describe_validate_dir");
        false
    })
}

/// Reports `(current_live_handles, max_simultaneous_live_handles)` across all `BarzMirrorDescribe`
/// handles in this process. When `reset_max` is true, resets the max to the current live count.
///
/// # Safety
/// Output pointers may be NULL or valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_describe_live_handle_stats(
    out_live: *mut usize,
    out_max: *mut usize,
    reset_max: bool,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let (live, max) = crate::describe::live_describer_handle_stats(reset_max);
        if !out_live.is_null() {
            unsafe { *out_live = live };
        }
        if !out_max.is_null() {
            unsafe { *out_max = max };
        }
    }));
}

/// Closes a describer handle, dropping every MLX array and clearing MLX's buffer cache.
///
/// # Safety
/// `describer` must be NULL or a live pointer owned by the calling OS thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_describe_close(describer: *mut BarzMirrorDescribe) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !describer.is_null() {
            drop(unsafe { Box::from_raw(describer) });
        }
    }));
}

/// Sets an optional prefill chunk size on a `BarzMirrorDescribe` handle (`0` = full prompt pass).
///
/// # Safety
/// `describer` is NULL or a live pointer owned by the calling OS thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_describe_set_prefill_chunk(
    describer: *mut BarzMirrorDescribe,
    chunk_tokens: usize,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        if let Some(d) = unsafe { describer.as_mut() } {
            d.describer
                .set_prefill_chunk((chunk_tokens > 0).then_some(chunk_tokens));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (describer, chunk_tokens);
    }));
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
unsafe fn describe_click_impl(
    describer: *mut BarzMirrorDescribe,
    cancel: *const BarzMirrorChatCancel,
    request_id: u64,
    still_rgb: *const u8,
    width: usize,
    height: usize,
    u: f32,
    v: f32,
    question: *const c_char,
    use_system_prompt: bool,
    max_answer_tokens: u32,
    out_result: *mut BarzMirrorDescribeResult,
    answer_buf: *mut c_char,
    answer_cap: usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let Some(d) = (unsafe { describer.as_mut() }) else {
        write_error(err_buf, err_cap, "describer handle is null");
        return BARZ_MIRROR_DESCRIBE_ERROR;
    };
    let Some(cancel_ref) = (unsafe { cancel.as_ref() }) else {
        write_error(err_buf, err_cap, "cancel handle is null");
        return BARZ_MIRROR_DESCRIBE_ERROR;
    };
    if still_rgb.is_null() {
        write_error(err_buf, err_cap, "still_rgb is null");
        return BARZ_MIRROR_DESCRIBE_ERROR;
    }
    let Some(len) = width.checked_mul(height).and_then(|n| n.checked_mul(3)) else {
        write_error(err_buf, err_cap, "image size overflow");
        return BARZ_MIRROR_DESCRIBE_ERROR;
    };
    let rgb = unsafe { std::slice::from_raw_parts(still_rgb, len) };
    let q_str = if question.is_null() {
        ""
    } else {
        match (unsafe { CStr::from_ptr(question) }).to_str() {
            Ok(s) => s,
            Err(_) => {
                write_error(err_buf, err_cap, "question is not valid UTF-8");
                return BARZ_MIRROR_DESCRIBE_ERROR;
            }
        }
    };
    let max_toks = if max_answer_tokens == 0 {
        crate::describe::DESCRIBE_MAX_ANSWER_TOKENS
    } else {
        max_answer_tokens as usize
    };
    match d.describer.describe_click(
        request_id,
        rgb,
        width,
        height,
        u,
        v,
        q_str,
        use_system_prompt,
        max_toks,
        &cancel_ref.cancelled_up_to,
    ) {
        Ok(out) => {
            if !out_result.is_null() {
                unsafe {
                    out_result.write(BarzMirrorDescribeResult {
                        model_kind: out.model as u32,
                        truncated: out.truncated,
                        vision_ms: out.vision_ms,
                        prefill_ms: out.prefill_ms,
                        decode_ms: out.decode_ms,
                        total_ms: out.total_ms,
                        image_tokens: out.image_tokens as u32,
                        answer_tokens: out.answer_tokens as u32,
                    });
                }
            }
            write_error(answer_buf, answer_cap, &out.answer);
            BARZ_MIRROR_DESCRIBE_OK
        }
        Err(DescribeError::Cancelled) => BARZ_MIRROR_DESCRIBE_CANCELLED,
        Err(DescribeError::QuestionTooLong(msg)) => {
            write_error(err_buf, err_cap, &msg);
            BARZ_MIRROR_DESCRIBE_QUESTION_TOO_LONG
        }
        Err(e) => {
            write_error(err_buf, err_cap, &e.to_string());
            BARZ_MIRROR_DESCRIBE_ERROR
        }
    }
}

/// Runs one stateless click-grounded description on `still_rgb` (`width × height`) marked at
/// unmirrored source coordinates `(u, v)`, forwarding `question` verbatim (or the default
/// "What's this?" question when NULL/empty).
///
/// # Safety
/// `describer` is a live handle on `describeWorker`; `cancel` is a valid cancel token;
/// `still_rgb` points to `width * height * 3` readable bytes; output buffers are writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn barz_mirror_describe_click(
    describer: *mut BarzMirrorDescribe,
    cancel: *const BarzMirrorChatCancel,
    request_id: u64,
    still_rgb: *const u8,
    width: usize,
    height: usize,
    u: f32,
    v: f32,
    question: *const c_char,
    max_answer_tokens: u32,
    out_result: *mut BarzMirrorDescribeResult,
    answer_buf: *mut c_char,
    answer_cap: usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            unsafe {
                describe_click_impl(
                    describer,
                    cancel,
                    request_id,
                    still_rgb,
                    width,
                    height,
                    u,
                    v,
                    question,
                    true,
                    max_answer_tokens,
                    out_result,
                    answer_buf,
                    answer_cap,
                    err_buf,
                    err_cap,
                )
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (
                describer,
                cancel,
                request_id,
                still_rgb,
                width,
                height,
                u,
                v,
                question,
                max_answer_tokens,
                out_result,
                answer_buf,
                answer_cap,
            );
            write_error(err_buf, err_cap, "BarzMirror describer requires MLX on macOS");
            BARZ_MIRROR_DESCRIBE_ERROR
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_describe_click");
        BARZ_MIRROR_DESCRIBE_ERROR
    })
}

/// Evaluation entry point matching [`barz_mirror_describe_click`] with explicit
/// `use_system_prompt` control (used by self-test click-QA benchmarks that supply their own
/// frozen prompt without an extra system message).
///
/// # Safety
/// Same safety preconditions as [`barz_mirror_describe_click`].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn barz_mirror_describe_click_eval(
    describer: *mut BarzMirrorDescribe,
    cancel: *const BarzMirrorChatCancel,
    request_id: u64,
    still_rgb: *const u8,
    width: usize,
    height: usize,
    u: f32,
    v: f32,
    question: *const c_char,
    use_system_prompt: bool,
    max_answer_tokens: u32,
    out_result: *mut BarzMirrorDescribeResult,
    answer_buf: *mut c_char,
    answer_cap: usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            unsafe {
                describe_click_impl(
                    describer,
                    cancel,
                    request_id,
                    still_rgb,
                    width,
                    height,
                    u,
                    v,
                    question,
                    use_system_prompt,
                    max_answer_tokens,
                    out_result,
                    answer_buf,
                    answer_cap,
                    err_buf,
                    err_cap,
                )
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (
                describer,
                cancel,
                request_id,
                still_rgb,
                width,
                height,
                u,
                v,
                question,
                use_system_prompt,
                max_answer_tokens,
                out_result,
                answer_buf,
                answer_cap,
            );
            write_error(err_buf, err_cap, "BarzMirror describer requires MLX on macOS");
            BARZ_MIRROR_DESCRIBE_ERROR
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic in barz_mirror_describe_click_eval");
        BARZ_MIRROR_DESCRIBE_ERROR
    })
}

/// Compares DINOv3 patch features from a caller-shrunk RGB8 frame against exact CPU resize.
///
/// # Safety
/// `mirror` is a live handle; `full_rgb` has `src_width * src_height * 3` readable bytes;
/// `shrunk_rgb` has `target_width * target_height * 3` readable bytes; output pointers are null
/// or writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn barz_mirror_compare_resized(
    mirror: *mut BarzMirror,
    full_rgb: *const u8,
    src_width: usize,
    src_height: usize,
    shrunk_rgb: *const u8,
    target_width: usize,
    target_height: usize,
    out_mean_cos: *mut f64,
    out_min_cos: *mut f64,
    out_cpu_preprocess_ms: *mut f64,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        {
            let Some(mirror) = (unsafe { mirror.as_mut() }) else {
                return false;
            };
            if full_rgb.is_null() || shrunk_rgb.is_null() {
                return false;
            }
            let Some(full_len) = src_width.checked_mul(src_height).and_then(|n| n.checked_mul(3)) else {
                return false;
            };
            let Some(shrunk_len) = target_width.checked_mul(target_height).and_then(|n| n.checked_mul(3)) else {
                return false;
            };
            let full = unsafe { std::slice::from_raw_parts(full_rgb, full_len) };
            let shrunk = unsafe { std::slice::from_raw_parts(shrunk_rgb, shrunk_len) };
            match mirror
                .engine
                .compare_resized(full, src_width, src_height, shrunk, target_width, target_height)
            {
                Ok((mean_cos, min_cos, cpu_ms)) => {
                    if !out_mean_cos.is_null() {
                        unsafe { *out_mean_cos = mean_cos };
                    }
                    if !out_min_cos.is_null() {
                        unsafe { *out_min_cos = min_cos };
                    }
                    if !out_cpu_preprocess_ms.is_null() {
                        unsafe { *out_cpu_preprocess_ms = cpu_ms };
                    }
                    true
                }
                Err(_) => false,
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (
                mirror,
                full_rgb,
                src_width,
                src_height,
                shrunk_rgb,
                target_width,
                target_height,
                out_mean_cos,
                out_min_cos,
                out_cpu_preprocess_ms,
            );
            false
        }
    }))
    .unwrap_or(false)
}

/// Opens LiftFeat (`liftfeat_480x640.tflite`) on LiteRT Metal GPU (FP32).
///
/// # Safety
/// `model_path` must be a valid NUL-terminated UTF-8 path; `err_buf` may be NULL or writable up
/// to `err_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_detail_open(
    model_path: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut BarzMirrorDetail {
    catch_unwind(AssertUnwindSafe(|| {
        if model_path.is_null() {
            write_error(err_buf, err_cap, "model_path is NULL");
            return ptr::null_mut();
        }
        #[cfg(target_os = "macos")]
        {
            let Ok(path_str) = (unsafe { CStr::from_ptr(model_path) }).to_str() else {
                write_error(err_buf, err_cap, "model_path is not valid UTF-8");
                return ptr::null_mut();
            };
            match LiftFeatDetailEngine::open(std::path::Path::new(path_str)) {
                Ok(engine) => Box::into_raw(Box::new(BarzMirrorDetail { engine })),
                Err(e) => {
                    write_error(err_buf, err_cap, &e);
                    ptr::null_mut()
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = model_path;
            write_error(err_buf, err_cap, "barz_mirror_detail_open is only supported on macOS");
            ptr::null_mut()
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic inside barz_mirror_detail_open");
        ptr::null_mut()
    })
}

/// Closes a handle returned by [`barz_mirror_detail_open`].
///
/// # Safety
/// `detail` must be NULL or a live pointer returned by `barz_mirror_detail_open`, called on the
/// same OS thread that owns it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_detail_close(detail: *mut BarzMirrorDetail) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !detail.is_null() {
            // SAFETY: caller relinquishes ownership of a pointer created by Box::into_raw.
            drop(unsafe { Box::from_raw(detail) });
        }
    }));
}

/// Resets temporal smoothing history and motion tracking on a [`BarzMirrorDetail`] handle.
///
/// # Safety
/// `detail` must be NULL or a live pointer owned by the calling thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_detail_reset(detail: *mut BarzMirrorDetail) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if detail.is_null() {
            return;
        }
        #[cfg(target_os = "macos")]
        {
            let handle = unsafe { &mut *detail };
            handle.engine.reset();
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = detail;
        }
    }));
}

/// Resets only Detail temporal smoothing on a [`BarzMirrorDetail`] handle.
///
/// # Safety
/// `detail` must be NULL or a live pointer owned by the calling thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_detail_reset_detail(detail: *mut BarzMirrorDetail) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if detail.is_null() {
            return;
        }
        #[cfg(target_os = "macos")]
        {
            let handle = unsafe { &mut *detail };
            handle.engine.reset_detail();
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = detail;
        }
    }));
}

/// Resets only Motion reference features and cumulative displacement on a [`BarzMirrorDetail`]
/// handle (call on Motion `0 -> on` while Detail keeps the worker alive).
///
/// # Safety
/// `detail` must be NULL or a live pointer owned by the calling thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_detail_reset_motion(detail: *mut BarzMirrorDetail) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if detail.is_null() {
            return;
        }
        #[cfg(target_os = "macos")]
        {
            let handle = unsafe { &mut *detail };
            handle.engine.reset_motion();
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = detail;
        }
    }));
}

/// Runs LiftFeat **once** on one RGB8 frame, optionally returning the Detail UV gradient field
/// immediately (before Motion matching) and/or stashing raw tensors for the immediately
/// following [`barz_mirror_detail_compute_motion`] call.
///
/// # Safety
/// `detail` and `rgb` (`width * height * 3` bytes) must be valid; output pointers are null or
/// writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn barz_mirror_detail_step_frame(
    detail: *mut BarzMirrorDetail,
    frame_id: u64,
    capture_ns: u64,
    rgb: *const u8,
    width: usize,
    height: usize,
    src_width: usize,
    src_height: usize,
    want_detail: bool,
    want_motion: bool,
    out_field: *mut BarzMirrorDetailField,
    out_has_field: *mut bool,
    out_network_ms: *mut f64,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_has_field.is_null() {
            unsafe { *out_has_field = false };
        }
        if !out_network_ms.is_null() {
            unsafe { *out_network_ms = 0.0 };
        }
        if detail.is_null() || rgb.is_null() {
            write_error(err_buf, err_cap, "NULL argument to barz_mirror_detail_step_frame");
            return false;
        }
        if want_detail && out_field.is_null() {
            write_error(err_buf, err_cap, "out_field is NULL while want_detail is true");
            return false;
        }
        let Some(len) = width.checked_mul(height).and_then(|n| n.checked_mul(3)) else {
            write_error(err_buf, err_cap, "overflow computing RGB byte length");
            return false;
        };
        if len == 0 {
            write_error(err_buf, err_cap, "empty RGB frame");
            return false;
        }
        #[cfg(target_os = "macos")]
        {
            let handle = unsafe { &mut *detail };
            let slice = unsafe { std::slice::from_raw_parts(rgb, len) };
            match handle.engine.step_frame(
                slice,
                width,
                height,
                src_width,
                src_height,
                frame_id,
                capture_ns,
                want_detail,
                want_motion,
            ) {
                Ok((field_opt, net_ms)) => {
                    if !out_network_ms.is_null() {
                        unsafe { *out_network_ms = net_ms };
                    }
                    if let Some(field) = field_opt {
                        let out = BarzMirrorDetailField {
                            frame_id: field.frame_id,
                            capture_ns: field.capture_ns,
                            src_width: field.src_width,
                            src_height: field.src_height,
                            field_w: field.field_w,
                            field_h: field.field_h,
                            model_ms: field.model_ms,
                            grad_xy: field.grad_xy.as_ptr(),
                            grad_xy_len: field.grad_xy.len(),
                        };
                        unsafe { out_field.write(out) };
                        if !out_has_field.is_null() {
                            unsafe { *out_has_field = true };
                        }
                    }
                    true
                }
                Err(e) => {
                    write_error(err_buf, err_cap, &e);
                    false
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (frame_id, capture_ns, src_width, src_height, want_detail, want_motion);
            write_error(
                err_buf,
                err_cap,
                "barz_mirror_detail_step_frame is only supported on macOS",
            );
            false
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic inside barz_mirror_detail_step_frame");
        false
    })
}

#[cfg(target_os = "macos")]
unsafe fn mask_ref_from_raw<'a>(raw: *const BarzMirrorSimMask) -> Option<SimMaskRef<'a>> {
    let m = unsafe { raw.as_ref() }?;
    if m.similarity.is_null() || m.width_patches == 0 || m.height_patches == 0 {
        return None;
    }
    let expected = m.width_patches.checked_mul(m.height_patches)?;
    if m.similarity_len < expected {
        return None;
    }
    let sim = unsafe { std::slice::from_raw_parts(m.similarity, expected) };
    Some(SimMaskRef {
        width_patches: m.width_patches,
        height_patches: m.height_patches,
        capture_ns: m.capture_ns,
        effect_generation: m.effect_generation,
        similarity: sim,
    })
}

/// Runs in-region Motion matching on the raw outputs stashed by the preceding
/// [`barz_mirror_detail_step_frame`] call (zero second GPU pass).
///
/// # Safety
/// `detail` and `out_motion` must be valid; `prev_mask` and `cur_mask` may be NULL or valid
/// borrowed descriptors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_detail_compute_motion(
    detail: *mut BarzMirrorDetail,
    effect_generation: u64,
    prev_mask: *const BarzMirrorSimMask,
    cur_mask: *const BarzMirrorSimMask,
    out_motion: *mut BarzMirrorMotionStep,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if detail.is_null() || out_motion.is_null() {
            write_error(err_buf, err_cap, "NULL argument to barz_mirror_detail_compute_motion");
            return false;
        }
        #[cfg(target_os = "macos")]
        {
            let handle = unsafe { &mut *detail };
            let prev = unsafe { mask_ref_from_raw(prev_mask) };
            let cur = unsafe { mask_ref_from_raw(cur_mask) };
            match handle.engine.compute_motion(effect_generation, prev, cur) {
                Ok((m, motion_ms)) => {
                    let out = BarzMirrorMotionStep {
                        frame_id: m.frame_id,
                        prev_capture_ns: m.prev_capture_ns,
                        capture_ns: m.capture_ns,
                        effect_generation: m.effect_generation,
                        track_id: m.track_id,
                        motion_seq: m.motion_seq,
                        step_du: m.step_du,
                        step_dv: m.step_dv,
                        cum_du: m.cum_du,
                        cum_dv: m.cum_dv,
                        inliers: m.inliers,
                        region_matches: m.region_matches,
                        emitted: m.emitted,
                        motion_ms,
                    };
                    unsafe { out_motion.write(out) };
                    true
                }
                Err(e) => {
                    write_error(err_buf, err_cap, &e);
                    false
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (effect_generation, prev_mask, cur_mask);
            write_error(
                err_buf,
                err_cap,
                "barz_mirror_detail_compute_motion is only supported on macOS",
            );
            false
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic inside barz_mirror_detail_compute_motion");
        false
    })
}

/// Processes one RGB8 frame with LiftFeat's pooled-heatmap fast path and writes the smoothed
/// UV gradient field into `out_field`.
///
/// # Safety
/// `detail`, `rgb` (`width * height * 3` bytes), and `out_field` must be valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_detail_step(
    detail: *mut BarzMirrorDetail,
    frame_id: u64,
    capture_ns: u64,
    rgb: *const u8,
    width: usize,
    height: usize,
    src_width: usize,
    src_height: usize,
    out_field: *mut BarzMirrorDetailField,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if detail.is_null() || rgb.is_null() || out_field.is_null() {
            write_error(err_buf, err_cap, "NULL argument to barz_mirror_detail_step");
            return false;
        }
        let Some(len) = width.checked_mul(height).and_then(|n| n.checked_mul(3)) else {
            write_error(err_buf, err_cap, "overflow computing RGB byte length");
            return false;
        };
        if len == 0 {
            write_error(err_buf, err_cap, "empty RGB frame");
            return false;
        }
        #[cfg(target_os = "macos")]
        {
            let handle = unsafe { &mut *detail };
            let slice = unsafe { std::slice::from_raw_parts(rgb, len) };
            match handle
                .engine
                .step_rgb(slice, width, height, src_width, src_height, frame_id, capture_ns)
            {
                Ok(field) => {
                    let out = BarzMirrorDetailField {
                        frame_id: field.frame_id,
                        capture_ns: field.capture_ns,
                        src_width: field.src_width,
                        src_height: field.src_height,
                        field_w: field.field_w,
                        field_h: field.field_h,
                        model_ms: field.model_ms,
                        grad_xy: field.grad_xy.as_ptr(),
                        grad_xy_len: field.grad_xy.len(),
                    };
                    unsafe { out_field.write(out) };
                    true
                }
                Err(e) => {
                    write_error(err_buf, err_cap, &e);
                    false
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (frame_id, capture_ns, src_width, src_height);
            write_error(err_buf, err_cap, "barz_mirror_detail_step is only supported on macOS");
            false
        }
    }))
    .unwrap_or_else(|_| {
        write_error(err_buf, err_cap, "panic inside barz_mirror_detail_step");
        false
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_handles_nulls_and_maps_target_size_and_coordinates() {
        unsafe {
            barz_mirror_close(ptr::null_mut());
            barz_mirror_reset_basis(ptr::null_mut());
            barz_mirror_set_reduce_motion(ptr::null_mut(), true);
            assert!(!barz_mirror_get_program(ptr::null(), ptr::null_mut()));
            assert!(!barz_mirror_apply_program_patch(
                ptr::null_mut(),
                ptr::null(),
                true,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0
            ));
            assert!(!barz_mirror_undo_program(
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0
            ));
            assert!(!barz_mirror_reset_program(
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0
            ));
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            assert!(!barz_mirror_tint_rgb(BARZ_MIRROR_TINT_SEMANTIC, &mut r, &mut g, &mut b));
            assert!(barz_mirror_tint_rgb(BARZ_MIRROR_TINT_GOLD, &mut r, &mut g, &mut b));
            assert!(r > 0.9 && g > 0.7 && b < 0.5);
            assert_eq!(
                barz_mirror_select(ptr::null_mut(), 1, 0.5, 0.5, ptr::null_mut()),
                BARZ_MIRROR_SELECT_ERROR
            );
            assert!(!barz_mirror_clear_selection(ptr::null_mut(), ptr::null_mut()));

            // Chat FFI null handling and lock-free monotonic cancel token.
            let cancel = barz_mirror_chat_cancel_new();
            assert!(!cancel.is_null());
            assert!(!barz_mirror_chat_cancel_is_cancelled(cancel, 1));
            barz_mirror_chat_cancel_up_to(cancel, 3);
            assert!(barz_mirror_chat_cancel_is_cancelled(cancel, 1));
            assert!(barz_mirror_chat_cancel_is_cancelled(cancel, 3));
            assert!(!barz_mirror_chat_cancel_is_cancelled(cancel, 4));
            barz_mirror_chat_cancel_free(cancel);
            barz_mirror_chat_close(ptr::null_mut());
            assert!(!barz_mirror_chat_begin_request(ptr::null_mut(), ptr::null_mut()));
            barz_mirror_chat_cancel_request(ptr::null_mut(), 1);
            assert!(!barz_mirror_chat_commit_action(
                ptr::null_mut(),
                1,
                1,
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0
            ));
            assert!(!barz_mirror_chat_accept_turn(ptr::null_mut(), 1));
            barz_mirror_chat_discard_turn(ptr::null_mut(), 1);
            barz_mirror_chat_clear_history(ptr::null_mut());
            assert_eq!(barz_mirror_chat_retained_turns(ptr::null()), 0);

            // Detail & Motion FFI null handling.
            assert!(barz_mirror_detail_open(ptr::null(), ptr::null_mut(), 0).is_null());
            barz_mirror_detail_reset(ptr::null_mut());
            barz_mirror_detail_reset_detail(ptr::null_mut());
            barz_mirror_detail_reset_motion(ptr::null_mut());
            barz_mirror_detail_close(ptr::null_mut());
            assert!(!barz_mirror_detail_step(
                ptr::null_mut(),
                1,
                1,
                ptr::null(),
                0,
                0,
                0,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                0
            ));
            assert!(!barz_mirror_detail_step_frame(
                ptr::null_mut(),
                1,
                1,
                ptr::null(),
                0,
                0,
                0,
                0,
                true,
                true,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0
            ));
            assert!(!barz_mirror_detail_compute_motion(
                ptr::null_mut(),
                1,
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                0
            ));

            // Describe & pinned-still FFI null handling.
            assert!(!barz_mirror_get_pinned_still(ptr::null(), ptr::null_mut()));
            assert!(
                barz_mirror_describe_open(BARZ_MIRROR_DESCRIBE_MODEL_OFF, ptr::null(), ptr::null_mut(), 0).is_null()
            );
            assert!(!barz_mirror_describe_validate_dir(
                BARZ_MIRROR_DESCRIBE_MODEL_GEMMA4_12B_8BIT,
                ptr::null(),
                ptr::null_mut(),
                0
            ));
            let mut live_handles = 99usize;
            let mut max_handles = 99usize;
            barz_mirror_describe_live_handle_stats(&mut live_handles, &mut max_handles, false);
            barz_mirror_describe_set_prefill_chunk(ptr::null_mut(), 0);
            barz_mirror_describe_close(ptr::null_mut());
            assert_eq!(
                barz_mirror_describe_click(
                    ptr::null_mut(),
                    ptr::null(),
                    1,
                    ptr::null(),
                    0,
                    0,
                    0.5,
                    0.5,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0
                ),
                BARZ_MIRROR_DESCRIBE_ERROR
            );
            assert_eq!(
                barz_mirror_describe_click_eval(
                    ptr::null_mut(),
                    ptr::null(),
                    1,
                    ptr::null(),
                    0,
                    0,
                    0.5,
                    0.5,
                    ptr::null(),
                    false,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0
                ),
                BARZ_MIRROR_DESCRIBE_ERROR
            );
            let mut active = 1usize;
            let mut cache = 1usize;
            barz_mirror_mlx_memory_bytes(&mut active, &mut cache);

            let mut w = 0usize;
            let mut h = 0usize;
            barz_mirror_target_size(1280, 720, &mut w, &mut h);
            assert_eq!((h, w), (384, 688));

            let mut u = 0.0f32;
            let mut v = 0.0f32;
            // Inside letterbox bar -> false.
            assert!(!barz_mirror_view_to_uv(
                1000.0,
                1000.0,
                1280.0,
                720.0,
                true,
                BARZ_MIRROR_FIT,
                500.0,
                50.0,
                &mut u,
                &mut v,
            ));
            // Center of 16:9 image -> (0.5, 0.5).
            assert!(barz_mirror_view_to_uv(
                1000.0,
                1000.0,
                1280.0,
                720.0,
                true,
                BARZ_MIRROR_FIT,
                500.0,
                500.0,
                &mut u,
                &mut v,
            ));
            assert!((u - 0.5).abs() < 1e-5 && (v - 0.5).abs() < 1e-5);
        }
    }
}
