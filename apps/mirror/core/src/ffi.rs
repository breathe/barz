//! C ABI for the Mac front-camera DINOv3 mirror (`include/barz_mirror.h`).
//!
//! Single-threaded per handle; catches panics at the boundary so no unwind ever crosses into
//! Swift. Compiles cleanly on non-macOS targets (returning NULL on `barz_mirror_open`) so the
//! whole workspace builds on Linux, iOS, and Android without pulling in MLX.

use crate::memory;
use crate::state::{DisplayTransform, FitMode, PATCH_SIZE, TARGET_PATCHES, target_pixel_size};
use std::ffi::{CStr, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

#[cfg(target_os = "macos")]
use crate::engine::MirrorEngine;
#[cfg(target_os = "macos")]
use crate::state::{Overlay, SelectOutcome};

pub const BARZ_MIRROR_SELECT_APPLIED: i32 = 0;
pub const BARZ_MIRROR_SELECT_STALE_FRAME: i32 = 1;
pub const BARZ_MIRROR_SELECT_NO_FRAME: i32 = 2;
pub const BARZ_MIRROR_SELECT_OUT_OF_BOUNDS: i32 = 3;
pub const BARZ_MIRROR_SELECT_ERROR: i32 = -1;

pub const BARZ_MIRROR_FIT: i32 = 0;
pub const BARZ_MIRROR_FILL: i32 = 1;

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

/// Opaque handle exposed to Swift/C.
#[derive(Debug)]
pub struct BarzMirror {
    #[cfg(target_os = "macos")]
    engine: MirrorEngine,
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

/// Enables or disables temporal EMA smoothing (off by default), always clearing history.
///
/// # Safety
/// `mirror` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_set_smoothing(mirror: *mut BarzMirror, enabled: bool) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        if let Some(mirror) = unsafe { mirror.as_mut() } {
            mirror.engine.set_smoothing(enabled);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (mirror, enabled);
    }));
}

/// Enables or disables GPU feature-change (`1 - cos`) computation for unselected trails.
///
/// # Safety
/// `mirror` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_mirror_set_trails(mirror: *mut BarzMirror, enabled: bool) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(target_os = "macos")]
        if let Some(mirror) = unsafe { mirror.as_mut() } {
            mirror.engine.set_trails(enabled);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (mirror, enabled);
    }));
}

/// Current process physical memory footprint in bytes.
#[unsafe(no_mangle)]
pub extern "C" fn barz_mirror_memory_bytes() -> u64 {
    memory::current_bytes()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_handles_nulls_and_maps_target_size_and_coordinates() {
        unsafe {
            barz_mirror_close(ptr::null_mut());
            barz_mirror_reset_basis(ptr::null_mut());
            barz_mirror_set_smoothing(ptr::null_mut(), true);
            barz_mirror_set_trails(ptr::null_mut(), true);
            assert_eq!(
                barz_mirror_select(ptr::null_mut(), 1, 0.5, 0.5, ptr::null_mut()),
                BARZ_MIRROR_SELECT_ERROR
            );
            assert!(!barz_mirror_clear_selection(ptr::null_mut(), ptr::null_mut()));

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
