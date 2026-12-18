//! The camera's C interface (`include/barz_camera.h`): what the iOS app calls. It follows
//! barz's own (`barz-ffi`) in everything: events through one callback, one thread at a time,
//! no panic across it.

use crate::{Camera, Config};
use barz_ffi::{BarzEventFn, guarded, photo, pixels, sink, tell_unopened, text};
use std::ffi::{c_char, c_void};

/// An open camera assistant: what a handle points to.
#[derive(Debug)]
pub struct BarzCamera {
    camera: Camera,
}

/// Opens the camera's assistant as `config` (JSON, [`Config::from_json`]) says, loading its
/// models. Every event from then on goes to `on_event` with `context`. Null if it could not
/// be opened, the reason told as an `error` event first.
///
/// # Safety
/// `config` is a NUL-terminated string. `on_event` may be called, with `context`, during
/// this and every later call on the handle, from the calling thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_camera_open(
    config: *const c_char,
    on_event: BarzEventFn,
    context: *mut c_void,
) -> *mut BarzCamera {
    let tell = sink(on_event, context);
    let mut opened = std::ptr::null_mut();
    guarded(|| {
        let config = unsafe { text(config) }
            .ok_or_else(|| "the configuration is not UTF-8".to_string())
            .and_then(Config::from_json);
        match config {
            Ok(config) => {
                if let Ok(camera) = Camera::open(&config, tell) {
                    opened = Box::into_raw(Box::new(BarzCamera { camera }));
                }
            }
            Err(message) => tell_unopened(tell, &message),
        }
        true
    });
    opened
}

/// The user's turn: `text`, and with `rgb` not null a new photo of `height` rows of `width`
/// RGB pixels (a byte a channel, copied before this returns). Returns when the turn is
/// over, its events told on the way. False if it failed (an `error` event says why).
///
/// # Safety
/// `camera` is a handle [`barz_camera_open`] gave and [`barz_camera_close`] has not taken.
/// `text` is a NUL-terminated string. `rgb` is null or `width * height * 3` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_camera_send(
    camera: *mut BarzCamera,
    text_: *const c_char,
    rgb: *const u8,
    width: usize,
    height: usize,
) -> bool {
    guarded(|| {
        let (Some(camera), Some(text)) = (unsafe { camera.as_mut() }, unsafe { text(text_) }) else {
            return false;
        };
        let Ok(photo) = (unsafe { photo(rgb, width, height) }) else {
            return false;
        };
        camera.camera.send(text, photo).is_ok()
    })
}

/// One later frame of the scene being followed (as [`barz_camera_send`]'s photo): tells a
/// `track_frame` event with where each box is. False if nothing is being followed or it
/// failed.
///
/// # Safety
/// As [`barz_camera_send`]; `rgb` is `width * height * 3` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_camera_track_frame(
    camera: *mut BarzCamera,
    rgb: *const u8,
    width: usize,
    height: usize,
) -> bool {
    guarded(|| {
        let (Some(camera), Some(rgb)) = (unsafe { camera.as_mut() }, unsafe { pixels(rgb, width, height) }) else {
            return false;
        };
        camera.camera.track_frame(rgb, width, height).is_ok()
    })
}

/// Ends following, if it was on (a `tracking` event says so).
///
/// # Safety
/// `camera` is a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_camera_stop_tracking(camera: *mut BarzCamera) {
    guarded(|| {
        if let Some(camera) = unsafe { camera.as_mut() } {
            camera.camera.stop_following();
        }
        true
    });
}

/// Turns the model's thinking on or off, from its next turn (a `thinking_set` event says
/// so). Thinking is slower, and what lets the model take a request in steps.
///
/// # Safety
/// `camera` is a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_camera_set_thinking(camera: *mut BarzCamera, on: bool) {
    guarded(|| {
        if let Some(camera) = unsafe { camera.as_mut() } {
            camera.camera.set_thinking(on);
        }
        true
    });
}

/// Closes the camera's assistant, freeing its models. The handle is not used again.
///
/// # Safety
/// `camera` is null or a handle [`barz_camera_open`] gave, closed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn barz_camera_close(camera: *mut BarzCamera) {
    if !camera.is_null() {
        guarded(|| {
            drop(unsafe { Box::from_raw(camera) });
            true
        });
    }
}
