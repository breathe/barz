// The camera app's C interface (apps/camera/core): an assistant that looks at a photo with
// its user, draws boxes on what it is asked to find and follows them into later frames,
// telling its caller each thing it does as a line of JSON. The events are listed in
// crates/barz-agent/src/record.rs (any assistant's) and apps/camera/core/src/lib.rs (the
// camera's own).
//
// The library this comes with (libbarz_camera.a) holds barz's own C interface too
// (crates/barz-ffi/include/barz.h).
//
// One thread at a time. Every call returns when its work is done, having told its events
// from the calling thread: call from a queue of your own, never the main thread.
#ifndef BARZ_CAMERA_H
#define BARZ_CAMERA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BarzCamera BarzCamera;

// Told each event (or null, to drop them): `json` is `len` bytes of UTF-8 (not
// NUL-terminated), one JSON object, valid only for the call. The same type as barz.h's.
#ifndef BARZ_H
typedef void (*BarzEventFn)(void *context, const char *json, size_t len);
#endif

// Opens the camera's assistant as `config` (a JSON object) says, loading its models. Null
// if it could not be opened, the reason told as an "error" event first.
BarzCamera *barz_camera_open(const char *config, BarzEventFn on_event, void *context);

// The user's turn: `text`, and with `rgb` not null a new photo of `height` rows of `width`
// RGB pixels, a byte a channel, copied before this returns. False if the turn failed.
bool barz_camera_send(BarzCamera *camera, const char *text, const uint8_t *rgb, size_t width, size_t height);

// One later frame of the scene being followed, lying as the photo did. Tells a
// "track_frame" event. False if nothing is being followed or it failed.
bool barz_camera_track_frame(BarzCamera *camera, const uint8_t *rgb, size_t width, size_t height);

// Ends following, if it was on.
void barz_camera_stop_tracking(BarzCamera *camera);

// Turns the model's thinking on or off, from its next turn. Thinking is slower, and what
// lets the model take a request in steps.
void barz_camera_set_thinking(BarzCamera *camera, bool on);

// Closes the camera's assistant. The handle is not used again.
void barz_camera_close(BarzCamera *camera);

#ifdef __cplusplus
}
#endif

#endif
