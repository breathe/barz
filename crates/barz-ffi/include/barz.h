// barz's C interface (crates/barz-ffi): an assistant that looks at a photo with its user,
// draws boxes on it and follows them into later frames, telling its caller each thing it
// does as a line of JSON. The events are listed in crates/barz-ffi/src/assistant.rs.
//
// One thread at a time. Every call returns when its work is done, having told its events
// from the calling thread: call from a queue of your own, never the main thread.
#ifndef BARZ_H
#define BARZ_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Barz Barz;

// Told each event (or null, to drop them): `json` is `len` bytes of UTF-8 (not
// NUL-terminated), one JSON object, valid only for the call.
typedef void (*BarzEventFn)(void *context, const char *json, size_t len);

// Opens an assistant as `config` (a JSON object) says, loading its models. Null if it
// could not be opened, the reason told as an "error" event first.
Barz *barz_open(const char *config, BarzEventFn on_event, void *context);

// The user's turn: `text`, and with `rgb` not null a new photo of `height` rows of `width`
// RGB pixels, a byte a channel, copied before this returns. False if the turn failed.
bool barz_send(Barz *barz, const char *text, const uint8_t *rgb, size_t width, size_t height);

// One later frame of the scene being followed, lying as the photo did. Tells a
// "track_frame" event. False if nothing is being followed or it failed.
bool barz_track_frame(Barz *barz, const uint8_t *rgb, size_t width, size_t height);

// Ends following, if it was on.
void barz_stop_tracking(Barz *barz);

// Turns the model's thinking on or off, from its next turn. Thinking is slower, and what
// lets the model take a request in steps.
void barz_set_thinking(Barz *barz, bool on);

// Closes an assistant. The handle is not used again.
void barz_close(Barz *barz);

#ifdef __cplusplus
}
#endif

#endif
