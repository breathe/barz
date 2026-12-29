// barz's C interface (crates/barz-ffi): an assistant an application gives its tools to, and
// a tracker that follows boxes from one image into later ones.
//
// An assistant tells its caller each thing it does as a line of JSON; the events are listed
// in crates/barz-agent/src/record.rs.
//
// One thread at a time. Every call returns when its work is done, having told its events
// and called its tools from the calling thread: call from a queue of your own, never the
// main thread.
#ifndef BARZ_H
#define BARZ_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Why the last call on this thread that names this failed. Valid until the next such
// failure on the thread; empty if none has.
const char *barz_last_error(void);

// ---- The assistant ----

typedef struct Barz Barz;

// Told each event (or null, to drop them): `json` is `len` bytes of UTF-8 (not
// NUL-terminated), one JSON object, valid only for the call.
typedef void (*BarzEventFn)(void *context, const char *json, size_t len);

// Opens an assistant as `config` (a JSON object) says, loading its decoder and vision
// models (optional encoders such as audio are validated here and loaded on first use,
// telling their "loading" and "loaded" events during that turn). Null if it could not be
// opened, the reason told as an "error" event first.
Barz *barz_open(const char *config, BarzEventFn on_event, void *context);

// Sets the system prompt: what the model is told before the conversation.
bool barz_system(Barz *barz, const char *text);

// The user's turn: `text`, and with `rgb` not null a new photo of `height` rows of `width`
// RGB pixels, a byte a channel (`width * height * 3` readable bytes, copied before this
// returns). Tools the model calls are run before it returns. False if the turn failed (an
// "error" event says why). One photo per turn; mixed or multiple media in one turn require
// the Rust Agent.
bool barz_send(Barz *barz, const char *text, const uint8_t *rgb, size_t width, size_t height);

// The user's turn with a video: `text`, and `frames` frames laid out end to end in `rgb`,
// each `height` rows of `width` RGB pixels, a byte a channel (`frames * width * height * 3`
// readable bytes, copied before this returns; `frames`, `width` and `height` non-zero).
// `seconds` is null (for two frames a second, starting at 0) or an aligned pointer to
// `frames` readable `double`s (copied before this returns) giving when each frame was taken:
// times that are not finite, are negative, or go backwards (equal is allowed) are refused.
// One video per turn; mixed or multiple media in one turn require the Rust Agent. False if
// the turn failed (an "error" event says why; a family that takes no video, such as Gemma 4,
// refuses it and the conversation goes on).
bool barz_send_video(Barz *barz, const char *text, const uint8_t *rgb, size_t frames,
                     size_t width, size_t height, const double *seconds);

// The user's turn with an audio clip: `text`, and `sample_count` mono 32-bit float samples
// at `sample_rate` Hz laid out in `samples` (`sample_count` readable `float`s, copied
// before this returns; 16 kHz mono, 1 to 480,000 samples / 30 s, finite values only; no
// resampling). One audio clip per turn; mixed or multiple media in one turn require the
// Rust Agent. False if the turn failed (an "error" event says why; a model without audio
// support refuses it and the conversation goes on).
bool barz_send_audio(Barz *barz, const char *text, const float *samples, size_t sample_count,
                     uint32_t sample_rate);

// Turns the model's thinking on or off, from its next turn. Thinking is slower, and what
// lets the model take a request in steps.
void barz_set_thinking(Barz *barz, bool on);

// Closes an assistant. The handle is not used again.
void barz_close(Barz *barz);

// ---- Tools ----

// A tool call in progress: valid only while its callback runs.
typedef struct BarzCall BarzCall;

// Runs a tool the model called: `arguments` is `len` bytes of UTF-8 (not NUL-terminated),
// the call's arguments as one JSON object. Give the result with barz_call_result before
// returning.
typedef void (*BarzToolFn)(void *context, BarzCall *call, const char *arguments, size_t len);

// Declares a tool the model may call. `declaration` is an OpenAI-style function as JSON:
//   {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}
// `run` is called with `context` each time the model calls it, during barz_send,
// barz_send_video, or barz_send_audio. The model's calls are held to the declaration's
// schema. False (barz_last_error) for a declaration that is not one.
bool barz_register_tool(Barz *barz, const char *declaration, BarzToolFn run, void *context);

// Gives a call its result: `len` bytes of UTF-8, any JSON value, which goes back to the
// model. Copied before this returns. False (barz_last_error) for bytes that are not JSON.
bool barz_call_result(BarzCall *call, const char *json, size_t len);

// Asks the model something on the side, apart from the conversation: answered in full, in
// at most `max_tokens`, before this returns. With `with_image`, about the conversation's
// newest photo (a turn that showed only a video or audio clip adds no image, so a tool sees
// an older photo, or none). The answer is `*len` bytes of UTF-8 (not NUL-terminated), valid
// until the call next asks or its callback returns. Null if it failed (barz_last_error).
const char *barz_call_ask(BarzCall *call, const char *question, bool with_image, size_t max_tokens, size_t *len);

// Has the model find `what` in the conversation's newest photo (as barz_call_ask: a turn
// that showed only a video or audio clip adds no image), asked and read in the model's own
// form for boxes. The answer, held as barz_call_ask's, is JSON:
//   {"question": ..., "answer": ..., "boxes": [{"label", "x0", "y0", "x1", "y1"}, ...]}
// the boxes in fractions of the image. Null if it failed (barz_last_error).
const char *barz_call_detect(BarzCall *call, const char *what, size_t *len);

// ---- The tracker ----

typedef struct BarzTracker BarzTracker;

// Where a box is in a followed frame, in fractions of it. A box is reported as found only
// on evidence from the thing itself (local keypoint matches or a passing dense template
// match); scene-only projections are not emitted.
typedef struct BarzFollowed {
  // Whether the box was found; the rest is meaningless if not.
  bool found;
  // True when placed by local keypoint matches inside the box itself (strong evidence,
  // confirmed); false when placed by dense template matching (weak evidence, estimated).
  bool own;
  // How many local keypoint matches agreed with where it was placed (0 for dense matches).
  size_t agreed;
  // Its four corners, x then y, from the top left clockwise: the box turned and scaled.
  double corners[8];
} BarzFollowed;

// Opens a tracker with LiftFeat converted to LiteRT at `model`, on the GPU or the CPU.
// Null if it could not be loaded (barz_last_error).
BarzTracker *barz_tracker_open(const char *model, bool on_gpu);

// Takes an image as the reference: the one boxes are drawn on, and later frames are
// matched against. False if it failed (barz_last_error).
bool barz_tracker_reference(BarzTracker *tracker, const uint8_t *rgb, size_t width, size_t height);

// Where each of `count` boxes drawn on the reference is in a later frame of the same
// scene, lying as the reference did. `boxes` is four numbers a box (left, top, right,
// bottom, in fractions of the image); `out` takes a result for each. False if nothing is
// being followed or it failed (barz_last_error).
bool barz_tracker_follow(BarzTracker *tracker, const uint8_t *rgb, size_t width, size_t height,
                         const double *boxes, size_t count, BarzFollowed *out);

// Forgets the reference: nothing is followed until another is taken.
void barz_tracker_stop(BarzTracker *tracker);

// Closes a tracker. The handle is not used again.
void barz_tracker_close(BarzTracker *tracker);

#ifdef __cplusplus
}
#endif

#endif
