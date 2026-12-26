// The Mac front-camera DINOv3 mirror's C interface (apps/mirror/core).
//
// Strictly single-threaded per handle: create, drive, and close a BarzMirror exclusively from
// one dedicated OS thread (not a GCD serial queue whose backing pthread can change, because
// MLX binds its GPU stream per OS thread). Never call into the same handle from two threads.
// Pointers inside BarzMirrorOverlay borrow buffers owned by the handle and remain valid until
// the next call on that handle.
#ifndef BARZ_MIRROR_H
#define BARZ_MIRROR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BarzMirror BarzMirror;
typedef struct BarzMirrorChat BarzMirrorChat;
typedef struct BarzMirrorChatCancel BarzMirrorChatCancel;
typedef struct BarzMirrorDescribe BarzMirrorDescribe;
typedef struct BarzMirrorDetail BarzMirrorDetail;

// Result codes for barz_mirror_select.
enum {
    BARZ_MIRROR_SELECT_APPLIED = 0,
    BARZ_MIRROR_SELECT_STALE_FRAME = 1,
    BARZ_MIRROR_SELECT_NO_FRAME = 2,
    BARZ_MIRROR_SELECT_OUT_OF_BOUNDS = 3,
    BARZ_MIRROR_SELECT_ERROR = -1,
};

// Display content modes for barz_mirror_view_to_uv.
enum {
    BARZ_MIRROR_FIT = 0,
    BARZ_MIRROR_FILL = 1,
};

// Base view modes for BarzMirrorProgram.view_mode.
enum {
    BARZ_MIRROR_VIEW_OVERLAY = 0,
    BARZ_MIRROR_VIEW_SEMANTIC = 1,
    BARZ_MIRROR_VIEW_CAMERA = 2,
};

// Target kinds for BarzMirrorProgram.target_kind.
enum {
    BARZ_MIRROR_TARGET_NONE = 0,
    BARZ_MIRROR_TARGET_CURRENT_CLICK = 1,
    BARZ_MIRROR_TARGET_DETECTED = 2,
};

// Effect tint kinds for BarzMirrorProgram.{trails_tint, particles_tint}.
enum {
    BARZ_MIRROR_TINT_SEMANTIC = 0,
    BARZ_MIRROR_TINT_GOLD = 1,
    BARZ_MIRROR_TINT_CYAN = 2,
    BARZ_MIRROR_TINT_MAGENTA = 3,
    BARZ_MIRROR_TINT_WHITE = 4,
};

// Action kinds emitted by a chat turn (BarzMirrorChatAction.kind).
enum {
    BARZ_MIRROR_CHAT_ACTION_NONE = 0,
    BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM = 1,
    BARZ_MIRROR_CHAT_ACTION_UNDO = 2,
    BARZ_MIRROR_CHAT_ACTION_RESET = 3,
    BARZ_MIRROR_CHAT_ACTION_DESCRIBE_CLICK = 4,
};

// Concrete click-describer model kinds.
enum {
    BARZ_MIRROR_DESCRIBE_MODEL_OFF = 0,
    BARZ_MIRROR_DESCRIBE_MODEL_QWEN4_4BIT = 1,
    BARZ_MIRROR_DESCRIBE_MODEL_GEMMA4_12B_8BIT = 2,
};

// Result status codes for barz_mirror_describe_click.
enum {
    BARZ_MIRROR_DESCRIBE_OK = 0,
    BARZ_MIRROR_DESCRIBE_CANCELLED = 1,
    BARZ_MIRROR_DESCRIBE_QUESTION_TOO_LONG = 2,
    BARZ_MIRROR_DESCRIBE_ERROR = -1,
};

// Result status codes for barz_mirror_chat_commit_action.
enum {
    BARZ_MIRROR_CHAT_COMMIT_APPLIED = 0,
    BARZ_MIRROR_CHAT_COMMIT_SUPERSEDED = 1,
    BARZ_MIRROR_CHAT_COMMIT_STALE_REVISION = 2,
    BARZ_MIRROR_CHAT_COMMIT_ERROR = -1,
};

// Result status codes for barz_mirror_chat_run_turn.
enum {
    BARZ_MIRROR_CHAT_TURN_OK = 0,
    BARZ_MIRROR_CHAT_TURN_CANCELLED = 1,
    BARZ_MIRROR_CHAT_TURN_ERROR = -1,
};

// Snapshot of the applied visualization program (the single source of truth for all mirror
// display settings) together with its monotonic `control_revision` and undo availability.
typedef struct BarzMirrorProgram {
    uint64_t control_revision;
    uint32_t view_mode;
    float blend;
    bool smoothing;
    uint32_t target_kind;
    float dim_background;
    bool trails_enabled;
    float trails_half_life_s;
    float trails_intensity;
    uint32_t trails_tint;
    bool particles_enabled;
    uint32_t particles_tint;
    float particle_detail_pull;
    float particle_motion_carry;
    bool can_undo;
    uint32_t undo_depth;
} BarzMirrorProgram;

// Flat optional patch applied atomically through barz_mirror_apply_program_patch.
// Zero-initialize and set only the `has_*` flags and values to change.
typedef struct BarzMirrorProgramPatch {
    bool has_view_mode;
    uint32_t view_mode;
    bool has_blend;
    float blend;
    bool has_smoothing;
    bool smoothing;
    bool has_target_kind;
    uint32_t target_kind;
    bool has_dim_background;
    float dim_background;
    bool has_trails_enabled;
    bool trails_enabled;
    bool has_trails_half_life_s;
    float trails_half_life_s;
    bool has_trails_intensity;
    float trails_intensity;
    bool has_trails_tint;
    uint32_t trails_tint;
    bool has_particles_enabled;
    bool particles_enabled;
    bool has_particles_tint;
    uint32_t particles_tint;
    bool has_particle_detail_pull;
    float particle_detail_pull;
    bool has_particle_motion_carry;
    float particle_motion_carry;
} BarzMirrorProgramPatch;

// Snapshot captured on the engine worker when a chat turn begins, pairing its monotonic
// request_id, submit_revision, and active_click_id with the applied image-free program state.
typedef struct BarzMirrorChatSnapshot {
    uint64_t request_id;
    uint64_t submit_revision;
    uint64_t active_click_id;
    BarzMirrorProgram program;
    bool has_active_click;
    bool can_undo;
    bool reduce_motion;
} BarzMirrorChatSnapshot;

// Unmirrored RGB8 source still pinned when a click was accepted on `expected_frame_id`.
// `rgb` borrows the engine's buffer until the next call on `mirror`.
typedef struct BarzMirrorPinnedStill {
    uint64_t click_id;
    uint64_t frame_id;
    float u;
    float v;
    size_t width;
    size_t height;
    const uint8_t *rgb;
    size_t rgb_len;
} BarzMirrorPinnedStill;

// Timing and metadata returned by barz_mirror_describe_click.
typedef struct BarzMirrorDescribeResult {
    uint32_t model_kind;
    bool truncated;
    double vision_ms;
    double prefill_ms;
    double decode_ms;
    double total_ms;
    uint32_t image_tokens;
    uint32_t answer_tokens;
} BarzMirrorDescribeResult;

// Validated action staged by one chat turn.
typedef struct BarzMirrorChatAction {
    uint32_t kind;
    BarzMirrorProgramPatch patch;
} BarzMirrorChatAction;

// Timing and staged action returned by barz_mirror_chat_run_turn.
typedef struct BarzMirrorChatTurnResult {
    uint64_t request_id;
    BarzMirrorChatAction action;
    uint32_t tool_calls;
    double prefill_ms;
    double decode_ms;
    double total_ms;
} BarzMirrorChatTurnResult;

// One processed overlay frame. `rgb` has `height_patches * width_patches * 3` bytes;
// `similarity` has `height_patches * width_patches` bytes when `has_query` is true (else
// NULL and `similarity_len == 0`); `feature_change` has `height_patches * width_patches`
// bytes when `has_feature_change` is true (only when trails are enabled, unselected, same
// grid as previous frame, and within 500 ms capture gap; else NULL and 0). All pointers
// stay valid until the next call on the handle.
typedef struct BarzMirrorOverlay {
    uint64_t frame_id;
    uint64_t capture_ns;
    uint64_t effect_generation;
    size_t src_width;
    size_t src_height;
    size_t height_patches;
    size_t width_patches;
    bool mirrored;
    bool basis_ready;
    bool has_query;
    bool has_feature_change;
    size_t selected_py;
    size_t selected_px;
    float selected_u;
    float selected_v;
    size_t peak_py;
    size_t peak_px;
    float peak_sim;
    double model_ms;
    const uint8_t *rgb;
    size_t rgb_len;
    const uint8_t *similarity;
    size_t similarity_len;
    const uint8_t *feature_change;
    size_t feature_change_len;
} BarzMirrorOverlay;

// Opens DINOv3 ViT-S/16 from `weights_dir` (local directory holding config.json,
// preprocessor_config.json, model.safetensors). `use_fp16` selects FP16 (recommended) vs
// FP32. Returns NULL on failure, writing a NUL-terminated UTF-8 message into `err_buf` if
// non-NULL and `err_cap > 0`.
BarzMirror *barz_mirror_open(
    const char *weights_dir,
    bool use_fp16,
    char *err_buf,
    size_t err_cap
);

// Closes a handle returned by barz_mirror_open. NULL is a no-op.
void barz_mirror_close(BarzMirror *mirror);

// Computes the aspect-preserving target pixel size (~1,024 patches, multiples of 16) for a
// source frame of `src_width` x `src_height`. Swift can pre-shrink with vImage directly to
// this size before calling barz_mirror_step.
void barz_mirror_target_size(
    size_t src_width,
    size_t src_height,
    size_t *out_width,
    size_t *out_height
);

// Maps a point (`x`, `y`) in a view of size (`view_width`, `view_height`) with top-left
// origin to normalized source-image coordinates (`*out_u`, `*out_v`) in [0, 1]^2, accounting
// for aspect fit/fill and horizontal mirroring. Returns false if the point lies in letterbox
// bars outside the image.
bool barz_mirror_view_to_uv(
    double view_width,
    double view_height,
    double img_width,
    double img_height,
    bool mirrored,
    int32_t fit_mode,
    double x,
    double y,
    float *out_u,
    float *out_v
);

// Runs DINOv3 on one RGB8 frame (`width` x `height`, `width * height * 3` bytes).
// `src_width` x `src_height` records the original camera/frame dimensions (may differ from
// `width` x `height` when the caller pre-shrunk with vImage to barz_mirror_target_size).
// Populates `*out_overlay` on success and returns true.
bool barz_mirror_step(
    BarzMirror *mirror,
    uint64_t frame_id,
    uint64_t capture_ns,
    const uint8_t *rgb,
    size_t width,
    size_t height,
    size_t src_width,
    size_t src_height,
    bool mirrored,
    BarzMirrorOverlay *out_overlay
);

// Selects the patch at normalized source-image coordinates (`u`, `v`) in [0, 1]^2 from the
// displayed overlay identified by `expected_frame_id` in the engine's 4-frame feature ring,
// and applies the resulting query immediately to the newest frame's overlay. Rejects with
// BARZ_MIRROR_SELECT_STALE_FRAME if `expected_frame_id` has already aged out of the ring.
int32_t barz_mirror_select(
    BarzMirror *mirror,
    uint64_t expected_frame_id,
    float u,
    float v,
    BarzMirrorOverlay *out_overlay
);

// Clears any active click selection and resets similarity smoothing history. If an overlay
// exists and `out_overlay` is non-NULL, populates it with `has_query = false`.
bool barz_mirror_clear_selection(BarzMirror *mirror, BarzMirrorOverlay *out_overlay);

// Reads the unmirrored source RGB still pinned when the active click was applied on
// `expected_frame_id`. Returns false if no click still is currently pinned.
bool barz_mirror_get_pinned_still(
    const BarzMirror *mirror,
    BarzMirrorPinnedStill *out_still
);

// --- Dedicated click describer worker (BarzMirrorDescribe*, single OS thread) ---

// Opens a click describer model (BARZ_MIRROR_DESCRIBE_MODEL_QWEN4_4BIT or
// BARZ_MIRROR_DESCRIBE_MODEL_GEMMA4_12B_8BIT) from `weights_dir` on its own dedicated OS
// thread, validating config.json model_type and quantization before allocating weights.
// Returns NULL on failure.
BarzMirrorDescribe *barz_mirror_describe_open(
    uint32_t model_kind,
    const char *weights_dir,
    char *err_buf,
    size_t err_cap
);

// Validates that `weights_dir` matches `model_kind` (model_type, quantization, required files)
// without loading any MLX weights.
bool barz_mirror_describe_validate_dir(
    uint32_t model_kind,
    const char *weights_dir,
    char *err_buf,
    size_t err_cap
);

// Reports current and maximum simultaneous live BarzMirrorDescribe handles in this process.
void barz_mirror_describe_live_handle_stats(
    size_t *out_live,
    size_t *out_max,
    bool reset_max
);

// Closes a describer handle, dropping every MLX array and clearing MLX's buffer cache.
void barz_mirror_describe_close(BarzMirrorDescribe *describer);

// Sets an optional prefill chunk size in tokens (0 = single-pass full prompt prefill).
void barz_mirror_describe_set_prefill_chunk(
    BarzMirrorDescribe *describer,
    size_t chunk_tokens
);

// Runs one stateless click-grounded description on `still_rgb` (width x height) marked at
// unmirrored source coordinates (u, v), forwarding `question` verbatim (or using the default
// "What's this?" question when NULL/empty).
int32_t barz_mirror_describe_click(
    BarzMirrorDescribe *describer,
    const BarzMirrorChatCancel *cancel,
    uint64_t request_id,
    const uint8_t *still_rgb,
    size_t width,
    size_t height,
    float u,
    float v,
    const char *question,
    uint32_t max_answer_tokens,
    BarzMirrorDescribeResult *out_result,
    char *answer_buf,
    size_t answer_cap,
    char *err_buf,
    size_t err_cap
);

// Evaluation entry point matching barz_mirror_describe_click with explicit `use_system_prompt`
// control (used by self-test click-QA benchmarks with a frozen prompt).
int32_t barz_mirror_describe_click_eval(
    BarzMirrorDescribe *describer,
    const BarzMirrorChatCancel *cancel,
    uint64_t request_id,
    const uint8_t *still_rgb,
    size_t width,
    size_t height,
    float u,
    float v,
    const char *question,
    bool use_system_prompt,
    uint32_t max_answer_tokens,
    BarzMirrorDescribeResult *out_result,
    char *answer_buf,
    size_t answer_cap,
    char *err_buf,
    size_t err_cap
);

// Reports current MLX active and cache memory in bytes (0 on non-macOS).
void barz_mirror_mlx_memory_bytes(size_t *out_active, size_t *out_cache);

// Clears the locked semantic colour basis (and colour EMA history) so the next non-degenerate
// frame fits and locks a fresh basis. Also bumps control_revision and effect_generation.
void barz_mirror_reset_basis(BarzMirror *mirror);

// Writes the RGB colour in [0, 1]^3 for `tint_kind` and returns true for named tints (Gold,
// Cyan, Magenta, White), or returns false for BARZ_MIRROR_TINT_SEMANTIC / unknown values.
bool barz_mirror_tint_rgb(
    uint32_t tint_kind,
    float *out_r,
    float *out_g,
    float *out_b
);

// Reads the currently applied VisualProgram, its monotonic control_revision, and undo state.
bool barz_mirror_get_program(
    const BarzMirror *mirror,
    BarzMirrorProgram *out_program
);

// Atomically validates and applies `patch` onto the engine's VisualProgram (the single source
// of truth for all mirror settings). Writes the resulting program (including its applied
// control_revision) into `*out_program` on success. When the patch rebuilds the overlay (e.g.
// clearing a target or toggling effects/smoothing), writes `*out_overlay` and sets
// `*out_has_overlay = true`; otherwise sets `*out_has_overlay = false`. On failure, leaves all
// engine state untouched, writes a UTF-8 explanation into `err_buf`, and returns false.
bool barz_mirror_apply_program_patch(
    BarzMirror *mirror,
    const BarzMirrorProgramPatch *patch,
    bool record_undo,
    BarzMirrorProgram *out_program,
    BarzMirrorOverlay *out_overlay,
    bool *out_has_overlay,
    char *err_buf,
    size_t err_cap
);

// Atomically undoes the last program or selection change, restoring both VisualProgram and
// the exact prior DINOv3 query vector. Sets `*out_did_undo = false` if the undo stack is
// empty. Writes the applied program (with its new control_revision) into `*out_program` and
// any rebuilt overlay into `*out_overlay` (`*out_has_overlay`).
bool barz_mirror_undo_program(
    BarzMirror *mirror,
    BarzMirrorProgram *out_program,
    BarzMirrorOverlay *out_overlay,
    bool *out_has_overlay,
    bool *out_did_undo,
    char *err_buf,
    size_t err_cap
);

// Atomically resets VisualProgram back to defaults and clears any active selection (pushing
// the prior state onto the undo stack so Reset itself can be undone). Writes the applied
// program and any rebuilt overlay.
bool barz_mirror_reset_program(
    BarzMirror *mirror,
    BarzMirrorProgram *out_program,
    BarzMirrorOverlay *out_overlay,
    bool *out_has_overlay,
    char *err_buf,
    size_t err_cap
);

// Informs the engine whether macOS Reduce Motion is currently active so unselected GPU
// feature-change computation is skipped while paused without mutating program.trails_enabled.
void barz_mirror_set_reduce_motion(BarzMirror *mirror, bool reduce_motion);

// --- Chat request coordination on the mirror engine worker (BarzMirror*) ---

// Begins a new chat request on the engine worker, superseding any earlier in-flight request
// even when control_revision has not changed, and writes the applied state snapshot into
// `*out_snapshot`.
bool barz_mirror_chat_begin_request(
    BarzMirror *mirror,
    BarzMirrorChatSnapshot *out_snapshot
);

// Marks `request_id` cancelled on the engine worker (passing 0 cancels whichever request is
// currently active) so any late commit from chatWorker is rejected as SUPERSEDED.
void barz_mirror_chat_cancel_request(
    BarzMirror *mirror,
    uint64_t request_id
);

// Validates BOTH `active_chat_request_id == request_id` and `control_revision == submit_revision`
// immediately before mutating anything on the engine worker, then applies `action` atomically as
// a discrete Chat edit (never coalescing with hand slider undo entries in either direction).
// Writes the status into `*out_status` (APPLIED / SUPERSEDED / STALE_REVISION / ERROR) and, on
// APPLIED, writes the resulting program (with its new applied control_revision) into `*out_program`
// and any rebuilt overlay into `*out_overlay`.
bool barz_mirror_chat_commit_action(
    BarzMirror *mirror,
    uint64_t request_id,
    uint64_t submit_revision,
    const BarzMirrorChatAction *action,
    BarzMirrorProgram *out_program,
    BarzMirrorOverlay *out_overlay,
    bool *out_has_overlay,
    int32_t *out_status,
    char *err_buf,
    size_t err_cap
);

// --- Lock-free monotonic cancellation token (safe to call from any thread) ---

BarzMirrorChatCancel *barz_mirror_chat_cancel_new(void);
void barz_mirror_chat_cancel_free(BarzMirrorChatCancel *cancel);
void barz_mirror_chat_cancel_up_to(const BarzMirrorChatCancel *cancel, uint64_t request_id);
bool barz_mirror_chat_cancel_is_cancelled(const BarzMirrorChatCancel *cancel, uint64_t request_id);

// --- Image-free Gemma 4 E2B chat worker (BarzMirrorChat*, single dedicated OS thread) ---

// Opens Gemma 4 E2B MLX (stored 4-bit weights) from `weights_dir` on the Mac GPU. Must be
// created, driven, and closed exclusively on its own dedicated OS thread (separate from
// DINOv3's inferenceWorker). Returns NULL on failure.
BarzMirrorChat *barz_mirror_chat_open(
    const char *weights_dir,
    char *err_buf,
    size_t err_cap
);

// Closes a handle returned by barz_mirror_chat_open. NULL is a no-op.
void barz_mirror_chat_close(BarzMirrorChat *chat);

// Runs one image-free chat turn for `snapshot->request_id`, checking `cancel` before starting,
// on every generated token, and between rounds. Stages messages in pending_turn without
// appending to retained history until the caller invokes barz_mirror_chat_accept_turn.
// Returns BARZ_MIRROR_CHAT_TURN_OK, BARZ_MIRROR_CHAT_TURN_CANCELLED, or BARZ_MIRROR_CHAT_TURN_ERROR.
int32_t barz_mirror_chat_run_turn(
    BarzMirrorChat *chat,
    const BarzMirrorChatCancel *cancel,
    const BarzMirrorChatSnapshot *snapshot,
    const char *user_text,
    BarzMirrorChatTurnResult *out_result,
    char *reply_buf,
    size_t reply_cap,
    char *filled_buf,
    size_t filled_cap,
    char *err_buf,
    size_t err_cap
);

// Commits the staged turn for `request_id` into retained chat history (call only after
// barz_mirror_chat_commit_action returns APPLIED).
bool barz_mirror_chat_accept_turn(BarzMirrorChat *chat, uint64_t request_id);

// Discards any staged turn for `request_id` (passing 0 discards any pending turn) so cancelled,
// superseded, or stale turns never enter retained history.
void barz_mirror_chat_discard_turn(BarzMirrorChat *chat, uint64_t request_id);

// Clears all retained and pending chat history (for "New Chat").
void barz_mirror_chat_clear_history(BarzMirrorChat *chat);

// Number of completed turns currently retained in E2B's working history.
uint32_t barz_mirror_chat_retained_turns(const BarzMirrorChat *chat);

// --- LiftFeat fine-detail particle field worker (BarzMirrorDetail*, single OS thread) ---

// Borrowed output of one processed LiftFeat detail field, aligned to source-image UV [0, 1]^2.
// `grad_xy` points to `field_w * field_h * 2` interleaved float32 (du, dv) pull vectors and
// remains valid until the next call on the handle.
typedef struct BarzMirrorDetailField {
    uint64_t frame_id;
    uint64_t capture_ns;
    size_t src_width;
    size_t src_height;
    size_t field_w;
    size_t field_h;
    double model_ms;
    const float *grad_xy;
    size_t grad_xy_len;
} BarzMirrorDetailField;

// Opens LiftFeat (`liftfeat_480x640.tflite`) on LiteRT Metal GPU (FP32). Must be created,
// driven, and closed on its own dedicated OS thread (separate from DINOv3's inferenceWorker
// and E2B's chatWorker). Returns NULL on failure.
BarzMirrorDetail *barz_mirror_detail_open(
    const char *model_path,
    char *err_buf,
    size_t err_cap
);

// Closes a handle returned by barz_mirror_detail_open. NULL is a no-op.
void barz_mirror_detail_close(BarzMirrorDetail *detail);

// Borrowed DINOv3 similarity grid (`0..=255`) passed to barz_mirror_detail_compute_motion.
typedef struct BarzMirrorSimMask {
    size_t width_patches;
    size_t height_patches;
    uint64_t capture_ns;
    uint64_t effect_generation;
    const uint8_t *similarity;
    size_t similarity_len;
} BarzMirrorSimMask;

// Composable cumulative in-region motion carry output returned by barz_mirror_detail_compute_motion.
typedef struct BarzMirrorMotionStep {
    uint64_t frame_id;
    uint64_t prev_capture_ns;
    uint64_t capture_ns;
    uint64_t effect_generation;
    uint64_t track_id;
    uint64_t motion_seq;
    float step_du;
    float step_dv;
    double cum_du;
    double cum_dv;
    uint32_t inliers;
    uint32_t region_matches;
    bool emitted;
    double motion_ms;
} BarzMirrorMotionStep;

// Resets temporal detail-field smoothing and motion tracking (call on disable/re-enable,
// camera switch, rotation, or clear selection). NULL is a no-op.
void barz_mirror_detail_reset(BarzMirrorDetail *detail);

// Resets only Detail temporal smoothing. NULL is a no-op.
void barz_mirror_detail_reset_detail(BarzMirrorDetail *detail);

// Resets only Motion reference features and cumulative displacement (call on Motion 0 -> on
// while Detail keeps the worker alive). NULL is a no-op.
void barz_mirror_detail_reset_motion(BarzMirrorDetail *detail);

// Runs LiftFeat ONCE on one RGB8 frame, optionally returning the Detail UV gradient field
// immediately (so the caller can publish Detail BEFORE Motion matching) and/or stashing raw
// tensors for the immediately following barz_mirror_detail_compute_motion call.
bool barz_mirror_detail_step_frame(
    BarzMirrorDetail *detail,
    uint64_t frame_id,
    uint64_t capture_ns,
    const uint8_t *rgb,
    size_t width,
    size_t height,
    size_t src_width,
    size_t src_height,
    bool want_detail,
    bool want_motion,
    BarzMirrorDetailField *out_field,
    bool *out_has_field,
    double *out_network_ms,
    char *err_buf,
    size_t err_cap
);

// Runs in-region Motion matching on the raw outputs stashed by the preceding
// barz_mirror_detail_step_frame call (zero second GPU pass).
bool barz_mirror_detail_compute_motion(
    BarzMirrorDetail *detail,
    uint64_t effect_generation,
    const BarzMirrorSimMask *prev_mask,
    const BarzMirrorSimMask *cur_mask,
    BarzMirrorMotionStep *out_motion,
    char *err_buf,
    size_t err_cap
);

// Runs LiftFeat's pooled-heatmap fast path on one RGB8 frame (`width` x `height`, where
// `src_width` x `src_height` is the original camera frame size for aspect-isotropic gradients)
// and writes the capture-time-smoothed UV gradient field into `*out_field`. Returns true on
// success.
bool barz_mirror_detail_step(
    BarzMirrorDetail *detail,
    uint64_t frame_id,
    uint64_t capture_ns,
    const uint8_t *rgb,
    size_t width,
    size_t height,
    size_t src_width,
    size_t src_height,
    BarzMirrorDetailField *out_field,
    char *err_buf,
    size_t err_cap
);

// Current process physical memory footprint in bytes (0 if unavailable on this platform).
uint64_t barz_mirror_memory_bytes(void);

// Compares DINOv3 patch features produced from a caller-shrunk RGB8 frame (`shrunk_rgb`,
// `target_width` x `target_height`) against the exact CPU resize of the full RGB8 frame
// (`full_rgb`, `src_width` x `src_height`). Does not mutate basis, query, or EMA state.
// Used by `--selftest` to validate fast vImage downscaling against exact CPU preprocessing.
bool barz_mirror_compare_resized(
    BarzMirror *mirror,
    const uint8_t *full_rgb,
    size_t src_width,
    size_t src_height,
    const uint8_t *shrunk_rgb,
    size_t target_width,
    size_t target_height,
    double *out_mean_cos,
    double *out_min_cos,
    double *out_cpu_preprocess_ms
);

#ifdef __cplusplus
}
#endif

#endif
