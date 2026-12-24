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

// Clears the locked semantic colour basis (and colour EMA history) so the next non-degenerate
// frame fits and locks a fresh basis.
void barz_mirror_reset_basis(BarzMirror *mirror);

// Enables or disables temporal EMA smoothing (off by default; alpha = 0.4 when enabled).
// Always clears EMA history on any state change.
void barz_mirror_set_smoothing(BarzMirror *mirror, bool enabled);

// Enables or disables GPU feature-change (`1 - cos`) computation for unselected trails.
// Off by default so disabled trails incur zero extra GPU work.
void barz_mirror_set_trails(BarzMirror *mirror, bool enabled);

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
