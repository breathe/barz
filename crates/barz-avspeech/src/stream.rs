//! Pure-Rust per-track bounded mouth-frame ring, timestamp gap/overlap reset logic,
//! two-frame lookahead settling/flush without double-emission, and distinct-frame
//! coverage validation.

use crate::{
    EdgeMode, Error, FlushResult, IngestAction, IngestResult, MOUTH_CROP_PIXELS, MouthFrame, Result, TrackId,
    VISUAL_LOOKAHEAD_FRAMES, VISUAL_TEMPORAL_KERNEL, VideoShift, WindowConfig, WindowDiagnostics,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// One normalized 88x88 mouth frame stored inside a track's bounded ring.
#[derive(Debug, Clone)]
pub struct StoredFrame {
    /// Monotonic frame index within the current contiguous segment (`0, 1, 2, ...`).
    pub seq: u64,
    pub timestamp_s: f64,
    pub mouth_width_px: f32,
    pub norm_pixels: Box<[f32; MOUTH_CROP_PIXELS]>,
}

/// One settled visual feature vector tagged with the exact 5-frame neighborhood `seq` IDs
/// that produced it (`None` denotes a zero-padded boundary frame).
#[derive(Debug, Clone)]
pub struct CachedVisualFeature {
    pub seq: u64,
    pub neighborhood: [Option<u64>; VISUAL_TEMPORAL_KERNEL],
    pub feature: Vec<f32>,
}

/// One 5-frame temporal stack `[t-2, t-1, t, t+1, t+2]` ready to evaluate through the
/// folded-`conv2d` visual frontend (`None` = zero frame).
#[derive(Debug, Clone)]
pub struct PendingPatch {
    pub seq: u64,
    pub neighborhood: [Option<u64>; VISUAL_TEMPORAL_KERNEL],
    /// Packed `[88, 88, 5]` NHWC float32 patch ready for MLX `conv2d`.
    pub stacked_nhwc: Vec<f32>,
}

/// Execution plan for assembling `[window_frames, feature_dim]` visual features for a scored
/// window, reusing exact cached interior frames and isolating any edge/non-contiguous patches.
#[derive(Debug, Clone)]
pub struct VisualWindowPlan {
    pub diagnostics: WindowDiagnostics,
    /// Per-slot resolution: either reuse cached feature vector (`Some(vec)`) or fill from
    /// `ephemeral_patches[idx]` (`None` -> index in `ephemeral_slots`).
    pub cached_slots: Vec<Option<Vec<f32>>>,
    /// Indices `j` in `0..window_frames` that require ephemeral visual-frontend evaluation.
    pub ephemeral_slots: Vec<usize>,
    /// Packed NHWC `[ephemeral_slots.len(), 88, 88, 5]` float32 batch for one GPU pass.
    pub ephemeral_stacked_nhwc: Vec<f32>,
}

#[derive(Debug)]
struct TrackState {
    last_access: u64,
    last_timestamp_s: Option<f64>,
    next_seq: u64,
    next_to_settle: u64,
    flushed: bool,
    frames: VecDeque<StoredFrame>,
    features: VecDeque<CachedVisualFeature>,
}

impl TrackState {
    fn new(access: u64) -> Self {
        Self {
            last_access: access,
            last_timestamp_s: None,
            next_seq: 0,
            next_to_settle: 0,
            flushed: false,
            frames: VecDeque::new(),
            features: VecDeque::new(),
        }
    }

    fn reset_segment(&mut self) {
        self.last_timestamp_s = None;
        self.next_seq = 0;
        self.next_to_settle = 0;
        self.flushed = false;
        self.frames.clear();
        self.features.clear();
    }

    fn frame_by_seq(&self, seq: u64) -> Option<&StoredFrame> {
        let first = self.frames.front()?.seq;
        if seq < first {
            return None;
        }
        let idx = (seq - first) as usize;
        self.frames.get(idx).filter(|f| f.seq == seq)
    }

    fn feature_by_seq(&self, seq: u64) -> Option<&CachedVisualFeature> {
        let first = self.features.front()?.seq;
        if seq < first {
            return None;
        }
        let idx = (seq - first) as usize;
        self.features.get(idx).filter(|f| f.seq == seq)
    }

    fn pack_neighborhood(&self, neighborhood: [Option<u64>; VISUAL_TEMPORAL_KERNEL]) -> Vec<f32> {
        let mut out = vec![0.0f32; MOUTH_CROP_PIXELS * VISUAL_TEMPORAL_KERNEL];
        for (c, maybe_seq) in neighborhood.iter().enumerate() {
            if let Some(seq) = maybe_seq
                && let Some(frame) = self.frame_by_seq(*seq)
            {
                let px = &frame.norm_pixels;
                for i in 0..MOUTH_CROP_PIXELS {
                    out[i * VISUAL_TEMPORAL_KERNEL + c] = px[i];
                }
            }
        }
        out
    }

    fn pending_tail_len(&self) -> usize {
        self.next_seq.saturating_sub(self.next_to_settle) as usize
    }
}

/// Bounded per-track state manager separating pure-Rust streaming invariants from MLX execution.
#[derive(Debug)]
pub struct TrackManager {
    window: WindowConfig,
    pixel_mean: f32,
    pixel_std: f32,
    access_clock: u64,
    tracks: BTreeMap<TrackId, TrackState>,
}

impl TrackManager {
    pub fn new(window: WindowConfig, pixel_mean: f32, pixel_std: f32) -> Result<Self> {
        window.validate()?;
        if !pixel_mean.is_finite() || !pixel_std.is_finite() || pixel_std <= 0.0 {
            return Err(Error::Config(
                "pixel_mean/pixel_std must be finite with pixel_std > 0".into(),
            ));
        }
        Ok(Self {
            window,
            pixel_mean,
            pixel_std,
            access_clock: 0,
            tracks: BTreeMap::new(),
        })
    }

    pub fn window_config(&self) -> WindowConfig {
        self.window
    }

    pub fn active_tracks(&self) -> usize {
        self.tracks.len()
    }

    pub fn cached_feature_count(&self, track_id: TrackId) -> usize {
        self.tracks.get(&track_id).map_or(0, |t| t.features.len())
    }

    pub fn pending_tail_count(&self, track_id: TrackId) -> usize {
        self.tracks.get(&track_id).map_or(0, TrackState::pending_tail_len)
    }

    pub fn stored_frame_count(&self, track_id: TrackId) -> usize {
        self.tracks.get(&track_id).map_or(0, |t| t.frames.len())
    }

    pub fn reset_track(&mut self, track_id: TrackId) {
        self.tracks.remove(&track_id);
    }

    pub fn reset_all(&mut self) {
        self.tracks.clear();
    }

    fn touch_or_insert(&mut self, track_id: TrackId) -> &mut TrackState {
        self.access_clock += 1;
        let clk = self.access_clock;
        if !self.tracks.contains_key(&track_id) {
            if self.tracks.len() >= self.window.max_tracks
                && let Some((&oldest_id, _)) = self.tracks.iter().min_by_key(|(_, st)| st.last_access)
            {
                self.tracks.remove(&oldest_id);
            }
            self.tracks.insert(track_id, TrackState::new(clk));
        }
        let st = self.tracks.get_mut(&track_id).unwrap();
        st.last_access = clk;
        st
    }

    /// Validate frame scalar fields before mutating any track state.
    pub fn validate_frame(frame: MouthFrame<'_>) -> Result<()> {
        if !frame.timestamp_s.is_finite() {
            return Err(Error::Input("mouth frame timestamp_s must be finite".into()));
        }
        if !frame.mouth_width_px.is_finite() || frame.mouth_width_px < 0.0 {
            return Err(Error::Input(
                "mouth frame mouth_width_px must be non-negative and finite".into(),
            ));
        }
        Ok(())
    }

    /// Ingest one mouth frame and return `(IngestAction, newly_ready_patches)` whose 2-frame
    /// lookahead is now complete. Call [`Self::commit_settled_features`] with the evaluated
    /// vectors to populate the cache.
    pub fn ingest_frame(&mut self, frame: MouthFrame<'_>) -> Result<(IngestAction, Vec<PendingPatch>)> {
        Self::validate_frame(frame)?;

        let norm_pixels = normalize_mouth_patch(frame.gray_88x88, self.pixel_mean, self.pixel_std);
        let max_gap = self.window.max_frame_gap_s;
        let max_ring = self.window.max_cached_frames_per_track;

        let st = self.touch_or_insert(frame.track_id);
        let action = if st.flushed {
            st.reset_segment();
            IngestAction::StartedNewSegment
        } else if let Some(prev_ts) = st.last_timestamp_s {
            if frame.timestamp_s <= prev_ts {
                st.reset_segment();
                IngestAction::ResetOverlap {
                    prev_timestamp_s: prev_ts,
                    timestamp_s: frame.timestamp_s,
                }
            } else if frame.timestamp_s - prev_ts > max_gap {
                let gap_s = frame.timestamp_s - prev_ts;
                st.reset_segment();
                IngestAction::ResetGap {
                    prev_timestamp_s: prev_ts,
                    gap_s,
                }
            } else {
                IngestAction::Appended
            }
        } else {
            IngestAction::StartedNewSegment
        };

        let seq = st.next_seq;
        st.next_seq += 1;
        st.last_timestamp_s = Some(frame.timestamp_s);
        st.frames.push_back(StoredFrame {
            seq,
            timestamp_s: frame.timestamp_s,
            mouth_width_px: frame.mouth_width_px,
            norm_pixels,
        });
        // Keep enough raw frames to cover the ring plus 2 extra lookahead frames on each side.
        let raw_cap = max_ring + VISUAL_LOOKAHEAD_FRAMES * 2;
        while st.frames.len() > raw_cap {
            st.frames.pop_front();
        }

        // Settle every frame `s` whose right lookahead `s + 2` has arrived (`s + 2 < next_seq`).
        let mut patches = Vec::new();
        while st.next_to_settle + VISUAL_LOOKAHEAD_FRAMES as u64 <= seq {
            let s = st.next_to_settle;
            let nb = [s.checked_sub(2), s.checked_sub(1), Some(s), Some(s + 1), Some(s + 2)];
            let stacked_nhwc = st.pack_neighborhood(nb);
            patches.push(PendingPatch {
                seq: s,
                neighborhood: nb,
                stacked_nhwc,
            });
            st.next_to_settle += 1;
        }

        Ok((action, patches))
    }

    /// Collect the remaining 1–2 trailing lookahead patches for `track_id` with right
    /// zero-padding and mark the track flushed. Idempotent: calling again returns an empty vec
    /// so trailing frames are never double-emitted.
    pub fn collect_flush_patches(&mut self, track_id: TrackId) -> Vec<PendingPatch> {
        let Some(st) = self.tracks.get_mut(&track_id) else {
            return Vec::new();
        };
        if st.flushed || st.next_to_settle >= st.next_seq {
            st.flushed = true;
            return Vec::new();
        }
        let mut patches = Vec::new();
        while st.next_to_settle < st.next_seq {
            let s = st.next_to_settle;
            let nb = [
                s.checked_sub(2),
                s.checked_sub(1),
                Some(s),
                if s + 1 < st.next_seq { Some(s + 1) } else { None },
                if s + 2 < st.next_seq { Some(s + 2) } else { None },
            ];
            let stacked_nhwc = st.pack_neighborhood(nb);
            patches.push(PendingPatch {
                seq: s,
                neighborhood: nb,
                stacked_nhwc,
            });
            st.next_to_settle += 1;
        }
        st.flushed = true;
        patches
    }

    /// Commit evaluated visual feature vectors returned by the visual frontend for `patches`.
    pub fn commit_settled_features(
        &mut self,
        track_id: TrackId,
        patches: &[PendingPatch],
        features: Vec<Vec<f32>>,
    ) -> Result<(usize, usize)> {
        if patches.len() != features.len() {
            return Err(Error::Runtime(format!(
                "settled feature count ({}) != patch count ({})",
                features.len(),
                patches.len()
            )));
        }
        let max_ring = self.window.max_cached_frames_per_track;
        let st = self
            .tracks
            .get_mut(&track_id)
            .ok_or_else(|| Error::Runtime(format!("missing track {track_id}")))?;
        for (p, feat) in patches.iter().zip(features) {
            st.features.push_back(CachedVisualFeature {
                seq: p.seq,
                neighborhood: p.neighborhood,
                feature: feat,
            });
            while st.features.len() > max_ring {
                st.features.pop_front();
            }
        }
        Ok((st.pending_tail_len(), st.features.len()))
    }

    /// Build a pure-Rust [`IngestResult`] helper after committing settled features.
    pub fn ingest_result(&self, track_id: TrackId, action: IngestAction, newly_settled: usize) -> IngestResult {
        IngestResult {
            action,
            newly_settled,
            pending_tail: self.pending_tail_count(track_id),
            cached_frames: self.cached_feature_count(track_id),
        }
    }

    /// Build a [`FlushResult`] after committing flushed features.
    pub fn flush_result(&self, track_id: TrackId, newly_settled: usize) -> FlushResult {
        FlushResult {
            newly_settled,
            cached_frames: self.cached_feature_count(track_id),
        }
    }

    /// Align `[end_s - duration_s, end_s]` onto the target `video_fps` grid for `track_id`,
    /// validate coverage, distinct-frame ratio, alignment error, and median mouth width, and
    /// produce an exact [`VisualWindowPlan`] reusing only cached features whose 5-frame
    /// neighborhood matches the requested `edge_mode`.
    pub fn plan_window(
        &mut self,
        track_id: TrackId,
        end_s: f64,
        duration_s: f64,
        video_shift: VideoShift,
        edge_mode: EdgeMode,
    ) -> Result<VisualWindowPlan> {
        if !end_s.is_finite() || !duration_s.is_finite() || duration_s <= 0.0 {
            return Err(Error::Input(
                "end_s and duration_s must be finite with duration_s > 0".into(),
            ));
        }
        if duration_s > self.window.max_window_s + 1e-9 {
            return Err(Error::Window(format!(
                "requested duration {duration_s:.3}s exceeds max_window_s ({:.3}s)",
                self.window.max_window_s
            )));
        }
        let window_frames = (duration_s * self.window.video_fps).round() as usize;
        if window_frames == 0 {
            return Err(Error::Window("duration_s produces 0 video frames".into()));
        }
        video_shift.validate_for_window(window_frames)?;

        self.access_clock += 1;
        let clk = self.access_clock;
        let st = self
            .tracks
            .get_mut(&track_id)
            .ok_or_else(|| Error::Window(format!("track {track_id} has no buffered frames")))?;
        st.last_access = clk;

        if st.frames.is_empty() {
            return Err(Error::Window(format!("track {track_id} has no buffered frames")));
        }

        let start_s = end_s - duration_s;
        let mut mapped_seqs = Vec::with_capacity(window_frames);
        let mut widths = Vec::with_capacity(window_frames);
        let mut distinct_seqs = BTreeSet::new();
        let mut covered_slots = 0usize;
        let mut max_align_error_s = 0.0f64;

        for j in 0..window_frames {
            let target_t = start_s + (j as f64 + 0.5) / self.window.video_fps;
            // Binary search on strictly increasing frame timestamps.
            let pos = st.frames.partition_point(|f| f.timestamp_s < target_t);
            let best = match (pos.checked_sub(1), st.frames.get(pos)) {
                (Some(prev_idx), Some(next_f)) => {
                    let prev_f = &st.frames[prev_idx];
                    if (prev_f.timestamp_s - target_t).abs() <= (next_f.timestamp_s - target_t).abs() {
                        prev_f
                    } else {
                        next_f
                    }
                }
                (Some(prev_idx), None) => &st.frames[prev_idx],
                (None, Some(next_f)) => next_f,
                (None, None) => unreachable!(),
            };
            let err = (best.timestamp_s - target_t).abs();
            if err > max_align_error_s {
                max_align_error_s = err;
            }
            if err <= self.window.max_align_error_s {
                covered_slots += 1;
            }
            mapped_seqs.push(best.seq);
            distinct_seqs.insert(best.seq);
            widths.push(best.mouth_width_px);
        }

        let coverage_ratio = covered_slots as f32 / window_frames as f32;
        let distinct_source_frames = distinct_seqs.len();
        let distinct_frame_ratio = distinct_source_frames as f32 / window_frames as f32;
        let effective_fps = distinct_source_frames as f64 / duration_s;

        widths.sort_by(|a, b| a.total_cmp(b));
        let median_mouth_width_px = if widths.len().is_multiple_of(2) {
            (widths[widths.len() / 2 - 1] + widths[widths.len() / 2]) * 0.5
        } else {
            widths[widths.len() / 2]
        };

        if coverage_ratio < self.window.min_coverage {
            return Err(Error::Window(format!(
                "track {track_id} coverage {coverage_ratio:.3} < min_coverage {:.3} ({covered_slots}/{window_frames} slots within {:.0} ms)",
                self.window.min_coverage,
                self.window.max_align_error_s * 1000.0
            )));
        }
        if max_align_error_s > self.window.max_frame_gap_s {
            return Err(Error::Window(format!(
                "track {track_id} max alignment error {max_align_error_s:.3}s exceeds max_frame_gap_s ({:.3}s)",
                self.window.max_frame_gap_s
            )));
        }
        if distinct_frame_ratio < self.window.min_distinct_frame_ratio {
            return Err(Error::Window(format!(
                "track {track_id} distinct frame coverage {distinct_frame_ratio:.3} ({distinct_source_frames}/{window_frames}, {effective_fps:.1} Hz) < min_distinct_frame_ratio {:.3}",
                self.window.min_distinct_frame_ratio
            )));
        }
        if median_mouth_width_px < self.window.min_median_mouth_width_px {
            return Err(Error::Window(format!(
                "track {track_id} median mouth width {median_mouth_width_px:.1}px < min {:.1}px",
                self.window.min_median_mouth_width_px
            )));
        }

        // Resolve each slot's exact 5-frame neighborhood and reuse cached features iff identical.
        let mut cached_slots: Vec<Option<Vec<f32>>> = Vec::with_capacity(window_frames);
        let mut ephemeral_slots: Vec<usize> = Vec::new();
        let mut ephemeral_stacked_nhwc: Vec<f32> = Vec::new();

        for j in 0..window_frames {
            let s = mapped_seqs[j];
            let desired_nb = match edge_mode {
                EdgeMode::WindowZeroPadded => [
                    if j >= 2 { Some(mapped_seqs[j - 2]) } else { None },
                    if j >= 1 { Some(mapped_seqs[j - 1]) } else { None },
                    Some(s),
                    if j + 1 < window_frames {
                        Some(mapped_seqs[j + 1])
                    } else {
                        None
                    },
                    if j + 2 < window_frames {
                        Some(mapped_seqs[j + 2])
                    } else {
                        None
                    },
                ],
                EdgeMode::ContinuousTrack => {
                    let left2 = if j >= 2 {
                        Some(mapped_seqs[j - 2])
                    } else {
                        s.checked_sub(2).filter(|&q| st.frame_by_seq(q).is_some())
                    };
                    let left1 = if j >= 1 {
                        Some(mapped_seqs[j - 1])
                    } else {
                        s.checked_sub(1).filter(|&q| st.frame_by_seq(q).is_some())
                    };
                    let right1 = if j + 1 < window_frames {
                        Some(mapped_seqs[j + 1])
                    } else if st.frame_by_seq(s + 1).is_some() {
                        Some(s + 1)
                    } else {
                        None
                    };
                    let right2 = if j + 2 < window_frames {
                        Some(mapped_seqs[j + 2])
                    } else if st.frame_by_seq(s + 2).is_some() {
                        Some(s + 2)
                    } else {
                        None
                    };
                    [left2, left1, Some(s), right1, right2]
                }
            };

            if let Some(cached) = st.feature_by_seq(s)
                && cached.neighborhood == desired_nb
            {
                cached_slots.push(Some(cached.feature.clone()));
            } else {
                cached_slots.push(None);
                ephemeral_slots.push(j);
                ephemeral_stacked_nhwc.extend_from_slice(&st.pack_neighborhood(desired_nb));
            }
        }

        let computed_visual_frames = ephemeral_slots.len();
        let reused_visual_frames = window_frames - computed_visual_frames;

        let diagnostics = WindowDiagnostics {
            window_frames,
            covered_slots,
            coverage_ratio,
            distinct_source_frames,
            distinct_frame_ratio,
            effective_fps,
            max_align_error_s,
            median_mouth_width_px,
            reused_visual_frames,
            computed_visual_frames,
            video_shift,
            edge_mode,
        };

        Ok(VisualWindowPlan {
            diagnostics,
            cached_slots,
            ephemeral_slots,
            ephemeral_stacked_nhwc,
        })
    }
}

/// Normalize an 88x88 u8 grayscale mouth crop into `(px / 255.0 - mean) / std`.
pub fn normalize_mouth_patch(gray: &[u8; MOUTH_CROP_PIXELS], mean: f32, std: f32) -> Box<[f32; MOUTH_CROP_PIXELS]> {
    let mut out = Box::new([0.0f32; MOUTH_CROP_PIXELS]);
    let inv_255 = 1.0f32 / 255.0;
    let inv_std = 1.0f32 / std;
    for (dst, &px) in out.iter_mut().zip(gray.iter()) {
        *dst = (px as f32 * inv_255 - mean) * inv_std;
    }
    out
}

/// Pure-Rust reference 3D convolution (`kernel = 5 x 7 x 7`, `stride = (1, 2, 2)`,
/// `padding = (2, 3, 3)`, `in_ch = 1`) for verifying the 5-frame folded-`conv2d` lowering.
///
/// `video` is `[T, H, W]`, `weight` is `[out_ch, 5, 7, 7]` (O, Kt, Kh, Kw).
/// Returns `[T, H_out, W_out, out_ch]` (NHWC).
pub fn reference_conv3d_5x7x7(
    video: &[f32],
    t_len: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    out_ch: usize,
) -> Vec<f32> {
    let h_out = (h + 2 * 3 - 7) / 2 + 1;
    let w_out = (w + 2 * 3 - 7) / 2 + 1;
    let mut out = vec![0.0f32; t_len * h_out * w_out * out_ch];
    let hw = h * w;
    for t in 0..t_len {
        for oy in 0..h_out {
            let iy_base = (oy * 2) as isize - 3;
            for ox in 0..w_out {
                let ix_base = (ox * 2) as isize - 3;
                let out_base = ((t * h_out + oy) * w_out + ox) * out_ch;
                for oc in 0..out_ch {
                    let w_oc = &weight[oc * 5 * 49..(oc + 1) * 5 * 49];
                    let mut acc = 0.0f32;
                    for kt in 0..5usize {
                        let it = t as isize + kt as isize - 2;
                        if it < 0 || it >= t_len as isize {
                            continue;
                        }
                        let frame = &video[(it as usize) * hw..(it as usize + 1) * hw];
                        for ky in 0..7usize {
                            let iy = iy_base + ky as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let row = &frame[(iy as usize) * w..(iy as usize + 1) * w];
                            for kx in 0..7usize {
                                let ix = ix_base + kx as isize;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                acc += row[ix as usize] * w_oc[(kt * 7 + ky) * 7 + kx];
                            }
                        }
                    }
                    out[out_base + oc] = acc;
                }
            }
        }
    }
    out
}
