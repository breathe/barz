//! MLX-backed DINOv3 mirror engine (macOS only).
//!
//! Strictly owned by one dedicated OS thread. Retains a fixed 4-frame ring (~6 MiB GPU total)
//! of L2-normalized spatial patch arrays (`[hp * wp, hidden]`, prefix tokens already stripped)
//! so a click on the frame currently displayed on screen selects from that exact frame's
//! features even when the worker is 1–3 frames ahead, applying the query immediately to the
//! newest overlay, while clicks older than the ring are explicitly refused as stale.

use crate::state::{
    EmaBuffer, Overlay, SelectOutcome, TARGET_PATCHES, has_usable_basis_variance, patch_center_uv,
    project_to_rgb_with_ema, similarity_map_to_u8, target_pixel_size, uv_to_patch,
};
use barz_mlx::{Array, Device, Stream, dtype};
use barz_track::dinov3::mlx::{Dinov3Mlx, Dtype, GpuBasis};
use barz_track::dinov3::{Error, Features, Result, Rgb8, pack_patches, preprocess};
use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;

/// Bounded GPU feature ring capacity (4 frames × ~1,032 × 384 × 4 B ≈ 6.3 MiB total).
pub const FEATURE_RING_CAPACITY: usize = 4;

fn runtime(e: barz_mlx::Error) -> Error {
    Error::Runtime(e.to_string())
}

/// GPU-resident spatial patch grid for the single most recently processed overlay.
#[derive(Debug)]
struct CachedGrid {
    frame_id: u64,
    capture_ns: u64,
    src_width: usize,
    src_height: usize,
    height_patches: usize,
    width_patches: usize,
    mirrored: bool,
    /// `[height_patches * width_patches, hidden_size]` in float32, L2-normalized per patch
    /// (CLS + register prefix tokens already stripped).
    patches_unit: Array,
    /// Last rendered semantic RGB bytes so `select` / `clear_selection` can immediately return
    /// an updated overlay for the displayed frame without re-running DINOv3.
    rgb: Vec<u8>,
    basis_ready: bool,
    model_ms: f64,
}

/// Single-threaded DINOv3 MLX mirror engine.
#[derive(Debug)]
pub struct MirrorEngine {
    encoder: Dinov3Mlx,
    stream: Stream,
    basis: Option<GpuBasis>,
    /// L2-normalized `[hidden_size, 1]` float32 query vector on GPU, set by `select`.
    query: Option<Array>,
    selected_patch: Option<(usize, usize)>,
    selected_uv: Option<(f32, f32)>,
    color_ema: EmaBuffer,
    sim_ema: EmaBuffer,
    ring: VecDeque<CachedGrid>,
    last_overlay: Option<Overlay>,
    target_patches: usize,
}

impl MirrorEngine {
    /// Opens DINOv3 ViT-S/16 on the Mac GPU from a local weights directory.
    pub fn open(weights_dir: &Path, use_fp16: bool) -> Result<Self> {
        let dt = if use_fp16 { Dtype::Float16 } else { Dtype::Float32 };
        let encoder = Dinov3Mlx::load(weights_dir, Device::Gpu, dt)?;
        Ok(Self::from_encoder(encoder, TARGET_PATCHES))
    }

    /// Wraps an already-loaded [`Dinov3Mlx`] encoder (used by [`open`](Self::open) and tests).
    pub fn from_encoder(encoder: Dinov3Mlx, target_patches: usize) -> Self {
        MirrorEngine {
            encoder,
            stream: Stream::new(Device::Gpu),
            basis: None,
            query: None,
            selected_patch: None,
            selected_uv: None,
            color_ema: EmaBuffer::new(),
            sim_ema: EmaBuffer::new(),
            ring: VecDeque::with_capacity(FEATURE_RING_CAPACITY),
            last_overlay: None,
            target_patches,
        }
    }

    pub fn patch_size(&self) -> usize {
        self.encoder.config().patch_size
    }

    pub fn target_size(&self, src_height: usize, src_width: usize) -> (usize, usize) {
        target_pixel_size(src_height, src_width, self.patch_size(), self.target_patches)
    }

    pub fn last_overlay(&self) -> Option<&Overlay> {
        self.last_overlay.as_ref()
    }

    /// Clears the locked semantic colour basis and resets colour EMA history so the next
    /// non-degenerate frame fits and locks a fresh basis.
    pub fn reset_basis(&mut self) {
        self.basis = None;
        self.color_ema.clear();
    }

    /// Enables or disables temporal EMA smoothing (off by default; `alpha = 0.4` when on).
    /// Always starts from empty history on any state change.
    pub fn set_smoothing(&mut self, enabled: bool) {
        self.color_ema.set_enabled(enabled);
        self.sim_ema.set_enabled(enabled);
    }

    /// Runs one frame through DINOv3, updating the cached GPU patch grid and returning the
    /// rendered overlay.
    ///
    /// `width` × `height` is the pixel size of `rgb` (which may already be pre-shrunk by the
    /// caller to [`target_size`](Self::target_size) to skip CPU resize); `src_width` ×
    /// `src_height` is the original camera/source frame size used to compute the aspect-
    /// preserving target patch grid.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        frame_id: u64,
        capture_ns: u64,
        rgb: &[u8],
        width: usize,
        height: usize,
        src_width: usize,
        src_height: usize,
        mirrored: bool,
    ) -> Result<&Overlay> {
        let t0 = Instant::now();
        let p = self.patch_size();
        let (target_h, target_w) = self.target_size(src_height, src_width);
        let (hp, wp) = (target_h / p, target_w / p);
        let n_patches = hp * wp;
        let h_dim = self.encoder.config().hidden_size;
        let prefix = self.encoder.config().prefix_tokens();

        let input = Rgb8 {
            width,
            height,
            pixels: rgb,
        };
        let nchw = preprocess(input, target_h, target_w, self.encoder.preprocess_config())?;
        let packed = pack_patches(&nchw, target_h, target_w, p)?;
        let hidden = self.encoder.forward_packed_array(&packed, hp, wp)?;

        // Explicitly strip CLS + register prefix tokens before indexing or normalizing patches.
        let s = &self.stream;
        let patches_raw = s
            .slice(
                &hidden,
                &[0, prefix as i32, 0],
                &[1, (prefix + n_patches) as i32, h_dim as i32],
            )
            .map_err(runtime)?;
        let patches = s
            .reshape(&patches_raw, &[n_patches as i32, h_dim as i32])
            .map_err(runtime)?;
        let patches_f32 = s.astype(&patches, dtype::MLX_FLOAT32).map_err(runtime)?;
        let sq = s.square(&patches_f32).map_err(runtime)?;
        let sum_sq = s.sum_axis(&sq, 1, true).map_err(runtime)?;
        let clamped = s.maximum(&sum_sq, &Array::scalar(1e-12)).map_err(runtime)?;
        let inv_norm = s.rsqrt(&clamped).map_err(runtime)?;
        let patches_unit = s.multiply(&patches_f32, &inv_norm).map_err(runtime)?;

        // Fit and lock the 3-channel colour basis on the first non-degenerate frame.
        if self.basis.is_none() {
            let host_patches = self.encoder.read_f32(&patches_f32)?;
            if has_usable_basis_variance(&host_patches, h_dim) {
                let feat = Features {
                    height_patches: hp,
                    width_patches: wp,
                    width: h_dim,
                    cls: vec![0.0; h_dim],
                    registers: vec![0.0; prefix.saturating_sub(1) * h_dim],
                    patches: host_patches,
                };
                let basis = self.encoder.upload_basis(feat.fit_projection())?;
                self.basis = Some(basis);
                self.color_ema.clear();
            }
        }

        // Single GPU eval + compact readback: `[N, 3]` projected colours + optional `[N, 1]`
        // cosine similarity map (never downloading `[N, 384]` in steady state).
        let (out_rgb, out_sim, peak_patch, basis_ready) = match (&self.basis, &self.query) {
            (Some(basis), Some(query)) => {
                let proj = self.encoder.project_patches_array(&hidden, hp, wp, basis)?;
                let proj_f32 = s.astype(&proj, dtype::MLX_FLOAT32).map_err(runtime)?;
                let sim = s.matmul(&patches_unit, query).map_err(runtime)?;
                let combined = s.concatenate(&[&proj_f32, &sim], 1).map_err(runtime)?;
                barz_mlx::eval(&[&combined, &patches_unit]).map_err(runtime)?;
                let flat = self.encoder.read_f32(&combined)?;
                let mut proj_vals = Vec::with_capacity(n_patches * 3);
                let mut sim_vals = Vec::with_capacity(n_patches);
                for row in flat.as_chunks::<4>().0 {
                    proj_vals.extend_from_slice(&row[..3]);
                    sim_vals.push(row[3]);
                }
                let rgb_bytes = project_to_rgb_with_ema(basis.cpu(), &proj_vals, &mut self.color_ema);
                let smoothed_sim = self.sim_ema.apply(&sim_vals);
                let (sim_bytes, peak) = similarity_map_to_u8(&smoothed_sim, hp, wp);
                (rgb_bytes, sim_bytes, peak, true)
            }
            (Some(basis), None) => {
                let proj = self.encoder.project_patches_array(&hidden, hp, wp, basis)?;
                barz_mlx::eval(&[&proj, &patches_unit]).map_err(runtime)?;
                let proj_vals = self.encoder.read_f32(&proj)?;
                let rgb_bytes = project_to_rgb_with_ema(basis.cpu(), &proj_vals, &mut self.color_ema);
                (rgb_bytes, Vec::new(), None, true)
            }
            (None, Some(query)) => {
                let sim = s.matmul(&patches_unit, query).map_err(runtime)?;
                barz_mlx::eval(&[&sim, &patches_unit]).map_err(runtime)?;
                let sim_vals = self.encoder.read_f32(&sim)?;
                let smoothed_sim = self.sim_ema.apply(&sim_vals);
                let (sim_bytes, peak) = similarity_map_to_u8(&smoothed_sim, hp, wp);
                (vec![128u8; n_patches * 3], sim_bytes, peak, false)
            }
            (None, None) => {
                patches_unit.eval().map_err(runtime)?;
                (vec![128u8; n_patches * 3], Vec::new(), None, false)
            }
        };

        let model_ms = t0.elapsed().as_secs_f64() * 1e3;
        if self.ring.len() == FEATURE_RING_CAPACITY {
            self.ring.pop_front();
        }
        self.ring.push_back(CachedGrid {
            frame_id,
            capture_ns,
            src_width,
            src_height,
            height_patches: hp,
            width_patches: wp,
            mirrored,
            patches_unit,
            rgb: out_rgb.clone(),
            basis_ready,
            model_ms,
        });

        let overlay = Overlay {
            frame_id,
            capture_ns,
            src_width,
            src_height,
            height_patches: hp,
            width_patches: wp,
            mirrored,
            basis_ready,
            has_query: self.query.is_some(),
            selected_patch: self.selected_patch,
            selected_uv: self.selected_uv,
            peak_patch,
            model_ms,
            rgb: out_rgb,
            similarity: out_sim,
        };
        self.last_overlay = Some(overlay);
        Ok(self.last_overlay.as_ref().expect("set above"))
    }

    /// Selects the patch at normalized source-image coordinates `(u, v)` in `[0, 1]^2` from
    /// the displayed overlay identified by `expected_frame_id` in the bounded 4-frame feature
    /// ring, then applies the new query immediately to the newest overlay in the ring.
    ///
    /// Explicitly refuses with [`SelectOutcome::StaleFrame`] if `expected_frame_id` has already
    /// been evicted from the ring so a long-delayed click is never applied to the wrong frame.
    pub fn select(&mut self, expected_frame_id: u64, u: f32, v: f32) -> Result<SelectOutcome> {
        let Some(latest) = self.ring.back() else {
            return Ok(SelectOutcome::NoFrame);
        };
        let Some(clicked) = self.ring.iter().rev().find(|g| g.frame_id == expected_frame_id) else {
            return Ok(SelectOutcome::StaleFrame {
                requested: expected_frame_id,
                current: latest.frame_id,
            });
        };
        let Some((py, px)) = uv_to_patch(u, v, clicked.height_patches, clicked.width_patches) else {
            return Ok(SelectOutcome::OutOfBounds);
        };
        let idx = (py * clicked.width_patches + px) as i32;
        let h_dim = self.encoder.config().hidden_size as i32;
        let s = &self.stream;
        let row = s
            .slice(&clicked.patches_unit, &[idx, 0], &[idx + 1, h_dim])
            .map_err(runtime)?;
        let query = s.transpose(&row, &[1, 0]).map_err(runtime)?;
        // Apply the query extracted from the clicked frame onto the newest frame's overlay.
        let sim = s.matmul(&latest.patches_unit, &query).map_err(runtime)?;
        barz_mlx::eval(&[&query, &sim]).map_err(runtime)?;
        let sim_vals = self.encoder.read_f32(&sim)?;

        self.query = Some(query);
        self.selected_patch = Some((py, px));
        // Compute normalized UV from the *clicked* grid's dimensions so the fading ring stays
        // accurately positioned and in-bounds even if `latest` has a different grid shape.
        self.selected_uv = Some(patch_center_uv(py, px, clicked.height_patches, clicked.width_patches));
        // A new query always restarts similarity smoothing from empty history.
        self.sim_ema.clear();
        let smoothed = self.sim_ema.apply(&sim_vals);
        let (sim_bytes, peak_patch) = similarity_map_to_u8(&smoothed, latest.height_patches, latest.width_patches);

        let overlay = Overlay {
            frame_id: latest.frame_id,
            capture_ns: latest.capture_ns,
            src_width: latest.src_width,
            src_height: latest.src_height,
            height_patches: latest.height_patches,
            width_patches: latest.width_patches,
            mirrored: latest.mirrored,
            basis_ready: latest.basis_ready,
            has_query: true,
            selected_patch: self.selected_patch,
            selected_uv: self.selected_uv,
            peak_patch,
            model_ms: latest.model_ms,
            rgb: latest.rgb.clone(),
            similarity: sim_bytes,
        };
        self.last_overlay = Some(overlay.clone());
        Ok(SelectOutcome::Applied(overlay))
    }

    /// Clears any active click selection and resets similarity EMA history.
    pub fn clear_selection(&mut self) -> Option<&Overlay> {
        self.query = None;
        self.selected_patch = None;
        self.selected_uv = None;
        self.sim_ema.clear();
        let latest = self.ring.back()?;
        let overlay = Overlay {
            frame_id: latest.frame_id,
            capture_ns: latest.capture_ns,
            src_width: latest.src_width,
            src_height: latest.src_height,
            height_patches: latest.height_patches,
            width_patches: latest.width_patches,
            mirrored: latest.mirrored,
            basis_ready: latest.basis_ready,
            has_query: false,
            selected_patch: None,
            selected_uv: None,
            peak_patch: None,
            model_ms: latest.model_ms,
            rgb: latest.rgb.clone(),
            similarity: Vec::new(),
        };
        self.last_overlay = Some(overlay);
        self.last_overlay.as_ref()
    }

    /// Compares DINOv3 patch features from a caller-shrunk RGB8 image (`target_w` × `target_h`)
    /// against exact CPU `dinov3::preprocess` resize from `full_rgb` (`src_w` × `src_h`).
    /// Does not touch basis, query, EMA, or cached overlay state.
    pub fn compare_resized(
        &mut self,
        full_rgb: &[u8],
        src_width: usize,
        src_height: usize,
        shrunk_rgb: &[u8],
        target_width: usize,
        target_height: usize,
    ) -> Result<(f64, f64, f64)> {
        let t0 = Instant::now();
        let nchw_cpu = preprocess(
            Rgb8 {
                width: src_width,
                height: src_height,
                pixels: full_rgb,
            },
            target_height,
            target_width,
            self.encoder.preprocess_config(),
        )?;
        let cpu_pre_ms = t0.elapsed().as_secs_f64() * 1e3;

        let nchw_fast = preprocess(
            Rgb8 {
                width: target_width,
                height: target_height,
                pixels: shrunk_rgb,
            },
            target_height,
            target_width,
            self.encoder.preprocess_config(),
        )?;

        let f_cpu = self.encoder.forward_nchw(&nchw_cpu, target_height, target_width)?;
        let f_fast = self.encoder.forward_nchw(&nchw_fast, target_height, target_width)?;
        let cmp = barz_track::dinov3::compare_tokens(&f_cpu.patches, &f_fast.patches, f_cpu.width)?;
        Ok((cmp.mean_cos, cmp.min_cos, cpu_pre_ms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            let u = (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u32 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_f32(scale)).collect()
        }
    }

    /// Writes a minimal valid 1-layer synthetic DINOv3 model (`patch_size=16`, `hidden=16`,
    /// `heads=2`, `registers=4`, `prefix_tokens=5`) to a temporary directory so the real
    /// `Dinov3Mlx::load` and `MirrorEngine` MLX GPU paths run with zero gated weights.
    fn write_synthetic_model_dir() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("barz-mirror-synth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (h, p, mlp, regs) = (16usize, 16usize, 32usize, 4usize);
        let config = format!(
            r#"{{
                "model_type": "dinov3_vit",
                "image_size": 224,
                "hidden_size": {h},
                "intermediate_size": {mlp},
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "patch_size": {p},
                "num_channels": 3,
                "num_register_tokens": {regs},
                "hidden_act": "gelu",
                "layer_norm_eps": 1e-5,
                "rope_theta": 100.0,
                "use_gated_mlp": false,
                "query_bias": true,
                "key_bias": false,
                "value_bias": true,
                "proj_bias": true,
                "mlp_bias": true
            }}"#
        );
        let pre = r#"{
            "do_resize": true,
            "resample": 2,
            "size": { "height": 224, "width": 224 },
            "do_rescale": true,
            "rescale_factor": 0.00392156862745098,
            "do_normalize": true,
            "image_mean": [0.485, 0.456, 0.406],
            "image_std": [0.229, 0.224, 0.225]
        }"#;
        std::fs::write(dir.join("config.json"), config).unwrap();
        std::fs::write(dir.join("preprocessor_config.json"), pre).unwrap();

        let mut rng = Rng(0x00C0_FFEE_CAFE);
        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        let mut add = |name: &str, shape: Vec<usize>, data: Vec<f32>| {
            tensors.insert(name.to_string(), (shape, data));
        };
        add("embeddings.cls_token", vec![1, 1, h], rng.vec(h, 0.2));
        add("embeddings.register_tokens", vec![1, regs, h], rng.vec(regs * h, 0.2));
        add(
            "embeddings.patch_embeddings.weight",
            vec![h, 3, p, p],
            rng.vec(h * 3 * p * p, 0.15),
        );
        add("embeddings.patch_embeddings.bias", vec![h], rng.vec(h, 0.05));
        add("norm.weight", vec![h], vec![1.0; h]);
        add("norm.bias", vec![h], vec![0.0; h]);

        let l = "layer.0";
        add(&format!("{l}.norm1.weight"), vec![h], vec![1.0; h]);
        add(&format!("{l}.norm1.bias"), vec![h], vec![0.0; h]);
        add(&format!("{l}.attention.q_proj.weight"), vec![h, h], rng.vec(h * h, 0.2));
        add(&format!("{l}.attention.q_proj.bias"), vec![h], rng.vec(h, 0.05));
        add(&format!("{l}.attention.k_proj.weight"), vec![h, h], rng.vec(h * h, 0.2));
        add(&format!("{l}.attention.v_proj.weight"), vec![h, h], rng.vec(h * h, 0.2));
        add(&format!("{l}.attention.v_proj.bias"), vec![h], rng.vec(h, 0.05));
        add(&format!("{l}.attention.o_proj.weight"), vec![h, h], rng.vec(h * h, 0.2));
        add(&format!("{l}.attention.o_proj.bias"), vec![h], rng.vec(h, 0.05));
        add(&format!("{l}.layer_scale1.lambda1"), vec![h], vec![0.5; h]);
        add(&format!("{l}.norm2.weight"), vec![h], vec![1.0; h]);
        add(&format!("{l}.norm2.bias"), vec![h], vec![0.0; h]);
        add(&format!("{l}.mlp.up_proj.weight"), vec![mlp, h], rng.vec(mlp * h, 0.2));
        add(&format!("{l}.mlp.up_proj.bias"), vec![mlp], rng.vec(mlp, 0.05));
        add(
            &format!("{l}.mlp.down_proj.weight"),
            vec![h, mlp],
            rng.vec(h * mlp, 0.2),
        );
        add(&format!("{l}.mlp.down_proj.bias"), vec![h], rng.vec(h, 0.05));
        add(&format!("{l}.layer_scale2.lambda1"), vec![h], vec![0.5; h]);

        // Write standard safetensors binary (u64 header_len + JSON header + raw LE f32 payload).
        let mut header_entries = Vec::new();
        let mut payload = Vec::new();
        for (name, (shape, data)) in &tensors {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let shape_str = shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",");
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let mut file_bytes = Vec::with_capacity(8 + header.len() + payload.len());
        file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(header.as_bytes());
        file_bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
        dir
    }

    fn textured_rgb(height: usize, width: usize, seed: usize) -> Vec<u8> {
        let mut rgb = vec![0u8; height * width * 3];
        for y in 0..height {
            for x in 0..width {
                let i = (y * width + x) * 3;
                rgb[i] = ((x * 7 + y * 3 + seed * 29) % 256) as u8;
                rgb[i + 1] = (((x * 5) ^ (y * 11 + seed * 17)) % 256) as u8;
                rgb[i + 2] = ((y * 13 + (x / 16) * 41 + seed * 13) % 256) as u8;
            }
        }
        rgb
    }

    #[test]
    fn mirror_gpu_step_select_stale_click_and_prefix_stripping() {
        let dir = write_synthetic_model_dir();
        for dt in [Dtype::Float32, Dtype::Float16] {
            let enc = Dinov3Mlx::load(&dir, Device::Gpu, dt).unwrap();
            // Small synthetic grid: 48x64 -> 3x4 = 12 patches, with 5 prefix tokens (1 CLS + 4 reg).
            let mut engine = MirrorEngine::from_encoder(enc, 12);

            let frame1 = textured_rgb(48, 64, 1);
            let ov1 = engine.step(10, 1_000_000, &frame1, 64, 48, 64, 48, true).unwrap();
            assert_eq!(ov1.frame_id, 10);
            assert_eq!(ov1.capture_ns, 1_000_000);
            assert_eq!((ov1.height_patches, ov1.width_patches), (3, 4));
            assert!(ov1.basis_ready, "textured frame should lock the colour basis ({dt:?})");
            assert_eq!(ov1.rgb.len(), 3 * 4 * 3);
            assert!(!ov1.has_query);

            // Click patch (py=2, px=3) on displayed frame 10: self-similarity at (2, 3) must be
            // maximal (255, cosine ≈ 1.0), verifying prefix tokens were stripped before indexing.
            let sel = engine.select(10, 0.9, 0.9).unwrap();
            let SelectOutcome::Applied(ov_sel) = sel else {
                panic!("expected Applied, got {sel:?}");
            };
            assert_eq!(ov_sel.selected_patch, Some((2, 3)));
            assert_eq!(ov_sel.similarity.len(), 12);
            assert_eq!(
                ov_sel.similarity[2 * 4 + 3],
                255,
                "clicked patch self-similarity must saturate to 255: {:?}",
                ov_sel.similarity
            );

            // Worker advances 1 frame ahead (frame 11) and 2 frames ahead (frame 12): clicks on
            // frame 10 MUST still succeed (selecting from frame 10's features inside the 4-frame
            // ring and applying the query to the newest frame's overlay).
            let frame2 = textured_rgb(48, 64, 2);
            let ov2 = engine.step(11, 2_000_000, &frame2, 64, 48, 64, 48, true).unwrap();
            assert_eq!(ov2.frame_id, 11);
            assert!(ov2.has_query);
            assert_eq!(ov2.similarity.len(), 12);

            let SelectOutcome::Applied(ov_behind1) = engine.select(10, 0.1, 0.1).unwrap() else {
                panic!("click 1 frame behind should succeed inside 4-frame ring");
            };
            assert_eq!(ov_behind1.frame_id, 11);
            assert_eq!(ov_behind1.selected_patch, Some((0, 0)));

            let frame3 = textured_rgb(48, 64, 3);
            let _ = engine.step(12, 3_000_000, &frame3, 64, 48, 64, 48, true).unwrap();
            let SelectOutcome::Applied(ov_behind2) = engine.select(10, 0.5, 0.5).unwrap() else {
                panic!("click 2 frames behind should succeed inside 4-frame ring");
            };
            assert_eq!(ov_behind2.frame_id, 12);
            assert_eq!(ov_behind2.selected_patch, Some((1, 2)));

            // Worker advances past the 4-frame ring (frames 13, 14): frame 10 is evicted -> refused!
            let frame4 = textured_rgb(48, 64, 4);
            let _ = engine.step(13, 4_000_000, &frame4, 64, 48, 64, 48, true).unwrap();
            let frame5 = textured_rgb(48, 64, 5);
            let _ = engine.step(14, 5_000_000, &frame5, 64, 48, 64, 48, true).unwrap();
            assert_eq!(engine.ring.len(), FEATURE_RING_CAPACITY);

            let stale = engine.select(10, 0.1, 0.1).unwrap();
            assert_eq!(
                stale,
                SelectOutcome::StaleFrame {
                    requested: 10,
                    current: 14
                }
            );

            // Turning smoothing on + resetting basis + clearing selection all succeed cleanly.
            engine.set_smoothing(true);
            engine.reset_basis();
            let cleared = engine.clear_selection().unwrap();
            assert!(!cleared.has_query);
            assert!(cleared.selected_uv.is_none());
            assert!(cleared.similarity.is_empty());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mirror_gpu_mixed_grid_edge_click_keeps_normalized_uv_in_bounds() {
        let dir = write_synthetic_model_dir();
        let enc = Dinov3Mlx::load(&dir, Device::Gpu, Dtype::Float16).unwrap();
        // target_patches = 15:
        // - wide 48x80 (5:3) -> (3, 5) patches (rightmost px = 4)
        // - square 48x48 (1:1) -> (4, 4) or tall 80x48 (3:5) -> (5, 3) patches (width = 3 < 4!)
        let mut engine = MirrorEngine::from_encoder(enc, 15);

        let wide = textured_rgb(48, 80, 1);
        let ov_wide = engine.step(1, 1_000_000, &wide, 80, 48, 80, 48, false).unwrap();
        assert_eq!((ov_wide.height_patches, ov_wide.width_patches), (3, 5));

        // Worker advances to a narrower 3-column grid (80x48 -> 5x3 patches).
        let narrow = textured_rgb(80, 48, 2);
        let ov_narrow = engine.step(2, 2_000_000, &narrow, 48, 80, 48, 80, false).unwrap();
        assert_eq!((ov_narrow.height_patches, ov_narrow.width_patches), (5, 3));

        // Click the far right edge of frame 1 (px = 4 on 5 columns, which exceeds frame 2's
        // 3 columns!). Normalized `selected_uv` must come from frame 1's 3x5 grid -> (0.9, 5/6)
        // strictly inside [0, 1]^2, NOT (4.5 / 3.0) = 1.5 offscreen.
        let SelectOutcome::Applied(ov_sel) = engine.select(1, 0.99, 0.99).unwrap() else {
            panic!("mixed-grid click on ring frame 1 should succeed");
        };
        assert_eq!(ov_sel.frame_id, 2);
        assert_eq!((ov_sel.height_patches, ov_sel.width_patches), (5, 3));
        assert_eq!(ov_sel.selected_patch, Some((2, 4)));
        let (u, v) = ov_sel.selected_uv.expect("selected_uv present");
        assert!((u - 0.9).abs() < 1e-5, "expected u=0.9 from 5-col grid, got {u}");
        assert!(
            (v - (2.5 / 3.0)).abs() < 1e-5,
            "expected v=2.5/3 from 3-row grid, got {v}"
        );
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));

        // Subsequent step on the narrower grid preserves the normalized UV in bounds.
        let ov_next = engine.step(3, 3_000_000, &narrow, 48, 80, 48, 80, false).unwrap();
        assert_eq!(ov_next.selected_uv, Some((u, v)));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
