//! Native macOS MLX incremental audiovisual speech engine.
//!
//! Lowers the 5-frame spatiotemporal visual stem (`5x7x7`, stride `(1, 2, 2)`, pad `(2, 3, 3)`)
//! onto existing `barz-mlx` `conv2d` via 5-frame channel stacking (zero `barz-mlx` edits),
//! caches settled 512-d visual features per track in [`TrackManager`], and scores candidate
//! transcripts across `aligned`, `audio_only`, `shifted_video`, and optional `video_only`
//! controls in one batched encoder/decoder pass.

use crate::audio::LogMelFrontend;
use crate::stream::{PendingPatch, TrackManager};
use crate::{
    CandidateComparison, Config, ControlScore, EdgeMode, Error, FlushResult, IngestResult, MOUTH_CROP_SIZE, MouthFrame,
    Result, TrackId, VISUAL_TEMPORAL_KERNEL, VideoShift, WindowConfig, WindowScoreReport,
};
use barz_mlx::{Array, Device, Function, Mask, Stream, dtype};
use std::collections::BTreeMap;
use std::path::Path;

/// Maximum number of settled visual-frontend patches evaluated in one MLX batch during
/// [`IncrementalAvSpeechMlx::push_mouth_frames`], keeping peak patch and activation memory bounded
/// regardless of input slice length.
const MAX_VISUAL_PATCH_BATCH: usize = 32;

/// Compute precision for the MLX visual frontend and encoder/decoder layers.
/// Log-softmax scoring always accumulates in `f64` on CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Float32,
    Float16,
}

impl Dtype {
    fn mlx(self) -> barz_mlx::Dtype {
        match self {
            Dtype::Float32 => dtype::MLX_FLOAT32,
            Dtype::Float16 => dtype::MLX_FLOAT16,
        }
    }
}

fn runtime(e: barz_mlx::Error) -> Error {
    Error::Runtime(e.to_string())
}

fn compile_exact_gelu(device: Device) -> Result<Function> {
    Function::compile(device, move |inputs| {
        let s = Stream::new(device);
        let x = &inputs[0];
        let dt = x.dtype();
        let half = s.astype(&Array::scalar(0.5), dt)?;
        let one = s.astype(&Array::scalar(1.0), dt)?;
        let inv_sqrt2 = s.astype(&Array::scalar(std::f32::consts::FRAC_1_SQRT_2), dt)?;
        let scaled = s.multiply(x, &inv_sqrt2)?;
        let erf = s.erf(&scaled)?;
        let gate = s.multiply(&half, &s.add(&one, &erf)?)?;
        Ok(vec![s.multiply(x, &gate)?])
    })
    .map_err(runtime)
}

fn take_tensor(tensors: &mut BTreeMap<String, Array>, name: &str, expected: &[i32]) -> Result<Array> {
    let a = tensors
        .remove(name)
        .ok_or_else(|| Error::Config(format!("missing tensor {name:?}")))?;
    let shape = a.shape();
    if shape != expected {
        return Err(Error::Config(format!(
            "tensor {name:?} has shape {shape:?}, expected {expected:?}"
        )));
    }
    Ok(a)
}

#[derive(Debug)]
struct Linear {
    weight_t: Array,
    bias: Option<Array>,
}

impl Linear {
    fn load(
        s: &Stream,
        tensors: &mut BTreeMap<String, Array>,
        prefix: &str,
        in_features: usize,
        out_features: usize,
        has_bias: bool,
        dt: barz_mlx::Dtype,
    ) -> Result<Self> {
        let w = take_tensor(
            tensors,
            &format!("{prefix}.weight"),
            &[out_features as i32, in_features as i32],
        )?;
        let w = s.astype(&w, dt).map_err(runtime)?;
        let weight_t = s.transpose(&w, &[1, 0]).map_err(runtime)?;
        let bias = if has_bias {
            let b = take_tensor(tensors, &format!("{prefix}.bias"), &[out_features as i32])?;
            Some(s.astype(&b, dt).map_err(runtime)?)
        } else {
            None
        };
        Ok(Self { weight_t, bias })
    }

    fn run(&self, s: &Stream, x: &Array) -> Result<Array> {
        let y = s.matmul(x, &self.weight_t).map_err(runtime)?;
        match &self.bias {
            Some(b) => s.add(&y, b).map_err(runtime),
            None => Ok(y),
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        match &self.bias {
            Some(b) => vec![&self.weight_t, b],
            None => vec![&self.weight_t],
        }
    }
}

#[derive(Debug)]
struct Conv2dBias {
    /// OHWI `[out_ch, kh, kw, in_ch]`
    weight_ohwi: Array,
    bias: Array,
    stride: [i32; 2],
    padding: [i32; 2],
}

impl Conv2dBias {
    #[allow(clippy::too_many_arguments)]
    fn load(
        s: &Stream,
        tensors: &mut BTreeMap<String, Array>,
        prefix: &str,
        in_ch: usize,
        out_ch: usize,
        k: usize,
        stride: i32,
        padding: i32,
        dt: barz_mlx::Dtype,
    ) -> Result<Self> {
        let w_oihw = take_tensor(
            tensors,
            &format!("{prefix}.weight"),
            &[out_ch as i32, in_ch as i32, k as i32, k as i32],
        )?;
        let weight_ohwi = s
            .astype(&s.transpose(&w_oihw, &[0, 2, 3, 1]).map_err(runtime)?, dt)
            .map_err(runtime)?;
        let bias = s
            .astype(&take_tensor(tensors, &format!("{prefix}.bias"), &[out_ch as i32])?, dt)
            .map_err(runtime)?;
        Ok(Self {
            weight_ohwi,
            bias,
            stride: [stride, stride],
            padding: [padding, padding],
        })
    }

    fn run(&self, s: &Stream, x: &Array) -> Result<Array> {
        let y = s
            .conv2d(x, &self.weight_ohwi, self.stride, self.padding, [1, 1], 1)
            .map_err(runtime)?;
        s.add(&y, &self.bias).map_err(runtime)
    }

    fn arrays(&self) -> Vec<&Array> {
        vec![&self.weight_ohwi, &self.bias]
    }
}

#[derive(Debug)]
struct ResNetBlock {
    conv1: Conv2dBias,
    conv2: Conv2dBias,
    shortcut: Option<Conv2dBias>,
}

impl ResNetBlock {
    fn run(&self, s: &Stream, x: &Array) -> Result<Array> {
        let zero = s.astype(&Array::scalar(0.0), x.dtype()).map_err(runtime)?;
        let h = s.maximum(&self.conv1.run(s, x)?, &zero).map_err(runtime)?;
        let h = self.conv2.run(s, &h)?;
        let skip = match &self.shortcut {
            Some(sc) => sc.run(s, x)?,
            None => x.clone(),
        };
        let out = s.add(&h, &skip).map_err(runtime)?;
        s.maximum(&out, &zero).map_err(runtime)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = self.conv1.arrays();
        all.extend(self.conv2.arrays());
        if let Some(sc) = &self.shortcut {
            all.extend(sc.arrays());
        }
        all
    }
}

/// 5-frame folded-`conv2d` spatiotemporal stem + 4-stage 2D ResNet visual frontend.
#[derive(Debug)]
struct VisualFrontendMlx {
    dtype: Dtype,
    feature_dim: usize,
    /// `[stem_ch, 7, 7, 5]` (OHWI folded from `[stem_ch, 5, 7, 7]`)
    stem_w_ohwi: Array,
    stem_bias: Array,
    blocks: Vec<ResNetBlock>,
}

impl VisualFrontendMlx {
    fn load(s: &Stream, config: &Config, tensors: &mut BTreeMap<String, Array>, dt_enum: Dtype) -> Result<Self> {
        let dt = dt_enum.mlx();
        let vc = &config.visual;
        let w_ot_hw = take_tensor(
            tensors,
            "visual.stem.weight",
            &[vc.stem_channels as i32, VISUAL_TEMPORAL_KERNEL as i32, 7, 7],
        )?;
        // Fold [O, 5, 7, 7] -> OHWI [O, 7, 7, 5] for existing barz-mlx conv2d.
        let stem_w_ohwi = s
            .astype(&s.transpose(&w_ot_hw, &[0, 2, 3, 1]).map_err(runtime)?, dt)
            .map_err(runtime)?;
        let stem_bias = s
            .astype(
                &take_tensor(tensors, "visual.stem.bias", &[vc.stem_channels as i32])?,
                dt,
            )
            .map_err(runtime)?;

        let mut blocks = Vec::new();
        let mut in_ch = vc.stem_channels;
        for (stage_idx, (&out_ch, &n_blocks)) in vc.stage_channels.iter().zip(vc.stage_blocks.iter()).enumerate() {
            for blk_idx in 0..n_blocks {
                let stride = if stage_idx > 0 && blk_idx == 0 { 2 } else { 1 };
                let pfx = format!("visual.stage{stage_idx}.block{blk_idx}");
                let conv1 = Conv2dBias::load(s, tensors, &format!("{pfx}.conv1"), in_ch, out_ch, 3, stride, 1, dt)?;
                let conv2 = Conv2dBias::load(s, tensors, &format!("{pfx}.conv2"), out_ch, out_ch, 3, 1, 1, dt)?;
                let shortcut = if stride != 1 || in_ch != out_ch {
                    Some(Conv2dBias::load(
                        s,
                        tensors,
                        &format!("{pfx}.shortcut"),
                        in_ch,
                        out_ch,
                        1,
                        stride,
                        0,
                        dt,
                    )?)
                } else {
                    None
                };
                blocks.push(ResNetBlock { conv1, conv2, shortcut });
                in_ch = out_ch;
            }
        }

        Ok(Self {
            dtype: dt_enum,
            feature_dim: vc.feature_dim,
            stem_w_ohwi,
            stem_bias,
            blocks,
        })
    }

    /// Run only the folded 5-frame `conv2d` stem (without bias/ReLU) on `[N, 88, 88, 5]`
    /// to verify equivalence against 3D convolution.
    fn run_stem_conv_only(&self, s: &Stream, stacked_nhwc: &Array) -> Result<Array> {
        let x = s.astype(stacked_nhwc, self.dtype.mlx()).map_err(runtime)?;
        s.conv2d(&x, &self.stem_w_ohwi, [2, 2], [3, 3], [1, 1], 1)
            .map_err(runtime)
    }

    /// Run the complete visual frontend on `[N, 88, 88, 5]` NHWC patches, returning `[N, feature_dim]`
    /// in `Float32`.
    fn forward(&self, s: &Stream, stacked_nhwc: &Array) -> Result<Array> {
        let dt = self.dtype.mlx();
        let x = s.astype(stacked_nhwc, dt).map_err(runtime)?;
        let y = s
            .conv2d(&x, &self.stem_w_ohwi, [2, 2], [3, 3], [1, 1], 1)
            .map_err(runtime)?;
        let y = s.add(&y, &self.stem_bias).map_err(runtime)?;
        let zero = s.astype(&Array::scalar(0.0), dt).map_err(runtime)?;
        let y = s.maximum(&y, &zero).map_err(runtime)?;
        let mut h = max_pool2d_3x3_s2_p1(s, &y)?;
        for blk in &self.blocks {
            h = blk.run(s, &h)?;
        }
        // Global spatial average pool: [N, H', W', C] -> [N, C].
        let pooled = s.mean_axis(&h, 1, false).map_err(runtime)?;
        let pooled = s.mean_axis(&pooled, 1, false).map_err(runtime)?;
        s.astype(&pooled, dtype::MLX_FLOAT32).map_err(runtime)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![&self.stem_w_ohwi, &self.stem_bias];
        for b in &self.blocks {
            all.extend(b.arrays());
        }
        all
    }
}

/// Exact `3x3` max-pooling with stride 2 and padding 1 on NHWC `[N, H, W, C]` (even `H, W`)
/// using existing `barz-mlx` ops without new FFI.
fn max_pool2d_3x3_s2_p1(s: &Stream, x: &Array) -> Result<Array> {
    let sh = x.shape();
    let (n, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let dt = x.dtype();
    let neg_inf = s.astype(&Array::scalar(-1e30), dt).map_err(runtime)?;

    // Pad top/bottom by 1 along axis 1 -> [N, H+2, W, C].
    let pad_row = s.broadcast_to(&neg_inf, &[n, 1, w, c]).map_err(runtime)?;
    let x_h = s.concatenate(&[&pad_row, x, &pad_row], 1).map_err(runtime)?;
    // Pad left/right by 1 along axis 2 -> [N, H+2, W+2, C].
    let pad_col = s.broadcast_to(&neg_inf, &[n, h + 2, 1, c]).map_err(runtime)?;
    let padded = s.concatenate(&[&pad_col, &x_h, &pad_col], 2).map_err(runtime)?;

    let out_h = h / 2;
    let out_w = w / 2;
    let mut best: Option<Array> = None;
    for dy in 0..3i32 {
        for dx in 0..3i32 {
            // Slice [N, H, W, C] starting at (dy, dx), reshape to [N, H/2, 2, W/2, 2, C],
            // then pick index 0 along both stride-2 axes.
            let view = s
                .slice(&padded, &[0, dy, dx, 0], &[n, dy + h, dx + w, c])
                .map_err(runtime)?;
            let r = s.reshape(&view, &[n, out_h, 2, out_w, 2, c]).map_err(runtime)?;
            let sub = s
                .slice(&r, &[0, 0, 0, 0, 0, 0], &[n, out_h, 1, out_w, 1, c])
                .map_err(runtime)?;
            let sub = s.reshape(&sub, &[n, out_h, out_w, c]).map_err(runtime)?;
            best = Some(match best {
                Some(acc) => s.maximum(&acc, &sub).map_err(runtime)?,
                None => sub,
            });
        }
    }
    Ok(best.unwrap())
}

#[derive(Debug)]
struct MultiHeadAttn {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl MultiHeadAttn {
    fn load(
        s: &Stream,
        tensors: &mut BTreeMap<String, Array>,
        prefix: &str,
        q_dim: usize,
        kv_dim: usize,
        num_heads: usize,
        dt: barz_mlx::Dtype,
    ) -> Result<Self> {
        let head_dim = q_dim / num_heads;
        Ok(Self {
            q: Linear::load(s, tensors, &format!("{prefix}.q"), q_dim, q_dim, true, dt)?,
            k: Linear::load(s, tensors, &format!("{prefix}.k"), kv_dim, q_dim, true, dt)?,
            v: Linear::load(s, tensors, &format!("{prefix}.v"), kv_dim, q_dim, true, dt)?,
            out: Linear::load(s, tensors, &format!("{prefix}.out"), q_dim, q_dim, true, dt)?,
            num_heads,
            head_dim,
        })
    }

    fn run(&self, s: &Stream, q_in: &Array, k_in: &Array, v_in: &Array, mask: Mask<'_>) -> Result<Array> {
        let b = q_in.shape()[0];
        let nq = q_in.shape()[1];
        let nk = k_in.shape()[1];
        let h = self.num_heads as i32;
        let hd = self.head_dim as i32;
        let scale = (self.head_dim as f32).powf(-0.5);

        let q = self.q.run(s, q_in)?;
        let q = s.reshape(&q, &[b, nq, h, hd]).map_err(runtime)?;
        let q = s.transpose(&q, &[0, 2, 1, 3]).map_err(runtime)?;

        let k = self.k.run(s, k_in)?;
        let k = s.reshape(&k, &[b, nk, h, hd]).map_err(runtime)?;
        let k = s.transpose(&k, &[0, 2, 1, 3]).map_err(runtime)?;

        let v = self.v.run(s, v_in)?;
        let v = s.reshape(&v, &[b, nk, h, hd]).map_err(runtime)?;
        let v = s.transpose(&v, &[0, 2, 1, 3]).map_err(runtime)?;

        let attn = s.attention(&q, &k, &v, scale, mask).map_err(runtime)?;
        let attn = s.transpose(&attn, &[0, 2, 1, 3]).map_err(runtime)?;
        let attn = s.reshape(&attn, &[b, nq, h * hd]).map_err(runtime)?;
        self.out.run(s, &attn)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = self.q.arrays();
        all.extend(self.k.arrays());
        all.extend(self.v.arrays());
        all.extend(self.out.arrays());
        all
    }
}

#[derive(Debug)]
struct EncoderLayer {
    norm1_w: Array,
    norm1_b: Array,
    self_attn: MultiHeadAttn,
    norm2_w: Array,
    norm2_b: Array,
    fc1: Linear,
    fc2: Linear,
}

impl EncoderLayer {
    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![&self.norm1_w, &self.norm1_b, &self.norm2_w, &self.norm2_b];
        all.extend(self.self_attn.arrays());
        all.extend(self.fc1.arrays());
        all.extend(self.fc2.arrays());
        all
    }
}

#[derive(Debug)]
struct DecoderLayer {
    norm1_w: Array,
    norm1_b: Array,
    self_attn: MultiHeadAttn,
    norm2_w: Array,
    norm2_b: Array,
    cross_attn: MultiHeadAttn,
    norm3_w: Array,
    norm3_b: Array,
    fc1: Linear,
    fc2: Linear,
}

impl DecoderLayer {
    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![
            &self.norm1_w,
            &self.norm1_b,
            &self.norm2_w,
            &self.norm2_b,
            &self.norm3_w,
            &self.norm3_b,
        ];
        all.extend(self.self_attn.arrays());
        all.extend(self.cross_attn.arrays());
        all.extend(self.fc1.arrays());
        all.extend(self.fc2.arrays());
        all
    }
}

#[derive(Debug)]
struct AvEncoderMlx {
    dim: usize,
    eps: f32,
    audio_proj: Linear,
    visual_proj: Linear,
    fusion_proj: Linear,
    fusion_norm_w: Array,
    fusion_norm_b: Array,
    layers: Vec<EncoderLayer>,
    norm_final_w: Array,
    norm_final_b: Array,
}

impl AvEncoderMlx {
    fn load(s: &Stream, config: &Config, tensors: &mut BTreeMap<String, Array>, dt: barz_mlx::Dtype) -> Result<Self> {
        let ec = &config.encoder;
        let d = ec.dim;
        let audio_proj = Linear::load(
            s,
            tensors,
            "encoder.audio_proj",
            config.audio.feature_dim(),
            d,
            true,
            dt,
        )?;
        let visual_proj = Linear::load(
            s,
            tensors,
            "encoder.visual_proj",
            config.visual.feature_dim,
            d,
            true,
            dt,
        )?;
        let fusion_proj = Linear::load(s, tensors, "encoder.fusion_proj", 2 * d, d, true, dt)?;
        let fusion_norm_w = s
            .astype(&take_tensor(tensors, "encoder.fusion_norm.weight", &[d as i32])?, dt)
            .map_err(runtime)?;
        let fusion_norm_b = s
            .astype(&take_tensor(tensors, "encoder.fusion_norm.bias", &[d as i32])?, dt)
            .map_err(runtime)?;

        let mut layers = Vec::with_capacity(ec.depth);
        for i in 0..ec.depth {
            let pfx = format!("encoder.layers.{i}");
            let norm1_w = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm1.weight"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let norm1_b = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm1.bias"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let self_attn = MultiHeadAttn::load(s, tensors, &format!("{pfx}.self_attn"), d, d, ec.num_heads, dt)?;
            let norm2_w = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm2.weight"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let norm2_b = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm2.bias"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let fc1 = Linear::load(s, tensors, &format!("{pfx}.fc1"), d, ec.ffn_dim, true, dt)?;
            let fc2 = Linear::load(s, tensors, &format!("{pfx}.fc2"), ec.ffn_dim, d, true, dt)?;
            layers.push(EncoderLayer {
                norm1_w,
                norm1_b,
                self_attn,
                norm2_w,
                norm2_b,
                fc1,
                fc2,
            });
        }
        let norm_final_w = s
            .astype(&take_tensor(tensors, "encoder.norm_final.weight", &[d as i32])?, dt)
            .map_err(runtime)?;
        let norm_final_b = s
            .astype(&take_tensor(tensors, "encoder.norm_final.bias", &[d as i32])?, dt)
            .map_err(runtime)?;

        Ok(Self {
            dim: d,
            eps: ec.layer_norm_eps,
            audio_proj,
            visual_proj,
            fusion_proj,
            fusion_norm_w,
            fusion_norm_b,
            layers,
            norm_final_w,
            norm_final_b,
        })
    }

    /// Encode all modality controls in a single batch (`[M, T, dim]`, `M = 3` or `4`):
    /// row 0 = `aligned`, row 1 = `audio_only`, row 2 = `shifted_video`, row 3 = `video_only`.
    #[allow(clippy::too_many_arguments)]
    fn forward_controls(
        &self,
        s: &Stream,
        gelu: &Function,
        audio_t_d: &Array,
        vis_aligned_t_d: &Array,
        vis_shifted_t_d: &Array,
        include_video_only: bool,
        dt: barz_mlx::Dtype,
    ) -> Result<Array> {
        let t = audio_t_d.shape()[0];
        let a_in = s.astype(audio_t_d, dt).map_err(runtime)?;
        let va_in = s.astype(vis_aligned_t_d, dt).map_err(runtime)?;
        let vs_in = s.astype(vis_shifted_t_d, dt).map_err(runtime)?;

        let a_proj = self.audio_proj.run(s, &a_in)?; // [T, dim]
        let va_proj = self.visual_proj.run(s, &va_in)?; // [T, dim]
        let vs_proj = self.visual_proj.run(s, &vs_in)?; // [T, dim]
        let z = s.zeros(&[t, self.dim as i32], dt).map_err(runtime)?;

        let r0 = s.concatenate(&[&a_proj, &va_proj], 1).map_err(runtime)?;
        let r1 = s.concatenate(&[&a_proj, &z], 1).map_err(runtime)?;
        let r2 = s.concatenate(&[&a_proj, &vs_proj], 1).map_err(runtime)?;
        let r0 = s.expand_dims(&r0, 0).map_err(runtime)?;
        let r1 = s.expand_dims(&r1, 0).map_err(runtime)?;
        let r2 = s.expand_dims(&r2, 0).map_err(runtime)?;

        let fused_in = if include_video_only {
            let r3 = s.concatenate(&[&z, &va_proj], 1).map_err(runtime)?;
            let r3 = s.expand_dims(&r3, 0).map_err(runtime)?;
            s.concatenate(&[&r0, &r1, &r2, &r3], 0).map_err(runtime)?
        } else {
            s.concatenate(&[&r0, &r1, &r2], 0).map_err(runtime)?
        };

        let mut x = self.fusion_proj.run(s, &fused_in)?;
        x = s
            .layer_norm(&x, &self.fusion_norm_w, &self.fusion_norm_b, self.eps)
            .map_err(runtime)?;
        let pe = sinusoidal_pe_mlx(s, t as usize, self.dim, dt)?;
        x = s.add(&x, &pe).map_err(runtime)?;

        for layer in &self.layers {
            let h = s
                .layer_norm(&x, &layer.norm1_w, &layer.norm1_b, self.eps)
                .map_err(runtime)?;
            let sa = layer.self_attn.run(s, &h, &h, &h, Mask::All)?;
            x = s.add(&x, &sa).map_err(runtime)?;

            let h2 = s
                .layer_norm(&x, &layer.norm2_w, &layer.norm2_b, self.eps)
                .map_err(runtime)?;
            let ff = layer.fc1.run(s, &h2)?;
            let ff = gelu.call(&[&ff]).map_err(runtime)?.pop().unwrap();
            let ff = layer.fc2.run(s, &ff)?;
            x = s.add(&x, &ff).map_err(runtime)?;
        }

        s.layer_norm(&x, &self.norm_final_w, &self.norm_final_b, self.eps)
            .map_err(runtime)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = self.audio_proj.arrays();
        all.extend(self.visual_proj.arrays());
        all.extend(self.fusion_proj.arrays());
        all.extend([
            &self.fusion_norm_w,
            &self.fusion_norm_b,
            &self.norm_final_w,
            &self.norm_final_b,
        ]);
        for l in &self.layers {
            all.extend(l.arrays());
        }
        all
    }
}

#[derive(Debug)]
struct AvDecoderMlx {
    dim: usize,
    vocab_size: usize,
    bos_token_id: u32,
    max_target_positions: usize,
    eps: f32,
    tok_emb: Array, // [vocab_size, dim]
    layers: Vec<DecoderLayer>,
    norm_final_w: Array,
    norm_final_b: Array,
    lm_head: Linear,
}

impl AvDecoderMlx {
    fn load(s: &Stream, config: &Config, tensors: &mut BTreeMap<String, Array>, dt: barz_mlx::Dtype) -> Result<Self> {
        let dc = &config.decoder;
        let d = dc.dim;
        let enc_d = config.encoder.dim;
        let tok_emb = s
            .astype(
                &take_tensor(tensors, "decoder.tok_emb.weight", &[dc.vocab_size as i32, d as i32])?,
                dt,
            )
            .map_err(runtime)?;

        let mut layers = Vec::with_capacity(dc.depth);
        for i in 0..dc.depth {
            let pfx = format!("decoder.layers.{i}");
            let norm1_w = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm1.weight"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let norm1_b = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm1.bias"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let self_attn = MultiHeadAttn::load(s, tensors, &format!("{pfx}.self_attn"), d, d, dc.num_heads, dt)?;
            let norm2_w = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm2.weight"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let norm2_b = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm2.bias"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let cross_attn = MultiHeadAttn::load(s, tensors, &format!("{pfx}.cross_attn"), d, enc_d, dc.num_heads, dt)?;
            let norm3_w = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm3.weight"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let norm3_b = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm3.bias"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let fc1 = Linear::load(s, tensors, &format!("{pfx}.fc1"), d, dc.ffn_dim, true, dt)?;
            let fc2 = Linear::load(s, tensors, &format!("{pfx}.fc2"), dc.ffn_dim, d, true, dt)?;
            layers.push(DecoderLayer {
                norm1_w,
                norm1_b,
                self_attn,
                norm2_w,
                norm2_b,
                cross_attn,
                norm3_w,
                norm3_b,
                fc1,
                fc2,
            });
        }
        let norm_final_w = s
            .astype(&take_tensor(tensors, "decoder.norm_final.weight", &[d as i32])?, dt)
            .map_err(runtime)?;
        let norm_final_b = s
            .astype(&take_tensor(tensors, "decoder.norm_final.bias", &[d as i32])?, dt)
            .map_err(runtime)?;
        let lm_head = Linear::load(s, tensors, "decoder.lm_head", d, dc.vocab_size, true, dt)?;

        Ok(Self {
            dim: d,
            vocab_size: dc.vocab_size,
            bos_token_id: dc.bos_token_id,
            max_target_positions: dc.max_target_positions,
            eps: dc.layer_norm_eps,
            tok_emb,
            layers,
            norm_final_w,
            norm_final_b,
            lm_head,
        })
    }

    /// Teacher-forced next-token log-probabilities for one candidate token sequence `[c_0..c_{L-1}]`
    /// across all `M` modality controls in `enc_out` (`[M, T, enc_dim]`).
    ///
    /// Exact alignment: decoder receives `[bos, c_0, ..., c_{L-2}]`, and logit row `i` scores
    /// target token `c_i` via `f64` log-softmax.
    fn score_candidate(
        &self,
        s: &Stream,
        gelu: &Function,
        enc_out: &Array,
        candidate: &[u32],
        dt: barz_mlx::Dtype,
    ) -> Result<Vec<ControlScore>> {
        if candidate.is_empty() {
            return Err(Error::Input("candidate token sequence must not be empty".into()));
        }
        if candidate.len() > self.max_target_positions {
            return Err(Error::Input(format!(
                "candidate length {} exceeds max_target_positions ({})",
                candidate.len(),
                self.max_target_positions
            )));
        }
        for (i, &tok) in candidate.iter().enumerate() {
            if (tok as usize) >= self.vocab_size {
                return Err(Error::Input(format!(
                    "candidate[{i}] token ID {tok} out of bounds for vocab_size {}",
                    self.vocab_size
                )));
            }
        }

        let m = enc_out.shape()[0] as usize;
        let len = candidate.len();
        let mut dec_in_ids = Vec::with_capacity(len);
        dec_in_ids.push(self.bos_token_id as i32);
        for &tok in &candidate[..len - 1] {
            dec_in_ids.push(tok as i32);
        }

        let ids_arr = Array::from_i32(&dec_in_ids, &[len as i32]);
        let emb_1 = s.take(&self.tok_emb, &ids_arr, 0).map_err(runtime)?; // [L, dim]
        let emb_1 = s.expand_dims(&emb_1, 0).map_err(runtime)?; // [1, L, dim]
        let pe = sinusoidal_pe_mlx(s, len, self.dim, dt)?;
        let emb_1 = s.add(&emb_1, &pe).map_err(runtime)?;
        let mut x = s
            .broadcast_to(&emb_1, &[m as i32, len as i32, self.dim as i32])
            .map_err(runtime)?;

        for layer in &self.layers {
            let h1 = s
                .layer_norm(&x, &layer.norm1_w, &layer.norm1_b, self.eps)
                .map_err(runtime)?;
            let sa = layer.self_attn.run(s, &h1, &h1, &h1, Mask::Causal)?;
            x = s.add(&x, &sa).map_err(runtime)?;

            let h2 = s
                .layer_norm(&x, &layer.norm2_w, &layer.norm2_b, self.eps)
                .map_err(runtime)?;
            let ca = layer.cross_attn.run(s, &h2, enc_out, enc_out, Mask::All)?;
            x = s.add(&x, &ca).map_err(runtime)?;

            let h3 = s
                .layer_norm(&x, &layer.norm3_w, &layer.norm3_b, self.eps)
                .map_err(runtime)?;
            let ff = layer.fc1.run(s, &h3)?;
            let ff = gelu.call(&[&ff]).map_err(runtime)?.pop().unwrap();
            let ff = layer.fc2.run(s, &ff)?;
            x = s.add(&x, &ff).map_err(runtime)?;
        }

        let normed = s
            .layer_norm(&x, &self.norm_final_w, &self.norm_final_b, self.eps)
            .map_err(runtime)?;
        let logits = self.lm_head.run(s, &normed)?; // [M, L, V]
        let logits_f32 = s
            .to_f32(&s.astype(&logits, dtype::MLX_FLOAT32).map_err(runtime)?)
            .map_err(runtime)?;

        let v = self.vocab_size;
        let mut scores = Vec::with_capacity(m);
        for row_m in 0..m {
            let mut token_logprobs = Vec::with_capacity(len);
            let mut total = 0.0f64;
            for (pos, &target) in candidate.iter().enumerate() {
                let start = (row_m * len + pos) * v;
                let row = &logits_f32[start..start + v];
                let lp = log_softmax_at_f64(row, target as usize);
                token_logprobs.push(lp as f32);
                total += lp;
            }
            scores.push(ControlScore {
                total_logprob: total as f32,
                mean_logprob: (total / len as f64) as f32,
                token_logprobs,
            });
        }
        Ok(scores)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![&self.tok_emb, &self.norm_final_w, &self.norm_final_b];
        for l in &self.layers {
            all.extend(l.arrays());
        }
        all.extend(self.lm_head.arrays());
        all
    }
}

fn sinusoidal_pe_mlx(s: &Stream, len: usize, dim: usize, dt: barz_mlx::Dtype) -> Result<Array> {
    let mut pe = vec![0.0f32; len * dim];
    for pos in 0..len {
        let row = &mut pe[pos * dim..(pos + 1) * dim];
        for i in (0..dim).step_by(2) {
            let div = (10_000.0f64).powf(i as f64 / dim as f64);
            let angle = pos as f64 / div;
            row[i] = angle.sin() as f32;
            if i + 1 < dim {
                row[i + 1] = angle.cos() as f32;
            }
        }
    }
    let arr = Array::from_f32(&pe, &[1, len as i32, dim as i32]);
    s.astype(&arr, dt).map_err(runtime)
}

fn log_softmax_at_f64(logits: &[f32], target: usize) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let xf = x as f64;
        if xf > max_v {
            max_v = xf;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += (x as f64 - max_v).exp();
    }
    (logits[target] as f64 - max_v) - sum_exp.ln()
}

/// Stateful incremental audiovisual speech engine on macOS MLX.
#[derive(Debug)]
pub struct IncrementalAvSpeechMlx {
    s: Stream,
    config: Config,
    dtype: Dtype,
    gelu: Function,
    audio_frontend: LogMelFrontend,
    visual_frontend: VisualFrontendMlx,
    encoder: AvEncoderMlx,
    decoder: AvDecoderMlx,
    tracks: TrackManager,
}

impl IncrementalAvSpeechMlx {
    /// Load a user-supplied local model directory (`config.json` + `model.safetensors`).
    pub fn load(model_dir: &Path, window: WindowConfig, device: Device, dtype: Dtype) -> Result<Self> {
        let config = Config::from_file(&model_dir.join("config.json"))?;
        let s = Stream::new(device);
        let tensors = s
            .load_safetensors(&model_dir.join("model.safetensors"))
            .map_err(runtime)?;
        Self::from_tensors(config, tensors, window, device, dtype)
    }

    /// Construct directly from in-memory tensors (used by zero-file synthetic tests and benchmarks).
    pub fn from_tensors(
        config: Config,
        mut tensors: BTreeMap<String, Array>,
        window: WindowConfig,
        device: Device,
        dtype_enum: Dtype,
    ) -> Result<Self> {
        config.validate()?;
        window.validate()?;
        if config.audio.sample_rate_hz != window.sample_rate_hz {
            return Err(Error::Config(format!(
                "config audio sample_rate_hz ({}) != window sample_rate_hz ({})",
                config.audio.sample_rate_hz, window.sample_rate_hz
            )));
        }

        let s = Stream::new(device);
        let dt = dtype_enum.mlx();
        let gelu = compile_exact_gelu(device)?;
        let audio_frontend = LogMelFrontend::new(config.audio.clone())?;
        let visual_frontend = VisualFrontendMlx::load(&s, &config, &mut tensors, dtype_enum)?;
        let encoder = AvEncoderMlx::load(&s, &config, &mut tensors, dt)?;
        let decoder = AvDecoderMlx::load(&s, &config, &mut tensors, dt)?;
        let tracks = TrackManager::new(window, config.visual.pixel_mean, config.visual.pixel_std)?;

        let model = Self {
            s,
            config,
            dtype: dtype_enum,
            gelu,
            audio_frontend,
            visual_frontend,
            encoder,
            decoder,
            tracks,
        };

        let mut all = model.visual_frontend.arrays();
        all.extend(model.encoder.arrays());
        all.extend(model.decoder.arrays());
        barz_mlx::eval(&all).map_err(runtime)?;

        Ok(model)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn tracks(&self) -> &TrackManager {
        &self.tracks
    }

    /// Explicitly reset one track's buffered frames and cached visual features.
    pub fn reset_track(&mut self, track_id: TrackId) {
        self.tracks.reset_track(track_id);
    }

    /// Explicitly reset all tracks.
    pub fn reset_all(&mut self) {
        self.tracks.reset_all();
    }

    /// Evaluate only the folded `5x7x7` stem `conv2d` on `[N, 88, 88, 5]` (for unit tests
    /// comparing folded `conv2d` against pure-Rust 3D convolution).
    pub fn debug_stem_conv_only(&self, stacked_nhwc: &[f32], n: usize) -> Result<Vec<f32>> {
        let arr = Array::from_f32(
            stacked_nhwc,
            &[
                n as i32,
                MOUTH_CROP_SIZE as i32,
                MOUTH_CROP_SIZE as i32,
                VISUAL_TEMPORAL_KERNEL as i32,
            ],
        );
        let y = self.visual_frontend.run_stem_conv_only(&self.s, &arr)?;
        let y_f32 = self.s.astype(&y, dtype::MLX_FLOAT32).map_err(runtime)?;
        self.s.to_f32(&y_f32).map_err(runtime)
    }

    fn eval_patches(&self, patches: &[PendingPatch]) -> Result<Vec<Vec<f32>>> {
        if patches.is_empty() {
            return Ok(Vec::new());
        }
        let n = patches.len();
        let mut batch = Vec::with_capacity(n * patches[0].stacked_nhwc.len());
        for p in patches {
            batch.extend_from_slice(&p.stacked_nhwc);
        }
        self.eval_stacked_batch(&batch, n)
    }

    fn eval_stacked_batch(&self, stacked_nhwc: &[f32], n: usize) -> Result<Vec<Vec<f32>>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let arr = Array::from_f32(
            stacked_nhwc,
            &[
                n as i32,
                MOUTH_CROP_SIZE as i32,
                MOUTH_CROP_SIZE as i32,
                VISUAL_TEMPORAL_KERNEL as i32,
            ],
        );
        let feats = self.visual_frontend.forward(&self.s, &arr)?;
        let flat = self.s.to_f32(&feats).map_err(runtime)?;
        let d = self.visual_frontend.feature_dim;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(flat[i * d..(i + 1) * d].to_vec());
        }
        Ok(out)
    }

    /// Ingest one timestamped mouth frame for a track, auto-resetting on timestamp gap or
    /// overlap, and computing/caching visual features for any newly settled frames (2-frame
    /// lookahead delay, zero double-emission).
    pub fn push_mouth_frame(&mut self, frame: MouthFrame<'_>) -> Result<IngestResult> {
        let (action, patches) = self.tracks.ingest_frame(frame)?;
        let newly_settled = patches.len();
        if !patches.is_empty() {
            let feats = self.eval_patches(&patches)?;
            self.tracks.commit_settled_features(frame.track_id, &patches, feats)?;
        }
        Ok(self.tracks.ingest_result(frame.track_id, action, newly_settled))
    }

    /// Ingest a slice of mouth frames, validating every frame before mutating any track state
    /// and evaluating settled visual-frontend patches in bounded sub-batches (at most
    /// [`MAX_VISUAL_PATCH_BATCH`] patches per MLX call) while producing the exact same per-frame
    /// [`IngestResult`]s as repeated [`Self::push_mouth_frame`] calls.
    pub fn push_mouth_frames(&mut self, frames: &[MouthFrame<'_>]) -> Result<Vec<IngestResult>> {
        for &frame in frames {
            TrackManager::validate_frame(frame)?;
        }

        let max_ring = self.tracks.window_config().max_cached_frames_per_track;
        let batch_limit = MAX_VISUAL_PATCH_BATCH.min(max_ring).max(1);
        let mut results = Vec::with_capacity(frames.len());
        let mut idx = 0usize;
        while idx < frames.len() {
            let track_id = frames[idx].track_id;
            let mut projected_cached = self.tracks.cached_feature_count(track_id);
            let mut chunk_patches = Vec::with_capacity(batch_limit);
            while idx < frames.len() && frames[idx].track_id == track_id {
                let (action, patches) = self.tracks.ingest_frame(frames[idx])?;
                // Any reset or new segment cleared the track's prior cached features inside
                // `ingest_frame`. Discard uncommitted pre-reset patches so they are not
                // committed into the new segment, while keeping already-recorded pre-reset
                // per-frame `IngestResult`s intact.
                if matches!(
                    action,
                    crate::IngestAction::ResetGap { .. }
                        | crate::IngestAction::ResetOverlap { .. }
                        | crate::IngestAction::StartedNewSegment
                ) {
                    chunk_patches.clear();
                    projected_cached = 0;
                }
                let newly_settled = patches.len();
                projected_cached = (projected_cached + newly_settled).min(max_ring);
                results.push(IngestResult {
                    action,
                    newly_settled,
                    pending_tail: self.tracks.pending_tail_count(track_id),
                    cached_frames: projected_cached,
                });
                chunk_patches.extend(patches);
                idx += 1;

                if chunk_patches.len() >= batch_limit {
                    let feats = self.eval_patches(&chunk_patches)?;
                    self.tracks.commit_settled_features(track_id, &chunk_patches, feats)?;
                    chunk_patches.clear();
                    debug_assert_eq!(self.tracks.cached_feature_count(track_id), projected_cached);
                }
            }
            if !chunk_patches.is_empty() {
                let feats = self.eval_patches(&chunk_patches)?;
                self.tracks.commit_settled_features(track_id, &chunk_patches, feats)?;
                debug_assert_eq!(self.tracks.cached_feature_count(track_id), projected_cached);
            }
        }
        Ok(results)
    }

    /// Explicitly flush the 1–2 trailing lookahead frames of `track_id` using right zero-padding.
    /// Idempotent on repeated calls (zero double-emission).
    pub fn flush_track(&mut self, track_id: TrackId) -> Result<FlushResult> {
        let patches = self.tracks.collect_flush_patches(track_id);
        let newly_settled = patches.len();
        if !patches.is_empty() {
            let feats = self.eval_patches(&patches)?;
            self.tracks.commit_settled_features(track_id, &patches, feats)?;
        }
        Ok(self.tracks.flush_result(track_id, newly_settled))
    }

    /// Score one or more candidate token sequences over `[end_s - duration_s, end_s]` for
    /// `track_id`, reusing cached settled visual features and comparing `aligned`, `audio_only`,
    /// `shifted_video`, and optional `video_only` controls.
    #[allow(clippy::too_many_arguments)]
    pub fn score_candidates(
        &mut self,
        track_id: TrackId,
        end_s: f64,
        duration_s: f64,
        audio_start_s: f64,
        audio_16khz: &[f32],
        candidates: &[&[u32]],
        video_shift: Option<VideoShift>,
        edge_mode: EdgeMode,
        include_video_only: bool,
    ) -> Result<WindowScoreReport> {
        if candidates.is_empty() {
            return Err(Error::Input("at least one candidate token sequence is required".into()));
        }
        let shift = video_shift.unwrap_or(self.tracks.window_config().default_video_shift);
        let plan = self.tracks.plan_window(track_id, end_s, duration_s, shift, edge_mode)?;

        let window_frames = plan.diagnostics.window_frames;
        let window_start_s = end_s - duration_s;
        let audio_feats = self.audio_frontend.extract_window(
            audio_start_s,
            audio_16khz,
            window_start_s,
            duration_s,
            window_frames,
        )?;

        let eph_feats = self.eval_stacked_batch(&plan.ephemeral_stacked_nhwc, plan.ephemeral_slots.len())?;
        let vis_dim = self.visual_frontend.feature_dim;
        let mut vis_aligned = vec![0.0f32; window_frames * vis_dim];
        let mut eph_cursor = 0usize;
        for (j, slot) in plan.cached_slots.iter().enumerate() {
            let src = match slot {
                Some(cached) => cached.as_slice(),
                None => {
                    let v = eph_feats[eph_cursor].as_slice();
                    eph_cursor += 1;
                    v
                }
            };
            vis_aligned[j * vis_dim..(j + 1) * vis_dim].copy_from_slice(src);
        }

        let mut vis_shifted = vec![0.0f32; window_frames * vis_dim];
        for j in 0..window_frames {
            let src_j = shift.source_index(j, window_frames);
            vis_shifted[j * vis_dim..(j + 1) * vis_dim]
                .copy_from_slice(&vis_aligned[src_j * vis_dim..(src_j + 1) * vis_dim]);
        }

        let audio_arr = Array::from_f32(
            &audio_feats,
            &[window_frames as i32, self.config.audio.feature_dim() as i32],
        );
        let va_arr = Array::from_f32(&vis_aligned, &[window_frames as i32, vis_dim as i32]);
        let vs_arr = Array::from_f32(&vis_shifted, &[window_frames as i32, vis_dim as i32]);

        let dt = self.dtype.mlx();
        let enc_out = self.encoder.forward_controls(
            &self.s,
            &self.gelu,
            &audio_arr,
            &va_arr,
            &vs_arr,
            include_video_only,
            dt,
        )?;

        let mut comparisons = Vec::with_capacity(candidates.len());
        for &cand in candidates {
            let mut scores = self.decoder.score_candidate(&self.s, &self.gelu, &enc_out, cand, dt)?;
            let video_only = if include_video_only {
                Some(scores.remove(3))
            } else {
                None
            };
            let shifted_video = scores.remove(2);
            let audio_only = scores.remove(1);
            let aligned = scores.remove(0);
            let delta_vs_audio_only = aligned.mean_logprob - audio_only.mean_logprob;
            let delta_vs_shifted_video = aligned.mean_logprob - shifted_video.mean_logprob;
            comparisons.push(CandidateComparison {
                candidate_tokens: cand.to_vec(),
                aligned,
                audio_only,
                shifted_video,
                video_only,
                delta_vs_audio_only,
                delta_vs_shifted_video,
            });
        }

        Ok(WindowScoreReport {
            diagnostics: plan.diagnostics,
            comparisons,
        })
    }

    /// Stateless fresh-window scoring over `frames` with zero cached visual reuse (evaluates
    /// every frame in the window from scratch with zero-padded window edges). Used for parity
    /// checks and batch-vs-incremental benchmarking.
    #[allow(clippy::too_many_arguments)]
    pub fn score_candidates_offline(
        &self,
        frames: &[MouthFrame<'_>],
        end_s: f64,
        duration_s: f64,
        audio_start_s: f64,
        audio_16khz: &[f32],
        candidates: &[&[u32]],
        video_shift: Option<VideoShift>,
        include_video_only: bool,
    ) -> Result<WindowScoreReport> {
        if frames.is_empty() {
            return Err(Error::Window("offline frames slice is empty".into()));
        }
        let track_id = frames[0].track_id;
        for f in frames {
            if f.track_id != track_id {
                return Err(Error::Input(
                    "score_candidates_offline requires all frames to belong to one track_id".into(),
                ));
            }
        }
        let mut tmp_tracks = TrackManager::new(
            self.tracks.window_config(),
            self.config.visual.pixel_mean,
            self.config.visual.pixel_std,
        )?;
        for &f in frames {
            let _ = tmp_tracks.ingest_frame(f)?;
        }
        let shift = video_shift.unwrap_or(self.tracks.window_config().default_video_shift);
        let plan = tmp_tracks.plan_window(track_id, end_s, duration_s, shift, EdgeMode::WindowZeroPadded)?;
        let window_frames = plan.diagnostics.window_frames;
        let window_start_s = end_s - duration_s;
        let audio_feats = self.audio_frontend.extract_window(
            audio_start_s,
            audio_16khz,
            window_start_s,
            duration_s,
            window_frames,
        )?;

        let eph_feats = self.eval_stacked_batch(&plan.ephemeral_stacked_nhwc, plan.ephemeral_slots.len())?;
        let vis_dim = self.visual_frontend.feature_dim;
        let mut vis_aligned = vec![0.0f32; window_frames * vis_dim];
        for (k, &slot_j) in plan.ephemeral_slots.iter().enumerate() {
            vis_aligned[slot_j * vis_dim..(slot_j + 1) * vis_dim].copy_from_slice(&eph_feats[k]);
        }
        let mut vis_shifted = vec![0.0f32; window_frames * vis_dim];
        for j in 0..window_frames {
            let src_j = shift.source_index(j, window_frames);
            vis_shifted[j * vis_dim..(j + 1) * vis_dim]
                .copy_from_slice(&vis_aligned[src_j * vis_dim..(src_j + 1) * vis_dim]);
        }

        let audio_arr = Array::from_f32(
            &audio_feats,
            &[window_frames as i32, self.config.audio.feature_dim() as i32],
        );
        let va_arr = Array::from_f32(&vis_aligned, &[window_frames as i32, vis_dim as i32]);
        let vs_arr = Array::from_f32(&vis_shifted, &[window_frames as i32, vis_dim as i32]);

        let dt = self.dtype.mlx();
        let enc_out = self.encoder.forward_controls(
            &self.s,
            &self.gelu,
            &audio_arr,
            &va_arr,
            &vs_arr,
            include_video_only,
            dt,
        )?;

        let mut comparisons = Vec::with_capacity(candidates.len());
        for &cand in candidates {
            let mut scores = self.decoder.score_candidate(&self.s, &self.gelu, &enc_out, cand, dt)?;
            let video_only = if include_video_only {
                Some(scores.remove(3))
            } else {
                None
            };
            let shifted_video = scores.remove(2);
            let audio_only = scores.remove(1);
            let aligned = scores.remove(0);
            let delta_vs_audio_only = aligned.mean_logprob - audio_only.mean_logprob;
            let delta_vs_shifted_video = aligned.mean_logprob - shifted_video.mean_logprob;
            comparisons.push(CandidateComparison {
                candidate_tokens: cand.to_vec(),
                aligned,
                audio_only,
                shifted_video,
                video_only,
                delta_vs_audio_only,
                delta_vs_shifted_video,
            });
        }

        Ok(WindowScoreReport {
            diagnostics: plan.diagnostics,
            comparisons,
        })
    }
}

/// Deterministic zero-file synthetic weight generator for any validated [`Config`].
/// Useful for unit tests and reproducible GPU/CPU benchmarks without external checkpoints.
pub fn synthetic_tensors(config: &Config, seed: u64) -> BTreeMap<String, Array> {
    let mut t = BTreeMap::new();
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut det = |shape: &[i32], scale: f32| -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            vals.push(u * scale);
        }
        Array::from_f32(&vals, shape)
    };
    let ones = |n: usize| Array::from_f32(&vec![1.0f32; n], &[n as i32]);
    let zeros = |n: usize| Array::from_f32(&vec![0.0f32; n], &[n as i32]);

    // Visual stem + 4-stage ResNet
    let vc = &config.visual;
    t.insert(
        "visual.stem.weight".into(),
        det(&[vc.stem_channels as i32, VISUAL_TEMPORAL_KERNEL as i32, 7, 7], 0.04),
    );
    t.insert("visual.stem.bias".into(), zeros(vc.stem_channels));

    let mut in_ch = vc.stem_channels;
    for (stage_idx, (&out_ch, &n_blocks)) in vc.stage_channels.iter().zip(vc.stage_blocks.iter()).enumerate() {
        for blk_idx in 0..n_blocks {
            let stride = if stage_idx > 0 && blk_idx == 0 { 2 } else { 1 };
            let pfx = format!("visual.stage{stage_idx}.block{blk_idx}");
            t.insert(
                format!("{pfx}.conv1.weight"),
                det(&[out_ch as i32, in_ch as i32, 3, 3], 0.05),
            );
            t.insert(format!("{pfx}.conv1.bias"), zeros(out_ch));
            t.insert(
                format!("{pfx}.conv2.weight"),
                det(&[out_ch as i32, out_ch as i32, 3, 3], 0.05),
            );
            t.insert(format!("{pfx}.conv2.bias"), zeros(out_ch));
            if stride != 1 || in_ch != out_ch {
                t.insert(
                    format!("{pfx}.shortcut.weight"),
                    det(&[out_ch as i32, in_ch as i32, 1, 1], 0.05),
                );
                t.insert(format!("{pfx}.shortcut.bias"), zeros(out_ch));
            }
            in_ch = out_ch;
        }
    }

    // Encoder
    let ec = &config.encoder;
    let d_enc = ec.dim as i32;
    let ad = config.audio.feature_dim() as i32;
    let vd = vc.feature_dim as i32;
    t.insert("encoder.audio_proj.weight".into(), det(&[d_enc, ad], 0.05));
    t.insert("encoder.audio_proj.bias".into(), zeros(ec.dim));
    t.insert("encoder.visual_proj.weight".into(), det(&[d_enc, vd], 0.05));
    t.insert("encoder.visual_proj.bias".into(), zeros(ec.dim));
    t.insert("encoder.fusion_proj.weight".into(), det(&[d_enc, 2 * d_enc], 0.04));
    t.insert("encoder.fusion_proj.bias".into(), zeros(ec.dim));
    t.insert("encoder.fusion_norm.weight".into(), ones(ec.dim));
    t.insert("encoder.fusion_norm.bias".into(), zeros(ec.dim));
    for i in 0..ec.depth {
        let pfx = format!("encoder.layers.{i}");
        t.insert(format!("{pfx}.norm1.weight"), ones(ec.dim));
        t.insert(format!("{pfx}.norm1.bias"), zeros(ec.dim));
        for proj in ["q", "k", "v", "out"] {
            t.insert(format!("{pfx}.self_attn.{proj}.weight"), det(&[d_enc, d_enc], 0.04));
            t.insert(format!("{pfx}.self_attn.{proj}.bias"), zeros(ec.dim));
        }
        t.insert(format!("{pfx}.norm2.weight"), ones(ec.dim));
        t.insert(format!("{pfx}.norm2.bias"), zeros(ec.dim));
        t.insert(format!("{pfx}.fc1.weight"), det(&[ec.ffn_dim as i32, d_enc], 0.04));
        t.insert(format!("{pfx}.fc1.bias"), zeros(ec.ffn_dim));
        t.insert(format!("{pfx}.fc2.weight"), det(&[d_enc, ec.ffn_dim as i32], 0.04));
        t.insert(format!("{pfx}.fc2.bias"), zeros(ec.dim));
    }
    t.insert("encoder.norm_final.weight".into(), ones(ec.dim));
    t.insert("encoder.norm_final.bias".into(), zeros(ec.dim));

    // Decoder
    let dc = &config.decoder;
    let d_dec = dc.dim as i32;
    t.insert(
        "decoder.tok_emb.weight".into(),
        det(&[dc.vocab_size as i32, d_dec], 0.05),
    );
    for i in 0..dc.depth {
        let pfx = format!("decoder.layers.{i}");
        t.insert(format!("{pfx}.norm1.weight"), ones(dc.dim));
        t.insert(format!("{pfx}.norm1.bias"), zeros(dc.dim));
        for proj in ["q", "k", "v", "out"] {
            t.insert(format!("{pfx}.self_attn.{proj}.weight"), det(&[d_dec, d_dec], 0.04));
            t.insert(format!("{pfx}.self_attn.{proj}.bias"), zeros(dc.dim));
        }
        t.insert(format!("{pfx}.norm2.weight"), ones(dc.dim));
        t.insert(format!("{pfx}.norm2.bias"), zeros(dc.dim));
        t.insert(format!("{pfx}.cross_attn.q.weight"), det(&[d_dec, d_dec], 0.04));
        t.insert(format!("{pfx}.cross_attn.q.bias"), zeros(dc.dim));
        t.insert(format!("{pfx}.cross_attn.k.weight"), det(&[d_dec, d_enc], 0.04));
        t.insert(format!("{pfx}.cross_attn.k.bias"), zeros(dc.dim));
        t.insert(format!("{pfx}.cross_attn.v.weight"), det(&[d_dec, d_enc], 0.04));
        t.insert(format!("{pfx}.cross_attn.v.bias"), zeros(dc.dim));
        t.insert(format!("{pfx}.cross_attn.out.weight"), det(&[d_dec, d_dec], 0.04));
        t.insert(format!("{pfx}.cross_attn.out.bias"), zeros(dc.dim));
        t.insert(format!("{pfx}.norm3.weight"), ones(dc.dim));
        t.insert(format!("{pfx}.norm3.bias"), zeros(dc.dim));
        t.insert(format!("{pfx}.fc1.weight"), det(&[dc.ffn_dim as i32, d_dec], 0.04));
        t.insert(format!("{pfx}.fc1.bias"), zeros(dc.ffn_dim));
        t.insert(format!("{pfx}.fc2.weight"), det(&[d_dec, dc.ffn_dim as i32], 0.04));
        t.insert(format!("{pfx}.fc2.bias"), zeros(dc.dim));
    }
    t.insert("decoder.norm_final.weight".into(), ones(dc.dim));
    t.insert("decoder.norm_final.bias".into(), zeros(dc.dim));
    t.insert(
        "decoder.lm_head.weight".into(),
        det(&[dc.vocab_size as i32, d_dec], 0.04),
    );
    t.insert("decoder.lm_head.bias".into(), zeros(dc.vocab_size));

    t
}
