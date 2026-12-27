//! Depth Anything V2 Small. Single-frame relative inverse depth on Apple silicon.
use crate::Rgb8;
use crate::dinov3::{PreprocessConfig, preprocess};
use barz_mlx::{Array, Device, Dtype, Error, Function, Mask, Result, Stream, dtype};
use std::{collections::BTreeMap, path::Path};

#[derive(Debug)]
pub struct DepthMap {
    pub width: usize,
    pub height: usize,
    /// Row major. Larger is nearer, with no fixed metric scale.
    pub inverse_depth: Vec<f32>,
}

/// Fit inside 640 by 480, rounding down to whole 14-pixel patches.
pub fn fit_size(width: usize, height: usize) -> Result<(usize, usize)> {
    if width == 0 || height == 0 || width.max(height) > i32::MAX as usize {
        return Err(Error("invalid depth frame size".into()));
    }
    let scale = (640. / width as f64).min(480. / height as f64);
    let fit = |n: usize| ((n as f64 * scale + 1e-9) as usize / 14).max(1) * 14;
    Ok((fit(width), fit(height)))
}

// Separable bicubic weights for the learned 37 x 37 patch grid. Replicate edge taps.
fn cubic(dst: i32) -> Array {
    let mut table = vec![0.; dst as usize * 37];
    for i in 0..dst {
        let p = (i as f64 + 0.5) * 37. / dst as f64 - 0.5;
        let base = p.floor() as i32;
        for j in base - 1..=base + 2 {
            let d = (j as f64 - p).abs();
            let w = if d < 1. {
                (1.25 * d - 2.25) * d * d + 1.
            } else {
                -0.75 * ((d - 5.) * d + 8.) * d + 3.
            };
            table[(i * 37 + j.clamp(0, 36)) as usize] += w as f32;
        }
    }
    Array::from_f32(&table, &[dst, 37])
}

// DPT's internal bilinear resizes align corners, unlike the RGB preprocessing.
fn resize(s: &Stream, mut x: Array, h: i32, w: i32) -> Result<Array> {
    for (axis, n) in [(1, h), (2, w)] {
        let src = x.shape()[axis];
        if src == n {
            continue;
        }
        let p: Vec<_> = (0..n)
            .map(|i| i as f32 * (src - 1) as f32 / (n - 1).max(1) as f32)
            .collect();
        let mut shape = [1; 4];
        shape[axis] = n;
        let indices = |delta: i32| {
            Array::from_i32(
                &p.iter().map(|&v| (v as i32 + delta).min(src - 1)).collect::<Vec<_>>(),
                &[n],
            )
        };
        let t = Array::from_f32(&p.iter().map(|v| v.fract()).collect::<Vec<_>>(), &shape);
        let a = s.take(&x, &indices(0), axis as i32)?;
        let b = s.take(&x, &indices(1), axis as i32)?;
        x = s.add(&a, &s.multiply(&s.subtract(&b, &a)?, &s.astype(&t, x.dtype())?)?)?;
    }
    Ok(x)
}

#[derive(Debug)]
pub struct Da2 {
    s: Stream,
    weights: BTreeMap<String, Array>,
    dt: Dtype,
    gelu: Function,
}

fn transposed(key: &str) -> bool {
    matches!(
        key.strip_suffix(".weight").unwrap_or(key),
        "neck.reassemble_stage.layers.0.resize" | "neck.reassemble_stage.layers.1.resize"
    )
}

fn require_relative(config: &serde_json::Value) -> Result<()> {
    if config
        .get("depth_estimation_type")
        .is_some_and(|kind| kind != "relative")
    {
        return Err(Error("expected relative inverse depth".into()));
    }
    Ok(())
}

#[test]
fn refuses_metric_before_loading_weights() {
    use serde_json::json;
    assert!(require_relative(&json!({})).is_ok());
    assert!(require_relative(&json!({"depth_estimation_type":"relative"})).is_ok());
    for kind in [json!("metric"), json!("other"), json!(null)] {
        assert!(require_relative(&json!({"depth_estimation_type":kind})).is_err());
    }
}

// Check the source layout before lazy weight conversion or the first frame.
fn validate_weights(weights: &BTreeMap<String, Array>) -> Result<()> {
    let check = |key: &str, shape: &[i32]| {
        let w = weights.get(key).ok_or_else(|| Error(format!("missing {key}")))?;
        if w.shape() != shape {
            return Err(Error(format!("{key}: expected {shape:?}, got {:?}", w.shape())));
        }
        Ok(())
    };
    let pair = |name: &str, shape: &[i32]| {
        check(&format!("{name}.weight"), shape)?;
        check(&format!("{name}.bias"), &shape[..1])
    };
    check("backbone.embeddings.cls_token", &[1, 1, 384])?;
    check("backbone.embeddings.position_embeddings", &[1, 1370, 384])?;
    pair("backbone.embeddings.patch_embeddings.projection", &[384, 3, 14, 14])?;
    pair("backbone.layernorm", &[384])?;
    for i in 0..12 {
        let k = format!("backbone.encoder.layer.{i}");
        for n in 1..=2 {
            pair(&format!("{k}.norm{n}"), &[384])?;
            check(&format!("{k}.layer_scale{n}.lambda1"), &[384])?;
        }
        for q in ["attention.query", "attention.key", "attention.value", "output.dense"] {
            pair(&format!("{k}.attention.{q}"), &[384, 384])?;
        }
        pair(&format!("{k}.mlp.fc1"), &[1536, 384])?;
        pair(&format!("{k}.mlp.fc2"), &[384, 1536])?;
    }
    for (i, (channels, kernel)) in [(48, 4), (96, 2), (192, 0), (384, 3)].into_iter().enumerate() {
        let k = format!("neck.reassemble_stage.layers.{i}");
        pair(&format!("{k}.projection"), &[channels, 384, 1, 1])?;
        if kernel > 0 {
            pair(&format!("{k}.resize"), &[channels, channels, kernel, kernel])?;
        }
        check(&format!("neck.convs.{i}.weight"), &[64, channels, 3, 3])?;
        let k = format!("neck.fusion_stage.layers.{i}");
        pair(&format!("{k}.projection"), &[64, 64, 1, 1])?;
        for layer in (if i == 0 { 2 } else { 1 })..=2 {
            for conv in 1..=2 {
                pair(&format!("{k}.residual_layer{layer}.convolution{conv}"), &[64, 64, 3, 3])?;
            }
        }
    }
    pair("head.conv1", &[32, 64, 3, 3])?;
    pair("head.conv2", &[32, 32, 3, 3])?;
    pair("head.conv3", &[1, 32, 1, 1])
}

impl Da2 {
    /// Precision applies to the DINOv2 encoder. Keep the depth decoder in float32.
    pub fn load(dir: &Path, device: Device, dt: Dtype) -> Result<Self> {
        let bytes = std::fs::read(dir.join("config.json")).map_err(|e| Error(e.to_string()))?;
        let c: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| Error(e.to_string()))?;
        require_relative(&c)?;
        let b = &c["backbone_config"];
        if c["model_type"] != "depth_anything"
            || b["model_type"] != "dinov2"
            || b["hidden_size"] != 384
            || b["num_attention_heads"] != 6
            || b["patch_size"] != 14
            || c["patch_size"] != 14
            || b["out_indices"] != serde_json::json!([3, 6, 9, 12])
            || c["neck_hidden_sizes"] != serde_json::json!([48, 96, 192, 384])
            || c["fusion_hidden_size"] != 64
            || c["reassemble_hidden_size"] != 384
            || b.get("num_hidden_layers").is_some_and(|v| v != 12)
            || b.get("hidden_act").is_some_and(|v| v != "gelu")
            || b.get("layer_norm_eps").is_some_and(|v| v != 1e-6)
            || ![dtype::MLX_FLOAT16, dtype::MLX_FLOAT32].contains(&dt)
        {
            return Err(Error("expected Depth Anything V2 Small and float16 or float32".into()));
        }
        let s = Stream::new(device);
        let mut weights = s.load_safetensors(&dir.join("model.safetensors"))?;
        validate_weights(&weights)?;
        for (name, w) in &mut weights {
            let precision = if name.starts_with("backbone.") {
                dt
            } else {
                dtype::MLX_FLOAT32
            };
            *w = s.astype(w, precision)?;
            if w.shape().len() == 4 {
                let axes = if transposed(name) { [1, 2, 3, 0] } else { [0, 2, 3, 1] };
                *w = s.transpose(w, &axes)?;
            }
        }
        let gelu = crate::dinov3::mlx::compile_exact_gelu(device).map_err(|e| Error(e.to_string()))?;
        Ok(Self { s, weights, dt, gelu })
    }

    fn weight(&self, name: &str) -> Result<&Array> {
        self.weights.get(name).ok_or_else(|| Error(format!("missing {name}")))
    }
    fn conv(&self, x: &Array, key: &str, stride: i32, pad: i32) -> Result<Array> {
        let w = self.weight(&format!("{key}.weight"))?;
        let y = if transposed(key) {
            self.s.conv_transpose2d(x, w, [stride; 2], [0; 2])?
        } else {
            self.s.conv2d(x, w, [stride; 2], [pad; 2], [1; 2], 1)?
        };
        if key.starts_with("neck.convs.") {
            Ok(y)
        } else {
            self.s.add(&y, self.weight(&format!("{key}.bias"))?)
        }
    }
    fn linear(&self, x: &Array, key: &str) -> Result<Array> {
        let w = self.s.transpose(self.weight(&format!("{key}.weight"))?, &[1, 0])?;
        self.s.add(&self.s.matmul(x, &w)?, self.weight(&format!("{key}.bias"))?)
    }
    fn norm(&self, x: &Array, key: &str) -> Result<Array> {
        self.s.layer_norm(
            x,
            self.weight(&format!("{key}.weight"))?,
            self.weight(&format!("{key}.bias"))?,
            1e-6,
        )
    }
    fn positions(&self, h: i32, w: i32) -> Result<Array> {
        let s = &self.s;
        let pos = s.astype(
            self.weight("backbone.embeddings.position_embeddings")?,
            dtype::MLX_FLOAT32,
        )?;
        let cls = s.slice(&pos, &[0, 0, 0], &[1, 1, 384])?;
        let patches = s.slice(&pos, &[0, 1, 0], &[1, 1370, 384])?;
        let rows = s.matmul(&cubic(h), &s.reshape(&patches, &[37, -1])?)?;
        let grid = s.matmul(&cubic(w), &s.reshape(&rows, &[h, 37, 384])?)?;
        s.astype(&s.concatenate(&[&cls, &s.reshape(&grid, &[1, -1, 384])?], 1)?, self.dt)
    }
    fn block(&self, x: Array, i: i32) -> Result<Array> {
        let s = &self.s;
        let k = format!("backbone.encoder.layer.{i}");
        let a = self.norm(&x, &format!("{k}.norm1"))?;
        let heads = |name: &str| {
            let y = self.linear(&a, &format!("{k}.attention.attention.{name}"))?;
            s.transpose(&s.reshape(&y, &[1, -1, 6, 64])?, &[0, 2, 1, 3])
        };
        let y = s.attention(&heads("query")?, &heads("key")?, &heads("value")?, 0.125, Mask::All)?;
        let y = s.reshape(&s.transpose(&y, &[0, 2, 1, 3])?, &[1, -1, 384])?;
        let y = self.linear(&y, &format!("{k}.attention.output.dense"))?;
        let x = s.add(&x, &s.multiply(&y, self.weight(&format!("{k}.layer_scale1.lambda1"))?)?)?;
        let a = self.norm(&x, &format!("{k}.norm2"))?;
        let y = self.linear(&a, &format!("{k}.mlp.fc1"))?;
        let y = self.linear(&self.gelu.call(&[&y])?[0], &format!("{k}.mlp.fc2"))?;
        s.add(&x, &s.multiply(&y, self.weight(&format!("{k}.layer_scale2.lambda1"))?)?)
    }
    fn relu(&self, x: &Array) -> Result<Array> {
        self.s.maximum(x, &self.s.astype(&Array::scalar(0.), x.dtype())?)
    }
    fn residual(&self, x: &Array, k: &str) -> Result<Array> {
        let y = self.conv(&self.relu(x)?, &format!("{k}.convolution1"), 1, 1)?;
        self.s
            .add(x, &self.conv(&self.relu(&y)?, &format!("{k}.convolution2"), 1, 1)?)
    }

    /// Normalized planar RGB at an explicit grid. The optional observer can read
    /// intermediate arrays in parity tests without copying them in the live path.
    pub fn forward_grid(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        mut observe: impl FnMut(&str, &Array) -> Result<()>,
    ) -> Result<Array> {
        if !(14..=1022).contains(&h)
            || !(14..=1022).contains(&w)
            || !h.is_multiple_of(14)
            || !w.is_multiple_of(14)
            || input.len() != 3 * h * w
        {
            return Err(Error("invalid DA2 input grid".into()));
        }
        let s = &self.s;
        let (h, w) = (h as i32, w as i32);
        let rgb = Array::from_f32(input, &[1, 3, h, w]);
        let rgb = s.astype(&s.transpose(&rgb, &[0, 2, 3, 1])?, self.dt)?;
        let patch = self.conv(&rgb, "backbone.embeddings.patch_embeddings.projection", 14, 0)?;
        let cls = self.weight("backbone.embeddings.cls_token")?;
        let seq = s.concatenate(&[cls, &s.reshape(&patch, &[1, -1, 384])?], 1)?;
        let mut x = s.add(&seq, &self.positions(h / 14, w / 14)?)?;
        observe("positions", &x)?;
        let mut stages = Vec::new();
        for i in 0..12 {
            x = self.block(x, i)?;
            if i % 3 != 2 {
                continue;
            }
            let j = i / 3;
            let norm = self.norm(&x, "backbone.layernorm")?;
            let tokens = s.slice(&norm, &[0, 1, 0], &norm.shape())?;
            observe(&format!("stage{j}"), &tokens)?;
            let k = format!("neck.reassemble_stage.layers.{j}");
            let mut y = self.conv(
                &s.astype(&s.reshape(&tokens, &patch.shape())?, dtype::MLX_FLOAT32)?,
                &format!("{k}.projection"),
                1,
                0,
            )?;
            if j < 2 {
                y = self.conv(&y, &format!("{k}.resize"), 4 >> j, 0)?
            }
            if j == 3 {
                y = self.conv(&y, &format!("{k}.resize"), 2, 1)?
            }
            stages.push(self.conv(&y, &format!("neck.convs.{j}"), 1, 1)?);
        }
        for (i, skip) in stages.iter().rev().enumerate() {
            let k = format!("neck.fusion_stage.layers.{i}");
            x = if i == 0 {
                skip.clone()
            } else {
                s.add(&x, &self.residual(skip, &format!("{k}.residual_layer1"))?)?
            };
            x = self.residual(&x, &format!("{k}.residual_layer2"))?;
            let (oh, ow) = if i < 3 {
                let shape = stages[2 - i].shape();
                (shape[1], shape[2])
            } else {
                (2 * x.shape()[1], 2 * x.shape()[2])
            };
            x = self.conv(&resize(s, x, oh, ow)?, &format!("{k}.projection"), 1, 0)?;
            observe(&format!("fusion{i}"), &x)?;
        }
        x = resize(s, self.conv(&x, "head.conv1", 1, 1)?, h, w)?;
        x = self.relu(&self.conv(&x, "head.conv2", 1, 1)?)?;
        self.relu(&self.conv(&x, "head.conv3", 1, 0)?)
    }

    pub fn predict(&self, rgb: Rgb8<'_>) -> Result<DepthMap> {
        let (width, height) = (rgb.width, rgb.height);
        let (w, h) = fit_size(width, height)?;
        let input = preprocess(rgb, h, w, &PreprocessConfig::default()).map_err(|e| Error(e.to_string()))?;
        let y = self.forward_grid(&input, h, w, |_, _| Ok(()))?;
        let y = resize(
            &self.s,
            self.s.astype(&y, dtype::MLX_FLOAT32)?,
            height as i32,
            width as i32,
        )?;
        let inverse_depth = self.s.to_f32(&y)?;
        if !inverse_depth.iter().all(|v| v.is_finite()) {
            return Err(Error("nonfinite depth".into()));
        }
        Ok(DepthMap {
            width,
            height,
            inverse_depth,
        })
    }
}
