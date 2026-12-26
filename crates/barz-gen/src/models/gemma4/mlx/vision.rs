//! Gemma 4's vision models on MLX, written out as the decoder is: an image's patches to the
//! embeddings the decoder takes in its place. Supports both:
//! - E2B/E4B (`Gemma4VisionModel` + `Gemma4MultimodalEmbedder`): 16×16 patches in [-1, 1]
//!   through a clipped-linear ViT, 3×3 spatial pooling, RMSNorm and linear projection;
//! - 12B unified (`Gemma4UnifiedVisionEmbedder` + `Gemma4UnifiedMultimodalEmbedder`): encoder-free
//!   48×48 super-patches in [0, 1] through `LN1 → Dense → LN2 → +factorized_pos → LN3 → RMSNorm → Linear`.
//!
//! transformers pads an image to its budget and masks the padding out; here only the image's
//! own patches are run, which is the same computation.

use super::{Array, Device, Function, Mask, Stream, Weights, config, gated, invalid, one, runtime};
use crate::causal_lm::Result;
use crate::models::gemma4::image::{
    BUDGETS, MERGED_PATCH, MERGED_PATCH_FLOATS, PATCH, PATCH_FLOATS, POOL, Patches, Vision,
};
use barz_mlx::dtype;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

const TOWER: &str = "model.vision_tower";
const UNIFIED: &str = "model.vision_embedder";
const PROJECTION: &str = "model.embed_vision.embedding_projection.weight";
/// PyTorch `nn.LayerNorm` default eps used by `Gemma4UnifiedVisionEmbedder`'s `patch_ln1`,
/// `patch_ln2`, and `pos_norm`.
const LAYER_NORM_EPS: f32 = 1e-5;

/// A linear layer without a bias, its input and its output each held to a range.
#[derive(Debug)]
struct Clipped {
    transposed: Array,
    /// The input's least and largest, then the output's.
    range: [Array; 4],
}

impl Clipped {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let [least_in, most_in, least_out, most_out] = &self.range;
        let x = s.minimum(&s.maximum(x, least_in)?, most_in)?;
        let y = s.matmul(&x, &self.transposed)?;
        s.minimum(&s.maximum(&y, least_out)?, most_out)
    }

    fn arrays(&self) -> impl Iterator<Item = &Array> {
        std::iter::once(&self.transposed).chain(&self.range)
    }
}

#[derive(Debug)]
struct Layer {
    input_norm: Array,
    q: Clipped,
    q_norm: Array,
    k: Clipped,
    k_norm: Array,
    v: Clipped,
    o: Clipped,
    post_attention_norm: Array,
    pre_feedforward_norm: Array,
    gate: Clipped,
    up: Clipped,
    down: Clipped,
    post_feedforward_norm: Array,
}

/// Gemma 4 E2B/E4B's vision tower and projection to its decoder, on MLX.
#[derive(Debug)]
struct TowerVision {
    gated: Function,
    /// The patches' projection, transposed.
    patches: Array,
    /// The embeddings of the columns, then of the rows, each `[positions, hidden]`.
    columns: Array,
    rows: Array,
    layers: Vec<Layer>,
    projection: Array,
    /// The periods' inverses, a quarter of a head's numbers of them.
    frequencies: Vec<f32>,
    hidden: i32,
    heads: i32,
    head_dim: i32,
    eps: f32,
}

/// Gemma 4 12B unified's encoder-free vision embedder (`48×48` super-patches → LM width).
#[derive(Debug)]
struct UnifiedVision {
    patch_ln1_w: Array,
    patch_ln1_b: Array,
    patch_dense_t: Array,
    patch_dense_b: Array,
    patch_ln2_w: Array,
    patch_ln2_b: Array,
    /// Factorized 2D position embeddings `[mm_posemb_size, mm_embed_dim]` for x (columns) and y (rows).
    columns: Array,
    rows: Array,
    pos_norm_w: Array,
    pos_norm_b: Array,
    projection_t: Array,
    eps: f32,
}

#[derive(Debug)]
enum Kind {
    Tower(TowerVision),
    Unified(UnifiedVision),
}

/// Gemma 4's vision models and projection to its decoder, on MLX (E2B/E4B tower or 12B unified).
#[derive(Debug)]
pub struct Gemma4MlxVision {
    s: Stream,
    float_type: barz_mlx::Dtype,
    kind: Kind,
}

/// Whether the model in `dir` has vision models: one `mlx-lm` converted has none, unless they
/// were put beside its text (`models/conversions/gemma-4-e2b-it-mlx.nix` or
/// `models/conversions/gemma-4-12b-it-mlx.nix`).
pub fn present(dir: &Path) -> Result<bool> {
    // The names alone: MLX reads an array when it is computed with.
    let s = Stream::new(Device::Cpu);
    let arrays = s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)?;
    Ok(arrays.contains_key(PROJECTION)
        && (arrays.keys().any(|k| k.starts_with(TOWER)) || arrays.keys().any(|k| k.starts_with(UNIFIED))))
}

impl Gemma4MlxVision {
    /// The vision models of the model in `dir`, named as Google publishes them, held as
    /// stored (`BF16`) or widened to 32-bit floats.
    pub fn load(dir: &Path, device: Device, weights: Weights) -> Result<Self> {
        let float_type = match weights {
            Weights::Stored => dtype::MLX_BFLOAT16,
            Weights::Float32 => dtype::MLX_FLOAT32,
            Weights::Quantized { .. } => return Err(invalid("the vision models are not quantized")),
        };
        let config = config(dir)?;
        let vision = &config["vision_config"];
        let number = |value: &serde_json::Value, name: &str| {
            value
                .as_f64()
                .ok_or_else(|| invalid(format!("config.json: vision_config.{name} is not a number")))
        };
        let int = |name: &str| number(&vision[name], name).map(|n| n as i32);
        let is_unified = vision["model_type"].as_str() == Some("gemma4_unified_vision");

        let s = Stream::new(device);
        let mut arrays: BTreeMap<String, Array> =
            s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)?;
        let mut take = |name: &str| -> Result<Array> {
            let array = arrays
                .remove(name)
                .ok_or_else(|| invalid(format!("model.safetensors has no {name}")))?;
            s.astype(&array, float_type).map_err(runtime)
        };
        let turned = |a: Array| s.transpose(&a, &[1, 0]).map_err(runtime);

        let kind = if is_unified {
            if int("patch_size")? != PATCH as i32
                || int("pooling_kernel_size")? != POOL as i32
                || int("model_patch_size")? != MERGED_PATCH as i32
                || config["text_config"]["use_bidirectional_attention"].as_str() != Some("vision")
            {
                return Err(invalid("config.json: unsupported Gemma 4 unified vision configuration"));
            }
            let pos_count = int("mm_posemb_size")?;
            let mm_dim = int("mm_embed_dim")?;
            let pos = take(&format!("{UNIFIED}.pos_embedding"))?;
            let axis = |index: i32| -> Result<Array> {
                let one = s
                    .slice(&pos, &[0, index, 0], &[pos_count, index + 1, mm_dim])
                    .map_err(runtime)?;
                s.reshape(&one, &[pos_count, mm_dim]).map_err(runtime)
            };
            let unified = UnifiedVision {
                patch_ln1_w: take(&format!("{UNIFIED}.patch_ln1.weight"))?,
                patch_ln1_b: take(&format!("{UNIFIED}.patch_ln1.bias"))?,
                patch_dense_t: turned(take(&format!("{UNIFIED}.patch_dense.weight"))?)?,
                patch_dense_b: take(&format!("{UNIFIED}.patch_dense.bias"))?,
                patch_ln2_w: take(&format!("{UNIFIED}.patch_ln2.weight"))?,
                patch_ln2_b: take(&format!("{UNIFIED}.patch_ln2.bias"))?,
                columns: axis(0)?,
                rows: axis(1)?,
                pos_norm_w: take(&format!("{UNIFIED}.pos_norm.weight"))?,
                pos_norm_b: take(&format!("{UNIFIED}.pos_norm.bias"))?,
                projection_t: turned(take(PROJECTION)?)?,
                eps: number(&vision["rms_norm_eps"], "rms_norm_eps")? as f32,
            };
            let all = [
                &unified.patch_ln1_w,
                &unified.patch_ln1_b,
                &unified.patch_dense_t,
                &unified.patch_dense_b,
                &unified.patch_ln2_w,
                &unified.patch_ln2_b,
                &unified.columns,
                &unified.rows,
                &unified.pos_norm_w,
                &unified.pos_norm_b,
                &unified.projection_t,
            ];
            barz_mlx::eval(&all).map_err(runtime)?;
            Kind::Unified(unified)
        } else {
            if vision["standardize"].as_bool() == Some(true)
                || vision["use_clipped_linears"].as_bool() != Some(true)
                || int("num_key_value_heads")? != int("num_attention_heads")?
                || int("patch_size")? != PATCH as i32
                || int("pooling_kernel_size")? != POOL as i32
                || !config["text_config"]["use_bidirectional_attention"].is_null()
            {
                return Err(invalid("config.json: not the vision models of a Gemma 4 E2B or E4B"));
            }
            let head_dim = int("head_dim")?;
            let base = number(&vision["rope_parameters"]["rope_theta"], "rope_parameters.rope_theta")? as f32;
            // Each axis turns half of a head's numbers, a pair to a frequency.
            let axis_dim = head_dim / 2;
            let frequencies = (0..axis_dim / 2)
                .map(|pair| 1.0 / base.powf((2 * pair) as f32 / axis_dim as f32))
                .collect();

            let mut layers = Vec::new();
            for index in 0..int("num_hidden_layers")? {
                let at = format!("{TOWER}.encoder.layers.{index}");
                let mut linear = |name: &str| -> Result<Clipped> {
                    let at = format!("{at}.{name}");
                    Ok(Clipped {
                        transposed: turned(take(&format!("{at}.linear.weight"))?)?,
                        range: [
                            take(&format!("{at}.input_min"))?,
                            take(&format!("{at}.input_max"))?,
                            take(&format!("{at}.output_min"))?,
                            take(&format!("{at}.output_max"))?,
                        ],
                    })
                };
                let (q, k) = (linear("self_attn.q_proj")?, linear("self_attn.k_proj")?);
                let (v, o) = (linear("self_attn.v_proj")?, linear("self_attn.o_proj")?);
                let (gate, up) = (linear("mlp.gate_proj")?, linear("mlp.up_proj")?);
                let down = linear("mlp.down_proj")?;
                let mut norm = |name: &str| take(&format!("{at}.{name}.weight"));
                layers.push(Layer {
                    input_norm: norm("input_layernorm")?,
                    q,
                    q_norm: norm("self_attn.q_norm")?,
                    k,
                    k_norm: norm("self_attn.k_norm")?,
                    v,
                    o,
                    post_attention_norm: norm("post_attention_layernorm")?,
                    pre_feedforward_norm: norm("pre_feedforward_layernorm")?,
                    gate,
                    up,
                    down,
                    post_feedforward_norm: norm("post_feedforward_layernorm")?,
                });
            }
            let hidden = int("hidden_size")?;
            let positions = take(&format!("{TOWER}.patch_embedder.position_embedding_table"))?;
            let count = int("position_embedding_size")?;
            let axis = |index: i32| -> Result<Array> {
                let one = s
                    .slice(&positions, &[index, 0, 0], &[index + 1, count, hidden])
                    .map_err(runtime)?;
                s.reshape(&one, &[count, hidden]).map_err(runtime)
            };
            let tower = TowerVision {
                gated: gated(device, |value| {
                    s.astype(&Array::scalar(value), float_type).map_err(runtime)
                })?,
                patches: turned(take(&format!("{TOWER}.patch_embedder.input_proj.weight"))?)?,
                columns: axis(0)?,
                rows: axis(1)?,
                layers,
                projection: turned(take(PROJECTION)?)?,
                frequencies,
                hidden,
                heads: int("num_attention_heads")?,
                head_dim,
                eps: number(&vision["rms_norm_eps"], "rms_norm_eps")? as f32,
            };
            let mut all = vec![&tower.patches, &tower.columns, &tower.rows, &tower.projection];
            for l in &tower.layers {
                all.extend([
                    &l.input_norm,
                    &l.q_norm,
                    &l.k_norm,
                    &l.post_attention_norm,
                    &l.pre_feedforward_norm,
                    &l.post_feedforward_norm,
                ]);
                for linear in [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down] {
                    all.extend(linear.arrays());
                }
            }
            barz_mlx::eval(&all).map_err(runtime)?;
            Kind::Tower(tower)
        };
        // The file's other models are no longer named by anything.
        drop(arrays);
        barz_mlx::clear_cache();
        Ok(Gemma4MlxVision { s, float_type, kind })
    }

    /// The cosines and sines of each patch's rotations, `[1, 1, patches, head_dim]`: its
    /// column's angles twice over, then its row's.
    fn rotations(&self, tower: &TowerVision, positions: &[i32]) -> barz_mlx::Result<(Array, Array)> {
        let turned = |turn: fn(f32) -> f32| {
            let mut out = Vec::with_capacity(positions.len() / 2 * tower.head_dim as usize);
            for &at in positions {
                for _ in 0..2 {
                    out.extend(tower.frequencies.iter().map(|f| turn(at as f32 * f)));
                }
            }
            let shape = [1, 1, positions.len() as i32 / 2, tower.head_dim];
            self.s.astype(&Array::from_f32(&out, &shape), self.float_type)
        };
        Ok((turned(f32::cos)?, turned(f32::sin)?))
    }

    /// `x` (`[1, heads, patches, head_dim]`) rotated: in each axis's half of the numbers,
    /// the first quarter is paired with the second.
    fn rotated(&self, head_dim: i32, x: &Array, (cos, sin): &(Array, Array)) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let shape = x.shape();
        let quarter = head_dim / 4;
        let part = |i: i32| {
            s.slice(
                x,
                &[0, 0, 0, i * quarter],
                &[shape[0], shape[1], shape[2], (i + 1) * quarter],
            )
        };
        let half = [&s.negative(&part(1)?)?, &part(0)?, &s.negative(&part(3)?)?, &part(2)?];
        s.add(&s.multiply(x, cos)?, &s.multiply(&s.concatenate(&half, 3)?, sin)?)
    }

    fn forward_tower(&self, tower: &TowerVision, image: &Patches) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let (wide, high) = ((image.width / PATCH) as i32, (image.height / PATCH) as i32);
        let count = wide * high;
        let pixels: Vec<f32> = image.patches[..count as usize * PATCH_FLOATS]
            .iter()
            .map(|v| 2.0 * (v - 0.5))
            .collect();
        let positions = &image.positions[..count as usize * 2];
        let along = |axis: usize| {
            let at: Vec<i32> = positions.iter().skip(axis).step_by(2).copied().collect();
            Array::from_i32(&at, &[1, count])
        };
        let pixels = s.astype(
            &Array::from_f32(&pixels, &[1, count, PATCH_FLOATS as i32]),
            self.float_type,
        )?;
        let place = s.add(
            &s.take(&tower.columns, &along(0), 0)?,
            &s.take(&tower.rows, &along(1), 0)?,
        )?;
        let mut h = s.add(&s.matmul(&pixels, &tower.patches)?, &place)?;
        let rotations = self.rotations(tower, positions)?;

        for layer in &tower.layers {
            let x = s.rms_norm(&h, Some(&layer.input_norm), tower.eps)?;
            // Of a linear layer's output by heads, normalized: `[1, heads, patches, head_dim]`.
            let by_head = |linear: &Clipped, norm: Option<&Array>| {
                let x = s.reshape(&linear.run(s, &x)?, &[1, count, tower.heads, tower.head_dim])?;
                s.transpose(&s.rms_norm(&x, norm, tower.eps)?, &[0, 2, 1, 3])
            };
            let q = self.rotated(tower.head_dim, &by_head(&layer.q, Some(&layer.q_norm))?, &rotations)?;
            let k = self.rotated(tower.head_dim, &by_head(&layer.k, Some(&layer.k_norm))?, &rotations)?;
            let v = by_head(&layer.v, None)?;
            let attended = s.attention(&q, &k, &v, 1.0, Mask::All)?;
            let attended = s.reshape(&s.transpose(&attended, &[0, 2, 1, 3])?, &[1, count, -1])?;
            let attended = layer.o.run(s, &attended)?;
            h = s.add(&h, &s.rms_norm(&attended, Some(&layer.post_attention_norm), tower.eps)?)?;

            let x = s.rms_norm(&h, Some(&layer.pre_feedforward_norm), tower.eps)?;
            let fed = one(tower.gated.call(&[&layer.gate.run(s, &x)?, &layer.up.run(s, &x)?])?)?;
            let fed = layer.down.run(s, &fed)?;
            h = s.add(&h, &s.rms_norm(&fed, Some(&layer.post_feedforward_norm), tower.eps)?)?;
        }

        // The mean of each square of patches, in 32-bit floats, as the reference takes it.
        let pool = POOL as i32;
        let squares = s.reshape(
            &s.astype(&h, dtype::MLX_FLOAT32)?,
            &[high / pool, pool, wide / pool, pool, tower.hidden],
        )?;
        let squares = s.reshape(
            &s.transpose(&squares, &[0, 2, 4, 1, 3])?,
            &[-1, tower.hidden, pool * pool],
        )?;
        let scale = (tower.hidden as f32).sqrt() / (pool * pool) as f32;
        let mean = Array::from_f32(&[scale; POOL * POOL], &[pool * pool, 1]);
        let pooled = s.reshape(&s.matmul(&squares, &mean)?, &[-1, tower.hidden])?;

        let pooled = s.rms_norm(&s.astype(&pooled, self.float_type)?, None, tower.eps)?;
        s.matmul(&pooled, &tower.projection)
    }

    fn forward_unified(&self, u: &UnifiedVision, image: &Patches) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let (merged, positions) = image.merged_48();
        let count = positions.len() as i32;
        let cols: Vec<i32> = positions.iter().map(|p| p[0]).collect();
        let rows: Vec<i32> = positions.iter().map(|p| p[1]).collect();
        // Raw [0, 1] merged 48x48x3 patches -> LN1 -> Dense+bias -> LN2 -> +pos -> LN3 -> RMSNorm -> Linear.
        let x = s.astype(
            &Array::from_f32(&merged, &[count, MERGED_PATCH_FLOATS as i32]),
            self.float_type,
        )?;
        let h = s.layer_norm(&x, &u.patch_ln1_w, &u.patch_ln1_b, LAYER_NORM_EPS)?;
        let h = s.add(&s.matmul(&h, &u.patch_dense_t)?, &u.patch_dense_b)?;
        let h = s.layer_norm(&h, &u.patch_ln2_w, &u.patch_ln2_b, LAYER_NORM_EPS)?;
        let pos = s.add(
            &s.take(&u.columns, &Array::from_i32(&cols, &[count]), 0)?,
            &s.take(&u.rows, &Array::from_i32(&rows, &[count]), 0)?,
        )?;
        let h = s.add(&h, &pos)?;
        let h = s.layer_norm(&h, &u.pos_norm_w, &u.pos_norm_b, LAYER_NORM_EPS)?;
        let h = s.rms_norm(&h, None, u.eps)?;
        s.matmul(&h, &u.projection_t)
    }

    fn forward(&self, image: &Patches) -> barz_mlx::Result<Array> {
        match &self.kind {
            Kind::Tower(t) => self.forward_tower(t, image),
            Kind::Unified(u) => self.forward_unified(u, image),
        }
    }
}

impl Vision for Gemma4MlxVision {
    /// All that Gemma 4 has: nothing here is made for one size.
    fn budgets(&self) -> Vec<usize> {
        BUDGETS.to_vec()
    }

    fn embed(&mut self, image: &Patches) -> Result<Vec<Arc<[f32]>>> {
        let rows = self.forward(image).map_err(runtime)?;
        let width = rows.shape()[1] as usize;
        let rows = self.s.to_f32(&rows).map_err(runtime)?;
        Ok(rows.chunks_exact(width).map(Arc::from).collect())
    }
}
