//! Qwen4's vision models on MLX, written out as the decoder is: an image's squares to the
//! embeddings the decoder takes in their place. After transformers' `Qwen4MoeVisionModel`.
//!
//! - each patch (16×16 pixels, in two frames) projected, with a learned embedding of its
//!   place added: a grid of 48×48 of them, stretched over the image, each patch taking its
//!   four nearest;
//! - the layers. Each: attention of every patch to every other, then a feed-forward, each
//!   after a layer norm and with a residual around it. Queries and keys are rotated by the
//!   patch's row in one half of their pairs and by its column in the other;
//! - each square's 2×2 patches normalized, joined and brought to the decoder's width.
//!
//! The patches run in the order of the squares, the four of a square together. The weights
//! are published in 16-bit floats and widened, the arithmetic in 32: in 16 a few of an
//! image's rows come out far from what they are (docs/decisions.md).

use super::super::image::{SIDE, SQUARE_FLOATS, Vision};
use super::{invalid, json, runtime};
use crate::causal_lm::Result;
use barz_mlx::{Array, Device, Mask, Stream, dtype};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

const PREFIX: &str = "model.visual.";
/// Pixels on a side of a patch, and patches on a side of a square.
const PATCH: i32 = 16;
const MERGE: i32 = 2;
/// What a layer norm adds to the variance, which the configuration does not say.
const EPS: f32 = 1e-6;
/// The base of the rotations' frequencies, transformers' own where the configuration, as
/// this model's, does not say.
const ROPE_BASE: f32 = 10_000.0;
/// The most tokens an image can be: 2048×2048 pixels. Nothing here is made for one size, and
/// the model's processor allows four times as many; the time grows with the square.
const MOST_TOKENS: usize = 4096;

/// A linear layer or a layer norm: its weight (a linear layer's transposed) and its bias.
#[derive(Debug)]
struct Weighted {
    weight: Array,
    bias: Array,
}

impl Weighted {
    fn linear(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        s.add(&s.matmul(x, &self.weight)?, &self.bias)
    }

    fn norm(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        s.layer_norm(x, &self.weight, &self.bias, EPS)
    }
}

#[derive(Debug)]
struct Layer {
    attention_norm: Weighted,
    qkv: Weighted,
    out: Weighted,
    feedforward_norm: Weighted,
    up: Weighted,
    down: Weighted,
}

/// Qwen4's vision encoder and the merger to its decoder's width, on MLX.
#[derive(Debug)]
pub struct Qwen4MlxVision {
    s: Stream,
    /// The patches' projection, over a patch's numbers by frame, row, column and colour.
    patches: Weighted,
    /// The learned places, `[side × side, hidden]`.
    places: Array,
    side: usize,
    layers: Vec<Layer>,
    merger_norm: Weighted,
    merger_up: Weighted,
    merger_down: Weighted,
    hidden: i32,
    heads: i32,
}

/// The files of the model in `dir` that hold its vision models.
fn files(dir: &Path) -> Result<Vec<String>> {
    let index = json(dir, "model.safetensors.index.json")?;
    let map = index["weight_map"]
        .as_object()
        .ok_or_else(|| invalid("model.safetensors.index.json: no weight_map"))?;
    let mut files: Vec<String> = map
        .iter()
        .filter(|(name, _)| name.starts_with(PREFIX))
        .filter_map(|(_, file)| file.as_str().map(str::to_owned))
        .collect();
    files.sort_unstable();
    files.dedup();
    Ok(files)
}

/// Whether the model in `dir` has vision models.
pub fn present(dir: &Path) -> Result<bool> {
    Ok(!files(dir)?.is_empty())
}

impl Qwen4MlxVision {
    /// The vision models of the model in `dir`, as Alibaba publishes it, on the GPU.
    pub fn load(dir: &Path) -> Result<Self> {
        let config = json(dir, "config.json")?;
        let vision = &config["vision_config"];
        let int = |name: &str| {
            vision[name]
                .as_i64()
                .map(|n| n as i32)
                .ok_or_else(|| invalid(format!("config.json: vision_config.{name} is not a number")))
        };
        if int("patch_size")? != PATCH
            || int("spatial_merge_size")? != MERGE
            || int("temporal_patch_size")? != 2
            || int("in_channels")? != 3
            || vision["hidden_act"].as_str() != Some("gelu_pytorch_tanh")
            || vision["deepstack_visual_indexes"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
            || !vision["rope_parameters"].is_null()
        {
            return Err(invalid("config.json: not the vision models of the Qwen4 written here"));
        }
        let hidden = int("hidden_size")?;
        let count = int("num_position_embeddings")? as usize;
        let side = count.isqrt();
        if side * side != count {
            return Err(invalid(format!("{count} learned places are no square")));
        }

        let s = Stream::new(Device::Gpu);
        let mut arrays: BTreeMap<String, Array> = BTreeMap::new();
        for file in files(dir)? {
            arrays.extend(s.load_safetensors(&dir.join(file)).map_err(runtime)?);
        }
        let mut take = |name: &str| -> Result<Array> {
            let array = arrays
                .remove(&format!("{PREFIX}{name}"))
                .ok_or_else(|| invalid(format!("the weights have no {PREFIX}{name}")))?;
            s.astype(&array, dtype::MLX_FLOAT32).map_err(runtime)
        };
        // `[hidden, colours, frames, rows, columns]`, to a matrix over a patch's numbers.
        let patches = Weighted {
            weight: s
                .transpose(&take("patch_embed.proj.weight")?, &[2, 3, 4, 1, 0])
                .and_then(|w| s.reshape(&w, &[2 * PATCH * PATCH * 3, hidden]))
                .map_err(runtime)?,
            bias: take("patch_embed.proj.bias")?,
        };
        let places = take("pos_embed.weight")?;
        let mut norm = |name: &str| -> Result<Weighted> {
            Ok(Weighted {
                weight: take(&format!("{name}.weight"))?,
                bias: take(&format!("{name}.bias"))?,
            })
        };
        let merger_norm = norm("merger.norm")?;
        let mut linear = |name: &str| -> Result<Weighted> {
            let Weighted { weight, bias } = norm(name)?;
            Ok(Weighted {
                weight: s.transpose(&weight, &[1, 0]).map_err(runtime)?,
                bias,
            })
        };
        let (merger_up, merger_down) = (linear("merger.linear_fc1")?, linear("merger.linear_fc2")?);
        let mut layers = Vec::new();
        for index in 0..int("depth")? {
            let at = |name: &str| format!("blocks.{index}.{name}");
            let (qkv, out) = (linear(&at("attn.qkv"))?, linear(&at("attn.proj"))?);
            let (up, down) = (linear(&at("mlp.linear_fc1"))?, linear(&at("mlp.linear_fc2"))?);
            layers.push((index, qkv, out, up, down));
        }
        let layers = layers
            .into_iter()
            .map(|(index, qkv, out, up, down)| {
                Ok(Layer {
                    attention_norm: norm(&format!("blocks.{index}.norm1"))?,
                    qkv,
                    out,
                    feedforward_norm: norm(&format!("blocks.{index}.norm2"))?,
                    up,
                    down,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let vision = Qwen4MlxVision {
            patches,
            places,
            side,
            layers,
            merger_norm,
            merger_up,
            merger_down,
            hidden,
            heads: int("num_heads")?,
            s,
        };
        let mut all = vec![&vision.places];
        let outside = [
            &vision.patches,
            &vision.merger_norm,
            &vision.merger_up,
            &vision.merger_down,
        ];
        let inside = vision
            .layers
            .iter()
            .flat_map(|l| [&l.attention_norm, &l.qkv, &l.out, &l.feedforward_norm, &l.up, &l.down]);
        for weighted in outside.into_iter().chain(inside) {
            all.extend([&weighted.weight, &weighted.bias]);
        }
        barz_mlx::eval(&all).map_err(runtime)?;
        // The files' other tensors are no longer named by anything.
        drop(arrays);
        barz_mlx::clear_cache();
        Ok(vision)
    }

    /// The learned embedding of each patch's place (`[row, column]` in an image of `high` by
    /// `wide` patches), `[patches, hidden]`: the grid stretched so that its corners are the
    /// image's, each patch taking the four of it around it by how near they are.
    fn placed(&self, at: &[[usize; 2]], high: usize, wide: usize) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let last = self.side - 1;
        let near = |index: usize, size: usize| {
            let place = (index * last) as f32 / (size - 1).max(1) as f32;
            let low = place.floor();
            let part = place - low;
            let low = low as usize;
            [(low.min(last), 1.0 - part), ((low + 1).min(last), part)]
        };
        let (mut indices, mut weights) = (Vec::new(), Vec::new());
        for &[row, column] in at {
            for (r, by_row) in near(row, high) {
                for (c, by_column) in near(column, wide) {
                    indices.push((r * self.side + c) as i32);
                    weights.push(by_row * by_column);
                }
            }
        }
        let count = at.len() as i32;
        let taken = s.take(&self.places, &Array::from_i32(&indices, &[count, 4]), 0)?;
        let weighted = s.multiply(&taken, &Array::from_f32(&weights, &[count, 4, 1]))?;
        s.sum_axis(&weighted, 1, false)
    }

    /// The cosines and sines of each patch's rotations, `[patches, head_dim / 2]`: its row's
    /// angles, then its column's.
    fn rotations(&self, at: &[[usize; 2]]) -> (Array, Array) {
        let pairs = self.hidden / self.heads / 2;
        let axis = pairs / 2;
        let frequencies: Vec<f32> = (0..axis)
            .map(|i| 1.0 / ROPE_BASE.powf(i as f32 / axis as f32))
            .collect();
        let turned = |turn: fn(f32) -> f32| {
            let angles = at
                .iter()
                .flatten()
                .flat_map(|&place| frequencies.iter().map(move |f| turn(place as f32 * f)));
            Array::from_f32(&angles.collect::<Vec<_>>(), &[at.len() as i32, pairs])
        };
        (turned(f32::cos), turned(f32::sin))
    }

    /// `x` (`[1, heads, patches, head_dim]`) rotated, the first half of its
    /// numbers each paired with one of the second.
    fn rotated(&self, x: &Array, (cos, sin): &(Array, Array)) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let [_, heads, count, width] = <[i32; 4]>::try_from(x.shape()).expect("by head");
        let a = s.slice(x, &[0, 0, 0, 0], &[1, heads, count, width / 2])?;
        let b = s.slice(x, &[0, 0, 0, width / 2], &[1, heads, count, width])?;
        let turned = [
            &s.subtract(&s.multiply(&a, cos)?, &s.multiply(&b, sin)?)?,
            &s.add(&s.multiply(&b, cos)?, &s.multiply(&a, sin)?)?,
        ];
        s.concatenate(&turned, 3)
    }

    fn forward(&self, frames: [&[f32]; 2], positions: &[i32]) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let squares = positions.len() as i32 / 2;
        let count = squares * MERGE * MERGE;
        // Each patch's place, by row and column, the four of a square together.
        let merge = MERGE as usize;
        let mut at = Vec::with_capacity(count as usize);
        for square in positions.as_chunks::<2>().0 {
            let [x, y] = square.map(|n| n as usize);
            for row in 0..merge {
                for column in 0..merge {
                    at.push([y * merge + row, x * merge + column]);
                }
            }
        }
        let most = |axis: usize| at.iter().map(|place| place[axis] + 1).max().unwrap_or(0);

        // Each frame's squares cut into their patches, and a patch's frames side by side.
        let cut = |frame: &[f32]| {
            let side = SIDE as i32;
            debug_assert_eq!(side, MERGE * PATCH);
            let x = Array::from_f32(frame, &[squares, MERGE, PATCH, MERGE, PATCH, 3]);
            s.reshape(&s.transpose(&x, &[0, 1, 3, 2, 4, 5])?, &[count, PATCH * PATCH * 3])
        };
        let patches = s.concatenate(&[&cut(frames[0])?, &cut(frames[1])?], 1)?;
        let patches = self.patches.linear(s, &patches)?;
        let h = s.add(&patches, &self.placed(&at, most(0), most(1))?)?;
        let mut h = s.reshape(&h, &[1, count, self.hidden])?;
        let rotations = self.rotations(&at);

        let head_dim = self.hidden / self.heads;
        let (half, one) = (Array::scalar(0.5), Array::scalar(1.0));
        let root = Array::scalar((2.0 / std::f32::consts::PI).sqrt());
        let cubed = Array::scalar(0.044715);
        for layer in &self.layers {
            let x = layer.attention_norm.norm(s, &h)?;
            let qkv = s.reshape(&layer.qkv.linear(s, &x)?, &[1, count, 3, self.heads, head_dim])?;
            let part = |i: i32| {
                let x = s.slice(&qkv, &[0, 0, i, 0, 0], &[1, count, i + 1, self.heads, head_dim])?;
                s.transpose(&s.reshape(&x, &[1, count, self.heads, head_dim])?, &[0, 2, 1, 3])
            };
            let (q, k) = (
                self.rotated(&part(0)?, &rotations)?,
                self.rotated(&part(1)?, &rotations)?,
            );
            let attended = s.attention(&q, &k, &part(2)?, 1.0 / (head_dim as f32).sqrt(), Mask::All)?;
            let attended = s.reshape(&s.transpose(&attended, &[0, 2, 1, 3])?, &[1, count, self.hidden])?;
            h = s.add(&h, &layer.out.linear(s, &attended)?)?;

            // GELU, by its approximation with the hyperbolic tangent.
            let x = layer.up.linear(s, &layer.feedforward_norm.norm(s, &h)?)?;
            let bent = s.add(&x, &s.multiply(&cubed, &s.multiply(&s.square(&x)?, &x)?)?)?;
            let gate = s.add(&one, &s.tanh(&s.multiply(&root, &bent)?)?)?;
            let x = s.multiply(&s.multiply(&half, &x)?, &gate)?;
            h = s.add(&h, &layer.down.linear(s, &x)?)?;
        }

        let joined = s.reshape(&self.merger_norm.norm(s, &h)?, &[squares, MERGE * MERGE * self.hidden])?;
        // GELU itself here.
        let x = self.merger_up.linear(s, &joined)?;
        let scaled = s.multiply(&x, &Array::scalar(std::f32::consts::FRAC_1_SQRT_2))?;
        let x = s.multiply(&s.multiply(&half, &x)?, &s.add(&one, &s.erf(&scaled)?)?)?;
        self.merger_down.linear(s, &x)
    }
}

impl Vision for Qwen4MlxVision {
    fn capacity(&self) -> usize {
        MOST_TOKENS
    }

    fn encode(&mut self, frames: [&[f32]; 2], positions: &[i32]) -> Result<Vec<Arc<[f32]>>> {
        let count = positions.len() / 2;
        if !(1..=MOST_TOKENS).contains(&count)
            || !positions.len().is_multiple_of(2)
            || positions.iter().any(|&p| p < 0)
            || frames.iter().any(|frame| frame.len() != count * SQUARE_FLOATS)
        {
            return Err(invalid(format!(
                "frames of {} and {} floats at {} numbers of positions; an image is 1 to {MOST_TOKENS} squares of {SQUARE_FLOATS} floats, each at a column and a row",
                frames[0].len(),
                frames[1].len(),
                positions.len()
            )));
        }
        let rows = self.forward(frames, positions).map_err(runtime)?;
        let width = rows.shape()[1] as usize;
        let rows = self.s.to_f32(&rows).map_err(runtime)?;
        Ok(rows.chunks_exact(width).map(Arc::from).collect())
    }
}
