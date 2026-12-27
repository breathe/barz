//! DINOv3 ViT encoder on MLX (macOS only), following Hugging Face `transformers`' Apache-2.0
//! `DINOv3ViTModel`.
//!
//! Model acknowledgement: validated against Meta AI's DINOv3 ViT-S/16 pretrained on
//! LVD-1689M (`facebook/dinov3-vits16-pretrain-lvd1689m`, licensed under the Meta DINOv3
//! License). Built with DINO.

use super::{
    Config, Error, Features, PreprocessConfig, ProjectionBasis, Result, Rgb8, pack_patches, preprocess, rope_tables,
};
use barz_mlx::{Array, Device, Function, Mask, Stream, dtype};
use std::collections::BTreeMap;
use std::path::Path;

/// Maximum number of `(height_patches, width_patches)` RoPE tables cached per encoder so
/// changing capture resolutions never grow memory unboundedly.
const MAX_ROPE_CACHE: usize = 8;

/// Precision in which DINOv3 weights and activations run on MLX.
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

/// Linear layer with weight stored transposed as `[in_features, out_features]` and optional bias.
#[derive(Debug)]
struct Linear {
    weight_t: Array,
    bias: Option<Array>,
}

impl Linear {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let y = s.matmul(x, &self.weight_t)?;
        match &self.bias {
            Some(b) => s.add(&y, b),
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
struct Layer {
    norm1_w: Array,
    norm1_b: Array,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ls1: Array,
    norm2_w: Array,
    norm2_b: Array,
    gate: Option<Linear>,
    up: Linear,
    down: Linear,
    ls2: Array,
}

impl Layer {
    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![
            &self.norm1_w,
            &self.norm1_b,
            &self.ls1,
            &self.norm2_w,
            &self.norm2_b,
            &self.ls2,
        ];
        all.extend(self.q.arrays());
        all.extend(self.k.arrays());
        all.extend(self.v.arrays());
        all.extend(self.o.arrays());
        if let Some(gate) = &self.gate {
            all.extend(gate.arrays());
        }
        all.extend(self.up.arrays());
        all.extend(self.down.arrays());
        all
    }
}

/// Fixed 3-channel projection basis resident on the MLX device so steady-state frames project
/// on GPU and read back only `[N_patches, 3]` floats instead of full `[N_patches, 384]` features.
#[derive(Debug)]
pub struct GpuBasis {
    mean: Array,
    matrix: Array,
    cpu: ProjectionBasis,
}

impl GpuBasis {
    pub fn cpu(&self) -> &ProjectionBasis {
        &self.cpu
    }
}

/// DINOv3 ViT encoder running on MLX.
#[derive(Debug)]
pub struct Dinov3Mlx {
    s: Stream,
    dtype: Dtype,
    config: Config,
    preprocess: PreprocessConfig,
    gelu: Function,
    /// `[1, 1 + num_register_tokens, hidden_size]`
    prefix: Array,
    /// `[3 * patch_size * patch_size, hidden_size]`
    patch_weight_t: Array,
    /// `[hidden_size]`
    patch_bias: Array,
    layers: Vec<Layer>,
    norm_w: Array,
    norm_b: Array,
    /// Bounded LRU cache of `(height_patches, width_patches) -> (cos, sin)` arrays of shape
    /// `[1, 1, Hp * Wp, head_dim]` in `self.dtype`.
    rope_cache: Vec<((usize, usize), Array, Array)>,
}

fn runtime(e: barz_mlx::Error) -> Error {
    Error::Runtime(e.to_string())
}

pub(crate) fn compile_exact_gelu(device: Device) -> Result<Function> {
    // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))), matching PyTorch nn.GELU().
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
        .ok_or_else(|| Error::Config(format!("missing tensor {name:?} in model.safetensors")))?;
    let shape = a.shape();
    if shape != expected {
        return Err(Error::Config(format!(
            "tensor {name:?} has shape {shape:?}, expected {expected:?}"
        )));
    }
    Ok(a)
}

impl Dinov3Mlx {
    /// Loads a DINOv3 ViT model directory containing `config.json`,
    /// `preprocessor_config.json`, and `model.safetensors`.
    pub fn load(dir: &Path, device: Device, dt: Dtype) -> Result<Self> {
        let config = Config::from_dir(dir)?;
        let preprocess = PreprocessConfig::from_dir(dir)?;
        let s = Stream::new(device);
        let mut tensors = s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)?;
        Self::from_tensors(config, preprocess, &mut tensors, device, dt)
    }

    fn from_tensors(
        config: Config,
        preprocess: PreprocessConfig,
        tensors: &mut BTreeMap<String, Array>,
        device: Device,
        dt: Dtype,
    ) -> Result<Self> {
        let s = Stream::new(device);
        let mlx_dt = dt.mlx();
        let cast = |a: &Array| -> Result<Array> { s.astype(a, mlx_dt).map_err(runtime) };
        let h = config.hidden_size as i32;
        let m = config.intermediate_size as i32;
        let p = config.patch_size as i32;
        let reg = config.num_register_tokens as i32;

        let cls = cast(&take_tensor(tensors, "embeddings.cls_token", &[1, 1, h])?)?;
        let prefix = if reg > 0 {
            let regs = cast(&take_tensor(tensors, "embeddings.register_tokens", &[1, reg, h])?)?;
            s.concatenate(&[&cls, &regs], 1).map_err(runtime)?
        } else {
            cls
        };
        let patch_w = take_tensor(tensors, "embeddings.patch_embeddings.weight", &[h, 3, p, p])?;
        let patch_w_flat = s.reshape(&patch_w, &[h, 3 * p * p]).map_err(runtime)?;
        let patch_weight_t = cast(&s.transpose(&patch_w_flat, &[1, 0]).map_err(runtime)?)?;
        let patch_bias = cast(&take_tensor(tensors, "embeddings.patch_embeddings.bias", &[h])?)?;

        let load_linear = |tensors: &mut BTreeMap<String, Array>,
                           prefix_name: &str,
                           in_f: i32,
                           out_f: i32,
                           has_bias: bool|
         -> Result<Linear> {
            let w = take_tensor(tensors, &format!("{prefix_name}.weight"), &[out_f, in_f])?;
            let weight_t = cast(&s.transpose(&w, &[1, 0]).map_err(runtime)?)?;
            let bias = if has_bias {
                Some(cast(&take_tensor(tensors, &format!("{prefix_name}.bias"), &[out_f])?)?)
            } else {
                None
            };
            Ok(Linear { weight_t, bias })
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lp = format!("layer.{i}");
            let norm1_w = cast(&take_tensor(tensors, &format!("{lp}.norm1.weight"), &[h])?)?;
            let norm1_b = cast(&take_tensor(tensors, &format!("{lp}.norm1.bias"), &[h])?)?;
            let q = load_linear(tensors, &format!("{lp}.attention.q_proj"), h, h, true)?;
            let k = load_linear(tensors, &format!("{lp}.attention.k_proj"), h, h, false)?;
            let v = load_linear(tensors, &format!("{lp}.attention.v_proj"), h, h, true)?;
            let o = load_linear(tensors, &format!("{lp}.attention.o_proj"), h, h, true)?;
            let ls1 = cast(&take_tensor(tensors, &format!("{lp}.layer_scale1.lambda1"), &[h])?)?;
            let norm2_w = cast(&take_tensor(tensors, &format!("{lp}.norm2.weight"), &[h])?)?;
            let norm2_b = cast(&take_tensor(tensors, &format!("{lp}.norm2.bias"), &[h])?)?;
            let up = load_linear(tensors, &format!("{lp}.mlp.up_proj"), h, m, true)?;
            let down = load_linear(tensors, &format!("{lp}.mlp.down_proj"), m, h, true)?;
            let ls2 = cast(&take_tensor(tensors, &format!("{lp}.layer_scale2.lambda1"), &[h])?)?;
            layers.push(Layer {
                norm1_w,
                norm1_b,
                q,
                k,
                v,
                o,
                ls1,
                norm2_w,
                norm2_b,
                gate: config
                    .use_gated_mlp
                    .then(|| load_linear(tensors, &format!("{lp}.mlp.gate_proj"), h, m, true))
                    .transpose()?,
                up,
                down,
                ls2,
            });
        }
        let norm_w = cast(&take_tensor(tensors, "norm.weight", &[h])?)?;
        let norm_b = cast(&take_tensor(tensors, "norm.bias", &[h])?)?;

        let gelu = compile_exact_gelu(device)?;
        let encoder = Dinov3Mlx {
            s,
            dtype: dt,
            config,
            preprocess,
            gelu,
            prefix,
            patch_weight_t,
            patch_bias,
            layers,
            norm_w,
            norm_b,
            rope_cache: Vec::new(),
        };
        // Evaluate all weight tensors once at load so inference does not include load/cast cost.
        let mut evals: Vec<&Array> = vec![
            &encoder.prefix,
            &encoder.patch_weight_t,
            &encoder.patch_bias,
            &encoder.norm_w,
            &encoder.norm_b,
        ];
        for layer in &encoder.layers {
            evals.extend(layer.arrays());
        }
        barz_mlx::eval(&evals).map_err(runtime)?;
        Ok(encoder)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn preprocess_config(&self) -> &PreprocessConfig {
        &self.preprocess
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn rope_cache_len(&self) -> usize {
        self.rope_cache.len()
    }

    /// Uploads a CPU [`ProjectionBasis`] to the MLX device in this encoder's dtype.
    pub fn upload_basis(&self, basis: ProjectionBasis) -> Result<GpuBasis> {
        if basis.width != self.config.hidden_size {
            return Err(Error::Input(format!(
                "basis width {} does not match model hidden_size {}",
                basis.width, self.config.hidden_size
            )));
        }
        let w = basis.width as i32;
        let dt = self.dtype.mlx();
        let mean = self
            .s
            .astype(&Array::from_f32(&basis.mean, &[1, w]), dt)
            .map_err(runtime)?;
        let matrix = self
            .s
            .astype(&Array::from_f32(&basis.matrix, &[w, 3]), dt)
            .map_err(runtime)?;
        barz_mlx::eval(&[&mean, &matrix]).map_err(runtime)?;
        Ok(GpuBasis {
            mean,
            matrix,
            cpu: basis,
        })
    }

    /// Returns cached `(cos, sin)` arrays of shape `[1, 1, hp * wp, head_dim]` in `self.dtype`.
    fn rope_for(&mut self, hp: usize, wp: usize) -> Result<(Array, Array)> {
        if let Some(idx) = self.rope_cache.iter().position(|(key, _, _)| *key == (hp, wp)) {
            let entry = self.rope_cache.remove(idx);
            let out = (entry.1.clone(), entry.2.clone());
            self.rope_cache.push(entry);
            return Ok(out);
        }
        let head_dim = self.config.head_dim();
        let (cos_v, sin_v) = rope_tables(hp, wp, head_dim, self.config.rope_theta);
        let n = (hp * wp) as i32;
        let hd = head_dim as i32;
        let dt = self.dtype.mlx();
        let cos = self
            .s
            .astype(&Array::from_f32(&cos_v, &[1, 1, n, hd]), dt)
            .map_err(runtime)?;
        let sin = self
            .s
            .astype(&Array::from_f32(&sin_v, &[1, 1, n, hd]), dt)
            .map_err(runtime)?;
        barz_mlx::eval(&[&cos, &sin]).map_err(runtime)?;
        if self.rope_cache.len() >= MAX_ROPE_CACHE {
            self.rope_cache.remove(0);
        }
        self.rope_cache.push(((hp, wp), cos.clone(), sin.clone()));
        Ok((cos, sin))
    }

    fn rotate_half(&self, x: &Array) -> barz_mlx::Result<Array> {
        let shape = x.shape();
        let (b, heads, n, d) = (shape[0], shape[1], shape[2], shape[3]);
        let half = d / 2;
        let x1 = self.s.slice(x, &[0, 0, 0, 0], &[b, heads, n, half])?;
        let x2 = self.s.slice(x, &[0, 0, 0, half], &[b, heads, n, d])?;
        let neg_x2 = self.s.negative(&x2)?;
        self.s.concatenate(&[&neg_x2, &x1], 3)
    }

    fn apply_rope(&self, x: &Array, cos: &Array, sin: &Array, prefix: i32) -> barz_mlx::Result<Array> {
        let shape = x.shape();
        let (b, heads, seq, d) = (shape[0], shape[1], shape[2], shape[3]);
        let x_pre = self.s.slice(x, &[0, 0, 0, 0], &[b, heads, prefix, d])?;
        let x_pat = self.s.slice(x, &[0, 0, prefix, 0], &[b, heads, seq, d])?;
        let rot = self.s.add(
            &self.s.multiply(&x_pat, cos)?,
            &self.s.multiply(&self.rotate_half(&x_pat)?, sin)?,
        )?;
        self.s.concatenate(&[&x_pre, &rot], 2)
    }

    /// Runs the full transformer forward pass (including final LayerNorm) on packed patch
    /// floats `[hp * wp, 3 * P * P]`, returning the lazy `[1, prefix + hp * wp, hidden]` array.
    pub fn forward_packed_array(&mut self, packed: &[f32], hp: usize, wp: usize) -> Result<Array> {
        let patch_dim = 3 * self.config.patch_size * self.config.patch_size;
        let n_patches = hp * wp;
        if packed.len() != n_patches * patch_dim {
            return Err(Error::Input(format!(
                "expected {} packed floats for {}x{} patches, got {}",
                n_patches * patch_dim,
                hp,
                wp,
                packed.len()
            )));
        }
        let (cos, sin) = self.rope_for(hp, wp)?;
        let s = &self.s;
        let dt = self.dtype.mlx();
        let h_dim = self.config.hidden_size as i32;
        let heads = self.config.num_attention_heads as i32;
        let head_dim = self.config.head_dim() as i32;
        let prefix = self.config.prefix_tokens() as i32;
        let seq = prefix + n_patches as i32;
        let scale = (head_dim as f32).powf(-0.5);
        let eps = self.config.layer_norm_eps;

        let raw_patches = Array::from_f32(packed, &[1, n_patches as i32, patch_dim as i32]);
        let patches_in = s.astype(&raw_patches, dt).map_err(runtime)?;
        let patch_emb = s
            .add(
                &s.matmul(&patches_in, &self.patch_weight_t).map_err(runtime)?,
                &self.patch_bias,
            )
            .map_err(runtime)?;
        let mut h = s.concatenate(&[&self.prefix, &patch_emb], 1).map_err(runtime)?;

        for layer in &self.layers {
            let residual = h.clone();
            let normed = s.layer_norm(&h, &layer.norm1_w, &layer.norm1_b, eps).map_err(runtime)?;
            let q = layer.q.run(s, &normed).map_err(runtime)?;
            let k = layer.k.run(s, &normed).map_err(runtime)?;
            let v = layer.v.run(s, &normed).map_err(runtime)?;

            let to_heads = |x: &Array| -> barz_mlx::Result<Array> {
                let r = s.reshape(x, &[1, seq, heads, head_dim])?;
                s.transpose(&r, &[0, 2, 1, 3])
            };
            let q = self
                .apply_rope(&to_heads(&q).map_err(runtime)?, &cos, &sin, prefix)
                .map_err(runtime)?;
            let k = self
                .apply_rope(&to_heads(&k).map_err(runtime)?, &cos, &sin, prefix)
                .map_err(runtime)?;
            let v = to_heads(&v).map_err(runtime)?;

            let attn = s.attention(&q, &k, &v, scale, Mask::All).map_err(runtime)?;
            let attn = s.transpose(&attn, &[0, 2, 1, 3]).map_err(runtime)?;
            let attn = s.reshape(&attn, &[1, seq, h_dim]).map_err(runtime)?;
            let proj = layer.o.run(s, &attn).map_err(runtime)?;
            let scaled = s.multiply(&proj, &layer.ls1).map_err(runtime)?;
            h = s.add(&residual, &scaled).map_err(runtime)?;

            let residual = h.clone();
            let normed = s.layer_norm(&h, &layer.norm2_w, &layer.norm2_b, eps).map_err(runtime)?;
            let up = layer.up.run(s, &normed).map_err(runtime)?;
            let act = if let Some(gate) = &layer.gate {
                let g = gate.run(s, &normed).map_err(runtime)?;
                let silu = s.multiply(&g, &s.sigmoid(&g).map_err(runtime)?).map_err(runtime)?;
                s.multiply(&silu, &up).map_err(runtime)?
            } else {
                self.gelu
                    .call(&[&up])
                    .map_err(runtime)?
                    .into_iter()
                    .next()
                    .expect("gelu returns 1 array")
            };
            let down = layer.down.run(s, &act).map_err(runtime)?;
            let scaled = s.multiply(&down, &layer.ls2).map_err(runtime)?;
            h = s.add(&residual, &scaled).map_err(runtime)?;
        }

        s.layer_norm(&h, &self.norm_w, &self.norm_b, eps).map_err(runtime)
    }

    /// Projects the spatial patch slice of a `[1, prefix + hp * wp, hidden]` output array on
    /// GPU using `basis`, returning the lazy `[hp * wp, 3]` array.
    pub fn project_patches_array(&self, hidden: &Array, hp: usize, wp: usize, basis: &GpuBasis) -> Result<Array> {
        let prefix = self.config.prefix_tokens() as i32;
        let n = (hp * wp) as i32;
        let h_dim = self.config.hidden_size as i32;
        let patches = self
            .s
            .slice(hidden, &[0, prefix, 0], &[1, prefix + n, h_dim])
            .map_err(runtime)?;
        let patches = self.s.reshape(&patches, &[n, h_dim]).map_err(runtime)?;
        let centered = self.s.subtract(&patches, &basis.mean).map_err(runtime)?;
        self.s.matmul(&centered, &basis.matrix).map_err(runtime)
    }

    /// Reads an array back to host `Vec<f32>` (forcing evaluation and synchronization).
    pub fn read_f32(&self, array: &Array) -> Result<Vec<f32>> {
        self.s.to_f32(array).map_err(runtime)
    }

    /// Runs the encoder on already-preprocessed NCHW `[3, height, width]` float32
    /// `pixel_values` (e.g. directly from a reference processor to isolate encoder error from
    /// preprocessing).
    pub fn forward_nchw(&mut self, pixel_values_nchw: &[f32], height: usize, width: usize) -> Result<Features> {
        let p = self.config.patch_size;
        let packed = pack_patches(pixel_values_nchw, height, width, p)?;
        let (hp, wp) = (height / p, width / p);
        let hidden = self.forward_packed_array(&packed, hp, wp)?;
        let raw = self.read_f32(&hidden)?;
        let w = self.config.hidden_size;
        let prefix = self.config.prefix_tokens();
        let cls = raw[..w].to_vec();
        let registers = raw[w..prefix * w].to_vec();
        let patches = raw[prefix * w..].to_vec();
        debug_assert_eq!(patches.len(), hp * wp * w);
        Ok(Features {
            height_patches: hp,
            width_patches: wp,
            width: w,
            cls,
            registers,
            patches,
        })
    }

    /// Preprocesses `rgb` to `(height, width)` and returns all DINOv3 features (CLS,
    /// registers, and spatial patches).
    pub fn encode(&mut self, rgb: Rgb8<'_>, height: usize, width: usize) -> Result<Features> {
        let nchw = preprocess(rgb, height, width, &self.preprocess)?;
        self.forward_nchw(&nchw, height, width)
    }

    /// Steady-state mirror path: preprocesses `rgb`, runs the encoder and GPU 3-channel
    /// projection with a single final synchronization/readback of `[hp * wp, 3]` floats (no
    /// full `[hp * wp, hidden]` feature download), returning RGB8 bytes.
    pub fn encode_projected_rgb(
        &mut self,
        rgb: Rgb8<'_>,
        height: usize,
        width: usize,
        basis: &GpuBasis,
    ) -> Result<Vec<u8>> {
        let p = self.config.patch_size;
        let nchw = preprocess(rgb, height, width, &self.preprocess)?;
        let packed = pack_patches(&nchw, height, width, p)?;
        let (hp, wp) = (height / p, width / p);
        let hidden = self.forward_packed_array(&packed, hp, wp)?;
        let proj = self.project_patches_array(&hidden, hp, wp, basis)?;
        let vals = self.read_f32(&proj)?;
        Ok(basis.cpu.projected_to_rgb(&vals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic PRNG (xorshift64*) for synthetic weight tests.
    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            let u = (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u32 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        }
        fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.next_f32(scale)).collect()
        }
    }

    struct SyntheticWeights {
        config: Config,
        cls: Vec<f32>,
        regs: Vec<f32>,
        patch_w: Vec<f32>,
        patch_b: Vec<f32>,
        layers: Vec<SynthLayer>,
        norm_w: Vec<f32>,
        norm_b: Vec<f32>,
    }

    struct SynthLayer {
        norm1_w: Vec<f32>,
        norm1_b: Vec<f32>,
        q_w: Vec<f32>,
        q_b: Vec<f32>,
        k_w: Vec<f32>,
        v_w: Vec<f32>,
        v_b: Vec<f32>,
        o_w: Vec<f32>,
        o_b: Vec<f32>,
        ls1: Vec<f32>,
        norm2_w: Vec<f32>,
        norm2_b: Vec<f32>,
        /// The gate's weight and bias, where the model has one.
        gate: Option<(Vec<f32>, Vec<f32>)>,
        up_w: Vec<f32>,
        up_b: Vec<f32>,
        down_w: Vec<f32>,
        down_b: Vec<f32>,
        ls2: Vec<f32>,
    }

    impl SyntheticWeights {
        fn make(config: Config, seed: u64) -> Self {
            let mut rng = Rng(seed);
            let h = config.hidden_size;
            let m = config.intermediate_size;
            let p = config.patch_size;
            let reg = config.num_register_tokens;
            let s = 0.15;
            let cls = rng.vec(h, s);
            let regs = rng.vec(reg * h, s);
            let patch_w = rng.vec(h * 3 * p * p, s);
            let patch_b = rng.vec(h, s);
            let mut layers = Vec::with_capacity(config.num_hidden_layers);
            for _ in 0..config.num_hidden_layers {
                layers.push(SynthLayer {
                    norm1_w: (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
                    norm1_b: rng.vec(h, 0.05),
                    q_w: rng.vec(h * h, s),
                    q_b: rng.vec(h, 0.05),
                    k_w: rng.vec(h * h, s),
                    v_w: rng.vec(h * h, s),
                    v_b: rng.vec(h, 0.05),
                    o_w: rng.vec(h * h, s),
                    o_b: rng.vec(h, 0.05),
                    ls1: (0..h).map(|_| 0.8 + rng.next_f32(0.2)).collect(),
                    norm2_w: (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
                    norm2_b: rng.vec(h, 0.05),
                    gate: config.use_gated_mlp.then(|| (rng.vec(m * h, s), rng.vec(m, 0.05))),
                    up_w: rng.vec(m * h, s),
                    up_b: rng.vec(m, 0.05),
                    down_w: rng.vec(h * m, s),
                    down_b: rng.vec(h, 0.05),
                    ls2: (0..h).map(|_| 0.8 + rng.next_f32(0.2)).collect(),
                });
            }
            let norm_w = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
            let norm_b = rng.vec(h, 0.05);
            SyntheticWeights {
                config,
                cls,
                regs,
                patch_w,
                patch_b,
                layers,
                norm_w,
                norm_b,
            }
        }

        fn to_mlx(&self, device: Device, dt: Dtype) -> Dinov3Mlx {
            self.load(self.config.clone(), device, dt).unwrap()
        }

        /// These weights as a model of `config`, which may ask for others.
        fn load(&self, config: Config, device: Device, dt: Dtype) -> Result<Dinov3Mlx> {
            let h = self.config.hidden_size as i32;
            let m = self.config.intermediate_size as i32;
            let p = self.config.patch_size as i32;
            let reg = self.config.num_register_tokens as i32;
            let mut t = BTreeMap::new();
            t.insert("embeddings.cls_token".into(), Array::from_f32(&self.cls, &[1, 1, h]));
            if reg > 0 {
                t.insert(
                    "embeddings.register_tokens".into(),
                    Array::from_f32(&self.regs, &[1, reg, h]),
                );
            }
            t.insert(
                "embeddings.patch_embeddings.weight".into(),
                Array::from_f32(&self.patch_w, &[h, 3, p, p]),
            );
            t.insert(
                "embeddings.patch_embeddings.bias".into(),
                Array::from_f32(&self.patch_b, &[h]),
            );
            for (i, l) in self.layers.iter().enumerate() {
                let lp = format!("layer.{i}");
                t.insert(format!("{lp}.norm1.weight"), Array::from_f32(&l.norm1_w, &[h]));
                t.insert(format!("{lp}.norm1.bias"), Array::from_f32(&l.norm1_b, &[h]));
                t.insert(
                    format!("{lp}.attention.q_proj.weight"),
                    Array::from_f32(&l.q_w, &[h, h]),
                );
                t.insert(format!("{lp}.attention.q_proj.bias"), Array::from_f32(&l.q_b, &[h]));
                t.insert(
                    format!("{lp}.attention.k_proj.weight"),
                    Array::from_f32(&l.k_w, &[h, h]),
                );
                t.insert(
                    format!("{lp}.attention.v_proj.weight"),
                    Array::from_f32(&l.v_w, &[h, h]),
                );
                t.insert(format!("{lp}.attention.v_proj.bias"), Array::from_f32(&l.v_b, &[h]));
                t.insert(
                    format!("{lp}.attention.o_proj.weight"),
                    Array::from_f32(&l.o_w, &[h, h]),
                );
                t.insert(format!("{lp}.attention.o_proj.bias"), Array::from_f32(&l.o_b, &[h]));
                t.insert(format!("{lp}.layer_scale1.lambda1"), Array::from_f32(&l.ls1, &[h]));
                t.insert(format!("{lp}.norm2.weight"), Array::from_f32(&l.norm2_w, &[h]));
                t.insert(format!("{lp}.norm2.bias"), Array::from_f32(&l.norm2_b, &[h]));
                if let Some((w, b)) = &l.gate {
                    t.insert(format!("{lp}.mlp.gate_proj.weight"), Array::from_f32(w, &[m, h]));
                    t.insert(format!("{lp}.mlp.gate_proj.bias"), Array::from_f32(b, &[m]));
                }
                t.insert(format!("{lp}.mlp.up_proj.weight"), Array::from_f32(&l.up_w, &[m, h]));
                t.insert(format!("{lp}.mlp.up_proj.bias"), Array::from_f32(&l.up_b, &[m]));
                t.insert(
                    format!("{lp}.mlp.down_proj.weight"),
                    Array::from_f32(&l.down_w, &[h, m]),
                );
                t.insert(format!("{lp}.mlp.down_proj.bias"), Array::from_f32(&l.down_b, &[h]));
                t.insert(format!("{lp}.layer_scale2.lambda1"), Array::from_f32(&l.ls2, &[h]));
            }
            t.insert("norm.weight".into(), Array::from_f32(&self.norm_w, &[h]));
            t.insert("norm.bias".into(), Array::from_f32(&self.norm_b, &[h]));
            Dinov3Mlx::from_tensors(config, PreprocessConfig::default(), &mut t, device, dt)
        }

        /// Naive double-precision CPU reference forward pass (explicit Conv2d, LayerNorm,
        /// 2D RoPE on patches only, bidirectional MHA, exact GELU via erfc/erf or gated SiLU, LayerScale).
        fn forward_cpu(&self, nchw: &[f32], height: usize, width: usize) -> Vec<f32> {
            let h = self.config.hidden_size;
            let m = self.config.intermediate_size;
            let p = self.config.patch_size;
            let heads = self.config.num_attention_heads;
            let hd = self.config.head_dim();
            let prefix = self.config.prefix_tokens();
            let (hp, wp) = (height / p, width / p);
            let n_patches = hp * wp;
            let seq = prefix + n_patches;

            let mut x = vec![0.0f64; seq * h];
            for (dst, &src) in x[..h].iter_mut().zip(&self.cls) {
                *dst = src as f64;
            }
            for r in 0..self.config.num_register_tokens {
                for d in 0..h {
                    x[(1 + r) * h + d] = self.regs[r * h + d] as f64;
                }
            }
            // Explicit Conv2d(3, h, kernel=p, stride=p).
            for py in 0..hp {
                for px in 0..wp {
                    let tok = prefix + py * wp + px;
                    for o in 0..h {
                        let mut acc = self.patch_b[o] as f64;
                        for c in 0..3 {
                            for dy in 0..p {
                                for dx in 0..p {
                                    let w_idx = ((o * 3 + c) * p + dy) * p + dx;
                                    let in_idx = (c * height + py * p + dy) * width + px * p + dx;
                                    acc += self.patch_w[w_idx] as f64 * nchw[in_idx] as f64;
                                }
                            }
                        }
                        x[tok * h + o] = acc;
                    }
                }
            }

            let (cos, sin) = rope_tables(hp, wp, hd, self.config.rope_theta);
            let ln = |inp: &[f64], w: &[f32], b: &[f32]| -> Vec<f64> {
                let mut out = vec![0.0f64; seq * h];
                for t in 0..seq {
                    let row = &inp[t * h..(t + 1) * h];
                    let mean = row.iter().sum::<f64>() / h as f64;
                    let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / h as f64;
                    let inv = 1.0 / (var + self.config.layer_norm_eps as f64).sqrt();
                    for d in 0..h {
                        out[t * h + d] = (row[d] - mean) * inv * w[d] as f64 + b[d] as f64;
                    }
                }
                out
            };
            let linear = |inp: &[f64], in_f: usize, out_f: usize, w: &[f32], b: Option<&[f32]>| -> Vec<f64> {
                let mut out = vec![0.0f64; seq * out_f];
                for t in 0..seq {
                    for o in 0..out_f {
                        let mut acc = b.map_or(0.0, |b| b[o] as f64);
                        for i in 0..in_f {
                            acc += inp[t * in_f + i] * w[o * in_f + i] as f64;
                        }
                        out[t * out_f + o] = acc;
                    }
                }
                out
            };
            let apply_rope = |vec: &mut [f64]| {
                let half = hd / 2;
                for p_idx in 0..n_patches {
                    let t = prefix + p_idx;
                    for head in 0..heads {
                        let base = t * h + head * hd;
                        let rbase = p_idx * hd;
                        let orig: Vec<f64> = vec[base..base + hd].to_vec();
                        for d in 0..half {
                            let (c1, s1) = (cos[rbase + d] as f64, sin[rbase + d] as f64);
                            let (c2, s2) = (cos[rbase + half + d] as f64, sin[rbase + half + d] as f64);
                            vec[base + d] = orig[d] * c1 + (-orig[half + d]) * s1;
                            vec[base + half + d] = orig[half + d] * c2 + orig[d] * s2;
                        }
                    }
                }
            };
            // High-precision erf approximation (Abramowitz & Stegun 7.1.26, error < 1.5e-7).
            let erf = |z: f64| -> f64 {
                let sign = if z < 0.0 { -1.0 } else { 1.0 };
                let x = z.abs();
                let t = 1.0 / (1.0 + 0.3275911 * x);
                let y = 1.0
                    - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
                        * t
                        * (-x * x).exp();
                sign * y
            };

            let scale = (hd as f64).powf(-0.5);
            for l in &self.layers {
                let n1 = ln(&x, &l.norm1_w, &l.norm1_b);
                let mut q = linear(&n1, h, h, &l.q_w, Some(&l.q_b));
                let mut k = linear(&n1, h, h, &l.k_w, None);
                let v = linear(&n1, h, h, &l.v_w, Some(&l.v_b));
                apply_rope(&mut q);
                apply_rope(&mut k);

                let mut attn_out = vec![0.0f64; seq * h];
                for head in 0..heads {
                    for ti in 0..seq {
                        let mut scores = vec![0.0f64; seq];
                        let mut mx = f64::NEG_INFINITY;
                        for tj in 0..seq {
                            let mut dot = 0.0;
                            for d in 0..hd {
                                dot += q[ti * h + head * hd + d] * k[tj * h + head * hd + d];
                            }
                            scores[tj] = dot * scale;
                            if scores[tj] > mx {
                                mx = scores[tj];
                            }
                        }
                        let mut denom = 0.0;
                        for s_v in &mut scores {
                            *s_v = (*s_v - mx).exp();
                            denom += *s_v;
                        }
                        for d in 0..hd {
                            let mut sum = 0.0;
                            for tj in 0..seq {
                                sum += (scores[tj] / denom) * v[tj * h + head * hd + d];
                            }
                            attn_out[ti * h + head * hd + d] = sum;
                        }
                    }
                }
                let o = linear(&attn_out, h, h, &l.o_w, Some(&l.o_b));
                for t in 0..seq {
                    for d in 0..h {
                        x[t * h + d] += o[t * h + d] * l.ls1[d] as f64;
                    }
                }

                let n2 = ln(&x, &l.norm2_w, &l.norm2_b);
                let mut up = linear(&n2, h, m, &l.up_w, Some(&l.up_b));
                if let Some((w, b)) = &l.gate {
                    // SiLU of the gate times the up projection, which has no activation.
                    for (u, g) in up.iter_mut().zip(linear(&n2, h, m, w, Some(b))) {
                        *u *= g / (1.0 + (-g).exp());
                    }
                } else {
                    for u in &mut up {
                        *u = 0.5 * *u * (1.0 + erf(*u * std::f64::consts::FRAC_1_SQRT_2));
                    }
                }
                let down = linear(&up, m, h, &l.down_w, Some(&l.down_b));
                for t in 0..seq {
                    for d in 0..h {
                        x[t * h + d] += down[t * h + d] * l.ls2[d] as f64;
                    }
                }
            }

            ln(&x, &self.norm_w, &self.norm_b)
                .into_iter()
                .map(|v| v as f32)
                .collect()
        }
    }

    /// S+/16's feed-forward block, on weights whose gate and up projections differ, so that
    /// one taken for the other fails.
    #[test]
    fn dinov3_mlx_gpu_gated_mlp_matches_naive_cpu() {
        // SAFETY: single-threaded before MLX is initialized.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
        let cfg = Config {
            hidden_size: 32,
            intermediate_size: 48,
            use_gated_mlp: true,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_register_tokens: 4,
            patch_size: 16,
            image_size: 32,
            rope_theta: 100.0,
            layer_norm_eps: 1e-5,
        };
        let mut synth = SyntheticWeights::make(cfg, 0xD1A0_3002);
        let (h, w) = (32, 48);
        let nchw = Rng(0x2345_6789).vec(3 * h * w, 1.0);
        let feat = synth
            .to_mlx(Device::Gpu, Dtype::Float32)
            .forward_nchw(&nchw, h, w)
            .unwrap();
        let got = [feat.cls, feat.registers, feat.patches].concat();
        let furthest = |cpu: &[f32]| {
            assert_eq!(got.len(), cpu.len());
            got.iter().zip(cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
        };
        let same = furthest(&synth.forward_cpu(&nchw, h, w));
        assert!(same < 1e-4, "gated FP32 max_diff {same} >= 1e-4");

        for layer in &mut synth.layers {
            let (gate_w, gate_b) = layer.gate.as_mut().unwrap();
            std::mem::swap(gate_w, &mut layer.up_w);
            std::mem::swap(gate_b, &mut layer.up_b);
        }
        let swapped = furthest(&synth.forward_cpu(&nchw, h, w));
        assert!(
            swapped > 1e-2,
            "the gate and up projections can be told apart: {swapped}"
        );

        // Weights with no gate are no gated model.
        for layer in &mut synth.layers {
            layer.gate = None;
        }
        let missing = synth.load(synth.config.clone(), Device::Gpu, Dtype::Float32);
        let error = missing.expect_err("a missing gate is refused").to_string();
        assert!(error.contains("mlp.gate_proj"), "{error}");
    }

    #[test]
    fn dinov3_mlx_gpu_matches_naive_cpu_and_bounds_rope_cache() {
        // True float32 without TF32 (nextest runs each test in its own process).
        // SAFETY: single-threaded before MLX is initialized.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
        let cfg = Config {
            hidden_size: 32,
            intermediate_size: 64,
            use_gated_mlp: false,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_register_tokens: 4,
            patch_size: 16,
            image_size: 32,
            rope_theta: 100.0,
            layer_norm_eps: 1e-5,
        };
        let synth = SyntheticWeights::make(cfg.clone(), 0xD1A0_3001);
        let mut mlx = synth.to_mlx(Device::Gpu, Dtype::Float32);

        // Non-square 32x48 (2x3 = 6 patches, plus 5 prefix tokens = 11 tokens).
        let (h, w) = (32, 48);
        let mut rng = Rng(0x1234_5678);
        let nchw = rng.vec(3 * h * w, 1.0);
        let cpu = synth.forward_cpu(&nchw, h, w);
        let feat = mlx.forward_nchw(&nchw, h, w).unwrap();
        assert_eq!((feat.height_patches, feat.width_patches), (2, 3));
        assert_eq!(feat.cls.len(), 32);
        assert_eq!(feat.registers.len(), 4 * 32);
        assert_eq!(feat.patches.len(), 6 * 32);

        let mut got = Vec::with_capacity(cpu.len());
        got.extend_from_slice(&feat.cls);
        got.extend_from_slice(&feat.registers);
        got.extend_from_slice(&feat.patches);
        let max_diff = got.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "synthetic FP32 max_diff {max_diff} >= 1e-4");

        // GPU projection matches CPU projection on the same basis.
        let basis = feat.fit_projection();
        let cpu_rgb = basis.project_rgb(&feat);
        let gpu_basis = mlx.upload_basis(basis).unwrap();
        let packed = pack_patches(&nchw, h, w, 16).unwrap();
        let hidden = mlx.forward_packed_array(&packed, 2, 3).unwrap();
        let proj = mlx.project_patches_array(&hidden, 2, 3, &gpu_basis).unwrap();
        let gpu_vals = mlx.read_f32(&proj).unwrap();
        let gpu_rgb = gpu_basis.cpu().projected_to_rgb(&gpu_vals);
        for (a, b) in cpu_rgb.iter().zip(&gpu_rgb) {
            assert!(a.abs_diff(*b) <= 1, "GPU vs CPU projected RGB differed: {a} vs {b}");
        }

        // Verify 480x640 -> 30x40 patch grid after stripping 5 prefix tokens, and verify the
        // RoPE cache stays bounded across > MAX_ROPE_CACHE distinct shapes.
        let big = vec![0.0f32; 3 * 480 * 640];
        let big_feat = mlx.forward_nchw(&big, 480, 640).unwrap();
        assert_eq!((big_feat.height_patches, big_feat.width_patches), (30, 40));
        assert_eq!(big_feat.patches.len(), 30 * 40 * 32);

        for k in 1..=(MAX_ROPE_CACHE + 4) {
            let (sh, sw) = (16 * k, 16);
            let dummy = vec![0.0f32; 3 * sh * sw];
            let _ = mlx.forward_nchw(&dummy, sh, sw).unwrap();
            assert!(
                mlx.rope_cache_len() <= MAX_ROPE_CACHE,
                "rope cache grew to {} > {MAX_ROPE_CACHE}",
                mlx.rope_cache_len()
            );
        }
    }
}
