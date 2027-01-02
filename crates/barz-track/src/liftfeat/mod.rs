//! LiftFeat itself, run on images: on LiteRT (the `litert` feature) and natively on macOS
//! MLX (the `mlx` feature), plus image preprocessing (`Lie`, `net_input`, `pool_heatmap_8x8`)
//! and [`ImageTracker`], which follows boxes drawn on one image into later images of the same
//! scene.
//!
//! Positions here are fractions of an image, 0 at its left and top, 1 at its right and
//! bottom, so they hold whatever size an image is shown or handed over at.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub mod mlx;

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub use mlx::{Dtype as LiftFeatDtype, LiftFeatMlx};

#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
use crate::dense::{DenseTemplate, prepare_centered_grid};
#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
use crate::{Features, Followed, Point, Rect, Settings, Tracker};
#[cfg(feature = "litert")]
use barz_infer::litert::LiteRt;
#[cfg(feature = "litert")]
use barz_infer::{LoadedModel, Runtime, Tensor};
#[cfg(feature = "litert")]
use barz_litert::{Accelerators, CompileOptions, GpuOptions, GpuPrecision};
#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
use std::path::Path;
#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
use std::time::Instant;

/// The size LiftFeat was converted for, and its descriptors' width.
pub const NET_HEIGHT: usize = 480;
pub const NET_WIDTH: usize = 640;
pub const NET_CHANNELS: usize = 64;

/// How an image lies in the network's frame, which is wider than tall: a tall image is
/// turned over its diagonal (x and y exchanged), so it fills the frame instead of being
/// squashed into it. Matching does not mind, as long as both images are turned alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lie {
    pub transposed: bool,
}

impl Lie {
    pub fn of(width: usize, height: usize) -> Lie {
        Lie {
            transposed: height > width,
        }
    }

    /// A fraction of the image as a pixel of the network's frame.
    pub fn to_net(self, x: f64, y: f64) -> (f64, f64) {
        let (x, y) = if self.transposed { (y, x) } else { (x, y) };
        (x * (NET_WIDTH - 1) as f64, y * (NET_HEIGHT - 1) as f64)
    }

    /// A pixel of the network's frame as a fraction of the image.
    pub fn out_of_net(self, x: f64, y: f64) -> (f64, f64) {
        let (x, y) = (x / (NET_WIDTH - 1) as f64, y / (NET_HEIGHT - 1) as f64);
        if self.transposed { (y, x) } else { (x, y) }
    }
}

/// `rgb` (`height` rows of `width` pixels, a byte a channel) as the network takes it:
/// channels first, 0 to 1, resampled to its frame (bilinear; an image already that size is
/// taken as it is).
pub fn net_input(rgb: &[u8], width: usize, height: usize, lie: Lie) -> Vec<f32> {
    let mut out = vec![0f32; 3 * NET_HEIGHT * NET_WIDTH];
    // The source's extent along the frame's x and y.
    let (along_x, along_y) = if lie.transposed {
        (height, width)
    } else {
        (width, height)
    };
    let at = |a: usize, b: usize, c: usize| {
        // `a` along the frame's x, `b` along its y.
        let (x, y) = if lie.transposed { (b, a) } else { (a, b) };
        rgb[(y * width + x) * 3 + c] as f32
    };
    let source = |i: usize, n: usize, from: usize| {
        // Pixel centres: frame pixel i covers the same share of the source.
        let s = ((i as f32 + 0.5) * from as f32 / n as f32 - 0.5).clamp(0.0, (from - 1) as f32);
        let low = s.floor() as usize;
        (low, (low + 1).min(from - 1), s - low as f32)
    };
    for y in 0..NET_HEIGHT {
        let (y0, y1, fy) = source(y, NET_HEIGHT, along_y);
        for x in 0..NET_WIDTH {
            let (x0, x1, fx) = source(x, NET_WIDTH, along_x);
            for c in 0..3 {
                let top = at(x0, y0, c) * (1.0 - fx) + at(x1, y0, c) * fx;
                let bottom = at(x0, y1, c) * (1.0 - fx) + at(x1, y1, c) * fx;
                out[(c * NET_HEIGHT + y) * NET_WIDTH + x] = (top * (1.0 - fy) + bottom * fy) / 255.0;
            }
        }
    }
    out
}

/// `rgb` (`height` rows of `width` pixels, a byte a channel) resampled bilinearly directly to
/// grayscale `[NET_HEIGHT, NET_WIDTH]` in `0..1` (`(R + G + B) / (3 * 255)`), matching
/// `net_input(...).mean(dim=1)` while allocating 3× less host memory.
pub fn gray_input(rgb: &[u8], width: usize, height: usize, lie: Lie) -> Result<Vec<f32>, String> {
    if !sized(rgb, width, height) {
        return Err(format!(
            "an image of {} bytes is not {width} by {height} RGB",
            rgb.len()
        ));
    }
    let mut out = vec![0f32; NET_HEIGHT * NET_WIDTH];
    let inv = 1.0f32 / (3.0 * 255.0);
    if !lie.transposed && width == NET_WIDTH && height == NET_HEIGHT {
        for (dst, px) in out.iter_mut().zip(rgb.as_chunks::<3>().0) {
            *dst = (px[0] as f32 + px[1] as f32 + px[2] as f32) * inv;
        }
        return Ok(out);
    }
    let (along_x, along_y) = if lie.transposed {
        (height, width)
    } else {
        (width, height)
    };
    let at_gray = |a: usize, b: usize| {
        let (x, y) = if lie.transposed { (b, a) } else { (a, b) };
        let off = (y * width + x) * 3;
        rgb[off] as f32 + rgb[off + 1] as f32 + rgb[off + 2] as f32
    };
    let source = |i: usize, n: usize, from: usize| {
        let s = ((i as f32 + 0.5) * from as f32 / n as f32 - 0.5).clamp(0.0, (from - 1) as f32);
        let low = s.floor() as usize;
        (low, (low + 1).min(from - 1), s - low as f32)
    };
    for y in 0..NET_HEIGHT {
        let (y0, y1, fy) = source(y, NET_HEIGHT, along_y);
        for x in 0..NET_WIDTH {
            let (x0, x1, fx) = source(x, NET_WIDTH, along_x);
            let top = at_gray(x0, y0) * (1.0 - fx) + at_gray(x1, y0) * fx;
            let bottom = at_gray(x0, y1) * (1.0 - fx) + at_gray(x1, y1) * fx;
            out[y * NET_WIDTH + x] = (top * (1.0 - fy) + bottom * fy) * inv;
        }
    }
    Ok(out)
}

/// Whether `rgb` is `height` rows of `width` RGB pixels, and there are some.
fn sized(rgb: &[u8], width: usize, height: usize) -> bool {
    width > 0 && height > 0 && Some(rgb.len()) == width.checked_mul(height).and_then(|n| n.checked_mul(3))
}

#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
enum Backend {
    #[cfg(feature = "litert")]
    LiteRt {
        model: Box<dyn LoadedModel>,
        descriptors_at: usize,
        heatmap_at: usize,
    },
    #[cfg(all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    ))]
    Mlx(Box<LiftFeatMlx>),
}

/// LiftFeat, loaded (LiteRT or macOS MLX).
#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
pub struct LiftFeat {
    backend: Backend,
    settings: Settings,
}

#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
impl std::fmt::Debug for LiftFeat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiftFeat").field("settings", &self.settings).finish()
    }
}

#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
impl LiftFeat {
    /// The converted LiteRT model at `path`, on the GPU or the CPU.
    #[cfg(feature = "litert")]
    pub fn load(path: &Path, on_gpu: bool) -> Result<LiftFeat, String> {
        let runtime = LiteRt::new().map_err(|e| e.to_string())?;
        let model = if on_gpu {
            // In full precision: in half, LiteRT's default on the GPU, the heatmap is far
            // enough from PyTorch's to move a box (docs/decisions.md, Tracking).
            runtime.load_with(
                path,
                &CompileOptions {
                    accelerators: Accelerators::GPU | Accelerators::CPU,
                    gpu: GpuOptions {
                        precision: Some(GpuPrecision::Fp32),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
        } else {
            runtime.load(path, barz_infer::Device::Cpu)
        }
        .map_err(|e| e.to_string())?;
        let signature = model
            .info()
            .signatures
            .first()
            .cloned()
            .ok_or("the tracker's model has no signature")?;
        let output = |shape: [usize; 4]| {
            let wanted: Vec<Option<usize>> = shape.iter().map(|d| Some(*d)).collect();
            signature
                .outputs
                .iter()
                .position(|spec| spec.shape == wanted)
                .ok_or(format!("the tracker's model has no output of shape {shape:?}"))
        };
        Ok(LiftFeat {
            backend: Backend::LiteRt {
                descriptors_at: output([1, NET_CHANNELS, NET_HEIGHT / 8, NET_WIDTH / 8])?,
                heatmap_at: output([1, 1, NET_HEIGHT, NET_WIDTH])?,
                model,
            },
            settings: Settings::default(),
        })
    }

    /// Native macOS MLX LiftFeat from `liftfeat.safetensors` (file or directory) on the GPU.
    #[cfg(all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    ))]
    pub fn load_mlx(path: &Path, dtype: LiftFeatDtype) -> Result<LiftFeat, String> {
        Ok(LiftFeat {
            backend: Backend::Mlx(Box::new(LiftFeatMlx::load(path, dtype)?)),
            settings: Settings::default(),
        })
    }

    /// Wrap an already-constructed [`LiftFeatMlx`] (e.g. for explicit device selection or tests).
    #[cfg(all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    ))]
    pub fn from_mlx(model: LiftFeatMlx) -> LiftFeat {
        LiftFeat {
            backend: Backend::Mlx(Box::new(model)),
            settings: Settings::default(),
        }
    }

    fn extract(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        lie: Lie,
        want_grid: bool,
        want_heatmap: bool,
    ) -> Result<Extracted, String> {
        match &mut self.backend {
            #[cfg(feature = "litert")]
            Backend::LiteRt {
                model,
                descriptors_at,
                heatmap_at,
            } => {
                let input = Tensor::new(vec![1, 3, NET_HEIGHT, NET_WIDTH], net_input(rgb, width, height, lie))
                    .map_err(|e| e.to_string())?;
                let start = Instant::now();
                let out = model.run(0, &[input]).map_err(|e| e.to_string())?;
                let ms = start.elapsed().as_secs_f64() * 1e3;
                let grid = out[*descriptors_at]
                    .as_slice::<f32>()
                    .ok_or("descriptors are not float32")?;
                let heat = out[*heatmap_at].as_slice::<f32>().ok_or("the heatmap is not float32")?;
                let features = Features::of(heat, grid, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, &self.settings);
                Ok(Extracted {
                    features,
                    grid: want_grid.then(|| grid.to_vec()),
                    heatmap: want_heatmap.then(|| heat.to_vec()),
                    ms,
                })
            }
            #[cfg(all(
                feature = "mlx",
                any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
            ))]
            Backend::Mlx(mlx) => {
                let (grid, heat, ms) = mlx.forward_rgb(rgb, width, height, lie)?;
                let features = Features::of(&heat, &grid, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, &self.settings);
                Ok(Extracted {
                    features,
                    grid: want_grid.then_some(grid),
                    heatmap: want_heatmap.then_some(heat),
                    ms,
                })
            }
        }
    }

    /// An image's keypoints, descriptors, and raw descriptor grid (`[channels, NET_HEIGHT/8,
    /// NET_WIDTH/8]`), plus the milliseconds the network took.
    pub fn features_with_grid(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        lie: Lie,
    ) -> Result<(Features, Vec<f32>, f64), String> {
        let ex = self.extract(rgb, width, height, lie, true, false)?;
        Ok((ex.features, ex.grid.expect("requested"), ex.ms))
    }

    /// An image's keypoints, descriptors, and raw keypoint heatmap (`[NET_HEIGHT, NET_WIDTH]`),
    /// plus the milliseconds the network took.
    pub fn features_with_heatmap(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        lie: Lie,
    ) -> Result<(Features, Vec<f32>, f64), String> {
        let ex = self.extract(rgb, width, height, lie, false, true)?;
        Ok((ex.features, ex.heatmap.expect("requested"), ex.ms))
    }

    /// An image's keypoints and descriptors, and the milliseconds the network took.
    pub fn features(&mut self, rgb: &[u8], width: usize, height: usize, lie: Lie) -> Result<(Features, f64), String> {
        let ex = self.extract(rgb, width, height, lie, false, false)?;
        Ok((ex.features, ex.ms))
    }

    /// Runs the network and average-pools the keypoint heatmap `8×8` in place into source-image
    /// orientation (`80×60` landscape, `60×80` portrait when `lie.transposed`), skipping keypoint
    /// NMS and descriptor extraction (`Features::of`) and avoiding copying the full `480×640`
    /// heatmap. On MLX, also skips the descriptor head, depth head, and FeatureBooster.
    /// Returns `(pooled, field_w, field_h, network_ms)`.
    pub fn pooled_heatmap(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        lie: Lie,
    ) -> Result<(Vec<f32>, usize, usize, f64), String> {
        let out = self.run_for_mirror(rgb, width, height, lie, true, false)?;
        let (pooled, fw, fh) = out.pooled_heatmap.expect("requested");
        Ok((pooled, fw, fh, out.network_ms))
    }

    /// Runs LiftFeat **once** on `rgb` for BarzMirror, optionally producing the `8×8`-pooled
    /// heatmap in source orientation (`want_pooled_heatmap`) and/or retaining the raw output
    /// tensors (`want_raw_for_features`) so the caller can publish Detail immediately BEFORE
    /// running `Features::of` and Motion matching on the same frame's outputs.
    pub fn run_for_mirror(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        lie: Lie,
        want_pooled_heatmap: bool,
        want_raw_for_features: bool,
    ) -> Result<MirrorLiftFeatRaw, String> {
        if !sized(rgb, width, height) {
            return Err(format!(
                "an image of {} bytes is not {width} by {height} RGB",
                rgb.len()
            ));
        }
        match &mut self.backend {
            #[cfg(feature = "litert")]
            Backend::LiteRt {
                model,
                descriptors_at,
                heatmap_at,
            } => {
                let input = Tensor::new(vec![1, 3, NET_HEIGHT, NET_WIDTH], net_input(rgb, width, height, lie))
                    .map_err(|e| e.to_string())?;
                let start = Instant::now();
                let out = model.run(0, &[input]).map_err(|e| e.to_string())?;
                let network_ms = start.elapsed().as_secs_f64() * 1e3;
                let heat = out[*heatmap_at].as_slice::<f32>().ok_or("the heatmap is not float32")?;
                let pooled_heatmap = want_pooled_heatmap.then(|| pool_heatmap_8x8(heat, lie));
                let raw_for_features = if want_raw_for_features {
                    let grid = out[*descriptors_at]
                        .as_slice::<f32>()
                        .ok_or("descriptors are not float32")?;
                    Some((heat.to_vec(), grid.to_vec()))
                } else {
                    None
                };
                Ok(MirrorLiftFeatRaw {
                    pooled_heatmap,
                    raw_for_features,
                    network_ms,
                })
            }
            #[cfg(all(
                feature = "mlx",
                any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
            ))]
            Backend::Mlx(mlx) => {
                if want_pooled_heatmap && !want_raw_for_features {
                    let (pooled, fw, fh, network_ms) = mlx.forward_pooled_heatmap_rgb(rgb, width, height, lie)?;
                    return Ok(MirrorLiftFeatRaw {
                        pooled_heatmap: Some((pooled, fw, fh)),
                        raw_for_features: None,
                        network_ms,
                    });
                }
                let (grid, heat, network_ms) = mlx.forward_rgb(rgb, width, height, lie)?;
                let pooled_heatmap = want_pooled_heatmap.then(|| pool_heatmap_8x8(&heat, lie));
                let raw_for_features = want_raw_for_features.then_some((heat, grid));
                Ok(MirrorLiftFeatRaw {
                    pooled_heatmap,
                    raw_for_features,
                    network_ms,
                })
            }
        }
    }

    /// Extracts LiftFeat keypoints and descriptors from raw `(heat, grid)` tensors previously
    /// produced by [`Self::run_for_mirror`], using this model's settings.
    pub fn features_from_raw(&self, heat: &[f32], grid: &[f32]) -> Features {
        Features::of(heat, grid, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, &self.settings)
    }
}

/// Output of a single LiftFeat GPU pass for BarzMirror ([`LiftFeat::run_for_mirror`]).
#[derive(Debug)]
pub struct MirrorLiftFeatRaw {
    pub pooled_heatmap: Option<(Vec<f32>, usize, usize)>,
    pub raw_for_features: Option<(Vec<f32>, Vec<f32>)>,
    pub network_ms: f64,
}

/// Average-pools LiftFeat's `[NET_HEIGHT, NET_WIDTH]` (`480×640`) keypoint heatmap in `8×8`
/// cells directly into source-image orientation: `(80, 60)` when `!lie.transposed`, or
/// `(60, 80)` when `lie.transposed` (portrait), so row `y` and column `x` always align with
/// source-image UV `(u, v)`.
pub fn pool_heatmap_8x8(heat: &[f32], lie: Lie) -> (Vec<f32>, usize, usize) {
    const NET_FH: usize = NET_HEIGHT / 8; // 60
    const NET_FW: usize = NET_WIDTH / 8; // 80
    debug_assert_eq!(heat.len(), NET_HEIGHT * NET_WIDTH);
    let (fw, fh) = if lie.transposed {
        (NET_FH, NET_FW)
    } else {
        (NET_FW, NET_FH)
    };
    let mut out = vec![0f32; fw * fh];
    for ny in 0..NET_FH {
        for nx in 0..NET_FW {
            let mut sum = 0.0f32;
            let base_y = ny * 8;
            let base_x = nx * 8;
            for dy in 0..8 {
                let row = (base_y + dy) * NET_WIDTH + base_x;
                for dx in 0..8 {
                    sum += heat[row + dx];
                }
            }
            let mean = sum / 64.0;
            if lie.transposed {
                // Net x runs along image y; net y runs along image x.
                out[nx * fw + ny] = mean;
            } else {
                out[ny * fw + nx] = mean;
            }
        }
    }
    (out, fw, fh)
}

#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
struct Extracted {
    features: Features,
    grid: Option<Vec<f32>>,
    heatmap: Option<Vec<f32>>,
    ms: f64,
}

/// A reference image taken ([`ImageTracker::reference`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reference {
    pub keypoints: usize,
    /// The milliseconds the network took.
    pub network_ms: f64,
}

/// A later image followed ([`ImageTracker::follow`]).
#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub keypoints: usize,
    /// The milliseconds the network took, and the matching after it.
    pub network_ms: f64,
    pub match_ms: f64,
    /// Where each box is, in fractions of the image, or none for one not found.
    pub boxes: Vec<Option<Followed>>,
}

#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
#[inline]
fn rect_cache_key(r: Rect) -> [u64; 4] {
    [r.x0.to_bits(), r.y0.to_bits(), r.x1.to_bits(), r.y1.to_bits()]
}

#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
#[derive(Debug)]
struct ReferenceState {
    tracker: Tracker,
    lie: Lie,
    /// Mean-centered unit descriptor grid `[60 * 80 * 64]` of the reference photo.
    centered_grid: Vec<f32>,
    /// Cached dense templates keyed by exact net-pixel `Rect` bit patterns for the current
    /// reference photo; cleared on a new reference photo or [`ImageTracker::stop`].
    templates: Vec<([u64; 4], DenseTemplate)>,
}

#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
impl ReferenceState {
    /// Returns dense templates aligned with `rects`, reusing cached entries only when their
    /// exact net-pixel `Rect` matches, and building fresh templates for any new/changed box.
    fn templates_for(&mut self, rects: &[Rect]) -> &[([u64; 4], DenseTemplate)] {
        let keys: Vec<[u64; 4]> = rects.iter().copied().map(rect_cache_key).collect();
        let exact_match = self.templates.len() == keys.len()
            && self
                .templates
                .iter()
                .zip(&keys)
                .all(|((cached_key, _), k)| cached_key == k);
        if !exact_match {
            let prev = std::mem::take(&mut self.templates);
            let mut next = Vec::with_capacity(rects.len());
            for (&rect, key) in rects.iter().zip(keys) {
                if let Some((_, tmpl)) = prev.iter().find(|(k, _)| *k == key) {
                    next.push((key, tmpl.clone()));
                } else {
                    next.push((key, DenseTemplate::build(&self.centered_grid, rect)));
                }
            }
            self.templates = next;
        }
        &self.templates
    }
}

/// LiftFeat following boxes from a reference image into later images of the same scene.
///
/// Boxes with enough local keypoint matches are placed as [`crate::By::Own`] (confirmed);
/// boxes without enough local matches are matched against their frozen frame-0 dense
/// descriptor template (`DescCentered` full-frame, [`crate::By::Dense`], estimated) and
/// dropped (`None`) when the dense match fails its gate. Scene-only `By::Whole` projections
/// are never emitted.
#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
#[derive(Debug)]
pub struct ImageTracker {
    model: LiftFeat,
    following: Option<ReferenceState>,
}

#[cfg(any(
    feature = "litert",
    all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )
))]
impl ImageTracker {
    /// With the converted LiteRT model at `path`, on the GPU or the CPU. Nothing is followed until
    /// a reference is taken.
    #[cfg(feature = "litert")]
    pub fn load(path: &Path, on_gpu: bool) -> Result<ImageTracker, String> {
        Ok(ImageTracker {
            model: LiftFeat::load(path, on_gpu)?,
            following: None,
        })
    }

    /// With native macOS MLX LiftFeat (`liftfeat.safetensors`) on the GPU.
    #[cfg(all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    ))]
    pub fn load_mlx(path: &Path, dtype: LiftFeatDtype) -> Result<ImageTracker, String> {
        Ok(ImageTracker {
            model: LiftFeat::load_mlx(path, dtype)?,
            following: None,
        })
    }

    /// Takes `rgb` (`height` rows of `width` RGB pixels) as the reference: the image boxes
    /// are drawn on, and later images are matched against. Clears any previously cached
    /// dense templates.
    pub fn reference(&mut self, rgb: &[u8], width: usize, height: usize) -> Result<Reference, String> {
        if !sized(rgb, width, height) {
            return Err(format!(
                "a reference of {} bytes is not {width} by {height} RGB",
                rgb.len()
            ));
        }
        let lie = Lie::of(width, height);
        let (reference, raw_grid, network_ms) = self
            .model
            .features_with_grid(rgb, width, height, lie)
            .map_err(|e| format!("the tracker, on the reference: {e}"))?;
        let keypoints = reference.points.len();
        let centered_grid = prepare_centered_grid(&raw_grid);
        self.following = Some(ReferenceState {
            tracker: Tracker::new(reference, Settings::default()),
            lie,
            centered_grid,
            templates: Vec::new(),
        });
        Ok(Reference { keypoints, network_ms })
    }

    /// Whether there is a reference to follow from.
    pub fn following(&self) -> bool {
        self.following.is_some()
    }

    /// Forgets the reference and clears cached templates. Whether there was one.
    pub fn stop(&mut self) -> bool {
        self.following.take().is_some()
    }

    /// Where each of `boxes`, drawn on the reference in fractions of it, is in a later image
    /// of the scene, lying as the reference did.
    pub fn follow(&mut self, rgb: &[u8], width: usize, height: usize, boxes: &[Rect]) -> Result<Frame, String> {
        if !sized(rgb, width, height) {
            return Err(format!("a frame of {} bytes is not {width} by {height} RGB", rgb.len()));
        }
        let Some(state) = &mut self.following else {
            return Err("a frame to follow, but nothing is being followed".into());
        };
        let lie = Lie::of(width, height);
        if lie != state.lie {
            return Err("the frame is turned the other way from the reference".into());
        }
        let (live, raw_grid, network_ms) = self
            .model
            .features_with_grid(rgb, width, height, lie)
            .map_err(|e| format!("the tracker, on a frame: {e}"))?;
        let rects: Vec<Rect> = boxes
            .iter()
            .map(|b| {
                let ((xa, ya), (xb, yb)) = (lie.to_net(b.x0, b.y0), lie.to_net(b.x1, b.y1));
                Rect {
                    x0: xa.min(xb),
                    y0: ya.min(yb),
                    x1: xa.max(xb),
                    y1: ya.max(yb),
                }
            })
            .collect();
        let start = Instant::now();
        let (mut followed, whole) = state.tracker.follow_own_and_whole(&live, &rects);
        if followed.iter().any(Option::is_none) {
            let live_centered = prepare_centered_grid(&raw_grid);
            let templates = state.templates_for(&rects);
            for ((slot, &rect), (_, tmpl)) in followed.iter_mut().zip(&rects).zip(templates) {
                if slot.is_none() {
                    let hit = tmpl.search(&live_centered, rect, whole);
                    *slot = hit.into_followed();
                }
            }
        }
        let match_ms = start.elapsed().as_secs_f64() * 1e3;
        let point = |p: Point| {
            let (x, y) = lie.out_of_net(p.x, p.y);
            Point { x, y }
        };
        Ok(Frame {
            keypoints: live.points.len(),
            network_ms,
            match_ms,
            boxes: followed
                .into_iter()
                .map(|found| {
                    found.map(|found| {
                        let (a, b) = (
                            point(Point {
                                x: found.rect.x0,
                                y: found.rect.y0,
                            }),
                            point(Point {
                                x: found.rect.x1,
                                y: found.rect.y1,
                            }),
                        );
                        Followed {
                            rect: Rect {
                                x0: a.x.min(b.x),
                                y0: a.y.min(b.y),
                                x1: a.x.max(b.x),
                                y1: a.y.max(b.y),
                            },
                            corners: found.corners.map(point),
                            by: found.by,
                            agreed: found.agreed,
                        }
                    })
                })
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image whose pixel at (x, y) is (x, y, 7), so where a sample came from can be read.
    fn ramp(width: usize, height: usize) -> Vec<u8> {
        (0..height)
            .flat_map(|y| (0..width).flat_map(move |x| [x as u8, y as u8, 7]))
            .collect()
    }

    #[test]
    fn an_image_the_networks_size_is_taken_as_it_is() {
        let lie = Lie::of(160, 120);
        assert!(!lie.transposed);
        // A quarter of the frame each way: every frame pixel lies between source pixels.
        let input = net_input(&ramp(160, 120), 160, 120, lie);
        let at = |c: usize, y: usize, x: usize| input[(c * NET_HEIGHT + y) * NET_WIDTH + x] * 255.0;
        // Frame pixel 2 covers source 0.125 to 0.875 of pixel 0..1: centre 0.125.
        assert!((at(0, 0, 2) - 0.125).abs() < 1e-4, "{}", at(0, 0, 2));
        assert!((at(1, 6, 0) - 1.125).abs() < 1e-4, "{}", at(1, 6, 0));
        assert!((at(2, 100, 100) - 7.0).abs() < 1e-4);

        let same = vec![9u8; NET_WIDTH * NET_HEIGHT * 3];
        let input = net_input(&same, NET_WIDTH, NET_HEIGHT, Lie::of(NET_WIDTH, NET_HEIGHT));
        assert!(input.iter().all(|&v| v == 9.0 / 255.0));
    }

    #[test]
    fn a_tall_image_is_turned_over_its_diagonal_and_positions_turn_back() {
        let lie = Lie::of(120, 160);
        assert!(lie.transposed);
        let input = net_input(&ramp(120, 160), 120, 160, lie);
        let at = |c: usize, y: usize, x: usize| input[(c * NET_HEIGHT + y) * NET_WIDTH + x] * 255.0;
        // Along the frame's x runs the image's y (channel 1), along its y the image's x.
        assert!(at(1, 0, 400) > at(1, 0, 40), "the image's y grows along the frame's x");
        assert!((at(1, 300, 2) - 0.125).abs() < 1e-4 && (at(0, 6, 300) - 1.125).abs() < 1e-4);
        for (x, y) in [(0.0, 0.0), (0.25, 0.9), (1.0, 0.5)] {
            let (nx, ny) = lie.to_net(x, y);
            assert_eq!((nx, ny), (y * 639.0, x * 479.0));
            let (bx, by) = lie.out_of_net(nx, ny);
            assert!((bx - x).abs() < 1e-12 && (by - y).abs() < 1e-12);
        }
    }

    #[test]
    fn pool_heatmap_8x8_aligns_landscape_and_untransposes_portrait() {
        let mut heat = vec![0.0f32; NET_HEIGHT * NET_WIDTH];
        // Put a spike in net cell (nx = 60, ny = 10) -> net pixels x in 480..488, y in 80..88.
        for dy in 0..8 {
            for dx in 0..8 {
                heat[(10 * 8 + dy) * NET_WIDTH + (60 * 8 + dx)] = 0.8;
            }
        }
        let (land, lw, lh) = pool_heatmap_8x8(&heat, Lie { transposed: false });
        assert_eq!((lw, lh), (80, 60));
        assert!((land[10 * 80 + 60] - 0.8).abs() < 1e-6);
        assert_eq!(land[10 * 80 + 10], 0.0);

        let (port, pw, ph) = pool_heatmap_8x8(&heat, Lie { transposed: true });
        assert_eq!((pw, ph), (60, 80));
        // Portrait: img_x = ny = 10, img_y = nx = 60.
        assert!((port[60 * 60 + 10] - 0.8).abs() < 1e-6);
        assert_eq!(port[10 * 60 + 60], 0.0);
    }

    #[cfg(any(
        feature = "litert",
        all(
            feature = "mlx",
            any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
        )
    ))]
    #[test]
    fn template_cache_clears_on_new_reference_and_updates_when_one_box_changes() {
        use crate::dense::{DENSE_CHANNELS, DENSE_GRID_CELLS, DENSE_GRID_H, DENSE_GRID_W};
        let make_grid = |seed: u64| -> Vec<f32> {
            let mut raw = vec![0.0f32; DENSE_CHANNELS * DENSE_GRID_CELLS];
            for gy in 0..DENSE_GRID_H {
                for gx in 0..DENSE_GRID_W {
                    let idx = gy * DENSE_GRID_W + gx;
                    for c in 0..DENSE_CHANNELS {
                        let mut x = seed
                            .wrapping_add((gy as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                            .wrapping_add((gx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                            .wrapping_add((c as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
                        x ^= x >> 30;
                        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        x ^= x >> 27;
                        raw[c * DENSE_GRID_CELLS + idx] = ((x as f64) / (u64::MAX as f64) * 2.0 - 1.0) as f32;
                    }
                }
            }
            let mut smooth = vec![0.0f32; raw.len()];
            for c in 0..DENSE_CHANNELS {
                let base = c * DENSE_GRID_CELLS;
                for gy in 0..DENSE_GRID_H {
                    for gx in 0..DENSE_GRID_W {
                        let mut s = 0.0f32;
                        for dy in -1i32..=1 {
                            let yy = (gy as i32 + dy).clamp(0, DENSE_GRID_H as i32 - 1) as usize;
                            let wy = if dy == 0 { 2.0 } else { 1.0 };
                            for dx in -1i32..=1 {
                                let xx = (gx as i32 + dx).clamp(0, DENSE_GRID_W as i32 - 1) as usize;
                                let wx = if dx == 0 { 2.0 } else { 1.0 };
                                s += wx * wy * raw[base + yy * DENSE_GRID_W + xx];
                            }
                        }
                        smooth[base + gy * DENSE_GRID_W + gx] = s;
                    }
                }
            }
            prepare_centered_grid(&smooth)
        };
        let grid_a = make_grid(10);
        let grid_b = make_grid(20);
        let empty_features = Features::from_points(vec![], vec![], NET_CHANNELS);
        let box0 = Rect {
            x0: 80.0,
            y0: 80.0,
            x1: 160.0,
            y1: 160.0,
        };
        let box1 = Rect {
            x0: 260.0,
            y0: 140.0,
            x1: 340.0,
            y1: 220.0,
        };
        let box1_moved = Rect {
            x0: 400.0,
            y0: 260.0,
            x1: 480.0,
            y1: 340.0,
        };

        let mut state = ReferenceState {
            tracker: Tracker::new(empty_features.clone(), Settings::default()),
            lie: Lie { transposed: false },
            centered_grid: grid_a.clone(),
            templates: Vec::new(),
        };
        // First call caches [box0, box1].
        let _ = state.templates_for(&[box0, box1]);
        assert_eq!(state.templates.len(), 2);
        let hit_orig_1 = state.templates[1].1.search(&grid_a, box1, None);
        assert!(hit_orig_1.passes(), "{hit_orig_1:?}");

        // Changing box 1 only must NOT return box1's old template.
        let _ = state.templates_for(&[box0, box1_moved]);
        assert_eq!(state.templates.len(), 2);
        assert_eq!(state.templates[0].0, rect_cache_key(box0));
        assert_eq!(state.templates[1].0, rect_cache_key(box1_moved));
        let hit_new_1 = state.templates[1].1.search(&grid_a, box1_moved, None);
        let fresh_1 = DenseTemplate::build(&grid_a, box1_moved).search(&grid_a, box1_moved, None);
        assert_eq!(hit_new_1, fresh_1);
        // And it must land at box1_moved (~440, 300), not box1 (~300, 180).
        let cx = 0.5 * (hit_new_1.rect.x0 + hit_new_1.rect.x1);
        let cy = 0.5 * (hit_new_1.rect.y0 + hit_new_1.rect.y1);
        assert!((cx - 440.0).abs() <= 2.0 && (cy - 300.0).abs() <= 2.0, "{hit_new_1:?}");

        // Replacing ReferenceState (as ImageTracker::reference does on a new photo) clears
        // templates and builds against grid_b, NOT grid_a.
        state = ReferenceState {
            tracker: Tracker::new(empty_features, Settings::default()),
            lie: Lie { transposed: false },
            centered_grid: grid_b.clone(),
            templates: Vec::new(),
        };
        assert!(state.templates.is_empty());
        let _ = state.templates_for(&[box0, box1_moved]);
        let hit_on_b = state.templates[0].1.search(&grid_b, box0, None);
        let hit_on_a = state.templates[0].1.search(&grid_a, box0, None);
        assert!(
            hit_on_b.passes(),
            "new reference template must match grid_b: {hit_on_b:?}"
        );
        assert!(
            !hit_on_a.passes(),
            "new reference template must not match old grid_a: {hit_on_a:?}"
        );
    }
}
