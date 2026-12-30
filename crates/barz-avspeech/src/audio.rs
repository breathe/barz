//! Pure-Rust 16 kHz mono log-mel audio frontend stacked to match 25 Hz video frames.
//!
//! Uses a self-contained radix-2 Cooley-Tukey FFT (no external FFT crate) and strict
//! timestamp/sample validation so silent gaps or out-of-range windows are always refused.

use crate::{AudioConfig, Error, Result};
use std::f32::consts::PI;

/// Precomputed HTK log-mel filterbank and window for [`AudioConfig`].
#[derive(Debug, Clone)]
pub struct LogMelFrontend {
    cfg: AudioConfig,
    win_len: usize,
    hop_len: usize,
    nfft: usize,
    window: Vec<f32>,
    /// Row-major `[num_mel_bins, nfft / 2 + 1]` triangular mel weights.
    mel_filters: Vec<f32>,
}

impl LogMelFrontend {
    pub fn new(cfg: AudioConfig) -> Result<Self> {
        let sr = cfg.sample_rate_hz as f32;
        let win_len = (cfg.window_ms * 1e-3 * sr).round() as usize;
        let hop_len = (cfg.hop_ms * 1e-3 * sr).round() as usize;
        if win_len == 0 || hop_len == 0 {
            return Err(Error::Config(
                "audio window_ms and hop_ms must produce >= 1 sample".into(),
            ));
        }
        let nfft = win_len.next_power_of_two();
        // Hamming window matching standard speech filterbanks.
        let window: Vec<f32> = (0..win_len)
            .map(|i| {
                if win_len == 1 {
                    1.0
                } else {
                    0.54 - 0.46 * (2.0 * PI * i as f32 / (win_len - 1) as f32).cos()
                }
            })
            .collect();
        let mel_filters = build_htk_mel_filters(cfg.sample_rate_hz, nfft, cfg.num_mel_bins);
        Ok(Self {
            cfg,
            win_len,
            hop_len,
            nfft,
            window,
            mel_filters,
        })
    }

    pub fn config(&self) -> &AudioConfig {
        &self.cfg
    }

    /// Slice `[window_start_s, window_start_s + duration_s]` from a contiguous 16 kHz mono buffer
    /// starting at `audio_start_s`, compute 10 ms log-mel frames, stack by `stack_factor`
    /// (`4 -> 25 Hz`), and apply per-frame LayerNorm.
    ///
    /// Returns row-major `[expected_frames, num_mel_bins * stack_factor]`.
    pub fn extract_window(
        &self,
        audio_start_s: f64,
        audio_samples: &[f32],
        window_start_s: f64,
        duration_s: f64,
        expected_frames: usize,
    ) -> Result<Vec<f32>> {
        if !audio_start_s.is_finite() || !window_start_s.is_finite() || !duration_s.is_finite() || duration_s <= 0.0 {
            return Err(Error::Input(
                "audio_start_s, window_start_s, and duration_s must be finite with duration > 0".into(),
            ));
        }
        if expected_frames == 0 {
            return Err(Error::Input("expected_frames must be > 0".into()));
        }

        let sr = self.cfg.sample_rate_hz as f64;
        let rel_start = (window_start_s - audio_start_s) * sr;
        let needed_samples = (duration_s * sr).round() as usize;
        if rel_start < -0.5 {
            return Err(Error::Window(format!(
                "audio starts at {audio_start_s:.4}s, after window start {window_start_s:.4}s"
            )));
        }
        let first = rel_start.max(0.0).round() as usize;
        let end = first
            .checked_add(needed_samples)
            .ok_or_else(|| Error::Input("audio sample index overflow".into()))?;
        if end > audio_samples.len() {
            return Err(Error::Window(format!(
                "audio buffer covers {:.4}s..{:.4}s, insufficient for window {:.4}s..{:.4}s",
                audio_start_s,
                audio_start_s + audio_samples.len() as f64 / sr,
                window_start_s,
                window_start_s + duration_s
            )));
        }

        let slice = &audio_samples[first..end];
        if slice.iter().any(|x| !x.is_finite()) {
            return Err(Error::Input("audio window contains non-finite samples".into()));
        }

        let raw_frames_needed = expected_frames * self.cfg.stack_factor;
        let bins = self.cfg.num_mel_bins;
        let n_spec = self.nfft / 2 + 1;
        let mut mel_seq = vec![0.0f32; raw_frames_needed * bins];

        let mut re = vec![0.0f32; self.nfft];
        let mut im = vec![0.0f32; self.nfft];

        for t in 0..raw_frames_needed {
            let start = t * self.hop_len;
            re.fill(0.0);
            im.fill(0.0);
            for i in 0..self.win_len {
                let s_idx = start + i;
                let sample = if s_idx < slice.len() {
                    let cur = slice[s_idx];
                    let prev = if s_idx > 0 { slice[s_idx - 1] } else { 0.0 };
                    // Standard 0.97 pre-emphasis filter.
                    cur - 0.97 * prev
                } else {
                    0.0
                };
                re[i] = sample * self.window[i];
            }
            fft_radix2_inplace(&mut re, &mut im);

            // Power spectrum |X[k]|^2 / nfft.
            let inv_nfft = 1.0f32 / self.nfft as f32;
            let mut power = vec![0.0f32; n_spec];
            for k in 0..n_spec {
                power[k] = (re[k] * re[k] + im[k] * im[k]) * inv_nfft;
            }

            let row = &mut mel_seq[t * bins..(t + 1) * bins];
            for (m, slot) in row.iter_mut().enumerate() {
                let f_row = &self.mel_filters[m * n_spec..(m + 1) * n_spec];
                let mut e = 0.0f32;
                for k in 0..n_spec {
                    e += f_row[k] * power[k];
                }
                *slot = e.max(1e-10).ln();
            }
        }

        // Stack consecutive frames (`stack_factor` = 4 -> 104-dim) and apply per-frame LayerNorm.
        let feat_dim = self.cfg.feature_dim();
        let mut out = vec![0.0f32; expected_frames * feat_dim];
        let eps = self.cfg.layer_norm_eps as f64;
        for f in 0..expected_frames {
            let src = &mel_seq[f * feat_dim..(f + 1) * feat_dim];
            let dst = &mut out[f * feat_dim..(f + 1) * feat_dim];
            let mean = src.iter().map(|&x| x as f64).sum::<f64>() / feat_dim as f64;
            let var = src
                .iter()
                .map(|&x| {
                    let d = x as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / feat_dim as f64;
            let inv_std = 1.0 / (var + eps).sqrt();
            for (d, &x) in dst.iter_mut().zip(src.iter()) {
                *d = ((x as f64 - mean) * inv_std) as f32;
            }
        }

        Ok(out)
    }
}

fn hz_to_mel_htk(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz_htk(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn build_htk_mel_filters(sample_rate: usize, nfft: usize, num_bins: usize) -> Vec<f32> {
    let n_spec = nfft / 2 + 1;
    let low_mel = hz_to_mel_htk(0.0);
    let high_mel = hz_to_mel_htk(sample_rate as f32 * 0.5);

    let mut bin_points = Vec::with_capacity(num_bins + 2);
    for i in 0..=(num_bins + 1) {
        let mel = low_mel + (high_mel - low_mel) * (i as f32) / ((num_bins + 1) as f32);
        let hz = mel_to_hz_htk(mel);
        let bin = ((nfft as f32 + 1.0) * hz / sample_rate as f32).floor() as usize;
        bin_points.push(bin.min(n_spec - 1));
    }

    let mut filters = vec![0.0f32; num_bins * n_spec];
    for m in 0..num_bins {
        let left = bin_points[m];
        let center = bin_points[m + 1];
        let right = bin_points[m + 2];
        let row = &mut filters[m * n_spec..(m + 1) * n_spec];
        if center > left {
            for (k, slot) in row.iter_mut().enumerate().take(center).skip(left) {
                *slot = (k - left) as f32 / (center - left) as f32;
            }
        }
        if right > center {
            for (k, slot) in row.iter_mut().enumerate().take(right + 1).skip(center) {
                *slot = (right - k) as f32 / (right - center) as f32;
            }
        } else {
            row[center] = 1.0;
        }
    }
    filters
}

/// Iterative in-place radix-2 Cooley-Tukey FFT (`len` must be a power of two).
fn fft_radix2_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Butterfly stages.
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / len as f32;
        let (w_sin, w_cos) = angle.sin_cos();
        let mut start = 0usize;
        while start < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let tr = wr * re[v_idx] - wi * im[v_idx];
                let ti = wr * im[v_idx] + wi * re[v_idx];
                re[v_idx] = re[u_idx] - tr;
                im[v_idx] = im[u_idx] - ti;
                re[u_idx] += tr;
                im[u_idx] += ti;
                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
            start += len;
        }
        len <<= 1;
    }
}
