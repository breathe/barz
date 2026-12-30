//! Pure-Rust Whisper log-mel spectrogram matching Hugging Face `WhisperFeatureExtractor`
//! (`torch.stft(..., n_fft=400, hop_length=160, center=True, pad_mode="reflect")` with periodic
//! Hann window, Slaney-scale / Slaney-normalized mel filter bank, `log10(max(x, 1e-10))`,
//! `max(x, global_max - 8.0)`, and `(x + 4.0) / 4.0`).

use crate::{Error, PreprocessConfig, Result};
use std::f64::consts::PI;

fn hz_to_mel_slaney(freq: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 27.0 / 6.4_f64.ln();
    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() * logstep
    } else {
        3.0 * freq / 200.0
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// Builds the `[num_mel_filters, num_frequency_bins]` Slaney mel filter bank in f32
/// (computed in f64 then cast to f32, matching `transformers.audio_utils.mel_filter_bank`).
pub fn slaney_mel_filters(num_frequency_bins: usize, num_mel_filters: usize, sampling_rate: usize) -> Vec<f32> {
    let max_freq = (sampling_rate / 2) as f64;
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(max_freq);
    let n_pts = num_mel_filters + 2;
    let mut filter_freqs = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_pts - 1) as f64);
        filter_freqs.push(mel_to_hz_slaney(m));
    }
    let mut fft_freqs = Vec::with_capacity(num_frequency_bins);
    for k in 0..num_frequency_bins {
        fft_freqs.push(max_freq * (k as f64) / ((num_frequency_bins - 1) as f64));
    }

    let mut out = vec![0.0f32; num_mel_filters * num_frequency_bins];
    for m in 0..num_mel_filters {
        let f_left = filter_freqs[m];
        let f_center = filter_freqs[m + 1];
        let f_right = filter_freqs[m + 2];
        let down_den = f_center - f_left;
        let up_den = f_right - f_center;
        let enorm = 2.0 / (f_right - f_left);
        let row = &mut out[m * num_frequency_bins..(m + 1) * num_frequency_bins];
        for (k, &f) in fft_freqs.iter().enumerate() {
            let down = (f - f_left) / down_den;
            let up = (f_right - f) / up_den;
            let w = down.min(up).max(0.0) * enorm;
            row[k] = w as f32;
        }
    }
    out
}

/// Complex number in f64 for exact mixed-radix FFT.
#[derive(Clone, Copy)]
struct C64(f64, f64);

impl C64 {
    #[inline]
    fn add(self, o: Self) -> Self {
        C64(self.0 + o.0, self.1 + o.1)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        C64(self.0 - o.0, self.1 - o.1)
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        C64(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    #[inline]
    fn norm_sq(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
}

/// Recursive Cooley-Tukey FFT factoring out 2, 3, and 5 (for Whisper's `n_fft = 400 = 2^4 * 5^2`,
/// completely exact and ~30× faster than naive DFT).
fn fft_mixed(input: &[C64], out: &mut [C64], scratch: &mut [C64]) {
    let n = input.len();
    if n == 1 {
        out[0] = input[0];
        return;
    }
    let radix = if n.is_multiple_of(2) {
        2
    } else if n.is_multiple_of(5) {
        5
    } else if n.is_multiple_of(3) {
        3
    } else {
        // Direct DFT fallback for any prime factor > 5.
        for (k, slot) in out.iter_mut().enumerate() {
            let mut sum = C64(0.0, 0.0);
            let base = -2.0 * PI * (k as f64) / (n as f64);
            for (j, &x) in input.iter().enumerate() {
                let (s, c) = (base * j as f64).sin_cos();
                sum = sum.add(x.mul(C64(c, s)));
            }
            *slot = sum;
        }
        return;
    };

    let m = n / radix;
    let (sub_in, rest) = scratch.split_at_mut(n);
    let (sub_out, next_scratch) = rest.split_at_mut(n);
    for r in 0..radix {
        for j in 0..m {
            sub_in[r * m + j] = input[j * radix + r];
        }
    }
    for r in 0..radix {
        fft_mixed(
            &sub_in[r * m..(r + 1) * m],
            &mut sub_out[r * m..(r + 1) * m],
            next_scratch,
        );
    }

    match radix {
        2 => {
            for k in 0..m {
                let angle = -2.0 * PI * (k as f64) / (n as f64);
                let (s, c) = angle.sin_cos();
                let w = C64(c, s);
                let even = sub_out[k];
                let odd = sub_out[m + k].mul(w);
                out[k] = even.add(odd);
                out[k + m] = even.sub(odd);
            }
        }
        3 => {
            let w3_1 = C64(-0.5, -(3.0_f64.sqrt()) / 2.0);
            let w3_2 = C64(-0.5, (3.0_f64.sqrt()) / 2.0);
            for k in 0..m {
                let base = -2.0 * PI * (k as f64) / (n as f64);
                let (s1, c1) = base.sin_cos();
                let (s2, c2) = (2.0 * base).sin_cos();
                let x0 = sub_out[k];
                let x1 = sub_out[m + k].mul(C64(c1, s1));
                let x2 = sub_out[2 * m + k].mul(C64(c2, s2));
                out[k] = x0.add(x1).add(x2);
                out[k + m] = x0.add(x1.mul(w3_1)).add(x2.mul(w3_2));
                out[k + 2 * m] = x0.add(x1.mul(w3_2)).add(x2.mul(w3_1));
            }
        }
        5 => {
            let mut w5 = [C64(1.0, 0.0); 5];
            for (r, slot) in w5.iter_mut().enumerate().skip(1) {
                let (s, c) = (-2.0 * PI * (r as f64) / 5.0).sin_cos();
                *slot = C64(c, s);
            }
            for k in 0..m {
                let base = -2.0 * PI * (k as f64) / (n as f64);
                let mut x = [C64(0.0, 0.0); 5];
                x[0] = sub_out[k];
                for (r, slot) in x.iter_mut().enumerate().skip(1) {
                    let (s, c) = (base * r as f64).sin_cos();
                    *slot = sub_out[r * m + k].mul(C64(c, s));
                }
                for p in 0..5 {
                    let mut sum = x[0];
                    for (r, &xr) in x.iter().enumerate().skip(1) {
                        sum = sum.add(xr.mul(w5[(p * r) % 5]));
                    }
                    out[k + p * m] = sum;
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Computes Whisper's log-mel spectrogram in time-major `[nb_max_frames, feature_size]` layout
/// (`[3000, 128]` for Whisper large-v3-turbo).
///
/// Refuses empty input, non-finite samples, and audio exceeding `cfg.n_samples` (30 s at 16 kHz)
/// so callers cannot silently lose audio past the single-window limit.
pub fn log_mel_spectrogram(samples: &[f32], cfg: &PreprocessConfig) -> Result<Vec<f32>> {
    if samples.is_empty() {
        return Err(Error::Input("audio must not be empty".into()));
    }
    if samples.len() > cfg.n_samples {
        return Err(Error::Input(format!(
            "audio has {} samples ({:.2} s), exceeding the {} sample ({} s) single-window limit; chunk audio before calling barz-whisper",
            samples.len(),
            samples.len() as f64 / cfg.sampling_rate as f64,
            cfg.n_samples,
            cfg.chunk_length
        )));
    }
    if samples.iter().any(|x| !x.is_finite()) {
        return Err(Error::Input("audio contains NaN or infinite samples".into()));
    }

    let n_samples = cfg.n_samples;
    let n_fft = cfg.n_fft;
    let hop = cfg.hop_length;
    let pad = n_fft / 2;
    let n_frames = cfg.nb_max_frames;
    let n_bins = n_fft / 2 + 1;
    let n_mels = cfg.feature_size;

    // 1. Right-pad with zeros to n_samples, then reflect-pad by n_fft / 2 on each side.
    let mut padded = vec![0.0f32; n_samples + 2 * pad];
    padded[pad..pad + samples.len()].copy_from_slice(samples);
    for i in 0..pad {
        padded[i] = padded[2 * pad - i];
        padded[pad + n_samples + i] = padded[pad + n_samples - 2 - i];
    }

    // 2. Periodic Hann window (matching torch.hann_window(n_fft, periodic=True)).
    let window: Vec<f64> = (0..n_fft)
        .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f64 / n_fft as f64).cos()))
        .collect();

    let filters = slaney_mel_filters(n_bins, n_mels, cfg.sampling_rate);

    // 3. STFT power spectrum -> Slaney mel -> log10(max(x, 1e-10)).
    let mut frame_in = vec![C64(0.0, 0.0); n_fft];
    let mut frame_out = vec![C64(0.0, 0.0); n_fft];
    let mut scratch = vec![C64(0.0, 0.0); n_fft * 16];
    let mut power = vec![0.0f32; n_bins];
    let mut out = vec![0.0f32; n_frames * n_mels];
    let mut global_max = f32::NEG_INFINITY;

    for t in 0..n_frames {
        let start = t * hop;
        let slice = &padded[start..start + n_fft];
        for i in 0..n_fft {
            frame_in[i] = C64(slice[i] as f64 * window[i], 0.0);
        }
        fft_mixed(&frame_in, &mut frame_out, &mut scratch);
        for k in 0..n_bins {
            power[k] = frame_out[k].norm_sq() as f32;
        }
        let out_row = &mut out[t * n_mels..(t + 1) * n_mels];
        for m in 0..n_mels {
            let f_row = &filters[m * n_bins..(m + 1) * n_bins];
            let mut acc = 0.0f32;
            for k in 0..n_bins {
                acc += f_row[k] * power[k];
            }
            let log_val = acc.max(1e-10).log10();
            if log_val > global_max {
                global_max = log_val;
            }
            out_row[m] = log_val;
        }
    }

    // 4. Dynamic range clamp [global_max - 8.0, global_max] and scale (x + 4.0) / 4.0.
    let floor = global_max - 8.0;
    for v in &mut out {
        *v = (v.max(floor) + 4.0) / 4.0;
    }
    Ok(out)
}
