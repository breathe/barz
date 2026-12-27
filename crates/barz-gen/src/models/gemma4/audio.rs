//! Gemma 4 audio front ends: 16 kHz mono WAV reading (16-bit PCM and 32-bit IEEE float, no
//! resampling), raw-waveform 640-sample framing for Gemma 4 12B (`gemma4_unified`), and
//! log-mel spectrogram extraction for Gemma 4 E2B (`Gemma4AudioFeatureExtractor`).
//!
//! 12B framing is checked bit-exact against `Gemma4UnifiedAudioFeatureExtractor`
//! (`nix/testdata/gemma4-12b-audio-reference.nix`). E2B log-mel features are checked
//! every frame against `Gemma4AudioFeatureExtractor` (`transformers 5.27.1`,
//! `nix/testdata/gemma4-e2b-audio-reference.nix`) to `max_abs <= 1e-5` with exact masks
//! (`provable run tests.barz-gen.gemma4_e2b_mel_reference`).

use std::f64::consts::PI;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Sample rate Gemma 4 audio expects (Hz).
pub const SAMPLE_RATE: u32 = 16_000;
/// Raw audio samples per output soft token on Gemma 4 12B (40 ms at 16 kHz).
pub const SAMPLES_PER_TOKEN: usize = 640;
/// Maximum soft tokens per audio clip (`audio_seq_length` in `processor_config.json`, 30.0 s).
pub const MAX_TOKENS: usize = 750;
/// Maximum raw audio samples per clip (`480,000` samples = 30.0 s at 16 kHz).
pub const MAX_SAMPLES: usize = SAMPLES_PER_TOKEN * MAX_TOKENS;

/// Gemma 4 E2B mel analysis frame length (20 ms at 16 kHz).
pub const MEL_FRAME_LENGTH: usize = 320;
/// Gemma 4 E2B mel analysis hop length (10 ms at 16 kHz).
pub const MEL_HOP_LENGTH: usize = 160;
/// Gemma 4 E2B mel FFT size (`2^ceil(log2(320))`).
pub const MEL_FFT_LENGTH: usize = 512;
/// Number of unique positive-frequency RFFT bins (`MEL_FFT_LENGTH / 2 + 1`).
const MEL_FFT_BINS: usize = MEL_FFT_LENGTH / 2 + 1;
/// Number of Gemma 4 E2B mel filterbank bins (`feature_size` in `processor_config.json`).
pub const MEL_BINS: usize = 128;
/// Waveform right-padding multiple used by `Gemma4AudioFeatureExtractor`.
pub const MEL_PAD_TO_MULTIPLE: usize = 128;
/// Additive log floor before `ln` (`mel_floor` in `processor_config.json`).
pub const MEL_FLOOR: f64 = 1e-3;
/// Minimum 16 kHz sample count yielding at least one valid E2B mel frame and soft token
/// (`pad_left = 160`, `frame_size_for_unfold = 321`, so the first valid frame ends at
/// original sample index 160 and requires at least 161 samples).
pub const MEL_MIN_SAMPLES: usize = MEL_FRAME_LENGTH / 2 + 1;

/// What went wrong reading or framing audio for Gemma 4.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Gemma 4 audio: {}", self.0)
    }
}

impl std::error::Error for Error {}

/// Framed raw 16 kHz mono audio ready for Gemma 4 12B's audio projection.
#[derive(Debug, Clone, PartialEq)]
pub struct Frames {
    /// Samples per soft token (`640`).
    pub samples_per_token: usize,
    /// Original unpadded sample count (`1..=480_000`).
    pub num_samples: usize,
    /// Number of soft tokens (`ceil(num_samples / 640)`, `1..=750`).
    pub num_tokens: usize,
    /// `num_tokens * samples_per_token` floats, right-zero-padded in the last frame.
    pub frames: Vec<f32>,
}

/// Frames 16 kHz mono `f32` samples into 640-sample chunks right-zero-padded to a multiple
/// of 640 (`Gemma4UnifiedAudioFeatureExtractor._extract_waveform_features`).
///
/// Refuses empty clips, clips longer than [`MAX_SAMPLES`] (30 s), and non-finite samples.
pub fn frame(samples: &[f32]) -> Result<Frames, Error> {
    if samples.is_empty() {
        return Err(Error("audio clip is empty (0 samples)".into()));
    }
    if samples.len() > MAX_SAMPLES {
        return Err(Error(format!(
            "audio clip has {} samples ({:.2} s), exceeding the 30 s limit of {MAX_SAMPLES} samples",
            samples.len(),
            samples.len() as f64 / SAMPLE_RATE as f64
        )));
    }
    if let Some((idx, &val)) = samples.iter().enumerate().find(|&(_, &v)| !v.is_finite()) {
        return Err(Error(format!("audio sample at index {idx} is not finite ({val})")));
    }
    let num_tokens = samples.len().div_ceil(SAMPLES_PER_TOKEN);
    let mut frames = vec![0.0f32; num_tokens * SAMPLES_PER_TOKEN];
    frames[..samples.len()].copy_from_slice(samples);
    Ok(Frames {
        samples_per_token: SAMPLES_PER_TOKEN,
        num_samples: samples.len(),
        num_tokens,
        frames,
    })
}

/// Log-mel spectrogram and frame validity mask for Gemma 4 E2B's audio Conformer
/// (`Gemma4AudioFeatureExtractor`).
#[derive(Debug, Clone, PartialEq)]
pub struct MelSpectrogram {
    /// Original unpadded sample count (`161..=480_000`).
    pub num_samples: usize,
    /// Total mel frames after right-padding the waveform to a multiple of 128 samples.
    pub num_frames: usize,
    /// Leading valid mel frames whose analysis window falls strictly inside the real audio.
    pub valid_frames: usize,
    /// Audio soft tokens after the two stride-2 subsampling convolutions (`1..=750`).
    pub num_tokens: usize,
    /// Mel bins per frame (`128`).
    pub num_bins: usize,
    /// Row-major `[num_frames, num_bins]` log-mel features; masked trailing frames are zero.
    pub features: Vec<f32>,
    /// Per-frame validity mask (`true` for the first `valid_frames`, `false` for padding).
    pub mask: Vec<bool>,
}

/// Number of Gemma 4 E2B audio soft tokens produced for `num_samples` 16 kHz samples,
/// matching `Gemma4AudioFeatureExtractor` + `Gemma4Processor.replace_audio_token` across
/// every length in `0..=480_000`:
/// - `num_samples < 161`: `0` valid mel frames (`0` soft tokens);
/// - `161..=480_000`: `valid_mel = (num_samples - 161) / 160 + 1`, `ceil(valid_mel / 4)`.
pub fn mel_token_count(num_samples: usize) -> usize {
    if num_samples < MEL_MIN_SAMPLES {
        return 0;
    }
    let valid_mel = (num_samples - MEL_MIN_SAMPLES) / MEL_HOP_LENGTH + 1;
    valid_mel.div_ceil(4).min(MAX_TOKENS)
}

/// Cached periodic Hann window and HTK triangular mel filterbank for E2B.
struct MelTables {
    /// Periodic Hann window of length `320` (`np.hanning(321)[:-1].astype(np.float32)`).
    window: [f32; MEL_FRAME_LENGTH],
    /// `[MEL_BINS][MEL_FFT_BINS]` HTK triangular mel filterbank (`norm=None`, `0..8000 Hz`).
    /// Stored transposed by mel bin with `[start..end]` nonzero bin bounds for fast exact dot.
    filters: Vec<(usize, Vec<f64>)>,
    /// Precomputed bit-reversal table and twiddle factors for the 512-point radix-2 FFT.
    bit_rev: [usize; MEL_FFT_LENGTH],
    twiddles: Vec<(f64, f64)>,
}

fn hertz_to_mel_htk(freq: f64) -> f64 {
    2595.0 * (1.0 + freq / 700.0).log10()
}

fn mel_to_hertz_htk(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

fn mel_tables() -> &'static MelTables {
    static TABLES: OnceLock<MelTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut window = [0.0f32; MEL_FRAME_LENGTH];
        for (n, slot) in window.iter_mut().enumerate() {
            // `np.hanning(321)[:-1].astype(np.float32)`: 0.5 - 0.5 * cos(2*pi*n / 320).
            *slot = (0.5 - 0.5 * (2.0 * PI * n as f64 / MEL_FRAME_LENGTH as f64).cos()) as f32;
        }

        // HTK triangular mel filterbank matching `transformers.audio_utils.mel_filter_bank`
        // (`num_frequency_bins=257, num_mel_filters=128, min_frequency=0, max_frequency=8000,
        // sampling_rate=16000, norm=None, mel_scale="htk", triangularize_in_mel_space=False`).
        let mel_min = hertz_to_mel_htk(0.0);
        let mel_max = hertz_to_mel_htk(SAMPLE_RATE as f64 / 2.0);
        let mut filter_freqs = [0.0f64; MEL_BINS + 2];
        for (m, slot) in filter_freqs.iter_mut().enumerate() {
            let mel = mel_min + (mel_max - mel_min) * (m as f64) / ((MEL_BINS + 1) as f64);
            *slot = mel_to_hertz_htk(mel);
        }
        let mut fft_freqs = [0.0f64; MEL_FFT_BINS];
        for (b, slot) in fft_freqs.iter_mut().enumerate() {
            *slot = (SAMPLE_RATE as f64 / 2.0) * (b as f64) / ((MEL_FFT_BINS - 1) as f64);
        }
        let mut filters = Vec::with_capacity(MEL_BINS);
        for m in 0..MEL_BINS {
            let f_left = filter_freqs[m];
            let f_center = filter_freqs[m + 1];
            let f_right = filter_freqs[m + 2];
            let d_left = f_center - f_left;
            let d_right = f_right - f_center;
            let mut weights = [0.0f64; MEL_FFT_BINS];
            let mut first = MEL_FFT_BINS;
            let mut last = 0usize;
            for (b, &freq) in fft_freqs.iter().enumerate() {
                let down = (freq - f_left) / d_left;
                let up = (f_right - freq) / d_right;
                let w = down.min(up).max(0.0);
                if w > 0.0 {
                    weights[b] = w;
                    first = first.min(b);
                    last = last.max(b + 1);
                }
            }
            if first < last {
                filters.push((first, weights[first..last].to_vec()));
            } else {
                filters.push((0, Vec::new()));
            }
        }

        // Radix-2 DIT bit-reversal permutation and twiddle factors for N = 512 (9 stages).
        let bits = MEL_FFT_LENGTH.trailing_zeros();
        let mut bit_rev = [0usize; MEL_FFT_LENGTH];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }
        let mut twiddles = Vec::with_capacity(MEL_FFT_LENGTH - 1);
        let mut half = 1usize;
        while half < MEL_FFT_LENGTH {
            let step = -PI / half as f64;
            for k in 0..half {
                let angle = step * k as f64;
                twiddles.push((angle.cos(), angle.sin()));
            }
            half <<= 1;
        }

        MelTables {
            window,
            filters,
            bit_rev,
            twiddles,
        }
    })
}

/// Computes the 257-bin positive-frequency magnitude spectrum of a 512-point real input
/// zero-padded from `frame` (length 320), matching `np.abs(np.fft.rfft(frame, n=512))`.
fn rfft_magnitude_512(frame: &[f64; MEL_FRAME_LENGTH], tables: &MelTables, mag: &mut [f64; MEL_FFT_BINS]) {
    let mut re = [0.0f64; MEL_FFT_LENGTH];
    let mut im = [0.0f64; MEL_FFT_LENGTH];
    for (i, &v) in frame.iter().enumerate() {
        re[tables.bit_rev[i]] = v;
    }
    let mut half = 1usize;
    let mut tw_offset = 0usize;
    while half < MEL_FFT_LENGTH {
        let len = half << 1;
        let tw = &tables.twiddles[tw_offset..tw_offset + half];
        let mut base = 0usize;
        while base < MEL_FFT_LENGTH {
            for (k, &(wr, wi)) in tw.iter().enumerate() {
                let i0 = base + k;
                let i1 = i0 + half;
                let tr = wr * re[i1] - wi * im[i1];
                let ti = wr * im[i1] + wi * re[i1];
                let ur = re[i0];
                let ui = im[i0];
                re[i0] = ur + tr;
                im[i0] = ui + ti;
                re[i1] = ur - tr;
                im[i1] = ui - ti;
            }
            base += len;
        }
        tw_offset += half;
        half = len;
    }
    for b in 0..MEL_FFT_BINS {
        mag[b] = re[b].hypot(im[b]);
    }
}

/// Extracts Gemma 4 E2B log-mel features and validity mask from 16 kHz mono `f32` samples,
/// matching `Gemma4AudioFeatureExtractor` (`transformers 5.27.1`).
///
/// Refuses empty clips, clips shorter than [`MEL_MIN_SAMPLES`] (161 samples, ~10 ms, below
/// which the semicausal STFT produces zero valid frames), clips longer than [`MAX_SAMPLES`]
/// (480,000 samples, 30 s), and non-finite samples.
pub fn mel_spectrogram(samples: &[f32]) -> Result<MelSpectrogram, Error> {
    if samples.is_empty() {
        return Err(Error("audio clip is empty (0 samples)".into()));
    }
    if samples.len() < MEL_MIN_SAMPLES {
        return Err(Error(format!(
            "audio clip has {} samples; Gemma 4 E2B requires at least {MEL_MIN_SAMPLES} samples (~10 ms) for 1 mel frame",
            samples.len()
        )));
    }
    if samples.len() > MAX_SAMPLES {
        return Err(Error(format!(
            "audio clip has {} samples ({:.2} s), exceeding the 30 s limit of {MAX_SAMPLES} samples",
            samples.len(),
            samples.len() as f64 / SAMPLE_RATE as f64
        )));
    }
    if let Some((idx, &val)) = samples.iter().enumerate().find(|&(_, &v)| !v.is_finite()) {
        return Err(Error(format!("audio sample at index {idx} is not finite ({val})")));
    }

    let padded_len = samples.len().div_ceil(MEL_PAD_TO_MULTIPLE) * MEL_PAD_TO_MULTIPLE;
    let pad_left = MEL_FRAME_LENGTH / 2;
    let frame_size_for_unfold = MEL_FRAME_LENGTH + 1;
    let total_len = padded_len + pad_left;
    let num_frames = (total_len - frame_size_for_unfold) / MEL_HOP_LENGTH + 1;
    let valid_frames = ((samples.len() - MEL_MIN_SAMPLES) / MEL_HOP_LENGTH + 1).min(num_frames);
    let num_tokens = valid_frames.div_ceil(4);
    debug_assert!((1..=MAX_TOKENS).contains(&num_tokens));

    let tables = mel_tables();
    let mut features = vec![0.0f32; num_frames * MEL_BINS];
    let mut mask = vec![false; num_frames];
    let mut frame_buf = [0.0f64; MEL_FRAME_LENGTH];
    let mut mag_buf = [0.0f64; MEL_FFT_BINS];

    for frame_idx in 0..valid_frames {
        mask[frame_idx] = true;
        let start = frame_idx * MEL_HOP_LENGTH;
        for (k, dst) in frame_buf.iter_mut().enumerate() {
            let pos = start + k;
            let sample = if pos < pad_left {
                0.0f32
            } else {
                let s_idx = pos - pad_left;
                if s_idx < samples.len() { samples[s_idx] } else { 0.0f32 }
            };
            // Window multiply happens in f32 before RFFT promotes to f64, matching numpy.
            *dst = (sample * tables.window[k]) as f64;
        }
        rfft_magnitude_512(&frame_buf, tables, &mut mag_buf);

        let row = &mut features[frame_idx * MEL_BINS..(frame_idx + 1) * MEL_BINS];
        for (m, (bin_start, weights)) in tables.filters.iter().enumerate() {
            let mut sum = 0.0f64;
            for (offset, &w) in weights.iter().enumerate() {
                sum += mag_buf[bin_start + offset] * w;
            }
            row[m] = (sum + MEL_FLOOR).ln() as f32;
        }
    }

    Ok(MelSpectrogram {
        num_samples: samples.len(),
        num_frames,
        valid_frames,
        num_tokens,
        num_bins: MEL_BINS,
        features,
        mask,
    })
}

/// Reads a 16 kHz mono RIFF/WAVE buffer into `f32` samples.
///
/// Accepts 16-bit signed PCM (format tag `1`, divided by `32768.0`) and 32-bit IEEE float
/// (format tag `3`). Refuses other sample rates, channel counts, formats, truncated chunks,
/// empty audio, and non-finite samples with an error naming what was found. No resampling.
pub fn read_wav(bytes: &[u8]) -> Result<Vec<f32>, Error> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error("not a RIFF/WAVE file".into()));
    }
    let mut pos = 12usize;
    let mut fmt_chunk: Option<&[u8]> = None;
    let mut data_chunk: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = pos
            .checked_add(size)
            .ok_or_else(|| Error("WAV chunk size overflow".into()))?;
        if end > bytes.len() {
            return Err(Error(format!(
                "truncated WAV chunk {:?}: claims {size} bytes, only {} remain",
                String::from_utf8_lossy(id),
                bytes.len() - pos
            )));
        }
        let chunk = &bytes[pos..end];
        if id == b"fmt " && fmt_chunk.is_none() {
            fmt_chunk = Some(chunk);
        } else if id == b"data" && data_chunk.is_none() {
            data_chunk = Some(chunk);
        }
        pos = end.saturating_add(size & 1);
    }

    let fmt = fmt_chunk.ok_or_else(|| Error("WAV file has no fmt chunk".into()))?;
    let data = data_chunk.ok_or_else(|| Error("WAV file has no data chunk".into()))?;
    if fmt.len() < 16 {
        return Err(Error(format!(
            "WAV fmt chunk is {} bytes; expected at least 16",
            fmt.len()
        )));
    }
    let format_tag = u16::from_le_bytes(fmt[0..2].try_into().unwrap());
    let channels = u16::from_le_bytes(fmt[2..4].try_into().unwrap());
    let sample_rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
    let bits_per_sample = u16::from_le_bytes(fmt[14..16].try_into().unwrap());

    if channels != 1 {
        return Err(Error(format!("WAV has {channels} channels; expected 1 (mono)")));
    }
    if sample_rate != SAMPLE_RATE {
        return Err(Error(format!(
            "WAV sample rate is {sample_rate} Hz; expected {SAMPLE_RATE} Hz (no resampling)"
        )));
    }
    if data.is_empty() {
        return Err(Error("WAV data chunk is empty (0 samples)".into()));
    }

    match (format_tag, bits_per_sample) {
        (1, 16) => {
            if data.len() % 2 != 0 {
                return Err(Error(format!(
                    "16-bit PCM WAV data length ({} bytes) is not a multiple of 2",
                    data.len()
                )));
            }
            let samples: Vec<f32> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i16::from_le_bytes(b) as f32 / 32768.0)
                .collect();
            Ok(samples)
        }
        (3, 32) => {
            if data.len() % 4 != 0 {
                return Err(Error(format!(
                    "32-bit float WAV data length ({} bytes) is not a multiple of 4",
                    data.len()
                )));
            }
            let samples: Vec<f32> = data.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
            if let Some((idx, &val)) = samples.iter().enumerate().find(|&(_, &v)| !v.is_finite()) {
                return Err(Error(format!(
                    "WAV 32-bit float sample at index {idx} is not finite ({val})"
                )));
            }
            Ok(samples)
        }
        _ => Err(Error(format!(
            "unsupported WAV format: tag {format_tag} ({bits_per_sample}-bit); \
             expected 16-bit PCM (tag 1) or 32-bit IEEE float (tag 3)"
        ))),
    }
}

/// Reads a 16 kHz mono WAV file from `path` into `f32` samples ([`read_wav`]).
pub fn read_wav_file(path: &Path) -> Result<Vec<f32>, Error> {
    let bytes = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    read_wav(&bytes).map_err(|e| Error(format!("{}: {}", path.display(), e.0)))
}

/// Turns Gemma 4 audio into causal soft-token embeddings of the decoder's width.
pub trait AudioEncoder {
    /// Embeds 640-sample framed audio (12B unified).
    fn embed(&mut self, frames: &Frames) -> crate::causal_lm::Result<Vec<Arc<[f32]>>>;

    /// Embeds raw 16 kHz mono `f32` samples directly using this encoder's native front end
    /// (640-sample framing on 12B unified, log-mel + Conformer on E2B).
    fn embed_samples(&mut self, samples: &[f32]) -> crate::causal_lm::Result<Vec<Arc<[f32]>>> {
        let frames = frame(samples).map_err(|e| crate::causal_lm::Error::Invalid(e.to_string()))?;
        self.embed(&frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(tag: u16, channels: u16, sample_rate: u32, bps: u16, data: &[u8]) -> Vec<u8> {
        let block_align = channels * (bps / 8);
        let byte_rate = sample_rate * block_align as u32;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        let riff_size = 4u32 + (8 + 16) + (8 + data.len() as u32);
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bps.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn framing_boundaries_and_refusals() {
        for (len, want_tokens) in [(1, 1), (639, 1), (640, 1), (641, 2), (MAX_SAMPLES, MAX_TOKENS)] {
            let samples = vec![0.25f32; len];
            let f = frame(&samples).unwrap();
            assert_eq!(f.num_samples, len);
            assert_eq!(f.num_tokens, want_tokens);
            assert_eq!(f.frames.len(), want_tokens * SAMPLES_PER_TOKEN);
            assert!(f.frames[..len].iter().all(|&x| x == 0.25));
            assert!(f.frames[len..].iter().all(|&x| x == 0.0));
        }

        assert!(frame(&[]).unwrap_err().0.contains("empty"));
        assert!(frame(&vec![0.0f32; MAX_SAMPLES + 1]).unwrap_err().0.contains("480000"));
        assert!(frame(&[0.0, f32::NAN, 0.0]).unwrap_err().0.contains("index 1"));
        assert!(frame(&[f32::INFINITY]).unwrap_err().0.contains("index 0"));
        assert!(frame(&[f32::NEG_INFINITY]).unwrap_err().0.contains("index 0"));
    }

    #[test]
    fn wav_reads_pcm16_and_f32_and_refuses_others() {
        // 16-bit PCM: -32768 -> -1.0, 0 -> 0.0, 16384 -> 0.5, 32767 -> 32767/32768.
        let pcm_samples: [i16; 4] = [-32768, 0, 16384, 32767];
        let pcm_bytes: Vec<u8> = pcm_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let wav = make_wav(1, 1, 16_000, 16, &pcm_bytes);
        let got = read_wav(&wav).unwrap();
        assert_eq!(got, vec![-1.0, 0.0, 0.5, 32767.0 / 32768.0]);

        // 32-bit IEEE float with an odd-length extra chunk before `data` (tests word alignment).
        let f32_samples: [f32; 3] = [-0.5, 1e-4, 0.75];
        let f32_bytes: Vec<u8> = f32_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut wav_f32 = make_wav(3, 1, 16_000, 32, &f32_bytes);
        // Splice a 3-byte JUNK chunk (+ 1 pad byte) right after fmt chunk (offset 36).
        let junk = [b'J', b'U', b'N', b'K', 3, 0, 0, 0, 1, 2, 3, 0];
        wav_f32.splice(36..36, junk);
        assert_eq!(read_wav(&wav_f32).unwrap(), f32_samples);

        // Refusals name what was found.
        let bad_sr = read_wav(&make_wav(1, 1, 44_100, 16, &pcm_bytes)).unwrap_err();
        assert!(bad_sr.0.contains("44100"), "{bad_sr}");

        let bad_ch = read_wav(&make_wav(1, 2, 16_000, 16, &pcm_bytes)).unwrap_err();
        assert!(bad_ch.0.contains("2 channels"), "{bad_ch}");

        let bad_fmt = read_wav(&make_wav(1, 1, 16_000, 24, &[0u8; 6])).unwrap_err();
        assert!(bad_fmt.0.contains("tag 1") && bad_fmt.0.contains("24-bit"), "{bad_fmt}");

        let bad_tag = read_wav(&make_wav(6, 1, 16_000, 8, &[0u8; 4])).unwrap_err();
        assert!(bad_tag.0.contains("tag 6"), "{bad_tag}");

        let nan_bytes: Vec<u8> = [0.0f32, f32::NAN].iter().flat_map(|s| s.to_le_bytes()).collect();
        let bad_nan = read_wav(&make_wav(3, 1, 16_000, 32, &nan_bytes)).unwrap_err();
        assert!(bad_nan.0.contains("not finite"), "{bad_nan}");

        assert!(read_wav(b"not a wav").is_err());
        assert!(read_wav(&make_wav(1, 1, 16_000, 16, &[])).is_err());
    }

    #[test]
    fn mel_token_count_and_boundaries() {
        // Every length below 161 yields 0 valid mel frames and 0 tokens; 161..=480_000 gives 1..=750.
        for (n, want) in [
            (0, 0),
            (1, 0),
            (160, 0),
            (161, 1),
            (320, 1),
            (321, 1),
            (640, 1),
            (641, 1),
            (800, 1),
            (801, 2),
            (479_360, 749),
            (479_361, 749),
            (479_840, 750),
            (479_841, 750),
            (MAX_SAMPLES, MAX_TOKENS),
        ] {
            assert_eq!(mel_token_count(n), want, "n={n}");
        }

        // Refusals: 0, 1, 160, 480_001, and non-finite samples.
        assert!(mel_spectrogram(&[]).unwrap_err().0.contains("empty"));
        assert!(mel_spectrogram(&[0.0]).unwrap_err().0.contains("161"));
        assert!(mel_spectrogram(&vec![0.0; 160]).unwrap_err().0.contains("161"));
        assert!(
            mel_spectrogram(&vec![0.0; MAX_SAMPLES + 1])
                .unwrap_err()
                .0
                .contains("480000")
        );
        let mut with_nan = vec![0.0f32; 200];
        with_nan[17] = f32::NAN;
        assert!(mel_spectrogram(&with_nan).unwrap_err().0.contains("index 17"));
    }

    #[test]
    fn mel_silence_masked_padding_and_sine_peak() {
        // Silence of 320 samples pads to 384 (multiple of 128), producing 2 total frames:
        // frame 0 valid (all bins = ln(0.001)), frame 1 masked (all bins = 0.0).
        let mel = mel_spectrogram(&vec![0.0f32; 320]).unwrap();
        assert_eq!(
            (mel.num_frames, mel.valid_frames, mel.num_tokens, mel.num_bins),
            (2, 1, 1, 128)
        );
        assert_eq!(mel.mask, vec![true, false]);
        let floor_ln = (MEL_FLOOR as f32).ln();
        for &v in &mel.features[..MEL_BINS] {
            assert!((v - floor_ln).abs() < 1e-6, "got {v}, want {floor_ln}");
        }
        assert!(mel.features[MEL_BINS..].iter().all(|&v| v == 0.0));

        // 1 kHz pure tone (1600 samples = 0.1 s): peak mel bin must align with 1000 Hz HTK mel.
        let tone: Vec<f32> = (0..1600)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let mel_tone = mel_spectrogram(&tone).unwrap();
        assert_eq!(mel_tone.valid_frames, 9);
        assert_eq!(mel_tone.num_tokens, 3);
        let mid = &mel_tone.features[4 * MEL_BINS..5 * MEL_BINS];
        let (peak_bin, &peak_val) = mid.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        // 1000 Hz in HTK mel is ~1000 / 2840 * 128 ≈ bin 44..46.
        assert!((43..=47).contains(&peak_bin), "unexpected 1 kHz peak bin {peak_bin}");
        assert!(peak_val > 2.0, "1 kHz tone peak too weak: {peak_val}");

        // Exact 30 s clip (480,000 samples): 2,999 valid frames, 750 tokens, no masked tail.
        let full = mel_spectrogram(&vec![0.0f32; MAX_SAMPLES]).unwrap();
        assert_eq!((full.num_frames, full.valid_frames, full.num_tokens), (2999, 2999, 750));
        assert!(full.mask.iter().all(|&m| m));
    }

    #[test]
    fn rfft_512_matches_direct_dft_to_machine_precision() {
        let tables = mel_tables();
        let mut frame = [0.0f64; MEL_FRAME_LENGTH];
        for (i, slot) in frame.iter_mut().enumerate() {
            *slot = (0.37 * i as f64).sin() + 0.5 * (1.13 * i as f64).cos();
        }
        let mut got = [0.0f64; MEL_FFT_BINS];
        rfft_magnitude_512(&frame, tables, &mut got);

        let mut worst = 0.0f64;
        for (k, &g) in got.iter().enumerate() {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &x) in frame.iter().enumerate() {
                let angle = -2.0 * PI * (k * n) as f64 / MEL_FFT_LENGTH as f64;
                re += x * angle.cos();
                im += x * angle.sin();
            }
            let want = re.hypot(im);
            worst = worst.max((g - want).abs());
        }
        assert!(worst < 1e-11, "radix-2 FFT vs direct DFT max diff {worst}");
    }

    #[test]
    fn mel_matches_transformers_5_27_1_golden_values() {
        // Same deterministic 320-sample multi-tone + chirp fed to
        // `Gemma4AudioFeatureExtractor` (transformers 5.27.1, google/gemma-4-E2B-it).
        let n = 320usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64;
                (0.35 * (2.0 * PI * 440.0 * t / 16_000.0).sin()
                    + 0.25 * (2.0 * PI * 1730.0 * t / 16_000.0).cos()
                    + 0.15 * (2.0 * PI * (200.0 + 3000.0 * t / n as f64) * t / 16_000.0).sin()) as f32
            })
            .collect();
        let mel = mel_spectrogram(&samples).unwrap();
        assert_eq!((mel.num_frames, mel.valid_frames, mel.num_tokens), (2, 1, 1));
        assert_eq!(mel.mask, vec![true, false]);
        assert!(mel.features[MEL_BINS..].iter().all(|&v| v == 0.0));

        let expected = [
            (0usize, -6.907_755_4_f32),
            (1, 0.957_372_55),
            (15, 1.041_155_9),
            (45, 0.472_002_42),
            (90, -0.493_844_18),
            (126, -0.577_981),
            (127, -0.563_632_4),
        ];
        for (bin, want) in expected {
            let got = mel.features[bin];
            assert!(
                (got - want).abs() <= 1e-6,
                "bin {bin}: got {got}, want {want} (diff {})",
                (got - want).abs()
            );
        }
    }
}
