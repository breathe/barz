//! Gemma 4 12B (`gemma4_unified`) audio input: 16 kHz mono WAV reading (16-bit PCM and
//! 32-bit IEEE float, no resampling) and raw-waveform framing into 640-sample (40 ms) chunks,
//! right-zero-padded to a multiple of 640 up to 30 s (480,000 samples / 750 tokens).
//!
//! Checked bit-exact against transformers' `Gemma4UnifiedAudioFeatureExtractor`
//! (`nix/testdata/gemma4-12b-audio-reference.nix`).

use std::fmt;
use std::path::Path;
use std::sync::Arc;

/// Sample rate Gemma 4 audio expects (Hz).
pub const SAMPLE_RATE: u32 = 16_000;
/// Raw audio samples per output soft token on Gemma 4 12B (40 ms at 16 kHz).
pub const SAMPLES_PER_TOKEN: usize = 640;
/// Maximum soft tokens per audio clip (`audio_seq_length` in `processor_config.json`, 30.0 s).
pub const MAX_TOKENS: usize = 750;
/// Maximum raw audio samples per clip (`480,000` samples = 30.0 s at 16 kHz).
pub const MAX_SAMPLES: usize = SAMPLES_PER_TOKEN * MAX_TOKENS;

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

/// Turns framed Gemma 4 audio into causal soft-token embeddings of the decoder's width.
pub trait AudioEncoder {
    fn embed(&mut self, frames: &Frames) -> crate::causal_lm::Result<Vec<Arc<[f32]>>>;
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
}
