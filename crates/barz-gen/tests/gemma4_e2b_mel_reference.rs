//! Standalone verification of Gemma 4 E2B's pure-Rust log-mel front end
//! (`models::gemma4::audio::{mel_spectrogram, mel_token_count}`) against transformers 5.27.1's
//! `Gemma4AudioFeatureExtractor` across every clip and every frame in
//! `nix/testdata/gemma4-e2b-audio-reference.nix` (including real speech and all 2,999 frames
//! of the 480,000-sample 30 s clip). macOS only, where the flake computes that reference; the
//! front end's own tests run everywhere.
#![cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]

use barz_gen::models::gemma4::audio::{self, MEL_BINS};
use barz_testing::absent;
use serde_json::Value;
use std::path::PathBuf;

const VAR: &str = "BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA";
/// Preregistered tolerance against `Gemma4AudioFeatureExtractor` float32 output.
const MAX_ABS_TOL: f32 = 1e-5;

#[test]
fn gemma4_e2b_mel_matches_transformers_every_frame() {
    if absent(VAR) {
        return;
    }
    let dir = PathBuf::from(std::env::var(VAR).unwrap());
    let index: Value =
        serde_json::from_slice(&std::fs::read(dir.join("index.json")).expect("read index.json")).unwrap();

    // 1. Verify exact token count formula against Gemma4Processor across all 14 edge lengths.
    let edges = index["edge_checks"].as_array().unwrap();
    assert!(edges.len() >= 14);
    for edge in edges {
        let n = edge["num_samples"].as_u64().unwrap() as usize;
        let want_tok = edge["num_tokens"].as_u64().unwrap() as usize;
        assert_eq!(audio::mel_token_count(n), want_tok, "edge n={n}");
    }

    // 2. Verify every frame of every processed clip (real speech, boundaries, silence, quiet,
    //    no-speech clips, and all 2,999 frames of max_480000).
    let processed = index["processed"].as_array().unwrap();
    assert!(processed.len() >= 18, "expected >= 18 clips, got {}", processed.len());

    let mut total_frames = 0usize;
    let mut global_worst = 0.0f32;
    let mut saw_real_speech = false;
    let mut saw_max_480000 = false;

    for entry in processed {
        let name = entry["clip"].as_str().unwrap();
        let file = entry["file"].as_str().unwrap();
        let num_samples = entry["num_samples"].as_u64().unwrap() as usize;
        let want_frames = entry["num_mel_frames"].as_u64().unwrap() as usize;
        let want_valid = entry["valid_mel_frames"].as_u64().unwrap() as usize;
        let want_tokens = entry["num_tokens"].as_u64().unwrap() as usize;

        let wav = audio::read_wav_file(&dir.join("clips").join(file)).unwrap();
        assert_eq!(wav.len(), num_samples, "{name}: sample count mismatch");

        let got = audio::mel_spectrogram(&wav).unwrap();
        assert_eq!(got.num_frames, want_frames, "{name}: num_frames");
        assert_eq!(got.valid_frames, want_valid, "{name}: valid_frames");
        assert_eq!(got.num_tokens, want_tokens, "{name}: num_tokens");
        assert_eq!(got.num_bins, MEL_BINS, "{name}: num_bins");

        let want_mask: Vec<bool> = std::fs::read(dir.join(entry["mel_mask"].as_str().unwrap()))
            .unwrap()
            .into_iter()
            .map(|b| b != 0)
            .collect();
        assert_eq!(got.mask, want_mask, "{name}: mask mismatch");

        let want_bytes = std::fs::read(dir.join(entry["mel"].as_str().unwrap())).unwrap();
        assert_eq!(want_bytes.len(), want_frames * MEL_BINS * 4, "{name}: mel byte len");
        let want_mel: Vec<f32> = want_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();

        assert_eq!(got.features.len(), want_mel.len(), "{name}: mel len mismatch");
        let mut clip_worst = 0.0f32;
        for (idx, (&g, &w)) in got.features.iter().zip(&want_mel).enumerate() {
            assert!(g.is_finite(), "{name}: non-finite mel at {idx}");
            assert!(w.is_finite(), "{name}: non-finite reference mel at {idx}");
            clip_worst = clip_worst.max((g - w).abs());
        }
        assert!(
            clip_worst <= MAX_ABS_TOL,
            "{name}: mel max_abs {clip_worst:.3e} > {MAX_ABS_TOL:.1e}"
        );
        global_worst = global_worst.max(clip_worst);
        total_frames += want_frames;
        if name == "andrew_keen" {
            saw_real_speech = true;
        }
        if name == "max_480000" {
            assert_eq!(want_frames, 2999);
            saw_max_480000 = true;
        }
    }

    assert!(saw_real_speech, "missing real speech clip");
    assert!(saw_max_480000, "missing 480,000-sample 30 s clip");
    eprintln!(
        "gemma4_e2b_mel: {} clips, {} frames checked, global max_abs={global_worst:.3e} (tol {MAX_ABS_TOL:.1e})",
        processed.len(),
        total_frames
    );
}
