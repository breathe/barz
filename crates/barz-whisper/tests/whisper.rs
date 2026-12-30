//! Tests for `barz_whisper`: config parsing, 30 s input limit enforcement, Slaney log-mel
//! spectrogram, GPT-2 byte-level BPE tokenizer + prompt encoding, repeated-punctuation
//! detector, and (on macOS with `mlx`) synthetic CPU/GPU encoder-decoder + KV-cache parity.

use barz_whisper::{
    Config, GenerationConfig, PreprocessConfig, WhisperTokenizer, has_repeated_punctuation, log_mel_spectrogram,
};

fn tiny_config_json() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "model_type": "whisper",
        "activation_function": "gelu",
        "d_model": 32,
        "encoder_layers": 2,
        "encoder_attention_heads": 4,
        "encoder_ffn_dim": 64,
        "decoder_layers": 2,
        "decoder_attention_heads": 4,
        "decoder_ffn_dim": 64,
        "num_mel_bins": 16,
        "max_source_positions": 10,
        "max_target_positions": 32,
        "vocab_size": 64,
        "bos_token_id": 50,
        "eos_token_id": 50,
        "pad_token_id": 50,
        "decoder_start_token_id": 51,
        "scale_embedding": false
    }))
    .unwrap()
}

fn tiny_generation_json() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "decoder_start_token_id": 51,
        "eos_token_id": 50,
        "prev_sot_token_id": 55,
        "no_timestamps_token_id": 56,
        "max_length": 32,
        "suppress_tokens": [1, 2],
        "begin_suppress_tokens": [3, 50],
        "lang_to_id": { "<|en|>": 52 },
        "task_to_id": { "transcribe": 53, "translate": 54 }
    }))
    .unwrap()
}

#[test]
fn config_parses_and_refuses_invalid() {
    let cfg = Config::from_json(&tiny_config_json()).unwrap();
    assert_eq!(cfg.d_model, 32);
    assert_eq!(cfg.encoder_layers, 2);
    assert_eq!(cfg.decoder_layers, 2);

    let mut bad: serde_json::Value = serde_json::from_slice(&tiny_config_json()).unwrap();
    bad["model_type"] = serde_json::json!("gemma4");
    assert!(Config::from_json(&serde_json::to_vec(&bad).unwrap()).is_err());

    let mut bad_act: serde_json::Value = serde_json::from_slice(&tiny_config_json()).unwrap();
    bad_act["activation_function"] = serde_json::json!("relu");
    assert!(Config::from_json(&serde_json::to_vec(&bad_act).unwrap()).is_err());

    let gen_cfg = GenerationConfig::from_json(&tiny_generation_json(), &cfg).unwrap();
    assert_eq!(gen_cfg.language_token_id("en").unwrap(), 52);
    assert_eq!(gen_cfg.language_token_id("<|en|>").unwrap(), 52);
    assert_eq!(gen_cfg.task_token_id("transcribe").unwrap(), 53);
    assert!(gen_cfg.language_token_id("xx").is_err());
}

#[test]
fn mel_enforces_30s_limit_and_handles_silence() {
    let cfg = PreprocessConfig {
        feature_size: 16,
        sampling_rate: 16_000,
        hop_length: 160,
        n_fft: 400,
        chunk_length: 1,
        n_samples: 3_200,
        nb_max_frames: 20,
    };

    // Empty audio refused.
    assert!(log_mel_spectrogram(&[], &cfg).is_err());
    // Audio 1 sample past limit refused (never silently truncated).
    let too_long = vec![0.0f32; 3_201];
    let err = log_mel_spectrogram(&too_long, &cfg).unwrap_err();
    assert!(err.to_string().contains("single-window limit"), "unexpected err: {err}");
    // Non-finite samples refused.
    assert!(log_mel_spectrogram(&[0.0, f32::NAN, 0.0], &cfg).is_err());
    assert!(log_mel_spectrogram(&[0.0, f32::INFINITY], &cfg).is_err());

    // Silence (all zeros) produces finite constant (-10 + 4) / 4 = -1.5 everywhere.
    let silence = vec![0.0f32; 1_600];
    let mel = log_mel_spectrogram(&silence, &cfg).unwrap();
    assert_eq!(mel.len(), 20 * 16);
    assert!(mel.iter().all(|&v| v.is_finite() && (v - (-1.5)).abs() < 1e-5));

    // Exact boundary length succeeds.
    let exact = vec![0.05f32; 3_200];
    let mel_exact = log_mel_spectrogram(&exact, &cfg).unwrap();
    assert_eq!(mel_exact.len(), 20 * 16);
    assert!(mel_exact.iter().all(|v| v.is_finite()));
}

#[test]
fn whisper_tokenizer_encodes_prompts_and_decodes_utf8() {
    let vocab = serde_json::json!({
        "Ġ": 0, "V": 1, "i": 2, "z": 3, ",": 4, "C": 5, "o": 6, "s": 7, "m": 8, "c": 9,
        "ĠV": 10, "iz": 11, "ĠViz": 12, "ĠC": 13, "os": 14, "mic": 15, "ĠCos": 16, "ĠCosmic": 17,
        "<|endoftext|>": 50
    });
    let merges = "\
#version: 0.2
Ġ V
i z
ĠV iz
Ġ C
o s
ĠC os
m i
mi c
ĠCos mic
";
    let added = serde_json::json!({
        "<|startoftranscript|>": 51,
        "<|en|>": 52,
        "<|startofprev|>": 55
    });
    let tok = WhisperTokenizer::from_vocab_merges_added(
        &serde_json::to_vec(&vocab).unwrap(),
        merges,
        Some(&serde_json::to_vec(&added).unwrap()),
    )
    .unwrap();

    // Prompt encoding prepends a single space to trimmed text, then prefixes prev_sot_id.
    let prompt_ids = tok.encode_prompt("  Viz, Cosmic  ", 55, 16).unwrap();
    assert_eq!(prompt_ids, vec![55, 12, 4, 17]);

    // Special token literals inside prompt text are refused.
    assert!(tok.encode_prompt("Viz <|endoftext|>", 55, 16).is_err());

    // Over-budget prompt is refused rather than silently truncated.
    assert!(tok.encode_prompt("Viz, Cosmic", 55, 3).is_err());

    // Decode strips special tokens when skip_special_tokens=true.
    let decoded = tok.decode(&[51, 52, 12, 4, 17, 50], true);
    assert_eq!(decoded, " Viz, Cosmic");
}

#[test]
fn repeated_punctuation_detector_flags_degeneracy_only() {
    assert!(!has_repeated_punctuation("Viz, make it Cosmic Piano!", 5));
    assert!(!has_repeated_punctuation("Wait... okay.", 5));
    assert!(has_repeated_punctuation("Viz ! ! ! ! ! !", 5));
    assert!(has_repeated_punctuation("........", 5));
}

#[cfg(all(feature = "mlx", target_os = "macos"))]
mod mlx_tests {
    use super::*;
    use barz_mlx::{Array, Device};
    use barz_whisper::TranscribeOptions;
    use barz_whisper::mlx::{Dtype, WhisperMlx};
    use std::collections::BTreeMap;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32);
            (bits * 2.0 - 1.0) * scale
        }
        fn tensor(&mut self, shape: &[i32], scale: f32) -> Array {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n).map(|_| self.next_f32(scale)).collect();
            Array::from_f32(&vals, shape)
        }
        fn norm_w(&mut self, dim: i32) -> Array {
            let vals: Vec<f32> = (0..dim as usize).map(|_| 1.0 + self.next_f32(0.1)).collect();
            Array::from_f32(&vals, &[dim])
        }
    }

    fn insert_lin(m: &mut BTreeMap<String, Array>, r: &mut Lcg, name: &str, i: i32, o: i32, bias: bool) {
        m.insert(format!("{name}.weight"), r.tensor(&[o, i], 0.1));
        if bias {
            m.insert(format!("{name}.bias"), r.tensor(&[o], 0.05));
        }
    }

    fn insert_ln(m: &mut BTreeMap<String, Array>, r: &mut Lcg, name: &str, d: i32) {
        m.insert(format!("{name}.weight"), r.norm_w(d));
        m.insert(format!("{name}.bias"), r.tensor(&[d], 0.05));
    }

    fn insert_attn(m: &mut BTreeMap<String, Array>, r: &mut Lcg, name: &str, d: i32) {
        insert_lin(m, r, &format!("{name}.q_proj"), d, d, true);
        insert_lin(m, r, &format!("{name}.k_proj"), d, d, false);
        insert_lin(m, r, &format!("{name}.v_proj"), d, d, true);
        insert_lin(m, r, &format!("{name}.out_proj"), d, d, true);
    }

    fn synthetic_tensors(cfg: &Config, seed: u64) -> BTreeMap<String, Array> {
        let mut r = Lcg(seed);
        let mut m = BTreeMap::new();
        let d = cfg.d_model as i32;
        let mels = cfg.num_mel_bins as i32;
        let ef = cfg.encoder_ffn_dim as i32;
        let df = cfg.decoder_ffn_dim as i32;

        m.insert("model.encoder.conv1.weight".into(), r.tensor(&[d, mels, 3], 0.1));
        m.insert("model.encoder.conv1.bias".into(), r.tensor(&[d], 0.05));
        m.insert("model.encoder.conv2.weight".into(), r.tensor(&[d, d, 3], 0.1));
        m.insert("model.encoder.conv2.bias".into(), r.tensor(&[d], 0.05));
        m.insert(
            "model.encoder.embed_positions.weight".into(),
            r.tensor(&[cfg.max_source_positions as i32, d], 0.1),
        );
        for i in 0..cfg.encoder_layers {
            let lp = format!("model.encoder.layers.{i}");
            insert_ln(&mut m, &mut r, &format!("{lp}.self_attn_layer_norm"), d);
            insert_attn(&mut m, &mut r, &format!("{lp}.self_attn"), d);
            insert_ln(&mut m, &mut r, &format!("{lp}.final_layer_norm"), d);
            insert_lin(&mut m, &mut r, &format!("{lp}.fc1"), d, ef, true);
            insert_lin(&mut m, &mut r, &format!("{lp}.fc2"), ef, d, true);
        }
        insert_ln(&mut m, &mut r, "model.encoder.layer_norm", d);

        m.insert(
            "model.decoder.embed_tokens.weight".into(),
            r.tensor(&[cfg.vocab_size as i32, d], 0.1),
        );
        m.insert(
            "model.decoder.embed_positions.weight".into(),
            r.tensor(&[cfg.max_target_positions as i32, d], 0.1),
        );
        for i in 0..cfg.decoder_layers {
            let lp = format!("model.decoder.layers.{i}");
            insert_ln(&mut m, &mut r, &format!("{lp}.self_attn_layer_norm"), d);
            insert_attn(&mut m, &mut r, &format!("{lp}.self_attn"), d);
            insert_ln(&mut m, &mut r, &format!("{lp}.encoder_attn_layer_norm"), d);
            insert_attn(&mut m, &mut r, &format!("{lp}.encoder_attn"), d);
            insert_ln(&mut m, &mut r, &format!("{lp}.final_layer_norm"), d);
            insert_lin(&mut m, &mut r, &format!("{lp}.fc1"), d, df, true);
            insert_lin(&mut m, &mut r, &format!("{lp}.fc2"), df, d, true);
        }
        insert_ln(&mut m, &mut r, "model.decoder.layer_norm", d);
        m
    }

    fn tiny_preprocess() -> PreprocessConfig {
        PreprocessConfig {
            feature_size: 16,
            sampling_rate: 16_000,
            hop_length: 160,
            n_fft: 400,
            chunk_length: 1,
            n_samples: 3_200,
            nb_max_frames: 20,
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(&x, &y)| {
                assert!(x.is_finite() && y.is_finite());
                (x - y).abs()
            })
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn whisper_mlx_synthetic_cpu_kv_cache_and_suppression() {
        let cfg = Config::from_json(&tiny_config_json()).unwrap();
        let gen_cfg = GenerationConfig::from_json(&tiny_generation_json(), &cfg).unwrap();
        let pp = tiny_preprocess();
        let mut tensors = synthetic_tensors(&cfg, 77);
        let model = WhisperMlx::from_tensors(
            cfg.clone(),
            pp.clone(),
            gen_cfg,
            None,
            &mut tensors,
            Device::Cpu,
            Dtype::Float32,
        )
        .unwrap();

        let audio: Vec<f32> = (0..1_600).map(|i| (i as f32 * 0.07).sin() * 0.25).collect();
        let enc = model.encode_audio(&audio).unwrap();
        let hidden = model.encoder_hidden_f32(&enc).unwrap();
        assert_eq!(hidden.len(), 10 * 32);
        assert!(hidden.iter().all(|v| v.is_finite()));

        // Verify KV-cached greedy decoding matches uncached full-sequence decode_logits at every step.
        let prefix = [51, 52, 53, 56];
        let empty = model.decode_with_prefix(&enc, &prefix, Some(0), true).unwrap();
        assert!(empty.token_ids.is_empty() && empty.hit_max_tokens);
        let tr = model.decode_with_prefix(&enc, &prefix, Some(6), true).unwrap();
        assert_eq!(tr.prefix_ids, prefix);
        assert!(!tr.token_ids.is_empty());

        // Check suppression: no suppressed token (1, 2) anywhere, and no begin-suppressed (3, 50) at step 0.
        assert!(!tr.token_ids.contains(&1));
        assert!(!tr.token_ids.contains(&2));
        assert_ne!(tr.token_ids[0], 3);
        assert_ne!(tr.token_ids[0], 50);

        // Full-sequence logits over prefix + generated must predict the exact same token at every position.
        let mut full = prefix.to_vec();
        full.extend_from_slice(&tr.token_ids);
        let uncached = model.decode_logits(&enc, &full).unwrap();
        let v = cfg.vocab_size;
        for (step, &got_tok) in tr.token_ids.iter().enumerate() {
            let pos = prefix.len() - 1 + step;
            let mut row = uncached[pos * v..(pos + 1) * v].to_vec();
            for &s_id in &[1i32, 2] {
                row[s_id as usize] = f32::NEG_INFINITY;
            }
            if step == 0 {
                for &s_id in &[3i32, 50] {
                    row[s_id as usize] = f32::NEG_INFINITY;
                }
            }
            let want_tok = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as i32;
            assert_eq!(
                got_tok, want_tok,
                "KV cache diverged from uncached decode at step {step}"
            );
        }

        // Over-limit audio refused at transcribe() entry.
        let too_long = vec![0.0f32; pp.n_samples + 1];
        assert!(model.transcribe(&too_long, &TranscribeOptions::default()).is_err());

        let mut blocked = model.generation_config().clone();
        blocked.suppress_tokens = (0..cfg.vocab_size as i32).collect();
        let mut tensors = synthetic_tensors(&cfg, 77);
        let blocked_model =
            WhisperMlx::from_tensors(cfg, pp, blocked, None, &mut tensors, Device::Cpu, Dtype::Float32).unwrap();
        let blocked_enc = blocked_model.encode_audio(&audio).unwrap();
        assert!(
            blocked_model
                .decode_with_prefix(&blocked_enc, &prefix, Some(1), true)
                .is_err()
        );
    }

    #[test]
    fn whisper_mlx_synthetic_gpu_matches_cpu() {
        if !barz_testing::gpu_present() {
            return;
        }
        // SAFETY: nextest runs each test in its own process before MLX starts.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };

        let cfg = Config::from_json(&tiny_config_json()).unwrap();
        let gen_cfg = GenerationConfig::from_json(&tiny_generation_json(), &cfg).unwrap();
        let pp = tiny_preprocess();

        let mut t_cpu = synthetic_tensors(&cfg, 91);
        let mut t_gpu = synthetic_tensors(&cfg, 91);
        let mut t_f16 = synthetic_tensors(&cfg, 91);
        let mut t_bf16 = synthetic_tensors(&cfg, 91);

        let cpu = WhisperMlx::from_tensors(
            cfg.clone(),
            pp.clone(),
            gen_cfg.clone(),
            None,
            &mut t_cpu,
            Device::Cpu,
            Dtype::Float32,
        )
        .unwrap();
        let gpu = WhisperMlx::from_tensors(
            cfg.clone(),
            pp.clone(),
            gen_cfg.clone(),
            None,
            &mut t_gpu,
            Device::Gpu,
            Dtype::Float32,
        )
        .unwrap();
        let gpu_f16 = WhisperMlx::from_tensors(
            cfg.clone(),
            pp.clone(),
            gen_cfg.clone(),
            None,
            &mut t_f16,
            Device::Gpu,
            Dtype::Float16,
        )
        .unwrap();
        let gpu_bf16 =
            WhisperMlx::from_tensors(cfg, pp, gen_cfg, None, &mut t_bf16, Device::Gpu, Dtype::BFloat16).unwrap();

        let audio: Vec<f32> = (0..2_400).map(|i| (i as f32 * 0.11).sin() * 0.2).collect();
        let enc_cpu = cpu.encode_audio(&audio).unwrap();
        let enc_gpu = gpu.encode_audio(&audio).unwrap();
        let enc_f16 = gpu_f16.encode_audio(&audio).unwrap();
        let enc_bf16 = gpu_bf16.encode_audio(&audio).unwrap();

        let h_cpu = cpu.encoder_hidden_f32(&enc_cpu).unwrap();
        let h_gpu = gpu.encoder_hidden_f32(&enc_gpu).unwrap();
        assert!(max_abs_diff(&h_cpu, &h_gpu) < 1e-4);

        let prefix = [51, 52, 53, 56];
        let l_cpu = cpu.decode_logits(&enc_cpu, &prefix).unwrap();
        let l_gpu = gpu.decode_logits(&enc_gpu, &prefix).unwrap();
        let l_f16 = gpu_f16.decode_logits(&enc_f16, &prefix).unwrap();
        let l_bf16 = gpu_bf16.decode_logits(&enc_bf16, &prefix).unwrap();

        assert!(max_abs_diff(&l_cpu, &l_gpu) < 1e-4);
        assert!(max_abs_diff(&l_cpu, &l_f16) < 2e-2);
        assert!(max_abs_diff(&l_cpu, &l_bf16) < 5e-2);
    }
}
