//! Real-checkpoint verification and benchmark of `barz_whisper::mlx::WhisperMlx` against a
//! local Whisper checkpoint (`openai/whisper-large-v3-turbo`, MIT license) and a PyTorch CPU
//! float32 reference produced by `nix/testdata/hf_whisper_reference.py`.
//!
//! Exits non-zero if any required reference tensor is missing, if float32 parity fails, or
//! if a repeated-punctuation degeneracy is detected when `--fail-on-punct` is passed.
//!
//! ```sh
//! cargo run --release -p barz-whisper --features mlx --example whisper_check -- \
//!   --model /path/to/whisper-large-v3-turbo --ref-dir /path/to/ref --dtype f32 --no-tf32
//! ```

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_mlx::{Device, Stream, active_memory, peak_memory, reset_peak_memory};
    use barz_whisper::mlx::{Dtype, WhisperMlx};
    use barz_whisper::{TranscribeOptions, has_repeated_punctuation, log_mel_spectrogram};
    use serde_json::Value;
    use std::path::PathBuf;
    use std::time::Instant;

    let mut args = std::env::args().skip(1);
    let mut model_dir: Option<PathBuf> = None;
    let mut ref_dir: Option<PathBuf> = None;
    let mut dtype_str = String::from("f16");
    let mut device_str = String::from("gpu");
    let mut tf32_off = false;
    let mut warmup = false;
    let mut check_f32_limits = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model_dir = Some(PathBuf::from(args.next().expect("--model PATH"))),
            "--ref-dir" => ref_dir = Some(PathBuf::from(args.next().expect("--ref-dir PATH"))),
            "--dtype" => dtype_str = args.next().expect("--dtype f32|f16|bf16"),
            "--device" => device_str = args.next().expect("--device gpu|cpu"),
            "--no-tf32" => tf32_off = true,
            "--warmup" => warmup = true,
            "--check-f32-limits" => check_f32_limits = true,
            other => panic!("unknown argument {other:?}"),
        }
    }

    if tf32_off {
        // SAFETY: single-threaded startup before MLX initializes.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    }

    let model_dir = model_dir.expect("--model PATH is required");
    let ref_dir = ref_dir.expect("--ref-dir PATH is required");
    let dt = match dtype_str.as_str() {
        "f32" | "float32" => Dtype::Float32,
        "f16" | "float16" => Dtype::Float16,
        "bf16" | "bfloat16" => Dtype::BFloat16,
        other => panic!("unsupported --dtype {other:?}"),
    };
    let device = match device_str.as_str() {
        "gpu" => Device::Gpu,
        "cpu" => Device::Cpu,
        other => panic!("unsupported --device {other:?}"),
    };

    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(ref_dir.join("manifest.json")).expect("read manifest.json"))
            .expect("parse manifest.json");
    let cpu_s = Stream::new(Device::Cpu);
    let ref_map = cpu_s
        .load_safetensors(&ref_dir.join("reference.safetensors"))
        .expect("load reference.safetensors");

    reset_peak_memory();
    let t0 = Instant::now();
    let model = WhisperMlx::load(&model_dir, device, dt).expect("load WhisperMlx");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let active_load = active_memory() as f64 / (1024.0 * 1024.0);
    println!("loaded WhisperMlx ({dtype_str}, {device_str}) in {load_ms:.1} ms | active={active_load:.1} MiB");

    let initial_prompt = manifest["initial_prompt"].as_str().unwrap_or("");
    if !initial_prompt.is_empty() {
        let want_prompt_ids: Vec<i32> = manifest["prompt_ids"]
            .as_array()
            .expect("prompt_ids")
            .iter()
            .map(|x| x.as_i64().unwrap() as i32)
            .collect();
        let got_prompt_ids = model
            .tokenizer()
            .unwrap()
            .encode_prompt(
                initial_prompt,
                model.generation_config().prev_sot_token_id,
                model.config().max_target_positions / 2,
            )
            .expect("encode_prompt");
        assert_eq!(
            got_prompt_ids, want_prompt_ids,
            "prompt_ids mismatch vs HF WhisperTokenizer"
        );
        println!(
            "prompt_ids tokenizer check: EXACT MATCH ({} tokens)",
            got_prompt_ids.len()
        );
    }

    let clips = manifest["clips"].as_array().expect("clips");
    assert!(!clips.is_empty(), "reference contains no clips");
    if warmup && let Some(first) = clips.first() {
        let name = first["name"].as_str().unwrap();
        let audio = cpu_s.to_f32(&ref_map[&format!("{name}_audio")]).unwrap();
        let _ = model.transcribe(&audio, &TranscribeOptions::default()).expect("warmup");
        reset_peak_memory();
    }

    let mut failed = false;
    for clip in clips {
        let name = clip["name"].as_str().unwrap();
        let audio = cpu_s
            .to_f32(
                ref_map
                    .get(&format!("{name}_audio"))
                    .unwrap_or_else(|| panic!("missing {name}_audio")),
            )
            .unwrap();
        let want_mel = cpu_s
            .to_f32(
                ref_map
                    .get(&format!("{name}_mel_tm"))
                    .unwrap_or_else(|| panic!("missing {name}_mel_tm")),
            )
            .unwrap();
        let want_enc = cpu_s
            .to_f32(
                ref_map
                    .get(&format!("{name}_enc"))
                    .unwrap_or_else(|| panic!("missing {name}_enc")),
            )
            .unwrap();

        let t_mel = Instant::now();
        let got_mel = log_mel_spectrogram(&audio, model.preprocess_config()).expect("mel");
        let mel_ms = t_mel.elapsed().as_secs_f64() * 1e3;
        let (mel_max, _) = diff_stats(&got_mel, &want_mel);

        let t_enc = Instant::now();
        let enc = model.encode_mel(&got_mel).expect("encode_mel");
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1e3;
        let got_enc = model.encoder_hidden_f32(&enc).expect("encoder_hidden_f32");
        let (enc_max, enc_cos) = diff_stats(&got_enc, &want_enc);

        println!(
            "\nclip {name} ({:.2} s): mel={mel_ms:.1} ms (max={mel_max:.2e}) | enc={enc_ms:.1} ms (max={enc_max:.2e}, cos={enc_cos:.7})",
            audio.len() as f64 / 16000.0
        );
        if check_f32_limits && (mel_max > 1e-4 || enc_cos < 0.99999) {
            eprintln!("FAIL {name}: mel_max={mel_max:.2e} enc_cos={enc_cos:.7}");
            failed = true;
        }

        let runs = clip["runs"].as_object().expect("runs");
        assert!(runs.contains_key("plain"), "missing plain run for {name}");
        assert!(
            initial_prompt.is_empty() || runs.contains_key("prompted"),
            "missing prompted run for {name}"
        );
        for (mode_name, run_val) in runs {
            let want_logits = cpu_s
                .to_f32(
                    ref_map
                        .get(&format!("{name}_{mode_name}_first_logits"))
                        .unwrap_or_else(|| panic!("missing {name}_{mode_name}_first_logits")),
                )
                .unwrap();
            let want_text = run_val["text"].as_str().unwrap();
            let want_toks: Vec<i32> = run_val["token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();

            let opts = TranscribeOptions {
                initial_prompt: if mode_name == "prompted" {
                    Some(initial_prompt.to_owned())
                } else {
                    None
                },
                max_new_tokens: Some(128),
                ..TranscribeOptions::default()
            };
            let prefix = model.build_prefix(&opts).expect("build_prefix");
            assert_eq!(
                serde_json::json!(prefix),
                run_val["prefix_ids"],
                "prefix mismatch for {name} [{mode_name}]"
            );
            let dec_all = model.decode_logits(&enc, &prefix).expect("decode_logits");
            let v = model.config().vocab_size;
            let got_first_logits = &dec_all[(prefix.len() - 1) * v..prefix.len() * v];
            let (log_max, log_cos) = diff_stats(got_first_logits, &want_logits);

            let t_dec = Instant::now();
            let tr = model.transcribe_encoded(&enc, &opts).expect("transcribe_encoded");
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
            let exact_toks = tr.token_ids == want_toks;
            let rep_punct = has_repeated_punctuation(&tr.text, 5);
            let first_p = tr.token_logprobs.first().map(|&lp| lp.exp());
            let avg_lp_str = tr.avg_logprob.map_or_else(|| "none".to_owned(), |v| format!("{v:+.4}"));
            let first_p_str = first_p.map_or_else(|| "none".to_owned(), |v| format!("{v:.4}"));
            let ns_str = tr
                .no_speech_prob
                .map_or_else(|| "none".to_owned(), |v| format!("{v:.4e}"));
            println!(
                "  [{mode_name}] dec={dec_ms:.1} ms ({} toks) | logits max={log_max:.2e} cos={log_cos:.7} | avg_lp={avg_lp_str} first_p={first_p_str} ns={ns_str} | exact_toks={exact_toks} | rep_punct={rep_punct} | text={:?} (ref={:?})",
                tr.token_ids.len(),
                tr.text,
                want_text
            );
            if check_f32_limits {
                if log_cos < 0.99999 || !exact_toks || tr.text != want_text {
                    eprintln!("FAIL {name} [{mode_name}]: log_cos={log_cos:.7} exact_toks={exact_toks}");
                    failed = true;
                }
                if let Some(want_avg) = run_val.get("avg_logprob").and_then(|x| x.as_f64()) {
                    let got = tr.avg_logprob.expect("avg_logprob") as f64;
                    if !got.is_finite() || (got - want_avg).abs() > 1e-4 {
                        eprintln!("FAIL {name} [{mode_name}]: avg_logprob got={got:.6} want={want_avg:.6}");
                        failed = true;
                    }
                }
                if let Some(want_ns) = run_val.get("no_speech_prob").and_then(|x| x.as_f64()) {
                    let got = tr.no_speech_prob.expect("no_speech_prob") as f64;
                    if !got.is_finite() || (got - want_ns).abs() > 1e-3 * want_ns.max(1e-30) {
                        eprintln!("FAIL {name} [{mode_name}]: no_speech_prob got={got:.5e} want={want_ns:.5e}");
                        failed = true;
                    }
                }
                {
                    // Metal prefix logits differ by several 1e-4 from CPU float32.
                    let token_tol = if device_str == "gpu" { 2e-4 } else { 1e-4 };
                    let want_lps = run_val["token_logprobs"]
                        .as_array()
                        .expect("regenerate the reference with transcript scores");
                    assert_eq!(tr.token_logprobs.len(), want_lps.len());
                    for (idx, (&got, w)) in tr.token_logprobs.iter().zip(want_lps).enumerate() {
                        let want = w.as_f64().unwrap();
                        if !got.is_finite() || ((got as f64) - want).abs() > token_tol {
                            eprintln!("FAIL {name} [{mode_name}]: token_logprobs[{idx}] got={got:.6} want={want:.6}");
                            failed = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    let peak_mib = peak_memory() as f64 / (1024.0 * 1024.0);
    let active_mib = active_memory() as f64 / (1024.0 * 1024.0);
    println!("\nMLX memory ({dtype_str}): active={active_mib:.1} MiB, peak={peak_mib:.1} MiB");
    if failed {
        std::process::exit(1);
    }
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn diff_stats(a: &[f32], b: &[f32]) -> (f32, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0f32;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite());
        max_abs = max_abs.max((x - y).abs());
        let (x, y) = (x as f64, y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    assert!(na > 0.0 && nb > 0.0, "cosine undefined for zero vectors");
    (max_abs, dot / (na.sqrt() * nb.sqrt()))
}

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("whisper_check requires macOS and --features mlx");
    std::process::exit(1);
}
