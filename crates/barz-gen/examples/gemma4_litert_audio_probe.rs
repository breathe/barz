//! Benchmark and deciding-comparison probe for Gemma 4 E2B audio on LiteRT
//! (`docs/decisions.md`, 2026-12-29).
//!
//! Modes:
//! - Encoder memory & latency only (isolated process, pair with `/usr/bin/time -l`):
//!   `cargo run --release -p barz-gen --example gemma4_litert_audio_probe -- --mem-only [--gpu|--gpu-cpu] <bundle> <e2b-audio-ref>`
//! - Decoder perturbation sweep (`f32_rows` vs `mlx_f32_cpu`, synthetic `±eps` on `silence_zero`,
//!   and single-element perturbation; requires `--features mlx`):
//!   `cargo run --release -p barz-gen --example gemma4_litert_audio_probe -- --sensitivity-sweep [--gpu] <mlx-model-dir> <bundle> <e2b-audio-ref>`
//! - BF16 sensitivity comparison (`mlx_bf16_cpu` vs `f32_rows` through `BundleLm`; requires `--features mlx`):
//!   `cargo run --release -p barz-gen --example gemma4_litert_audio_probe -- [--gpu] --bf16-mlx-cpu <mlx-model-dir> <bundle> <e2b-audio-ref>`
//! - Candidate bundle comparison (272 post-prompt positions, speech WER, 14 no-speech probes):
//!   `cargo run --release -p barz-gen --example gemma4_litert_audio_probe -- [--gpu] [--audio-gpu-cpu|--audio-cpu] <base-bundle> <e2b-audio-ref> -- <candidate-bundle>...`

#[cfg(not(feature = "litert"))]
fn main() {
    eprintln!("gemma4_litert_audio_probe requires --features litert");
    std::process::exit(1);
}

#[cfg(feature = "litert")]
fn main() {
    probe::run();
}

#[cfg(feature = "litert")]
mod probe {
    use barz_gen::bundle::{BundleLm, Device, Options, VisionOptions};
    use barz_gen::causal_lm::{CausalLm, Input};
    use barz_gen::models::gemma4::audio::{self, AudioEncoder};
    use barz_gen::models::gemma4::image::{self, Rgb8, Vision};
    use barz_gen::models::gemma4::litert::audio::{AudioOptions, Gemma4Audio};
    use barz_gen::models::gemma4::litert::vision::Gemma4Vision;
    use barz_gen::models::gemma4::{AUDIO, IMAGE};
    use barz_gen::tokenizer::Tokenizer;
    use barz_litert::{Accelerators, EnvironmentOptions, LogSeverity};
    use barz_litertlm::Bundle;
    use serde_json::Value;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    const HIDDEN: usize = 1536;
    const STOP: [u32; 2] = [1, 106];
    const NEEDED_CLIPS: [&str; 10] = [
        "andrew_keen",
        "jim_stolze",
        "silence_zero",
        "quiet_tone",
        "chord_c_major",
        "noise_pink",
        "drums_groove",
        "ambient_pad",
        "chirp_sweep",
        "max_480000",
    ];

    struct ProcessedClip {
        clip: String,
        file: String,
        num_tokens: usize,
        embeddings: Vec<f32>,
    }

    struct ImageSpec {
        file: String,
        max_soft_tokens: usize,
    }

    struct GreedyRef {
        clip: String,
        prompt_ids: Vec<u32>,
        decoded: String,
    }

    struct NoSpeechRef {
        clip: String,
        prompt_id: String,
        prompt_ids: Vec<u32>,
    }

    struct Reference {
        name: String,
        clips: Vec<String>,
        images: Vec<ImageSpec>,
        ids: Vec<u32>,
        prompt_len: usize,
        top: Vec<Vec<(u32, f32)>>,
    }

    struct Data {
        dir: PathBuf,
        processed: Vec<ProcessedClip>,
        greedy: Vec<GreedyRef>,
        no_speech: Vec<NoSpeechRef>,
        references: Vec<Reference>,
    }

    fn quiet_env() -> EnvironmentOptions {
        EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        }
    }

    fn open_bundle(path: &Path) -> Bundle {
        let p = if path.is_dir() {
            path.join("model.litertlm")
        } else {
            path.to_path_buf()
        };
        Bundle::open(&p).unwrap_or_else(|e| panic!("open {}: {e}", p.display()))
    }

    fn read(dir: &Path, name: &str) -> Vec<u8> {
        std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    fn f32s(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }

    fn u32s(v: &Value) -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    }

    fn usize_of(v: &Value) -> usize {
        v.as_u64().unwrap() as usize
    }

    fn load_data(dir: &Path) -> Data {
        let index: Value = serde_json::from_slice(&read(dir, "index.json")).unwrap();
        let file = |v: &Value| read(dir, v.as_str().unwrap());
        let string = |v: &Value| v.as_str().unwrap().to_string();
        let processed = index["processed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| ProcessedClip {
                clip: string(&p["clip"]),
                file: string(&p["file"]),
                num_tokens: usize_of(&p["num_tokens"]),
                embeddings: f32s(&file(&p["embeddings"])),
            })
            .collect();
        let greedy = index["greedy"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| GreedyRef {
                clip: string(&g["clip"]),
                prompt_ids: u32s(&g["prompt_ids"]),
                decoded: string(&g["decoded"]),
            })
            .collect();
        let no_speech = index["no_speech"]
            .as_array()
            .unwrap()
            .iter()
            .map(|ns| NoSpeechRef {
                clip: string(&ns["clip"]),
                prompt_id: string(&ns["prompt_id"]),
                prompt_ids: u32s(&ns["prompt_ids"]),
            })
            .collect();
        let top_k = usize_of(&index["top_k"]);
        let references = index["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let ids = u32s(&r["ids"]);
                let raw = file(&r["top"]);
                assert_eq!(raw.len(), (ids.len() - 1) * top_k * 8);
                let top = raw
                    .chunks_exact(top_k * 8)
                    .map(|row| {
                        row.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|pair| {
                                (
                                    u32::from_le_bytes(pair[0..4].try_into().unwrap()),
                                    f32::from_le_bytes(pair[4..8].try_into().unwrap()),
                                )
                            })
                            .collect()
                    })
                    .collect();
                Reference {
                    name: string(&r["name"]),
                    clips: r["clips"].as_array().unwrap().iter().map(string).collect(),
                    images: r["images"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|img| ImageSpec {
                            file: string(&img["file"]),
                            max_soft_tokens: usize_of(&img["max_soft_tokens"]),
                        })
                        .collect(),
                    ids,
                    prompt_len: usize_of(&r["prompt_len"]),
                    top,
                }
            })
            .collect();
        Data {
            dir: dir.to_path_buf(),
            processed,
            greedy,
            no_speech,
            references,
        }
    }

    fn decode_png(path: &Path) -> (usize, usize, Vec<u8>) {
        let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let mut reader = png::Decoder::new(file).read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        assert_eq!(info.color_type, png::ColorType::Rgb);
        (
            info.width as usize,
            info.height as usize,
            buf[..info.buffer_size()].to_vec(),
        )
    }

    fn log_softmax_all(logits: &[f32]) -> (Vec<f64>, u32) {
        let mut max = f64::NEG_INFINITY;
        let mut argmax = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            let vf = v as f64;
            if vf > max {
                max = vf;
                argmax = i;
            }
        }
        let sum: f64 = logits.iter().map(|&v| (v as f64 - max).exp()).sum();
        let lse = max + sum.ln();
        let lp = logits.iter().map(|&v| v as f64 - lse).collect();
        (lp, argmax as u32)
    }

    fn kl_full(p_logits: &[f32], q_logits: &[f32]) -> f64 {
        let (lp, _) = log_softmax_all(p_logits);
        let (lq, _) = log_softmax_all(q_logits);
        lp.iter()
            .zip(&lq)
            .map(|(&a, &b)| {
                let p = a.exp();
                if p > 0.0 { p * (a - b) } else { 0.0 }
            })
            .sum::<f64>()
            .max(0.0)
    }

    fn kl_against_ref(top: &[(u32, f32)], cand_logits: &[f32]) -> (bool, f64) {
        let (cand_lp, cand_top1) = log_softmax_all(cand_logits);
        let ref_top1 = top[0].0;
        let mut kl = 0.0f64;
        let mut p_sum = 0.0f64;
        let mut q_sum = 0.0f64;
        for &(id, ref_lp) in top {
            let p = (ref_lp as f64).exp();
            let q_lp = cand_lp[id as usize];
            p_sum += p;
            q_sum += q_lp.exp();
            kl += p * (ref_lp as f64 - q_lp);
        }
        let p_rem = (1.0 - p_sum).max(0.0);
        let q_rem = (1.0 - q_sum).max(1e-30);
        if p_rem > 1e-12 {
            kl += p_rem * (p_rem.ln() - q_rem.ln());
        }
        (cand_top1 == ref_top1, kl.max(0.0))
    }

    fn normalize_words(text: &str) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect()
    }

    fn wer(reference: &str, hypothesis: &str) -> f64 {
        let r = normalize_words(reference);
        let h = normalize_words(hypothesis);
        if r.is_empty() {
            return if h.is_empty() { 0.0 } else { 1.0 };
        }
        let mut dp = vec![vec![0usize; h.len() + 1]; r.len() + 1];
        for (i, row) in dp.iter_mut().enumerate() {
            row[0] = i;
        }
        for (j, cell) in dp[0].iter_mut().enumerate() {
            *cell = j;
        }
        for i in 1..=r.len() {
            for j in 1..=h.len() {
                let cost = usize::from(r[i - 1] != h[j - 1]);
                dp[i][j] = (dp[i - 1][j] + 1).min(dp[i][j - 1] + 1).min(dp[i - 1][j - 1] + cost);
            }
        }
        dp[r.len()][h.len()] as f64 / r.len() as f64
    }

    fn build_inputs(ids: &[u32], audio_clips: &[&[Arc<[f32]>]], images: &[&[Arc<[f32]>]]) -> Vec<Input> {
        let mut out = Vec::with_capacity(ids.len());
        let (mut a_idx, mut a_row) = (0usize, 0usize);
        let (mut i_idx, mut i_row) = (0usize, 0usize);
        for &id in ids {
            if id == AUDIO {
                while a_idx < audio_clips.len() && a_row >= audio_clips[a_idx].len() {
                    a_idx += 1;
                    a_row = 0;
                }
                out.push(Input::CausalEmbedding(audio_clips[a_idx][a_row].clone()));
                a_row += 1;
            } else if id == IMAGE {
                while i_idx < images.len() && i_row >= images[i_idx].len() {
                    i_idx += 1;
                    i_row = 0;
                }
                out.push(Input::Embedding(images[i_idx][i_row].clone(), None));
                i_row += 1;
            } else {
                out.push(Input::Token(id));
            }
        }
        out
    }

    fn collect_post_prompt_logits(lm: &mut BundleLm, inputs: &[Input], prompt_len: usize) -> Vec<Vec<f32>> {
        lm.truncate(0).unwrap();
        if prompt_len > 1 {
            lm.prefill_inputs(&inputs[..prompt_len - 1]).unwrap();
        }
        let mut out = Vec::with_capacity(inputs.len() - prompt_len);
        for inp in &inputs[prompt_len - 1..inputs.len() - 1] {
            out.push(lm.decode_input(inp).unwrap().to_vec());
        }
        out
    }

    fn greedy_decode(lm: &mut BundleLm, tokenizer: &Tokenizer, prompt: &[Input], max_tokens: usize) -> String {
        lm.truncate(0).unwrap();
        if prompt.len() > 1 {
            lm.prefill_inputs(&prompt[..prompt.len() - 1]).unwrap();
        }
        let mut logits = lm.decode_input(prompt.last().unwrap()).unwrap().to_vec();
        let mut generated = Vec::new();
        for _ in 0..max_tokens {
            let (_, next) = log_softmax_all(&logits);
            if STOP.contains(&next) {
                break;
            }
            generated.push(next);
            logits = lm.decode_input(&Input::Token(next)).unwrap().to_vec();
        }
        tokenizer.decode(&generated).unwrap().trim().to_string()
    }

    fn f32_rows_map(data: &Data) -> HashMap<String, Vec<Arc<[f32]>>> {
        let mut map = HashMap::new();
        for p in &data.processed {
            if !NEEDED_CLIPS.contains(&p.clip.as_str()) {
                continue;
            }
            let rows: Vec<Arc<[f32]>> = p
                .embeddings
                .as_chunks::<HIDDEN>()
                .0
                .iter()
                .map(|r| Arc::from(r.as_slice()))
                .collect();
            assert_eq!(rows.len(), p.num_tokens);
            map.insert(p.clip.clone(), rows);
        }
        map
    }

    fn embed_images(bundle: &Bundle, data: &Data, on_gpu: bool) -> HashMap<(String, usize), Vec<Arc<[f32]>>> {
        let mut vision = Gemma4Vision::load(
            bundle,
            VisionOptions {
                accelerators: if on_gpu { Accelerators::GPU } else { Accelerators::CPU },
                environment: quiet_env(),
                ..VisionOptions::default()
            },
        )
        .unwrap();
        let mut cache = HashMap::new();
        for r in &data.references {
            for img in &r.images {
                cache.entry((img.file.clone(), img.max_soft_tokens)).or_insert_with(|| {
                    let (w, h, rgb) = decode_png(&data.dir.join(&img.file));
                    let patches = image::preprocess(
                        Rgb8 {
                            width: w,
                            height: h,
                            pixels: &rgb,
                        },
                        img.max_soft_tokens,
                    )
                    .unwrap();
                    vision.embed(&patches).unwrap()
                });
            }
        }
        cache
    }

    fn score_candidate(
        label: &str,
        lm: &mut BundleLm,
        tokenizer: &Tokenizer,
        data: &Data,
        image_cache: &HashMap<(String, usize), Vec<Arc<[f32]>>>,
        f32_audio: &HashMap<String, Vec<Arc<[f32]>>>,
        cand_audio: &HashMap<String, Vec<Arc<[f32]>>>,
    ) {
        println!("\n=== Candidate: {label} ===");
        let (mut tot_n, mut tot_agree, mut tot_kl, mut tot_hf_t1, mut tot_hf_kl) = (0usize, 0usize, 0.0, 0usize, 0.0);
        let (mut worst_name, mut worst_kl) = (String::new(), 0.0f64);
        for r in &data.references {
            let imgs: Vec<&[Arc<[f32]>]> = r
                .images
                .iter()
                .map(|im| image_cache[&(im.file.clone(), im.max_soft_tokens)].as_slice())
                .collect();
            let f32_clips: Vec<&[Arc<[f32]>]> = r.clips.iter().map(|c| f32_audio[c].as_slice()).collect();
            let cand_clips: Vec<&[Arc<[f32]>]> = r.clips.iter().map(|c| cand_audio[c].as_slice()).collect();
            let base_logits = collect_post_prompt_logits(lm, &build_inputs(&r.ids, &f32_clips, &imgs), r.prompt_len);
            let cand_logits = collect_post_prompt_logits(lm, &build_inputs(&r.ids, &cand_clips, &imgs), r.prompt_len);
            let (mut agree, mut kl_sum, mut hf_t1, mut hf_kl) = (0usize, 0.0, 0usize, 0.0);
            for (i, (bl, cl)) in base_logits.iter().zip(&cand_logits).enumerate() {
                let (_, tb) = log_softmax_all(bl);
                let (_, tc) = log_softmax_all(cl);
                agree += usize::from(tb == tc);
                kl_sum += kl_full(bl, cl);
                let (ok, kh) = kl_against_ref(&r.top[r.prompt_len - 1 + i], cl);
                hf_t1 += usize::from(ok);
                hf_kl += kh;
            }
            let n = base_logits.len();
            let mean_k = kl_sum / n as f64;
            if mean_k > worst_kl {
                worst_kl = mean_k;
                worst_name = r.name.clone();
            }
            println!(
                "  {:18}: pos={:3} agree={:.4} mean_kl={mean_k:.5} | vs_hf top1={:.4} kl={:.5}",
                r.name,
                n,
                agree as f64 / n as f64,
                hf_t1 as f64 / n as f64,
                hf_kl / n as f64
            );
            tot_n += n;
            tot_agree += agree;
            tot_kl += kl_sum;
            tot_hf_t1 += hf_t1;
            tot_hf_kl += hf_kl;
        }
        println!(
            "  TOTAL ({tot_n} pos): agree={:.4} mean_kl={:.5} worst={worst_name} ({worst_kl:.5}) | vs_hf top1={:.4} kl={:.5}",
            tot_agree as f64 / tot_n as f64,
            tot_kl / tot_n as f64,
            tot_hf_t1 as f64 / tot_n as f64,
            tot_hf_kl / tot_n as f64
        );

        for g in &data.greedy {
            let base_txt = greedy_decode(
                lm,
                tokenizer,
                &build_inputs(&g.prompt_ids, &[f32_audio[&g.clip].as_slice()], &[]),
                96,
            );
            let cand_txt = greedy_decode(
                lm,
                tokenizer,
                &build_inputs(&g.prompt_ids, &[cand_audio[&g.clip].as_slice()], &[]),
                96,
            );
            println!(
                "  speech {:12}: f32_wer={:.4} cand_wer={:.4} | cand={cand_txt:?}",
                g.clip,
                wer(&g.decoded, &base_txt),
                wer(&g.decoded, &cand_txt)
            );
        }
        for ns in &data.no_speech {
            let cand_txt = greedy_decode(
                lm,
                tokenizer,
                &build_inputs(&ns.prompt_ids, &[cand_audio[&ns.clip].as_slice()], &[]),
                48,
            );
            println!("  no_speech {:14} [{:17}]: {cand_txt:?}", ns.clip, ns.prompt_id);
        }
    }

    fn run_mem_only(bundle_path: &Path, ref_dir: &Path, acc: Accelerators) {
        let m0 = barz_testing::memory();
        let data = load_data(ref_dir);
        let p_3s = data.processed.iter().find(|p| p.clip == "jim_stolze").unwrap();
        let p_30s = data.processed.iter().find(|p| p.clip == "max_480000").unwrap();
        let wav_3s = audio::read_wav_file(&data.dir.join("clips").join(&p_3s.file)).unwrap();
        let wav_30s = audio::read_wav_file(&data.dir.join("clips").join(&p_30s.file)).unwrap();

        let bundle = open_bundle(bundle_path);
        let t0 = Instant::now();
        let mut enc = Gemma4Audio::load(
            &bundle,
            AudioOptions {
                accelerators: acc,
                environment: quiet_env(),
                ..AudioOptions::default()
            },
        )
        .unwrap();
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let m_load = barz_testing::memory();

        let t1 = Instant::now();
        let r_3s = enc.embed_samples(&wav_3s).unwrap();
        let cold_3s = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = Instant::now();
        let _ = enc.embed_samples(&wav_3s).unwrap();
        let warm_3s = t2.elapsed().as_secs_f64() * 1e3;
        let t3 = Instant::now();
        let r_30s = enc.embed_samples(&wav_30s).unwrap();
        let warm_30s = t3.elapsed().as_secs_f64() * 1e3;
        let m_end = barz_testing::memory();

        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        println!(
            "mem-only ({acc:?}): load={load_ms:.1}ms 3s_cold={cold_3s:.1}ms ({} tok) 3s_warm={warm_3s:.1}ms 30s_warm={warm_30s:.1}ms ({} tok)",
            r_3s.len(),
            r_30s.len()
        );
        println!(
            "  footprint: before={:.1} MiB after_load={:.1} MiB after_run={:.1} MiB peak={:.1} MiB",
            mib(m0.now),
            mib(m_load.now),
            mib(m_end.now),
            mib(m_end.peak)
        );
    }

    #[cfg(all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    ))]
    fn run_mlx_mode(mode: &str, on_gpu: bool, mlx_dir: &Path, bundle_path: &Path, ref_dir: &Path) {
        use barz_gen::models::gemma4::mlx::Weights;
        use barz_gen::models::gemma4::mlx::audio::Gemma4MlxAudio;
        use barz_mlx::Device as MlxDevice;

        let data = load_data(ref_dir);
        let bundle = open_bundle(bundle_path);
        let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
        let f32_audio = f32_rows_map(&data);

        if mode == "--bf16-mlx-cpu" {
            let image_cache = embed_images(&bundle, &data, on_gpu);
            let mut mlx_enc = Gemma4MlxAudio::load_with(mlx_dir, MlxDevice::Cpu, Weights::Stored).unwrap();
            let mut cand_audio = HashMap::new();
            for p in &data.processed {
                if !NEEDED_CLIPS.contains(&p.clip.as_str()) {
                    continue;
                }
                let wav = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
                cand_audio.insert(p.clip.clone(), mlx_enc.embed_samples(&wav).unwrap());
            }
            drop(mlx_enc);
            let mut lm = BundleLm::load(
                &bundle,
                Options {
                    max_positions: 2048,
                    device: if on_gpu { Device::Gpu } else { Device::Cpu },
                    environment: quiet_env(),
                    ..Options::default()
                },
            )
            .unwrap();
            score_candidate(
                "mlx_bf16_cpu",
                &mut lm,
                &tokenizer,
                &data,
                &image_cache,
                &f32_audio,
                &cand_audio,
            );
            return;
        }

        // --sensitivity-sweep
        let mut mlx_f32 = Gemma4MlxAudio::load_with(mlx_dir, MlxDevice::Cpu, Weights::Float32).unwrap();
        let mut lm = BundleLm::load(
            &bundle,
            Options {
                max_positions: 2048,
                device: if on_gpu { Device::Gpu } else { Device::Cpu },
                environment: quiet_env(),
                ..Options::default()
            },
        )
        .unwrap();
        let dev = if on_gpu { "GPU" } else { "CPU" };
        println!("=== Sensitivity sweep ({dev}) ===");
        for name in ["andrew_keen", "jim_stolze", "silence_zero", "quiet_tone"] {
            let r = data.references.iter().find(|r| r.name == name).unwrap();
            let p = data.processed.iter().find(|p| p.clip == name).unwrap();
            let wav = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
            let mlx_rows = mlx_f32.embed_samples(&wav).unwrap();
            let base =
                collect_post_prompt_logits(&mut lm, &build_inputs(&r.ids, &[&f32_audio[name]], &[]), r.prompt_len);
            let cand = collect_post_prompt_logits(&mut lm, &build_inputs(&r.ids, &[&mlx_rows], &[]), r.prompt_len);
            let mut kl_sum = 0.0;
            let mut max_diff = 0.0f32;
            for (bl, cl) in base.iter().zip(&cand) {
                kl_sum += kl_full(bl, cl);
                for (&a, &b) in bl.iter().zip(cl) {
                    max_diff = max_diff.max((a - b).abs());
                }
            }
            println!(
                "  f32_rows vs mlx_f32_cpu {:14}: mean_kl={:.6} max_logit_diff={max_diff:.6}",
                name,
                kl_sum / base.len() as f64
            );
        }

        let r_sil = data.references.iter().find(|r| r.name == "silence_zero").unwrap();
        let base_sil = collect_post_prompt_logits(
            &mut lm,
            &build_inputs(&r_sil.ids, &[&f32_audio["silence_zero"]], &[]),
            r_sil.prompt_len,
        );
        for &eps in &[0.0f32, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3] {
            let pert: Vec<Arc<[f32]>> = f32_audio["silence_zero"]
                .iter()
                .enumerate()
                .map(|(ri, row)| {
                    let v: Vec<f32> = row
                        .iter()
                        .enumerate()
                        .map(|(ci, &x)| {
                            let sign = if (ri + ci).is_multiple_of(2) { 1.0 } else { -1.0 };
                            x + sign * eps
                        })
                        .collect();
                    Arc::from(v)
                })
                .collect();
            let cand = collect_post_prompt_logits(&mut lm, &build_inputs(&r_sil.ids, &[&pert], &[]), r_sil.prompt_len);
            let mut kl_sum = 0.0;
            let mut max_diff = 0.0f32;
            for (bl, cl) in base_sil.iter().zip(&cand) {
                kl_sum += kl_full(bl, cl);
                for (&a, &b) in bl.iter().zip(cl) {
                    max_diff = max_diff.max((a - b).abs());
                }
            }
            println!(
                "  silence_zero +/- eps={eps:.0e}: mean_kl={:.6} max_logit_diff={max_diff:.6}",
                kl_sum / base_sil.len() as f64
            );
        }
    }

    #[cfg(not(all(
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )))]
    fn run_mlx_mode(mode: &str, _on_gpu: bool, _mlx_dir: &Path, _bundle_path: &Path, _ref_dir: &Path) {
        eprintln!("{mode} requires --features mlx");
        std::process::exit(1);
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
            eprintln!("usage: see module doc in gemma4_litert_audio_probe.rs");
            std::process::exit(2);
        }

        if args[0] == "--mem-only" {
            let mut idx = 1;
            let mut acc = Accelerators::CPU;
            while idx < args.len() && args[idx].starts_with("--") {
                match args[idx].as_str() {
                    "--gpu" => acc = Accelerators::GPU,
                    "--gpu-cpu" => acc = Accelerators::GPU | Accelerators::CPU,
                    other => panic!("unknown flag {other}"),
                }
                idx += 1;
            }
            assert_eq!(args.len() - idx, 2, "expected <bundle> <e2b-audio-ref>");
            run_mem_only(Path::new(&args[idx]), Path::new(&args[idx + 1]), acc);
            return;
        }

        let mut on_gpu = false;
        let mut audio_acc: Option<Accelerators> = None;
        let mut mlx_mode: Option<&str> = None;
        let mut pos = Vec::new();
        let mut cands = Vec::new();
        let mut after_sep = false;
        for a in &args {
            if a == "--" {
                after_sep = true;
                continue;
            }
            if after_sep {
                cands.push(PathBuf::from(a));
                continue;
            }
            match a.as_str() {
                "--gpu" => on_gpu = true,
                "--audio-gpu-cpu" => audio_acc = Some(Accelerators::GPU | Accelerators::CPU),
                "--audio-cpu" => audio_acc = Some(Accelerators::CPU),
                "--sensitivity-sweep" => mlx_mode = Some("--sensitivity-sweep"),
                "--bf16-mlx-cpu" => mlx_mode = Some("--bf16-mlx-cpu"),
                other if other.starts_with("--") => panic!("unknown flag {other}"),
                _ => pos.push(PathBuf::from(a)),
            }
        }

        if let Some(mode) = mlx_mode {
            assert_eq!(pos.len(), 3, "expected <mlx-model-dir> <bundle> <e2b-audio-ref>");
            run_mlx_mode(mode, on_gpu, &pos[0], &pos[1], &pos[2]);
            return;
        }

        assert_eq!(pos.len(), 2, "expected <base-bundle> <e2b-audio-ref> -- <candidate>...");
        assert!(!cands.is_empty(), "expected at least one candidate after --");
        let base_bundle = open_bundle(&pos[0]);
        let data = load_data(&pos[1]);
        let tokenizer = Tokenizer::from_bundle(&base_bundle).unwrap();
        let image_cache = embed_images(&base_bundle, &data, on_gpu);
        let f32_audio = f32_rows_map(&data);
        let enc_acc = audio_acc.unwrap_or(if on_gpu {
            Accelerators::GPU | Accelerators::CPU
        } else {
            Accelerators::CPU
        });

        let mut lm = BundleLm::load(
            &base_bundle,
            Options {
                max_positions: 2048,
                device: if on_gpu { Device::Gpu } else { Device::Cpu },
                environment: quiet_env(),
                ..Options::default()
            },
        )
        .unwrap();

        for cand_path in &cands {
            let cand_bundle = open_bundle(cand_path);
            let mut enc = Gemma4Audio::load(
                &cand_bundle,
                AudioOptions {
                    accelerators: enc_acc,
                    environment: quiet_env(),
                    ..AudioOptions::default()
                },
            )
            .unwrap();
            let mut cand_audio = HashMap::new();
            for p in &data.processed {
                if !NEEDED_CLIPS.contains(&p.clip.as_str()) {
                    continue;
                }
                let wav = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
                cand_audio.insert(p.clip.clone(), enc.embed_samples(&wav).unwrap());
            }
            drop(enc);
            score_candidate(
                &cand_path.display().to_string(),
                &mut lm,
                &tokenizer,
                &data,
                &image_cache,
                &f32_audio,
                &cand_audio,
            );
        }
    }
}
