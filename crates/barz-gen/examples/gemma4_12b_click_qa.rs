//! Frozen 24-click Q&A parity and DINOv3-size benchmark for native barz Gemma 4 12B on MLX.
//!
//! Runs Arm `(a)` (marked full still with bright green crosshair `[40, 255, 80]`) against an
//! external `click_qa_cases.json` + frames directory (kept outside Git), scores each answer
//! with the frozen strict word-boundary rubric and moved-marker pair count, optionally compares
//! case-by-case against an `mlx-vlm` baseline JSONL, and reports MLX memory and latencies.
//!
//! ```sh
//! cargo run --release -p barz-gen --example gemma4_12b_click_qa -- \
//!   --model MODEL_DIR --cases click_qa_cases.json --frames click_qa_frames \
//!   [--baseline click_qa_gemma4_12b_mlx8.jsonl] [--budget 280] [--dino-input-size]
//! ```
//!
//! macOS only.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_gen::causal_lm::CausalLm;
    use barz_gen::chat::{Content, Conversation, Message, Part, Role};
    use barz_gen::models::gemma4;
    use barz_gen::models::gemma4::image::{self, Rgb8, Vision};
    use barz_gen::models::gemma4::mlx::vision::Gemma4MlxVision;
    use barz_gen::models::gemma4::mlx::{Device, Gemma4Mlx, Options, Weights};
    use barz_gen::sampler::{Sampler, SamplerState};
    use barz_gen::session::Session;
    use barz_gen::tokenizer::Tokenizer;
    use serde_json::{Map, Value};
    use std::collections::BTreeMap;
    use std::fs::{self, File};
    use std::io::{BufRead, BufReader};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    fn flag(args: &[String], name: &str) -> Option<String> {
        args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
    }

    fn has_flag(args: &[String], name: &str) -> bool {
        args.iter().any(|a| a == name)
    }

    fn decode_png_rgb(path: &Path) -> (usize, usize, Vec<u8>) {
        let file = BufReader::new(File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())));
        let mut decoder = png::Decoder::new(file);
        decoder.set_transformations(png::Transformations::STRIP_16 | png::Transformations::ALPHA);
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        let bytes = &buf[..info.buffer_size()];
        let rgb = match info.color_type {
            png::ColorType::Rgb => bytes.to_vec(),
            png::ColorType::Rgba => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect(),
            png::ColorType::Grayscale => bytes.iter().flat_map(|&g| [g, g, g]).collect(),
            other => panic!("{}: unsupported color type {other:?}", path.display()),
        };
        (info.width as usize, info.height as usize, rgb)
    }

    /// Exact aspect-preserving DINOv3 target size (`TARGET_PATCHES = 1024`, `patch_size = 16`,
    /// matching `apps/mirror/core/src/state.rs::target_pixel_size`, e.g. `688×384` for 16:9).
    fn dino_target_size(src_h: usize, src_w: usize) -> (usize, usize) {
        let aspect = src_w as f64 / src_h as f64;
        let target = 1024.0;
        let base_hp = ((target / aspect).sqrt().round() as isize).max(1);
        let mut best = (1usize, 1usize);
        let mut best_cost = f64::INFINITY;
        for dhp in -1..=1 {
            let hp = (base_hp + dhp).max(1) as usize;
            let ideal_wp = (hp as f64 * aspect).round() as isize;
            for dwp in -1..=1 {
                let wp = (ideal_wp + dwp).max(1) as usize;
                let count_err = ((hp * wp) as f64 - target).abs() / target;
                let aspect_err = ((wp as f64 / hp as f64) - aspect).abs() / aspect;
                let cost = 2.0 * aspect_err + count_err;
                if cost < best_cost {
                    best_cost = cost;
                    best = (hp, wp);
                }
            }
        }
        (best.0 * 16, best.1 * 16)
    }

    /// Exact bright green circle + crosshair (`[40, 255, 80]`) matching `draw_click_marker`.
    fn draw_click_marker(rgb: &[u8], w: usize, h: usize, u: f32, v: f32) -> Vec<u8> {
        let mut out = rgb.to_vec();
        let cx = (u * w as f32).round() as isize;
        let cy = (v * h as f32).round() as isize;
        let radius = (w.min(h) as f32 * 0.045).clamp(8.0, 28.0) as isize;
        let mut paint = |x: isize, y: isize, col: [u8; 3]| {
            if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                let i = ((y as usize) * w + (x as usize)) * 3;
                out[i] = col[0];
                out[i + 1] = col[1];
                out[i + 2] = col[2];
            }
        };
        for dy in -(radius + 3)..=(radius + 3) {
            for dx in -(radius + 3)..=(radius + 3) {
                let d = ((dx * dx + dy * dy) as f32).sqrt();
                let on_ring = (d - radius as f32).abs() <= 1.8;
                let on_cross = (dx.abs() <= 1 && dy.abs() <= radius + 2 && dy.abs() >= 3)
                    || (dy.abs() <= 1 && dx.abs() <= radius + 2 && dx.abs() >= 3);
                if on_ring || on_cross {
                    paint(cx + dx, cy + dy, [40, 255, 80]);
                }
            }
        }
        out
    }

    /// Whole-word matcher identical to `apps/mirror/core/src/program.rs::contains_term`.
    fn contains_term(text: &str, term: &str) -> bool {
        let norm = |s: &str| -> Vec<String> {
            s.to_lowercase()
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(str::to_string)
                .collect()
        };
        let hay = norm(text);
        let needle = norm(term);
        if needle.is_empty() || needle.len() > hay.len() {
            return false;
        }
        hay.windows(needle.len()).any(|w| w == needle.as_slice())
    }

    fn eval_strict(ans: &str, cs: &Value) -> (bool, bool, bool) {
        let acc = cs["accepted_names"]
            .as_array()
            .is_some_and(|arr| arr.iter().filter_map(Value::as_str).any(|t| contains_term(ans, t)));
        let wrg = cs["wrong_names"]
            .as_array()
            .is_some_and(|arr| arr.iter().filter_map(Value::as_str).any(|t| contains_term(ans, t)));
        (acc && !wrg, acc, wrg)
    }

    fn percentile(sorted: &[f64], p: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_dir = PathBuf::from(flag(&args, "--model").expect("missing --model"));
    let cases_path = PathBuf::from(flag(&args, "--cases").expect("missing --cases"));
    let frames_dir = PathBuf::from(flag(&args, "--frames").expect("missing --frames"));
    let baseline_path = flag(&args, "--baseline").map(PathBuf::from);
    let budget: usize = flag(&args, "--budget").and_then(|s| s.parse().ok()).unwrap_or(280);
    let dino_size = has_flag(&args, "--dino-input-size");

    let spec: Value = serde_json::from_str(&fs::read_to_string(&cases_path).unwrap()).unwrap();
    let prompt_text = spec["prompt"].as_str().unwrap();
    let clicks = spec["clicks"].as_array().unwrap();
    let paired = spec["paired_stills"].as_array().unwrap();

    // Load optional baseline JSONL (`arm_a_answer` per click id).
    let mut baseline_answers: BTreeMap<String, String> = BTreeMap::new();
    if let Some(ref bp) = baseline_path {
        let reader = BufReader::new(File::open(bp).unwrap());
        for line in reader.lines() {
            let line = line.unwrap();
            if line.trim().is_empty() {
                continue;
            }
            let rec: Value = serde_json::from_str(&line).unwrap();
            if rec["record_type"].as_str() == Some("click_qa")
                && let (Some(id), Some(ans)) = (rec["id"].as_str(), rec["arm_a_answer"].as_str())
            {
                baseline_answers.insert(id.to_string(), ans.to_string());
            }
        }
    }

    barz_mlx::reset_peak_memory();
    let t_load = Instant::now();
    let render_options = gemma4::RenderOptions::from_dir(&model_dir).unwrap();
    let tokenizer = Tokenizer::from_hf_json(&fs::read(model_dir.join("tokenizer.json")).unwrap()).unwrap();
    let mut vision = Gemma4MlxVision::load(&model_dir, Device::Gpu, Weights::Stored).unwrap();
    let lm = Gemma4Mlx::load(
        &model_dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 2048,
        },
    )
    .unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let active_after_load = barz_mlx::active_memory() as f64 / (1024.0 * 1024.0);
    let peak_after_load = barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0);
    println!(
        "Loaded 12B 8-bit in {load_ms:.1} ms | MLX active={active_after_load:.1} MiB, peak={peak_after_load:.1} MiB | budget={budget}, dino_input_size={dino_size}, close_empty_thought={}",
        render_options.close_empty_thought
    );

    let mut session = Session::new(lm).unwrap();
    let mut strict_hits = 0usize;
    let mut acc_hits = 0usize;
    let mut wrong_hits = 0usize;
    let mut results: Map<String, Value> = Map::new();
    let mut latencies_ms: Vec<f64> = Vec::new();
    let mut vision_ms_list: Vec<f64> = Vec::new();
    let mut prefill_decode_ms_list: Vec<f64> = Vec::new();
    let mut diffs: Vec<String> = Vec::new();

    // Warm up one dummy pass? No, measure every click cleanly (and report both all-24 and warm 2..24).
    for (idx, cs) in clicks.iter().enumerate() {
        let id = cs["id"].as_str().unwrap();
        let img_name = cs["image"].as_str().unwrap();
        let u = cs["click_uv"][0].as_f64().unwrap() as f32;
        let v = cs["click_uv"][1].as_f64().unwrap() as f32;
        let (src_w, src_h, src_rgb) = decode_png_rgb(&frames_dir.join(img_name));
        let (work_w, work_h, work_rgb) = if dino_size {
            let (dh, dw) = dino_target_size(src_h, src_w);
            let resized = image::resize(
                Rgb8 {
                    width: src_w,
                    height: src_h,
                    pixels: &src_rgb,
                },
                dh,
                dw,
            );
            (dw, dh, resized)
        } else {
            (src_w, src_h, src_rgb)
        };
        let marked = draw_click_marker(&work_rgb, work_w, work_h, u, v);

        let t0 = Instant::now();
        let patches = image::preprocess(
            Rgb8 {
                width: work_w,
                height: work_h,
                pixels: &marked,
            },
            budget,
        )
        .unwrap();
        let rows = vision.embed(&patches).unwrap();
        let vis_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut msg = Message::text(Role::User, "");
        msg.content = Content::Parts(vec![Part::Image, Part::Text(prompt_text.into())]);
        let rendered = gemma4::render_with_options(
            &Conversation {
                messages: vec![msg],
                add_generation_prompt: true,
                ..Conversation::default()
            },
            render_options,
        )
        .unwrap();
        let prompt = gemma4::expand_images(&tokenizer.encode(&rendered), &[rows]).unwrap();
        // Stateless single-turn description: clear KV cache before and after.
        session.lm().position();
        let mut sampler = SamplerState::new(Sampler::Greedy);
        let (out_tokens, _) = session
            .generate(&prompt, 48, &[1, 106], &mut sampler, |_| true)
            .unwrap();
        // Trim stop token if present.
        let body: Vec<u32> = out_tokens.into_iter().take_while(|&t| t != 1 && t != 106).collect();
        let raw_answer = tokenizer.decode(&body).unwrap_or_default();
        let parsed = gemma4::parse_response(&raw_answer).unwrap_or_default();
        let answer = parsed.content.trim().to_string();
        let lm_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let (ok, acc, wrg) = eval_strict(&answer, cs);
        strict_hits += usize::from(ok);
        acc_hits += usize::from(acc);
        wrong_hits += usize::from(wrg);
        latencies_ms.push(total_ms);
        vision_ms_list.push(vis_ms);
        prefill_decode_ms_list.push(lm_ms);
        results.insert(id.to_string(), serde_json::json!({"ok": ok, "answer": answer}));

        let mut base_note = String::new();
        if let Some(base_ans) = baseline_answers.get(id) {
            let (base_ok, _, _) = eval_strict(base_ans, cs);
            if base_ok != ok {
                let tag = if ok { "GAIN" } else { "LOSS" };
                let line = format!(
                    "  DIFF [{tag}] {id}: barz={} ({answer:?}) vs mlx-vlm={} ({base_ans:?})",
                    if ok { "OK" } else { "NO" },
                    if base_ok { "OK" } else { "NO" }
                );
                diffs.push(line);
                base_note = format!(" [DIFF vs mlx-vlm={base_ans:?}]");
            }
        }
        println!(
            "{:>2}/{} {:<22} [{:<13}] ({}x{}->{:>3}tok) {:>5.1}ms (vis {:>4.1} + lm {:>5.1}) {} {:?}{}",
            idx + 1,
            clicks.len(),
            id,
            cs["category"].as_str().unwrap(),
            work_w,
            work_h,
            patches.soft_tokens,
            total_ms,
            vis_ms,
            lm_ms,
            if ok { "OK" } else { "NO" },
            answer,
            base_note
        );

        // Reset session cleanly so each click is truly stateless.
        let mut lm = session.into_lm();
        lm.truncate(0).unwrap();
        session = Session::new(lm).unwrap();
    }

    let mut pairs_ok = 0usize;
    for p in paired {
        let a = p["click_a"].as_str().unwrap();
        let b = p["click_b"].as_str().unwrap();
        let oa = results[a]["ok"].as_bool().unwrap_or(false);
        let ob = results[b]["ok"].as_bool().unwrap_or(false);
        if oa && ob {
            pairs_ok += 1;
        }
    }

    let mut sorted = latencies_ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mean_ms = latencies_ms.iter().sum::<f64>() / latencies_ms.len() as f64;
    let med_ms = percentile(&sorted, 0.50);
    let p95_ms = percentile(&sorted, 0.95);
    let warm_sorted = {
        let mut v = latencies_ms[1..].to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        v
    };
    let warm_med = percentile(&warm_sorted, 0.50);
    let warm_p95 = percentile(&warm_sorted, 0.95);
    let peak_end = barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0);
    let active_end = barz_mlx::active_memory() as f64 / (1024.0 * 1024.0);

    println!("=== Summary (budget={budget}, dino_input_size={dino_size}) ===");
    println!(
        "Strict: {strict_hits}/{} ({:.1}%), acc={acc_hits}/{}, wrong={wrong_hits}/{}, pairs={pairs_ok}/{}",
        clicks.len(),
        100.0 * strict_hits as f64 / clicks.len() as f64,
        clicks.len(),
        clicks.len(),
        paired.len()
    );
    println!(
        "Latency all 24: mean={mean_ms:.1} ms, median={med_ms:.1} ms, p95={p95_ms:.1} ms | warm (2..24): median={warm_med:.1} ms, p95={warm_p95:.1} ms"
    );
    println!(
        "MLX memory: active_after_load={active_after_load:.1} MiB, peak_end={peak_end:.1} MiB, active_end={active_end:.1} MiB"
    );
    if !baseline_answers.is_empty() {
        println!(
            "Verdict diffs vs baseline ({}): {}",
            baseline_path.unwrap().display(),
            diffs.len()
        );
        for d in &diffs {
            println!("{d}");
        }
    }
}

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("gemma4_12b_click_qa runs on macOS with --features mlx");
    std::process::exit(1);
}
