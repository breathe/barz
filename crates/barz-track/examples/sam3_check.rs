//! Real-weight verification and benchmark of `barz_track::sam3::mlx::Sam3Mlx` against a local
//! `facebook/sam3` checkpoint (SAM License; weights never live in this repository).
//!
//! ```sh
//! cargo run --release -p barz-track --features mlx --example sam3_check -- \
//!   --model /path/to/facebook-sam3 --image coffee.png \
//!   --prompt "coffee cup" --prompt "saucer" --prompt "chandelier"
//! ```

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_mlx::{Device, Stream, active_memory, peak_memory, reset_peak_memory};
    use barz_track::dinov3::Rgb8;
    use barz_track::sam3::PostprocessOptions;
    use barz_track::sam3::mlx::{Dtype, Sam3Mlx};
    use std::path::PathBuf;
    use std::time::Instant;

    let mut args = std::env::args().skip(1);
    let mut model_dir: Option<PathBuf> = None;
    let mut image_path: Option<PathBuf> = None;
    let mut prompts: Vec<String> = Vec::new();
    let mut ref_path: Option<PathBuf> = None;
    let mut dtype_str = String::from("bf16");
    let mut device_str = String::from("gpu");
    let mut score_threshold: f32 = 0.3;
    let mut tf32_off = false;
    let mut warmup = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model_dir = Some(PathBuf::from(args.next().expect("--model PATH"))),
            "--image" => image_path = Some(PathBuf::from(args.next().expect("--image PATH"))),
            "--prompt" => prompts.push(args.next().expect("--prompt TEXT")),
            "--ref" => ref_path = Some(PathBuf::from(args.next().expect("--ref SAFETENSORS"))),
            "--dtype" => dtype_str = args.next().expect("--dtype f32|bf16|f16"),
            "--device" => device_str = args.next().expect("--device gpu|cpu"),
            "--threshold" => score_threshold = args.next().expect("--threshold F32").parse().unwrap(),
            "--no-tf32" => tf32_off = true,
            "--warmup" => warmup = true,
            other => panic!("unknown argument {other:?}"),
        }
    }

    if tf32_off {
        // SAFETY: single-threaded startup before MLX initializes.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    }

    let model_dir = model_dir.expect("--model PATH is required");
    let image_path = image_path.expect("--image PATH is required");
    if prompts.is_empty() {
        prompts.push("coffee cup".into());
    }
    let dt = match dtype_str.as_str() {
        "f32" | "float32" => Dtype::Float32,
        "bf16" | "bfloat16" => Dtype::BFloat16,
        "f16" | "float16" => Dtype::Float16,
        other => panic!("unsupported --dtype {other:?}"),
    };
    let device = match device_str.as_str() {
        "gpu" => Device::Gpu,
        "cpu" => Device::Cpu,
        other => panic!("unsupported --device {other:?}"),
    };

    // Decode RGB PNG.
    let file = std::fs::File::open(&image_path).unwrap_or_else(|e| panic!("open {}: {e}", image_path.display()));
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().expect("read png info");
    let mut buf = vec![0u8; reader.output_buffer_size().expect("png buf size")];
    let info = reader.next_frame(&mut buf).expect("decode png");
    buf.truncate(info.buffer_size());
    let rgb_pixels: Vec<u8> = match info.color_type {
        png::ColorType::Rgb => buf,
        png::ColorType::Rgba => buf.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect(),
        other => panic!("unsupported PNG color type {other:?}"),
    };
    let rgb = Rgb8 {
        pixels: &rgb_pixels,
        width: info.width as usize,
        height: info.height as usize,
    };

    reset_peak_memory();
    let t0 = Instant::now();
    let model = Sam3Mlx::load(&model_dir, device, dt).expect("load Sam3Mlx");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let load_active_mib = active_memory() as f64 / (1024.0 * 1024.0);
    println!(
        "loaded Sam3Mlx ({dtype_str}, {device_str}) in {load_ms:.1} ms | active={load_active_mib:.1} MiB | image={}x{}",
        rgb.width, rgb.height
    );

    if warmup {
        let w_img = model.encode_image(rgb).expect("warmup encode_image");
        let w_txt = model.encode_text(&prompts[0]).expect("warmup encode_text");
        let _ = model.segment_raw(&w_img, &w_txt).expect("warmup segment_raw");
        reset_peak_memory();
    }

    let t_img = Instant::now();
    let img_feats = model.encode_image(rgb).expect("encode_image");
    let img_ms = t_img.elapsed().as_secs_f64() * 1e3;
    println!("encode_image (1008x1008, 72x72 grid): {img_ms:.1} ms");

    let cpu_s = Stream::new(Device::Cpu);
    let ref_tensors = ref_path.as_ref().map(|p| {
        cpu_s
            .load_safetensors(p)
            .unwrap_or_else(|e| panic!("load ref {}: {e}", p.display()))
    });

    let opts = PostprocessOptions {
        score_threshold,
        mask_threshold: 0.5,
    };
    for (idx, prompt) in prompts.iter().enumerate() {
        let t_txt = Instant::now();
        let txt_feats = model.encode_text(prompt).expect("encode_text");
        let txt_ms = t_txt.elapsed().as_secs_f64() * 1e3;

        let t_seg = Instant::now();
        let raw = model.segment_raw(&img_feats, &txt_feats).expect("segment_raw");
        let seg_ms = t_seg.elapsed().as_secs_f64() * 1e3;

        let res = barz_track::sam3::postprocess_instances(
            &raw.pred_logits,
            raw.presence_logit,
            &raw.pred_boxes_xyxy,
            &raw.pred_masks,
            raw.mask_width,
            raw.mask_height,
            raw.image_width,
            raw.image_height,
            opts,
        )
        .expect("postprocess");

        println!(
            "prompt {prompt:?}: text={txt_ms:.1} ms, decode={seg_ms:.1} ms, presence={:.4} (logit={:.4}), instances={}",
            res.presence_score,
            raw.presence_logit,
            res.instances.len()
        );
        for (i, inst) in res.instances.iter().enumerate() {
            let fg: usize = inst.mask.iter().map(|&m| m as usize).sum();
            let frac = fg as f64 / inst.mask.len() as f64 * 100.0;
            println!(
                "  [{i}] score={:.4} (q={:.4}) box_px=[{:.1}, {:.1}, {:.1}, {:.1}] mask_fg={fg} ({frac:.1}%)",
                inst.score, inst.query_score, inst.box_px[0], inst.box_px[1], inst.box_px[2], inst.box_px[3]
            );
        }

        if let Some(ref_map) = &ref_tensors {
            let key_prefix = format!("p{idx}_");
            {
                let want_ids = &ref_map[&format!("{key_prefix}input_ids")];
                let want_ids: Vec<i32> = cpu_s.to_f32(want_ids).unwrap().into_iter().map(|v| v as i32).collect();
                let got_tok = model.tokenizer().unwrap().encode(prompt);
                assert_eq!(got_tok.input_ids, want_ids, "tokenizer mismatch for {prompt:?}");
                println!(
                    "  ref tokenizer: EXACT MATCH ({} valid tokens)",
                    txt_feats.num_valid_tokens
                );
            }
            {
                let want_logits = &ref_map[&format!("{key_prefix}pred_logits")];
                let wl = cpu_s.to_f32(want_logits).unwrap();
                let wp = cpu_s.to_f32(&ref_map[&format!("{key_prefix}presence_logits")]).unwrap()[0];
                let wb = cpu_s.to_f32(&ref_map[&format!("{key_prefix}pred_boxes")]).unwrap();
                let wm = cpu_s.to_f32(&ref_map[&format!("{key_prefix}pred_masks")]).unwrap();
                let ws = cpu_s.to_f32(&ref_map[&format!("{key_prefix}semantic_seg")]).unwrap();
                let (e_l, c_l) = diff_stats(&raw.pred_logits, &wl);
                let e_p = (raw.presence_logit - wp).abs();
                assert!(e_p.is_finite(), "invalid presence comparison");
                let (e_b, _) = diff_stats(&raw.pred_boxes_xyxy, &wb);
                let (e_m, c_m) = diff_stats(&raw.pred_masks, &wm);
                let (e_s, c_s) = diff_stats(&raw.semantic_seg, &ws);
                println!(
                    "  ref parity: logits max={e_l:.2e} cos={c_l:.7} | pres abs={e_p:.2e} | boxes max={e_b:.2e} | masks max={e_m:.2e} cos={c_m:.7} | sem max={e_s:.2e} cos={c_s:.7}"
                );
                if dtype_str == "f32" || dtype_str == "float32" {
                    assert!(
                        e_l < 1e-3 && e_p < 1e-4 && e_b < 1e-3 && c_m > 0.9999 && c_s > 0.9999,
                        "float32 reference mismatch for {prompt:?}"
                    );
                }
            }
        }
    }

    let peak_mib = peak_memory() as f64 / (1024.0 * 1024.0);
    let final_active_mib = active_memory() as f64 / (1024.0 * 1024.0);
    println!("MLX memory: active={final_active_mib:.1} MiB, peak={peak_mib:.1} MiB");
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
    (max_abs, dot / (na.sqrt() * nb.sqrt()))
}

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("sam3_check requires macOS and --features mlx");
    std::process::exit(1);
}
