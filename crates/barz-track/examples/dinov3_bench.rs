//! Synchronized latency and sustained-memory benchmark for DINOv3 ViT-S/16 on Barz MLX.
//!
//! Measures on an idle Apple Silicon GPU, for both FP16 and FP32 (`MLX_ENABLE_TF32=0`), at
//! `224x224`, `512x512`, and `480x640` (always height×width):
//! 1. Cold first-frame latency (kernel compilation + first evaluation) separately from warm;
//! 2. Headline figure: independently timed steady-state full path over changing frames
//!    (`preprocess -> forward -> GPU 3-channel fixed-basis projection -> single RGB readback`,
//!    with no full `[N, 384]` feature download);
//! 3. Synchronized per-component breakdown (preprocess, inference `eval`, GPU projection +
//!    readback `to_f32`);
//! 4. 300-frame sustained run at `512x512` FP16 over changing frames reporting stable median,
//!    p95, and MLX active/peak/kept plus process `now`/`peak` memory at frames 1, 150, 300.
//!
//! ```sh
//! cargo run --release -p barz-track --features mlx --example dinov3_bench -- MODEL_DIR [IMAGE_PNG ...]
//! ```
//!
//! Model acknowledgement: benchmarks Meta AI's DINOv3 ViT-S/16 pretrained on LVD-1689M
//! (`facebook/dinov3-vits16-pretrain-lvd1689m`, Meta DINOv3 License). Built with DINO.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_mlx::Device;
    use barz_track::dinov3::mlx::{Dinov3Mlx, Dtype};
    use barz_track::dinov3::{Rgb8, pack_patches, preprocess};
    use std::path::PathBuf;
    use std::time::Instant;

    // Ensure FP32 runs in true float32 without TF32.
    // SAFETY: single-threaded startup before any MLX call.
    unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };

    let mut args = std::env::args().skip(1);
    let usage = "usage: dinov3_bench MODEL_DIR [IMAGE_PNG ...]";
    let model_dir = PathBuf::from(args.next().expect(usage));
    let image_paths: Vec<PathBuf> = args.map(PathBuf::from).collect();

    struct OwnedRgb {
        height: usize,
        width: usize,
        pixels: Vec<u8>,
    }
    impl OwnedRgb {
        fn as_rgb8(&self) -> Rgb8<'_> {
            Rgb8 {
                width: self.width,
                height: self.height,
                pixels: &self.pixels,
            }
        }
    }

    // Load supplied PNGs (or generate 4 distinct synthetic changing frames if none supplied).
    let mut frames: Vec<OwnedRgb> = Vec::new();
    for path in &image_paths {
        let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let decoder = png::Decoder::new(std::io::BufReader::new(file));
        let mut reader = decoder.read_info().expect("decode png");
        let mut buf = vec![0u8; reader.output_buffer_size().expect("png size")];
        let info = reader.next_frame(&mut buf).expect("png frame");
        assert_eq!(info.color_type, png::ColorType::Rgb);
        buf.truncate(info.buffer_size());
        frames.push(OwnedRgb {
            height: info.height as usize,
            width: info.width as usize,
            pixels: buf,
        });
    }
    if frames.len() < 4 {
        let base_h = 480;
        let base_w = 640;
        for f_idx in frames.len()..4 {
            let mut pixels = vec![0u8; base_h * base_w * 3];
            for y in 0..base_h {
                for x in 0..base_w {
                    let i = (y * base_w + x) * 3;
                    pixels[i] = ((x + f_idx * 37) % 256) as u8;
                    pixels[i + 1] = ((y + f_idx * 53) % 256) as u8;
                    pixels[i + 2] = (((x ^ y) + f_idx * 19) % 256) as u8;
                }
            }
            frames.push(OwnedRgb {
                height: base_h,
                width: base_w,
                pixels,
            });
        }
    }

    let stats_ms = |samples: &[f64]| -> (f64, f64) {
        let mut s = samples.to_vec();
        s.sort_by(f64::total_cmp);
        let med = s[s.len() / 2];
        let p95 = s[((s.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(s.len() - 1)];
        (med, p95)
    };

    let mem_mib = || -> (f64, f64, f64, f64, f64) {
        let proc = barz_testing::memory();
        let mib = (1u64 << 20) as f64;
        (
            barz_mlx::active_memory() as f64 / mib,
            barz_mlx::peak_memory() as f64 / mib,
            barz_mlx::kept_memory() as f64 / mib,
            proc.now as f64 / mib,
            proc.peak as f64 / mib,
        )
    };

    let sizes: [(usize, usize); 3] = [(224, 224), (512, 512), (480, 640)]; // height x width
    const WARMUP: usize = 10;
    const TIMED: usize = 50;

    for (dt_name, dt) in [("FP16", Dtype::Float16), ("FP32", Dtype::Float32)] {
        barz_mlx::clear_cache();
        barz_mlx::reset_peak_memory();
        let load_t0 = Instant::now();
        let mut enc = Dinov3Mlx::load(&model_dir, Device::Gpu, dt).expect("load model");
        let load_ms = load_t0.elapsed().as_secs_f64() * 1e3;
        let pre_cfg = enc.preprocess_config().clone();
        let p = enc.config().patch_size;

        // Fit fixed 3-channel reference basis once on frame 0 at 224x224.
        let cold_basis_t0 = Instant::now();
        let ref_feat = enc.encode(frames[0].as_rgb8(), 224, 224).expect("fit frame");
        let first_compile_ms = cold_basis_t0.elapsed().as_secs_f64() * 1e3;
        let basis = enc.upload_basis(ref_feat.fit_projection()).expect("upload basis");

        println!(
            "\n== {dt_name} (load={load_ms:.1} ms, initial cold compile+eval 224x224={first_compile_ms:.1} ms) =="
        );
        println!(
            "| {:>9} | {:>7} | {:>8} | {:>17} | {:>15} | {:>15} | {:>15} |",
            "HxW", "patches", "cold ms", "full e2e med/p95", "preproc med/p95", "infer med/p95", "proj+rb med/p95"
        );
        println!("|{}", "---|".repeat(7));

        for (h, w) in sizes {
            let (hp, wp) = (h / p, w / p);
            // Cold first frame at this resolution (shape RoPE + any shape-specific kernel).
            let t_cold = Instant::now();
            let _ = enc
                .encode_projected_rgb(frames[0].as_rgb8(), h, w, &basis)
                .expect("cold frame");
            let cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;

            // Warmup on changing frames.
            for i in 0..WARMUP {
                let _ = enc
                    .encode_projected_rgb(frames[i % frames.len()].as_rgb8(), h, w, &basis)
                    .expect("warmup");
            }

            // 1. Independently timed steady-state full path (single final RGB readback sync).
            let mut full_ms = Vec::with_capacity(TIMED);
            for i in 0..TIMED {
                let f = &frames[i % frames.len()];
                let t0 = Instant::now();
                let rgb = enc.encode_projected_rgb(f.as_rgb8(), h, w, &basis).expect("full");
                std::hint::black_box(&rgb);
                full_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            // 2. Synchronized per-component breakdown over changing frames.
            let mut pre_ms = Vec::with_capacity(TIMED);
            let mut inf_ms = Vec::with_capacity(TIMED);
            let mut proj_ms = Vec::with_capacity(TIMED);
            for i in 0..TIMED {
                let f = &frames[i % frames.len()];
                let t0 = Instant::now();
                let nchw = preprocess(f.as_rgb8(), h, w, &pre_cfg).expect("preprocess");
                let packed = pack_patches(&nchw, h, w, p).expect("pack");
                pre_ms.push(t0.elapsed().as_secs_f64() * 1e3);

                let t1 = Instant::now();
                let hidden = enc.forward_packed_array(&packed, hp, wp).expect("forward");
                hidden.eval().expect("eval hidden");
                inf_ms.push(t1.elapsed().as_secs_f64() * 1e3);

                let t2 = Instant::now();
                let proj = enc.project_patches_array(&hidden, hp, wp, &basis).expect("proj");
                let vals = enc.read_f32(&proj).expect("readback");
                let rgb = basis.cpu().projected_to_rgb(&vals);
                std::hint::black_box(&rgb);
                proj_ms.push(t2.elapsed().as_secs_f64() * 1e3);
            }

            let (f_med, f_p95) = stats_ms(&full_ms);
            let (p_med, p_p95) = stats_ms(&pre_ms);
            let (i_med, i_p95) = stats_ms(&inf_ms);
            let (r_med, r_p95) = stats_ms(&proj_ms);
            println!(
                "| {:>4}x{:<4} | {:>3}x{:<3} | {:>8.2} | {:>7.2} / {:<7.2} | {:>6.2} / {:<6.2} | {:>6.2} / {:<6.2} | {:>6.2} / {:<6.2} |",
                h, w, hp, wp, cold_ms, f_med, f_p95, p_med, p_p95, i_med, i_p95, r_med, r_p95
            );
        }

        // 300-frame sustained run at 512x512 for FP16.
        if dt == Dtype::Float16 {
            println!("\n== Sustained 300-frame run: 512x512 FP16 (changing frames, single-sync full path) ==");
            barz_mlx::reset_peak_memory();
            let mut sustained = Vec::with_capacity(300);
            for frame_idx in 1..=300usize {
                let f = &frames[frame_idx % frames.len()];
                let t0 = Instant::now();
                let rgb = enc
                    .encode_projected_rgb(f.as_rgb8(), 512, 512, &basis)
                    .expect("sustained");
                std::hint::black_box(&rgb);
                sustained.push(t0.elapsed().as_secs_f64() * 1e3);
                if matches!(frame_idx, 1 | 150 | 300) {
                    let (active, peak, kept, proc_now, proc_peak) = mem_mib();
                    println!(
                        "  frame {frame_idx:>3}: MLX active={active:>6.1} MiB, peak={peak:>6.1} MiB, kept={kept:>6.1} MiB | proc now={proc_now:>6.1} MiB, peak={proc_peak:>6.1} MiB"
                    );
                }
            }
            let (med, p95) = stats_ms(&sustained);
            println!("  300-frame full e2e: median={med:.2} ms/image, p95={p95:.2} ms/image");
        }
    }
}

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("dinov3_bench runs on MLX, on macOS");
    std::process::exit(1);
}
