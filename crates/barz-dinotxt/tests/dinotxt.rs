use barz_dinotxt::tokenizer::ClipTokenizer;
use barz_dinotxt::{
    AlignedFrame, Config, Error, PreprocessConfig, Rgb8, TextEmbeddings, estimate_offline_storage, l2_normalize_rows,
    pack_patches, preprocess, rope_tables_2d, score_frame_cpu,
};

fn tiny_config_json() -> &'static str {
    r#"{
      "architecture": "dinov3_dinotxt",
      "embed_dim": 64,
      "vision_backbone": {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_register_tokens": 4,
        "patch_size": 16,
        "rope_theta": 100.0,
        "layer_norm_eps": 1e-5
      },
      "vision_head": {
        "num_blocks": 2,
        "num_attention_heads": 4,
        "swiglu_hidden_size": 48,
        "layer_norm_eps": 1e-5,
        "use_class_token": true,
        "use_patch_tokens": true,
        "patch_tokens_pooler": "mean"
      },
      "text": {
        "context_length": 16,
        "vocab_size": 520,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "ffn_dim": 64,
        "layer_norm_eps": 1e-5,
        "sot_token_id": 518,
        "eot_token_id": 519,
        "pad_token_id": 0
      },
      "preprocess": {
        "default_height": 64,
        "default_width": 64,
        "rescale_factor": 0.00392156862745098,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225]
      }
    }"#
}

fn synthetic_merges() -> &'static str {
    "#version: 0.2\n\
     c a\n\
     ca t</w>\n\
     d o\n\
     do g</w>\n\
     t h\n\
     th e</w>\n"
}

fn make_rgb(height: usize, width: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; height * width * 3];
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xfeed_face;
    for b in &mut out {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s >> 56) as u8;
    }
    out
}

#[test]
fn config_validation_and_offline_storage_math() {
    let cfg = Config::from_json(tiny_config_json().as_bytes()).expect("valid config");
    assert_eq!(cfg.embed_dim, 64);
    assert_eq!(cfg.vision_backbone.head_dim(), 8);
    assert_eq!(cfg.vision_backbone.prefix_tokens(), 5);

    let bad_arch = tiny_config_json().replace("dinov3_dinotxt", "other");
    assert!(matches!(Config::from_json(bad_arch.as_bytes()), Err(Error::Config(_))));

    let bad_embed = tiny_config_json().replace("\"embed_dim\": 64", "\"embed_dim\": 96");
    assert!(matches!(Config::from_json(bad_embed.as_bytes()), Err(Error::Config(_))));

    // Verify offline storage estimate math (14x14 patches, 1024-d f16, 24 fps, 16 prompts).
    let est = estimate_offline_storage(14, 14, 1024, 24.0, 16);
    assert_eq!(est.embedding_bytes_per_frame_f16, 196 * 1024 * 2);
    assert_eq!(est.map_bytes_per_frame_f16, 196 * 16 * 2);
    assert_eq!(est.embedding_bytes_per_minute_f16, 196 * 1024 * 2 * 1440);
    assert_eq!(est.map_bytes_per_minute_f16, 196 * 16 * 2 * 1440);
}

#[test]
fn clip_tokenizer_unicode_html_contractions_and_truncation() {
    let tok = ClipTokenizer::from_bpe_merges_str(synthetic_merges(), 16, None).unwrap();
    // 256 bytes + 256 </w> + 6 merges + SOT + EOT = 520.
    assert_eq!(tok.vocab_size(), 520);
    assert_eq!(tok.sot_token_id(), 518);
    assert_eq!(tok.eot_token_id(), 519);
    assert_eq!(tok.pad_token_id(), 0);

    // Basic ASCII + case/whitespace + HTML double-unescape.
    let ids = tok.tokenize_one("  THE   Cat &amp;amp; Dog! \t\n ");
    assert_eq!(ids.len(), 16);
    assert_eq!(ids[0], tok.sot_token_id());
    let eot_pos = ids.iter().position(|&x| x == tok.eot_token_id()).unwrap();
    assert!(eot_pos > 1 && eot_pos < 16);
    assert!(ids[eot_pos + 1..].iter().all(|&x| x == 0));
    assert_eq!(tok.decode(&ids), "the cat & dog !");

    // Unicode: accented Latin, CJK, and emoji encode cleanly via UTF-8 bytes and round-trip.
    let tok_uni = ClipTokenizer::from_bpe_merges_str(synthetic_merges(), 40, None).unwrap();
    let uni_prompt = "café naïve 東京 🌵 42";
    let uni_ids = tok_uni.tokenize_one(uni_prompt);
    assert_eq!(uni_ids.len(), 40);
    assert_eq!(uni_ids[0], tok_uni.sot_token_id());
    assert!(uni_ids.contains(&tok_uni.eot_token_id()));
    assert_eq!(tok_uni.decode(&uni_ids), "café naïve 東京 🌵 4 2");

    // Contractions tokenize without panicking and preserve apostrophe split.
    let c_ids = tok.tokenize_one("don't you're we've I'm he'll she'd");
    assert_eq!(c_ids[0], tok.sot_token_id());
    assert!(c_ids.contains(&tok.eot_token_id()));

    // Truncation (> context_length): length stays exactly 16 with EOT pinned at the final slot.
    let long_prompt = "cat dog ".repeat(25);
    let long_ids = tok.tokenize_one(&long_prompt);
    assert_eq!(long_ids.len(), 16);
    assert_eq!(long_ids[0], tok.sot_token_id());
    assert_eq!(long_ids[15], tok.eot_token_id());
    // EOT appears only at the final slot, so argmax locates index 15.
    let argmax = long_ids
        .iter()
        .enumerate()
        .max_by_key(|&(_, v)| v)
        .map(|(i, _)| i)
        .unwrap();
    assert_eq!(argmax, 15);

    // Empty / whitespace-only string still produces [SOT, EOT, 0, ...].
    let empty_ids = tok.tokenize_one("   \t\n  ");
    assert_eq!(empty_ids[0], tok.sot_token_id());
    assert_eq!(empty_ids[1], tok.eot_token_id());
    assert!(empty_ids[2..].iter().all(|&x| x == 0));
}

#[test]
fn preprocess_rope_and_patch_vs_global_scoring_distinction() {
    let pre = PreprocessConfig::default();
    let rgb_pixels = make_rgb(32, 48, 7);
    let nchw = preprocess(
        Rgb8 {
            width: 48,
            height: 32,
            pixels: &rgb_pixels,
        },
        32,
        48,
        &pre,
    )
    .unwrap();
    let packed = pack_patches(&nchw, 32, 48, 16).unwrap();
    assert_eq!(packed.len(), 2 * 3 * 3 * 16 * 16);

    // Non-square 2D RoPE sanity: cos^2 + sin^2 == 1 everywhere.
    let (cos, sin) = rope_tables_2d(2, 3, 16, 100.0);
    assert_eq!(cos.len(), 6 * 16);
    for (&c, &s) in cos.iter().zip(sin.iter()) {
        assert!((c * c + s * s - 1.0).abs() < 1e-5);
    }

    // Explicitly verify global logits (scaled by logit_scale_exp over full 2D) vs derived patch
    // cosine similarity (unscaled over second half [D..2D]).
    let frame = AlignedFrame {
        grid_h: 1,
        grid_w: 2,
        embed_dim: 4,
        patch_dim: 2,
        global_raw: vec![1.0, 0.0, 0.0, 1.0],
        global_norm: l2_normalize_rows(&[1.0, 0.0, 0.0, 1.0], 4),
        patches_raw: vec![1.0, 0.0, 0.0, 1.0],
        patches_norm: l2_normalize_rows(&[1.0, 0.0, 0.0, 1.0], 2),
    };
    let text_raw = vec![1.0, 0.0, 0.0, 1.0]; // first half [1,0], second half [0,1]
    let text = TextEmbeddings {
        num_prompts: 1,
        embed_dim: 4,
        patch_dim: 2,
        raw: text_raw.clone(),
        global_norm: l2_normalize_rows(&text_raw, 4),
        patch_half_norm: l2_normalize_rows(&text_raw[2..4], 2),
        logit_scale: 100.0f32.ln(),
        logit_scale_exp: 100.0,
    };
    let (global, patch_maps) = score_frame_cpu(&frame, &text).unwrap();
    assert!((global.cosines[0] - 1.0).abs() < 1e-6);
    assert!((global.logits[0] - 100.0).abs() < 1e-4);
    // Patch 0 is [1, 0] vs text second half [0, 1] -> cosine 0.0 (unscaled!).
    // Patch 1 is [0, 1] vs text second half [0, 1] -> cosine 1.0 (NOT 100.0!).
    let m = patch_maps.prompt_map(0).unwrap();
    assert!((m[0] - 0.0).abs() < 1e-6);
    assert!((m[1] - 1.0).abs() < 1e-6);
    assert!(patch_maps.prompt_map(usize::MAX).is_none());
    let mut broken = frame;
    broken.patches_norm.pop();
    assert!(score_frame_cpu(&broken, &text).is_err());
    broken.grid_h = usize::MAX;
    assert!(score_frame_cpu(&broken, &text).is_err());
    assert!(pack_patches(&[], usize::MAX, 2, 1).is_err());
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
mod mlx_tests {
    use super::{make_rgb, synthetic_merges, tiny_config_json};
    use barz_dinotxt::mlx::{DinoTxtMlx, Dtype, synthetic_tensors};
    use barz_dinotxt::tokenizer::ClipTokenizer;
    use barz_dinotxt::{Config, Rgb8, score_frame_cpu};
    use barz_mlx::Device;

    #[test]
    fn non_square_grids_cpu_gpu_parity_and_prompt_cache_equivalence_gpu() {
        let cfg = Config::from_json(tiny_config_json().as_bytes()).unwrap();
        let tok = ClipTokenizer::from_bpe_merges_str(synthetic_merges(), cfg.text.context_length, None).unwrap();

        let mut gpu_f32 = DinoTxtMlx::from_tensors(
            cfg.clone(),
            synthetic_tensors(&cfg, 19),
            Some(tok.clone()),
            Device::Gpu,
            Dtype::Float32,
        )
        .unwrap();
        let mut cpu_f32 = DinoTxtMlx::from_tensors(
            cfg.clone(),
            synthetic_tensors(&cfg, 19),
            Some(tok.clone()),
            Device::Cpu,
            Dtype::Float32,
        )
        .unwrap();
        let mut gpu_bf16 = DinoTxtMlx::from_tensors(
            cfg.clone(),
            synthetic_tensors(&cfg, 19),
            Some(tok),
            Device::Gpu,
            Dtype::BFloat16,
        )
        .unwrap();

        // Test both square (64x64 -> 4x4) and non-square (48x80 -> 3x5) grids.
        let long_prompt = "cat dog ".repeat(10);
        let prompts_a = ["the cat", "café 東京 🌵", long_prompt.as_str()];
        let prompts_b = ["the dog", "a bright spotlight"];
        let prompt_a_refs: Vec<&str> = prompts_a.to_vec();

        let text_a_gpu = gpu_f32.encode_text_cached(&prompt_a_refs).unwrap();
        let text_a_cpu = cpu_f32.encode_text(&prompt_a_refs).unwrap();
        let text_a_gpu_cpu = gpu_f32.text_to_cpu(&text_a_gpu).unwrap();
        let text_b_gpu = gpu_f32.encode_text_cached(&prompts_b).unwrap();
        let text_b_gpu_cpu = gpu_f32.text_to_cpu(&text_b_gpu).unwrap();

        for (g, c) in text_a_gpu_cpu.global_norm.iter().zip(text_a_cpu.global_norm.iter()) {
            assert!((g - c).abs() < 2e-3, "text global_norm GPU vs CPU mismatch: {g} vs {c}");
        }
        for (g, c) in text_a_gpu_cpu
            .patch_half_norm
            .iter()
            .zip(text_a_cpu.patch_half_norm.iter())
        {
            assert!(
                (g - c).abs() < 2e-3,
                "text patch_half_norm GPU vs CPU mismatch: {g} vs {c}"
            );
        }

        for &(h, w, seed) in &[(64usize, 64usize, 1u64), (48usize, 80usize, 2u64)] {
            let pixels = make_rgb(h, w, seed);
            let rgb = Rgb8 {
                width: w,
                height: h,
                pixels: &pixels,
            };

            let cached_gpu = gpu_f32.encode_image_cached(rgb, Some((h, w))).unwrap();
            assert_eq!((cached_gpu.grid_h, cached_gpu.grid_w), (h / 16, w / 16));
            let frame_gpu_cpu = gpu_f32.frame_to_cpu(&cached_gpu).unwrap();
            let frame_cpu = cpu_f32.encode_image(rgb, Some((h, w))).unwrap();
            let frame_bf16 = gpu_bf16.encode_image(rgb, Some((h, w))).unwrap();

            for (g, c) in frame_gpu_cpu.global_norm.iter().zip(frame_cpu.global_norm.iter()) {
                assert!(
                    g.is_finite() && (g - c).abs() < 2e-3,
                    "{h}x{w} frame global_norm mismatch: {g} vs {c}"
                );
            }
            for (g, c) in frame_gpu_cpu.patches_norm.iter().zip(frame_cpu.patches_norm.iter()) {
                assert!(
                    g.is_finite() && (g - c).abs() < 2e-3,
                    "{h}x{w} frame patches_norm mismatch: {g} vs {c}"
                );
            }
            for (hf, c) in frame_bf16.global_norm.iter().zip(frame_cpu.global_norm.iter()) {
                assert!(
                    hf.is_finite() && (hf - c).abs() < 5e-2,
                    "{h}x{w} bf16 vs f32: {hf} vs {c}"
                );
            }

            // Prompt-cache equivalence:
            // 1) GPU score_cached matches CPU score_frame_cpu on both prompt sets A and B.
            // 2) Reusing cached_gpu for new prompt set B equals fresh encode_image + score.
            let (gl_a_gpu, pm_a_gpu) = gpu_f32.score_cached(&cached_gpu, &text_a_gpu).unwrap();
            let (gl_a_cpu, pm_a_cpu) = score_frame_cpu(&frame_gpu_cpu, &text_a_gpu_cpu).unwrap();
            for (a, b) in gl_a_gpu.logits.iter().zip(gl_a_cpu.logits.iter()) {
                assert!((a - b).abs() < 5e-2, "global logits GPU vs CPU: {a} vs {b}");
            }
            for (a, b) in pm_a_gpu.cosines.iter().zip(pm_a_cpu.cosines.iter()) {
                assert!((a - b).abs() < 5e-4, "patch cosine GPU vs CPU: {a} vs {b}");
            }

            let (gl_b_reused, pm_b_reused) = gpu_f32.score_cached(&cached_gpu, &text_b_gpu).unwrap();
            let fresh_b = gpu_f32.encode_image_cached(rgb, Some((h, w))).unwrap();
            let (gl_b_fresh, pm_b_fresh) = gpu_f32.score_cached(&fresh_b, &text_b_gpu).unwrap();
            assert_eq!(gl_b_reused.logits, gl_b_fresh.logits);
            assert_eq!(pm_b_reused.cosines, pm_b_fresh.cosines);
            let (gl_b_cpu, pm_b_cpu) = score_frame_cpu(&frame_gpu_cpu, &text_b_gpu_cpu).unwrap();
            for (a, b) in gl_b_reused.logits.iter().zip(gl_b_cpu.logits.iter()) {
                assert!((a - b).abs() < 5e-2);
            }
            for (a, b) in pm_b_reused.cosines.iter().zip(pm_b_cpu.cosines.iter()) {
                assert!((a - b).abs() < 5e-4);
            }

            // Offline batch path matches single-frame encoding.
            let batch_frames = gpu_f32.encode_images_batch(&[rgb, rgb], (h, w)).unwrap();
            assert_eq!(batch_frames.len(), 2);
            for (a, b) in batch_frames[1].global_norm.iter().zip(frame_gpu_cpu.global_norm.iter()) {
                assert!((a - b).abs() < 1e-3, "batch vs single mismatch: {a} vs {b}");
            }
        }
    }
}
