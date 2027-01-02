//! Tests for `barz_track::sam3`: config parsing, CLIP BPE tokenizer, image preprocessing,
//! positional encodings, presence-gated postprocessing, and (on macOS with `mlx`) synthetic
//! CPU/GPU forward passes and PyTorch parity verification.

use barz_track::dinov3::Rgb8;
use barz_track::sam3::{
    ClipTokenizer, Config, PostprocessOptions, PreprocessConfig, TextAct, TextConfig, encode_boxes_sine,
    postprocess_instances, preprocess, resize_bilinear_f32, sine_position_encoding_2d, vit_axial_rope,
};

fn minimal_config_json(model_type: &str, text_act: &str, wrap_video: bool) -> Vec<u8> {
    let det = serde_json::json!({
        "model_type": model_type,
        "vision_config": {
            "backbone_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "image_size": 32,
                "patch_size": 4,
                "pretrain_image_size": 16,
                "window_size": 4,
                "global_attn_indexes": [1],
                "layer_norm_eps": 1e-6,
                "hidden_act": "gelu",
                "rope_parameters": { "rope_type": "axial", "rope_theta": 10000.0 }
            },
            "fpn_hidden_size": 16,
            "scale_factors": [4.0, 2.0, 1.0, 0.5]
        },
        "text_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "max_position_embeddings": 12,
            "layer_norm_eps": 1e-5,
            "hidden_act": text_act,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 2
        },
        "detr_encoder_config": {
            "hidden_size": 16,
            "num_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "hidden_act": "relu"
        },
        "detr_decoder_config": {
            "hidden_size": 16,
            "num_layers": 2,
            "num_queries": 5,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "hidden_act": "relu"
        },
        "mask_decoder_config": {
            "hidden_size": 16,
            "num_upsampling_stages": 3,
            "num_attention_heads": 4
        }
    });
    let root = if wrap_video {
        serde_json::json!({ "model_type": "sam3_video", "detector_config": det })
    } else {
        det
    };
    serde_json::to_vec(&root).unwrap()
}

#[test]
fn config_parses_standalone_and_video_and_refuses_invalid() {
    let standalone = Config::from_json(&minimal_config_json("sam3", "gelu", false)).unwrap();
    let wrapped = Config::from_json(&minimal_config_json("sam3", "quick_gelu", true)).unwrap();
    assert_eq!(standalone.vision.backbone.image_size, 32);
    assert_eq!(standalone.text.hidden_act, TextAct::Gelu);
    assert_eq!(wrapped.text.hidden_act, TextAct::QuickGelu);
    assert_eq!(wrapped.detr_decoder.num_queries, 5);

    // Unsupported model_type refused.
    assert!(Config::from_json(&minimal_config_json("dinov3_vit", "gelu", false)).is_err());

    // Unsupported text activation refused.
    assert!(Config::from_json(&minimal_config_json("sam3", "silu", false)).is_err());

    // Mismatched FPN vs DETR hidden size refused.
    let mut bad: serde_json::Value = serde_json::from_slice(&minimal_config_json("sam3", "gelu", false)).unwrap();
    bad["detr_encoder_config"]["hidden_size"] = serde_json::json!(24);
    assert!(Config::from_json(&serde_json::to_vec(&bad).unwrap()).is_err());

    // Non-RGB channels refused.
    let mut bad_ch: serde_json::Value = serde_json::from_slice(&minimal_config_json("sam3", "gelu", false)).unwrap();
    bad_ch["vision_config"]["backbone_config"]["num_channels"] = serde_json::json!(4);
    assert!(Config::from_json(&serde_json::to_vec(&bad_ch).unwrap()).is_err());
}

#[test]
fn clip_tokenizer_lowercases_merges_and_pads() {
    let text_cfg = TextConfig {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        max_position_embeddings: 8,
        layer_norm_eps: 1e-5,
        hidden_act: TextAct::Gelu,
        bos_token_id: 1,
        eos_token_id: 2,
        pad_token_id: 2,
    };
    let vocab = serde_json::json!({
        "<|startoftext|>": 1,
        "<|endoftext|>": 2,
        "j": 3, "a": 4, "c": 5, "k": 6, "e": 7, "t</w>": 8,
        "ja": 9, "ck": 10, "et</w>": 11, "jacket</w>": 12,
        "red</w>": 13, "r": 14, "d</w>": 15, "re": 16,
        "'": 17, "s</w>": 18, "'s</w>": 19,
        "jack": 20
    });
    let merges = "\
#version: 0.2
j a
c k
ja ck
e t</w>
jack et</w>
r e
re d</w>
' s</w>
";
    let tok = ClipTokenizer::from_vocab_and_merges(&serde_json::to_vec(&vocab).unwrap(), merges, &text_cfg).unwrap();
    let enc = tok.encode("  RED   Jacket's  ");
    assert_eq!(enc.input_ids, vec![1, 13, 12, 19, 2, 2, 2, 2]);
    assert_eq!(
        enc.attention_mask,
        vec![true, true, true, true, true, false, false, false]
    );

    // Truncation preserves EOS in the last slot.
    let long = tok.encode("red red red red red red red red red");
    assert_eq!(long.input_ids.len(), 8);
    assert_eq!(long.input_ids[0], 1);
    assert_eq!(long.input_ids[7], 2);
    assert!(long.attention_mask.iter().all(|&m| m));

    // Also loads from tokenizer.json format (array merges).
    let tok_json = serde_json::json!({
        "model": {
            "vocab": vocab,
            "merges": [["j", "a"], ["c", "k"], ["ja", "ck"], ["e", "t</w>"], ["jack", "et</w>"], ["r", "e"], ["re", "d</w>"], ["'", "s</w>"]]
        }
    });
    let tok2 = ClipTokenizer::from_tokenizer_json(&serde_json::to_vec(&tok_json).unwrap(), &text_cfg).unwrap();
    assert_eq!(tok2.encode("RED Jacket's"), enc);

    // from_dir honors tokenizer_config.json's pad_token even when TextConfig.pad_token_id differs
    // (as in facebook/sam3 where config.json has pad_token_id=1 but tokenizer_config.json pads with <|endoftext|>).
    let tmp = std::env::temp_dir().join(format!("barz-sam3-tok-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join("vocab.json"), serde_json::to_vec(&vocab).unwrap()).unwrap();
    std::fs::write(tmp.join("merges.txt"), merges).unwrap();
    std::fs::write(
        tmp.join("tokenizer_config.json"),
        br#"{"bos_token":"<|startoftext|>","eos_token":"<|endoftext|>","pad_token":"<|endoftext|>"}"#,
    )
    .unwrap();
    let mut cfg_alt_pad = text_cfg;
    cfg_alt_pad.pad_token_id = 99;
    let tok_dir = ClipTokenizer::from_dir(&tmp, &cfg_alt_pad).unwrap();
    assert_eq!(tok_dir.encode("  RED   Jacket's  "), enc);

    // processor_config.json wrapping image_processor (as shipped by facebook/sam3) parses cleanly.
    std::fs::write(
        tmp.join("processor_config.json"),
        br#"{"image_processor":{"size":{"height":1008,"width":1008},"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}}"#,
    )
    .unwrap();
    let pp = PreprocessConfig::from_dir(&tmp, 32).unwrap();
    assert_eq!(pp.width, 1008);
    assert_eq!(pp.height, 1008);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn preprocess_normalizes_and_refuses_bad_input() {
    let cfg = PreprocessConfig {
        width: 4,
        height: 4,
        mean: [0.5, 0.5, 0.5],
        std: [0.5, 0.5, 0.5],
    };
    let pixels = [255u8, 0, 128].repeat(6);
    let out = preprocess(
        Rgb8 {
            pixels: &pixels,
            width: 3,
            height: 2,
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(out.len(), 4 * 4 * 3);
    for px in out.as_chunks::<3>().0 {
        assert!((px[0] - 1.0).abs() < 1e-6);
        assert!((px[1] - (-1.0)).abs() < 1e-6);
        assert!((px[2] - ((128.0 / 255.0 - 0.5) / 0.5)).abs() < 1e-5);
    }

    assert!(
        preprocess(
            Rgb8 {
                pixels: &pixels[..3],
                width: 3,
                height: 2,
            },
            &cfg
        )
        .is_err()
    );
}

#[test]
fn positional_encodings_match_analytical_properties() {
    // ViT axial RoPE: origin (0, 0) has cos=1, sin=0 everywhere, and entries repeat pairwise.
    let (cos, sin) = vit_axial_rope(4, 4, 2, 8, 10_000.0);
    assert_eq!(cos.len(), 16 * 8);
    for d in 0..8 {
        assert!((cos[d] - 1.0).abs() < 1e-6);
        assert!(sin[d].abs() < 1e-6);
    }
    for pos in 0..16 {
        for p in 0..4 {
            assert_eq!(cos[pos * 8 + 2 * p], cos[pos * 8 + 2 * p + 1]);
            assert_eq!(sin[pos * 8 + 2 * p], sin[pos * 8 + 2 * p + 1]);
        }
    }

    // 2D sine encoding has unit norm per sin/cos pair.
    let pe = sine_position_encoding_2d(3, 5, 8, true);
    assert_eq!(pe.len(), 3 * 5 * 16);
    for pair in pe.as_chunks::<2>().0 {
        assert!((pair[0] * pair[0] + pair[1] * pair[1] - 1.0).abs() < 1e-5);
    }

    // Box sine encoding matches [y, x, w, h] ordering.
    let b = encode_boxes_sine(&[0.25, 0.5, 0.1, 0.2], 4);
    assert_eq!(b.len(), 16);
    // First slot is sin(cy * 2*pi / 1) = sin(pi) ~ 0, cos(pi) ~ -1.
    assert!(b[0].abs() < 1e-5);
    assert!((b[1] + 1.0).abs() < 1e-5);
    // Fifth slot (index 4) is sin(cx * 2*pi / 1) = sin(pi/2) ~ 1, cos(pi/2) ~ 0.
    assert!((b[4] - 1.0).abs() < 1e-5);
    assert!(b[5].abs() < 1e-5);
}

#[test]
fn postprocess_presence_gating_rejects_absent_concept_and_ranks_present() {
    let pred_logits = [3.0f32, 1.0, -2.0];
    let boxes = [
        0.1, 0.2, 0.5, 0.8, // query 0
        0.2, 0.1, 0.4, 0.6, // query 1
        0.0, 0.0, 1.0, 1.0, // query 2
    ];
    // 2x2 mask logits per query: query 0 positive on right half, query 1 positive everywhere.
    let masks = [
        -4.0, 4.0, -4.0, 4.0, // q0
        4.0, 4.0, 4.0, 4.0, // q1
        -4.0, -4.0, -4.0, -4.0, // q2
    ];
    let opts = PostprocessOptions {
        score_threshold: 0.3,
        mask_threshold: 0.5,
    };

    // Low presence logit (absent concept, e.g. "chandelier") gates out even high query logits.
    let absent = postprocess_instances(&pred_logits, -6.0, &boxes, &masks, 2, 2, 10, 8, opts).unwrap();
    assert!(absent.presence_score < 0.01);
    assert!(absent.instances.is_empty());

    // High presence logit keeps queries 0 and 1, sorted descending by score, with scaled boxes & masks.
    let present = postprocess_instances(&pred_logits, 4.0, &boxes, &masks, 2, 2, 10, 8, opts).unwrap();
    assert!(present.presence_score > 0.98);
    assert_eq!(present.instances.len(), 2);
    assert!(present.instances[0].score > present.instances[1].score);
    assert_eq!(present.instances[0].box_px, [1.0, 1.6, 5.0, 6.4]);
    assert_eq!(present.instances[0].mask.len(), 80);
    // Leftmost column of query 0 mask is 0, rightmost column is 1.
    assert_eq!(present.instances[0].mask[0], 0);
    assert_eq!(present.instances[0].mask[9], 1);
    let coverage = barz_track::dinov3::mask_coverage(
        &present.instances[0].mask,
        present.image_width,
        present.image_height,
        3,
        2,
    )
    .unwrap();
    assert_eq!(coverage, [0., 0.5, 1., 0., 0.5, 1.]);
    // Query 1 mask is all 1s.
    assert!(present.instances[1].mask.iter().all(|&m| m == 1));
}

#[test]
fn resize_bilinear_preserves_constant_plane() {
    let plane = vec![0.37f32; 9];
    let resized = resize_bilinear_f32(&plane, 3, 3, 7, 5);
    assert_eq!(resized.len(), 35);
    assert!(resized.iter().all(|&v| (v - 0.37).abs() < 1e-6));
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
mod mlx_tests {
    use super::*;
    use barz_mlx::Array;
    use barz_mlx::Device;
    use barz_track::sam3::mlx::{Dtype, Sam3Mlx};
    use std::collections::BTreeMap;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
            (bits * 2.0 - 1.0) * scale
        }
        fn tensor(&mut self, shape: &[i32], scale: f32) -> Array {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n).map(|_| self.next_f32(scale)).collect();
            Array::from_f32(&vals, shape)
        }
        fn norm_w(&mut self, dim: i32) -> Array {
            let vals: Vec<f32> = (0..dim as usize).map(|_| 1.0 + self.next_f32(0.15)).collect();
            Array::from_f32(&vals, &[dim])
        }
    }

    fn insert_linear(map: &mut BTreeMap<String, Array>, rng: &mut Lcg, pfx: &str, name: &str, in_f: i32, out_f: i32) {
        map.insert(format!("{pfx}{name}.weight"), rng.tensor(&[out_f, in_f], 0.1));
        map.insert(format!("{pfx}{name}.bias"), rng.tensor(&[out_f], 0.05));
    }

    fn insert_ln(map: &mut BTreeMap<String, Array>, rng: &mut Lcg, pfx: &str, name: &str, dim: i32) {
        map.insert(format!("{pfx}{name}.weight"), rng.norm_w(dim));
        map.insert(format!("{pfx}{name}.bias"), rng.tensor(&[dim], 0.05));
    }

    fn insert_attn(map: &mut BTreeMap<String, Array>, rng: &mut Lcg, pfx: &str, name: &str, dim: i32, out_name: &str) {
        insert_linear(map, rng, pfx, &format!("{name}.q_proj"), dim, dim);
        insert_linear(map, rng, pfx, &format!("{name}.k_proj"), dim, dim);
        insert_linear(map, rng, pfx, &format!("{name}.v_proj"), dim, dim);
        insert_linear(map, rng, pfx, &format!("{name}.{out_name}"), dim, dim);
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_conv(
        map: &mut BTreeMap<String, Array>,
        rng: &mut Lcg,
        pfx: &str,
        name: &str,
        in_c: i32,
        out_c: i32,
        k: i32,
        bias: bool,
        mlx_layout: bool,
    ) {
        let shape = if mlx_layout {
            [out_c, k, k, in_c]
        } else {
            [out_c, in_c, k, k]
        };
        map.insert(format!("{pfx}{name}.weight"), rng.tensor(&shape, 0.1));
        if bias {
            map.insert(format!("{pfx}{name}.bias"), rng.tensor(&[out_c], 0.05));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_conv_t(
        map: &mut BTreeMap<String, Array>,
        rng: &mut Lcg,
        pfx: &str,
        name: &str,
        in_c: i32,
        out_c: i32,
        k: i32,
        mlx_layout: bool,
    ) {
        let shape = if mlx_layout {
            [out_c, k, k, in_c]
        } else {
            [in_c, out_c, k, k]
        };
        map.insert(format!("{pfx}{name}.weight"), rng.tensor(&shape, 0.1));
        map.insert(format!("{pfx}{name}.bias"), rng.tensor(&[out_c], 0.05));
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_dec_mlp(
        map: &mut BTreeMap<String, Array>,
        rng: &mut Lcg,
        pfx: &str,
        name: &str,
        in_d: i32,
        hidden: i32,
        out_d: i32,
        layers: usize,
    ) {
        if layers == 2 {
            insert_linear(map, rng, pfx, &format!("{name}.layer1"), in_d, hidden);
            insert_linear(map, rng, pfx, &format!("{name}.layer2"), hidden, out_d);
        } else {
            insert_linear(map, rng, pfx, &format!("{name}.layer1"), in_d, hidden);
            insert_linear(map, rng, pfx, &format!("{name}.layer2"), hidden, hidden);
            insert_linear(map, rng, pfx, &format!("{name}.layer3"), hidden, out_d);
        }
    }

    fn synthetic_tensors(cfg: &Config, seed: u64, prefix: &str, mlx_layout: bool) -> BTreeMap<String, Array> {
        let mut rng = Lcg(seed);
        let mut m = BTreeMap::new();

        // Text encoder.
        let th = cfg.text.hidden_size as i32;
        let tm = cfg.text.intermediate_size as i32;
        let d = cfg.detr_encoder.hidden_size as i32;
        m.insert(
            format!("{prefix}text_encoder.text_model.embeddings.token_embedding.weight"),
            rng.tensor(&[cfg.text.vocab_size as i32, th], 0.1),
        );
        m.insert(
            format!("{prefix}text_encoder.text_model.embeddings.position_embedding.weight"),
            rng.tensor(&[cfg.text.max_position_embeddings as i32, th], 0.1),
        );
        for i in 0..cfg.text.num_hidden_layers {
            let lp = format!("text_encoder.text_model.encoder.layers.{i}");
            insert_ln(&mut m, &mut rng, prefix, &format!("{lp}.layer_norm1"), th);
            insert_attn(&mut m, &mut rng, prefix, &format!("{lp}.self_attn"), th, "out_proj");
            insert_ln(&mut m, &mut rng, prefix, &format!("{lp}.layer_norm2"), th);
            insert_linear(&mut m, &mut rng, prefix, &format!("{lp}.mlp.fc1"), th, tm);
            insert_linear(&mut m, &mut rng, prefix, &format!("{lp}.mlp.fc2"), tm, th);
        }
        insert_ln(&mut m, &mut rng, prefix, "text_encoder.text_model.final_layer_norm", th);
        insert_linear(&mut m, &mut rng, prefix, "text_projection", th, d);

        // Vision backbone + neck.
        let bb = &cfg.vision.backbone;
        let vh = bb.hidden_size as i32;
        let vm = bb.intermediate_size as i32;
        let p = bb.patch_size as i32;
        let pg = (bb.pretrain_image_size / bb.patch_size) as i32;
        insert_conv(
            &mut m,
            &mut rng,
            prefix,
            "vision_encoder.backbone.embeddings.patch_embeddings.projection",
            3,
            vh,
            p,
            false,
            mlx_layout,
        );
        m.insert(
            format!("{prefix}vision_encoder.backbone.embeddings.position_embeddings"),
            rng.tensor(&[1, pg * pg, vh], 0.1),
        );
        insert_ln(&mut m, &mut rng, prefix, "vision_encoder.backbone.layer_norm", vh);
        for i in 0..bb.num_hidden_layers {
            let lp = format!("vision_encoder.backbone.layers.{i}");
            insert_ln(&mut m, &mut rng, prefix, &format!("{lp}.layer_norm1"), vh);
            insert_attn(&mut m, &mut rng, prefix, &format!("{lp}.attention"), vh, "o_proj");
            insert_ln(&mut m, &mut rng, prefix, &format!("{lp}.layer_norm2"), vh);
            insert_linear(&mut m, &mut rng, prefix, &format!("{lp}.mlp.fc1"), vh, vm);
            insert_linear(&mut m, &mut rng, prefix, &format!("{lp}.mlp.fc2"), vm, vh);
        }
        insert_conv_t(
            &mut m,
            &mut rng,
            prefix,
            "vision_encoder.neck.fpn_layers.0.scale_layers.0",
            vh,
            vh / 2,
            2,
            mlx_layout,
        );
        insert_conv_t(
            &mut m,
            &mut rng,
            prefix,
            "vision_encoder.neck.fpn_layers.0.scale_layers.2",
            vh / 2,
            vh / 4,
            2,
            mlx_layout,
        );
        insert_conv(
            &mut m,
            &mut rng,
            prefix,
            "vision_encoder.neck.fpn_layers.0.proj1",
            vh / 4,
            d,
            1,
            true,
            mlx_layout,
        );
        insert_conv(
            &mut m,
            &mut rng,
            prefix,
            "vision_encoder.neck.fpn_layers.0.proj2",
            d,
            d,
            3,
            true,
            mlx_layout,
        );
        insert_conv_t(
            &mut m,
            &mut rng,
            prefix,
            "vision_encoder.neck.fpn_layers.1.scale_layers.0",
            vh,
            vh / 2,
            2,
            mlx_layout,
        );
        insert_conv(
            &mut m,
            &mut rng,
            prefix,
            "vision_encoder.neck.fpn_layers.1.proj1",
            vh / 2,
            d,
            1,
            true,
            mlx_layout,
        );
        insert_conv(
            &mut m,
            &mut rng,
            prefix,
            "vision_encoder.neck.fpn_layers.1.proj2",
            d,
            d,
            3,
            true,
            mlx_layout,
        );
        insert_conv(
            &mut m,
            &mut rng,
            prefix,
            "vision_encoder.neck.fpn_layers.2.proj1",
            vh,
            d,
            1,
            true,
            mlx_layout,
        );
        insert_conv(
            &mut m,
            &mut rng,
            prefix,
            "vision_encoder.neck.fpn_layers.2.proj2",
            d,
            d,
            3,
            true,
            mlx_layout,
        );

        // DETR encoder.
        let em = cfg.detr_encoder.intermediate_size as i32;
        for i in 0..cfg.detr_encoder.num_layers {
            let lp = format!("detr_encoder.layers.{i}");
            insert_ln(&mut m, &mut rng, prefix, &format!("{lp}.layer_norm1"), d);
            insert_attn(&mut m, &mut rng, prefix, &format!("{lp}.self_attn"), d, "o_proj");
            insert_ln(&mut m, &mut rng, prefix, &format!("{lp}.layer_norm2"), d);
            insert_attn(&mut m, &mut rng, prefix, &format!("{lp}.cross_attn"), d, "o_proj");
            insert_ln(&mut m, &mut rng, prefix, &format!("{lp}.layer_norm3"), d);
            insert_linear(&mut m, &mut rng, prefix, &format!("{lp}.mlp.fc1"), d, em);
            insert_linear(&mut m, &mut rng, prefix, &format!("{lp}.mlp.fc2"), em, d);
        }

        // DETR decoder.
        let dm = cfg.detr_decoder.intermediate_size as i32;
        let q = cfg.detr_decoder.num_queries as i32;
        let heads = cfg.detr_decoder.num_attention_heads as i32;
        for i in 0..cfg.detr_decoder.num_layers {
            let lp = format!("detr_decoder.layers.{i}");
            insert_attn(&mut m, &mut rng, prefix, &format!("{lp}.self_attn"), d, "o_proj");
            insert_ln(&mut m, &mut rng, prefix, &format!("{lp}.self_attn_layer_norm"), d);
            insert_attn(&mut m, &mut rng, prefix, &format!("{lp}.text_cross_attn"), d, "o_proj");
            insert_ln(&mut m, &mut rng, prefix, &format!("{lp}.text_cross_attn_layer_norm"), d);
            insert_attn(
                &mut m,
                &mut rng,
                prefix,
                &format!("{lp}.vision_cross_attn"),
                d,
                "o_proj",
            );
            insert_ln(
                &mut m,
                &mut rng,
                prefix,
                &format!("{lp}.vision_cross_attn_layer_norm"),
                d,
            );
            insert_linear(&mut m, &mut rng, prefix, &format!("{lp}.mlp.fc1"), d, dm);
            insert_linear(&mut m, &mut rng, prefix, &format!("{lp}.mlp.fc2"), dm, d);
            insert_ln(&mut m, &mut rng, prefix, &format!("{lp}.mlp_layer_norm"), d);
        }
        insert_ln(&mut m, &mut rng, prefix, "detr_decoder.output_layer_norm", d);
        insert_dec_mlp(&mut m, &mut rng, prefix, "detr_decoder.box_head", d, d, 4, 3);
        m.insert(
            format!("{prefix}detr_decoder.query_embed.weight"),
            rng.tensor(&[q, d], 0.1),
        );
        m.insert(
            format!("{prefix}detr_decoder.reference_points.weight"),
            rng.tensor(&[q, 4], 0.3),
        );
        m.insert(
            format!("{prefix}detr_decoder.presence_token.weight"),
            rng.tensor(&[1, d], 0.1),
        );
        insert_dec_mlp(&mut m, &mut rng, prefix, "detr_decoder.presence_head", d, d, 1, 3);
        insert_ln(&mut m, &mut rng, prefix, "detr_decoder.presence_layer_norm", d);
        insert_dec_mlp(&mut m, &mut rng, prefix, "detr_decoder.ref_point_head", 2 * d, d, d, 2);
        insert_dec_mlp(&mut m, &mut rng, prefix, "detr_decoder.box_rpb_embed_x", 2, d, heads, 2);
        insert_dec_mlp(&mut m, &mut rng, prefix, "detr_decoder.box_rpb_embed_y", 2, d, heads, 2);

        // Dot-product scoring.
        insert_dec_mlp(&mut m, &mut rng, prefix, "dot_product_scoring.text_mlp", d, dm, d, 2);
        insert_ln(&mut m, &mut rng, prefix, "dot_product_scoring.text_mlp_out_norm", d);
        insert_linear(&mut m, &mut rng, prefix, "dot_product_scoring.text_proj", d, d);
        insert_linear(&mut m, &mut rng, prefix, "dot_product_scoring.query_proj", d, d);

        // Mask decoder.
        insert_attn(&mut m, &mut rng, prefix, "mask_decoder.prompt_cross_attn", d, "o_proj");
        insert_ln(&mut m, &mut rng, prefix, "mask_decoder.prompt_cross_attn_norm", d);
        for s in 0..2 {
            insert_conv(
                &mut m,
                &mut rng,
                prefix,
                &format!("mask_decoder.pixel_decoder.conv_layers.{s}"),
                d,
                d,
                3,
                true,
                mlx_layout,
            );
            insert_ln(
                &mut m,
                &mut rng,
                prefix,
                &format!("mask_decoder.pixel_decoder.norms.{s}"),
                d,
            );
        }
        for l in 0..3 {
            insert_linear(
                &mut m,
                &mut rng,
                prefix,
                &format!("mask_decoder.mask_embedder.layers.{l}"),
                d,
                d,
            );
        }
        insert_conv(
            &mut m,
            &mut rng,
            prefix,
            "mask_decoder.instance_projection",
            d,
            d,
            1,
            true,
            mlx_layout,
        );
        insert_conv(
            &mut m,
            &mut rng,
            prefix,
            "mask_decoder.semantic_projection",
            d,
            1,
            1,
            true,
            mlx_layout,
        );

        m
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(&x, &y)| {
                assert!(x.is_finite() && y.is_finite(), "non-finite value: {x} vs {y}");
                (x - y).abs()
            })
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn sam3_mlx_synthetic_cpu_end_to_end_and_caching() {
        let cfg = Config::from_json(&minimal_config_json("sam3", "gelu", false)).unwrap();
        let pp = PreprocessConfig {
            width: 32,
            height: 32,
            ..PreprocessConfig::default()
        };
        let mut tensors = synthetic_tensors(&cfg, 7, "", false);
        let model =
            Sam3Mlx::from_tensors(cfg.clone(), pp.clone(), None, &mut tensors, Device::Cpu, Dtype::Float32).unwrap();

        let pixels: Vec<u8> = (0..(20 * 15 * 3)).map(|i| ((i * 37) % 256) as u8).collect();
        let rgb = Rgb8 {
            pixels: &pixels,
            width: 20,
            height: 15,
        };
        let img = model.encode_image(rgb).unwrap();
        assert_eq!((img.grid_h, img.grid_w), (8, 8));

        let txt1 = model
            .encode_text_tokens(&[1, 5, 9, 2, 2, 2], &[true, true, true, true, false, false])
            .unwrap();
        let txt2 = model
            .encode_text_tokens(&[1, 14, 2, 2, 2, 2], &[true, true, true, false, false, false])
            .unwrap();

        let raw1 = model.segment_raw(&img, &txt1).unwrap();
        let raw1_again = model.segment_raw(&img, &txt1).unwrap();
        let raw2 = model.segment_raw(&img, &txt2).unwrap();

        assert_eq!(raw1.pred_logits.len(), 5);
        assert_eq!(raw1.pred_boxes_xyxy.len(), 20);
        assert_eq!((raw1.mask_width, raw1.mask_height), (32, 32));
        assert_eq!(raw1.pred_masks.len(), 5 * 32 * 32);
        assert_eq!(raw1.semantic_seg.len(), 32 * 32);
        assert!(raw1.presence_logit.is_finite());
        assert!(raw1.pred_logits.iter().all(|v| v.is_finite()));
        assert!(raw1.pred_masks.iter().all(|v| v.is_finite()));

        // Feature reuse is exact and different prompts produce different logits.
        assert_eq!(raw1.pred_logits, raw1_again.pred_logits);
        assert!(max_abs_diff(&raw1.pred_logits, &raw2.pred_logits) > 1e-4);

        // Input validation.
        assert!(model.encode_text_tokens(&[], &[]).is_err());
        for id in [-1, cfg.text.vocab_size as i32] {
            assert!(model.encode_text_tokens(&[id], &[true]).is_err());
        }
        assert!(model.encode_text_tokens(&[1, 2], &[false, false]).is_err());
        assert!(model.encode_text_tokens(&[1, 2], &[false, true]).is_err());

        // Also test detector_model. prefix + MLX OHWI layout + QuickGelu.
        let cfg2 = Config::from_json(&minimal_config_json("sam3", "quick_gelu", true)).unwrap();
        let mut tensors2 = synthetic_tensors(&cfg2, 11, "detector_model.", true);
        let model2 = Sam3Mlx::from_tensors(cfg2, pp, None, &mut tensors2, Device::Cpu, Dtype::Float32).unwrap();
        let img2 = model2.encode_image(rgb).unwrap();
        let txt = model2
            .encode_text_tokens(&[1, 7, 2, 2], &[true, true, true, false])
            .unwrap();
        let seg = model2
            .segment_features(&img2, &txt, PostprocessOptions::default())
            .unwrap();
        assert!(seg.presence_score.is_finite());
    }

    #[test]
    fn sam3_mlx_synthetic_gpu_matches_cpu() {
        if !barz_testing::gpu_present() {
            return;
        }
        // Disable TF32 before MLX initializes in this nextest process so GPU Float32 matches CPU Float32.
        // SAFETY: nextest runs each test in its own process before MLX starts.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
        let cfg = Config::from_json(&minimal_config_json("sam3", "gelu", false)).unwrap();
        let pp = PreprocessConfig {
            width: 32,
            height: 32,
            ..PreprocessConfig::default()
        };
        let mut t_cpu = synthetic_tensors(&cfg, 19, "", false);
        let mut t_gpu = synthetic_tensors(&cfg, 19, "", false);
        let mut t_bf16 = synthetic_tensors(&cfg, 19, "", false);

        let cpu =
            Sam3Mlx::from_tensors(cfg.clone(), pp.clone(), None, &mut t_cpu, Device::Cpu, Dtype::Float32).unwrap();
        let gpu =
            Sam3Mlx::from_tensors(cfg.clone(), pp.clone(), None, &mut t_gpu, Device::Gpu, Dtype::Float32).unwrap();
        let gpu_bf16 = Sam3Mlx::from_tensors(cfg, pp, None, &mut t_bf16, Device::Gpu, Dtype::BFloat16).unwrap();

        let pixels: Vec<u8> = (0..(18 * 14 * 3)).map(|i| ((i * 53 + 7) % 256) as u8).collect();
        let rgb = Rgb8 {
            pixels: &pixels,
            width: 18,
            height: 14,
        };
        let ids = [1, 4, 11, 2, 2, 2];
        let mask = [true, true, true, true, false, false];

        let r_cpu = cpu
            .segment_raw(
                &cpu.encode_image(rgb).unwrap(),
                &cpu.encode_text_tokens(&ids, &mask).unwrap(),
            )
            .unwrap();
        let r_gpu = gpu
            .segment_raw(
                &gpu.encode_image(rgb).unwrap(),
                &gpu.encode_text_tokens(&ids, &mask).unwrap(),
            )
            .unwrap();
        let r_bf16 = gpu_bf16
            .segment_raw(
                &gpu_bf16.encode_image(rgb).unwrap(),
                &gpu_bf16.encode_text_tokens(&ids, &mask).unwrap(),
            )
            .unwrap();

        assert!(max_abs_diff(&r_cpu.pred_logits, &r_gpu.pred_logits) < 1e-4);
        assert!((r_cpu.presence_logit - r_gpu.presence_logit).abs() < 1e-4);
        assert!(max_abs_diff(&r_cpu.pred_boxes_xyxy, &r_gpu.pred_boxes_xyxy) < 1e-4);
        assert!(max_abs_diff(&r_cpu.pred_masks, &r_gpu.pred_masks) < 1e-4);
        assert!(max_abs_diff(&r_cpu.semantic_seg, &r_gpu.semantic_seg) < 1e-4);

        // BF16 stays finite and close to Float32 on synthetic weights.
        assert!(r_bf16.presence_logit.is_finite());
        assert!(max_abs_diff(&r_cpu.pred_boxes_xyxy, &r_bf16.pred_boxes_xyxy) < 5e-2);
        assert!(max_abs_diff(&r_cpu.pred_logits, &r_bf16.pred_logits) < 5e-2);
    }
}
