//! Gemma 4's vision models from the bundle barz converts: every exported budget compiles and
//! runs. Its values against transformers', on the CPU and the GPU, are the vision reference's
//! to check (gemma4_vision_reference.rs).
//!
//! The bundle is test data of the checks' shell only (flake.nix, `testEnv`); a plain
//! `cargo test` skips these. Not on aarch64-linux, which has no converter.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

use barz_gen::models::gemma4::litert::vision::{Gemma4Vision, PATCH_FLOATS, PATCHES_PER_TOKEN, VisionOptions};
use barz_litert::{Accelerators, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use std::path::PathBuf;

fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

fn load(accelerators: Accelerators) -> Gemma4Vision {
    let dir = PathBuf::from(std::env::var("BARZ_GEMMA4_BUNDLE").unwrap());
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let options = VisionOptions {
        accelerators,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        },
        ..VisionOptions::default()
    };
    Gemma4Vision::load(&bundle, options).unwrap()
}

/// A smooth synthetic image filling `budget`'s patches: a grid of patches, each pixel a
/// gradient in [0, 1], with `[x, y]` positions in the grid (the exact layout transformers
/// uses is the vision reference's to settle; this exercises the models).
fn synthetic(budget: usize) -> (Vec<f32>, Vec<i32>) {
    let n = budget * PATCHES_PER_TOKEN;
    let columns = (1..=n).rev().find(|c| n.is_multiple_of(*c) && c * c <= n * 2).unwrap();
    let mut patches = Vec::with_capacity(n * PATCH_FLOATS);
    let mut positions = Vec::with_capacity(n * 2);
    for p in 0..n {
        let (x, y) = (p % columns, p / columns);
        positions.extend([x as i32, y as i32]);
        patches.extend((0..PATCH_FLOATS).map(|i| ((x * 7 + y * 3 + i) % 256) as f32 / 255.0));
    }
    (patches, positions)
}

#[test]
fn encodes_at_every_budget_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let mut vision = load(Accelerators::CPU);
    assert_eq!(vision.budgets(), [70, 140, 280]);
    let eoi = vision.end_of_image();
    assert_eq!(eoi.len(), 1536);
    assert!(eoi.iter().all(|x| x.is_finite()) && eoi.iter().any(|&x| x != 0.0));
    for budget in vision.budgets() {
        let (patches, positions) = synthetic(budget);
        let image = vision.encode(budget, &patches, &positions).unwrap();
        assert_eq!(image.embeddings.len(), budget * 1536);
        assert!(image.embeddings.iter().all(|x| x.is_finite()));
        let valid = image.valid.iter().filter(|v| **v).count();
        eprintln!("budget {budget}: {valid} valid soft tokens");
        assert!(valid > 0);
    }
}
