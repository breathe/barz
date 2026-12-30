# Memor on Apple silicon (Stages 1–3: SceneMemory, GeometryDecoder, TrackingDecoder, GroundingDecoder)

> **Noncommercial research only.** This crate (`crates/barz-memor`), the
> `facebook/memor` checkpoint, and **any outputs or results produced by running
> them** are governed by Meta's FAIR Noncommercial Research License v1 and FAIR
> Acceptable Use Policy — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
> `barz-memor` is opt-in and must stay out of all application and permissive
> (`MIT OR BSD-3-Clause`) crate dependency graphs.

## Scope (Stages 1–3)

- `SceneMemory` builder (`DINOv3Encoder` 20-layer ViT-7B/16 + `SparseAAT`
  16-layer alternating local/global consolidator) with:
  - Offline bidirectional consolidation (`build_memory`)
  - Online causal group extension (`extend`) via `PackedKVExporter`
  - Exact dense attention for strictly fewer than 32 cumulative views
    (`MAX_DENSE_VIEWS = 31`; cumulative `>= 32` views are refused before any
    state mutation)
  - Explicit `reset()` clearing memory, causal KV, and decoder caches
- `GeometryDecoder` (`VCTKVExporter` + `PoseDecoder`, `ScaleDecoder`, and
  `PointmapDecoder` supporting both bundled `dpt`/`mogev2_conv` and `linear`
  heads) on macOS MLX (`BFloat16` default, plus `Float32`).
- `TrackingDecoder` (sparse `(T, K, ...)` and dense `(T, H, W, ...)` 4D point
  tracking sharing `GeometryDecoder`'s projected VCT KV bank, with `source`,
  `target`, or explicit-view camera frames, 3D points, visibility, confidence,
  pixel-space UV, and radial-log-inverted 3D displacement).
- `GroundingDecoder` (3D referring language grounding: standalone uncased
  WordPiece tokenizer reading `memor.grounding_vocab` from
  `grounding/model.safetensors` metadata with zero external `jinaai/*` files,
  12-layer ALiBi Jina-BERT text encoder with prompt-only caching, 4-layer
  dual-stream VCT over ephemeral per-layer scene-memory KV banks dropped before
  return, FP32 3D point and optional camera rotation/translation conditioning,
  and explicit Memor metric coordinate conversion via
  `GeometryPrediction::to_memor_coordinate`).
- `NavigationDecoder` is intentionally skipped.

The tokenizer handles common Latin accents and punctuation with built-in tables.
Prompts using other Unicode marks or punctuation can tokenize differently from
the Python reference, which uses the full Unicode database.

## Local Weights & Usage

Keep all downloaded weights, reference outputs, and fixtures strictly local
outside Git, Nix, and shared caches. No weight conversion is needed: `barz-memor`
loads `config.json` and `model.safetensors` directly from your local
`facebook/memor` directory (pinned revision and SHA-256 checksums are in
[`NOTICE`](NOTICE)).

Run from the Barz repository root in the development shell:

```sh
# 1. Generate local exact_eager reference tensors (2 and 4 views, offline + online; add --with-tracking / --with-grounding for Stages 2–3):
PY=$(nix build --no-link --print-out-paths .#litert-torch)/bin/python3
"$PY" crates/barz-memor/tools/memor_reference.py \
  --memor-src "$MEMOR_SRC" \
  --model-dir "$MEMOR_HF_DIR" \
  --out-dir "$MEMOR_REF_DIR" \
  --with-tracking \
  --with-grounding \
  --dtype bf16

# 2. Check finiteness and report numerical differences in Rust/MLX:
cargo run --release -p barz-memor --features mlx --example memor_check -- \
  --model-dir "$MEMOR_HF_DIR" \
  --verify "$MEMOR_REF_DIR/reference_bf16_128x128.safetensors" \
  --with-tracking \
  --with-grounding \
  --dtype bf16
```

## Removing Local Files & Crate

1. Remove all local weights, reference source, and generated fixtures listed in
   your local `LOCAL_INVENTORY.txt` (for example
   `rm -rf /path/to/local/memor`).
2. To remove the crate from a workspace fork, delete `crates/barz-memor/`,
   remove `"crates/barz-memor"` from the root `Cargo.toml`, and remove its
   exclusion entry from the root `LICENSE`.
