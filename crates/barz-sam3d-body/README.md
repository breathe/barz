# SAM 3D Body on Apple silicon

This optional crate and its tools use the [SAM License](LICENSE). See [NOTICE](NOTICE)
for provenance. Applications enable the `mlx` feature and call
`Sam3dBodyMlx::load` once, then `estimate` with RGB bytes, the image dimensions
and a person box in pixel coordinates. Person detection is up to the caller.

## Local setup

Keep the inputs and generated files outside the checkout and shared caches.
Run these commands in the Barz development shell from the repository root.
Set `SAM_DIR` to your authorized local [DINOv3 checkpoint](https://huggingface.co/facebook/sam-3d-body-dinov3)
directory containing `model.ckpt` and `model_config.yaml`. Set `MHR_DIR` to the
directory with `rig.npz` and `lod1.npz` from [MHR v1.2.2](https://github.com/facebookresearch/MHR/releases/tag/v1.2.2).
For LOD 3 output add `lod3.npz`. The decoder always uses LOD 1 internally.

Convert once using the pinned Python environment. Only the converter needs Python.

```sh
export SAM_OUT="$HOME/.cache/barz/sam3d-local"
python_env=$(nix build --no-link --print-out-paths .#litert-torch)
"$python_env/bin/python3" crates/barz-sam3d-body/tools/convert_sam3d_body.py \
  --src-dir "$SAM_DIR" --out-dir "$SAM_OUT"
```

Set `PERSON_PNG` to a local PNG. Adjust the example box to the person's left,
top, right and bottom edges. Omit both image and box for a synthetic mannequin.

```sh
cargo run --release -p barz-sam3d-body --features mlx --example sam3d_body_check -- \
  --model-dir "$SAM_OUT" --mhr-assets "$MHR_DIR" --image "$PERSON_PNG" \
  --bbox 100,40,500,720 --mode body --dtype f16 --lod 1 --out-obj "$SAM_OUT/person.obj"
```

Use `--mode full` for hand refinement. For local numerical comparisons, the
[measurement commands](../../docs/decisions.md) generate a reference and run
`--verify`. This reports distances to the reference without a quality threshold.
