# dino.txt on Apple silicon

Built with DINO. See the [DINOv3 License](LICENSE) and [source and vocabulary
notices](NOTICE). Keep weights, vocabulary, converted files and reference data
outside the checkout and any shared cache.

Run from the Barz repository root in the development shell. Set `BACKBONE` to your
local ViT-L/16 Hugging Face snapshot, `HEAD_PTH` to the alignment head and text
encoder checkpoint, and `VOCAB` to the local `bpe_simple_vocab_16e6.txt.gz`.
The exact revisions and checksums are in the notice.

```sh
OUT="$HOME/.cache/barz/dinotxt"
env_dir=$(nix build --no-link --print-out-paths .#litert-torch)
"$env_dir/bin/python3" crates/barz-dinotxt/tools/convert_dinotxt.py \
  --backbone-dir "$BACKBONE" --dinotxt-pth "$HEAD_PTH" --vocab "$VOCAB" --out-dir "$OUT"
cargo run --release -p barz-dinotxt --features mlx --example dinotxt_check -- \
  --model-dir "$OUT" --dtype bf16 --bench 20
```

Load `mlx::DinoTxtMlx` once, call `encode_image_cached` per frame and
`encode_text_cached` when prompts change. `score_cached` returns scaled image
logits and a separate unscaled patch cosine map per prompt. Use the maps for
coarse localization. They do not identify instance boundaries. Use NFC text
and decode uncommon HTML entities before tokenization.

For local parity checks see the [reference commands](../../docs/decisions.md).
