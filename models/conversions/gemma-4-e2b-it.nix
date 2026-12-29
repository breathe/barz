# Gemma 4 E2B, converted to a LiteRT-LM bundle (.litertlm) by litert-torch, in a build with
# no network. Every choice the exporter would otherwise make for itself is stated here:
#
# - task: text, images, and audio (`multimodal_lm`);
# - target: CPU and GPU, so the decoder, embedders, and vision encoder stay int4 in blocks of
#   32 with float activations (`dynamic_wi4b32_afp32`, byte-identical to the image-only bundle);
# - audio: single 30 s signature (`audio_750`: `[1, 3000, 128] -> [1, 750, 1536]`) quantized
#   to `dynamic_wi8_afp32` (~284 MiB), paired with an unquantized float32 `audio_adapter_750`
#   (~9 MiB) and `eoa`;
# - the LiteRT-LM metadata (start and stop tokens, default sampler, model type), which the
#   exporter would fetch from LiteRT-LM's `main` branch at conversion time, is pinned here
#   at one commit instead;
# - the bundle's uuid, which the builder makes random, is derived from its bytes instead
#   (fix_uuid.py), so the same inputs give the same file. The export log, which has
#   timings, stays in the build log (`nix log`) rather than the output.
{
  fetchurl,
  runCommand,
  litert-torch,
  gemma-4-e2b-it-hf,
}:
let
  liteRtLmCommit = "823e5573a38dfce340f3b5fe1363d0013d7e6601";
  metadata = fetchurl {
    name = "gemma4-LlmMetadataProto.pbtext";
    url = "https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/${liteRtLmCommit}/models/gemma4/LlmMetadataProto.pbtext";
    sha256 = "79b9dec86cd84b431db88e4868ab871aed9f4bcbb497fa5706e3d73b841f7c1a";
  };
in
runCommand "gemma-4-e2b-it-litertlm"
  {
    nativeBuildInputs = [ litert-torch ];
    passthru = { inherit metadata liteRtLmCommit; };
  }
  ''
    export HOME="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0
    python3 -c '
    import os, sys, torch
    from litert_torch.generative.export_hf import export as export_mod
    from litert_torch.generative.export_hf.core import export_lib
    from litert_torch.generative.export_hf.model_ext.gemma4 import audio_exportable

    # Export a single 30 s audio signature (audio_750: 3000 mel frames -> 750 soft tokens)
    # rather than upstream litert-torch 0.11.1 default audio_204 (8 s).
    def get_encoder_inputs_750(self, model_config, **kwargs):
        del model_config
        if kwargs.get("feature_extractor") is None:
            raise ValueError("Feature extractor is required for exporting Gemma4 audio encoder.")
        return {
            "audio_750": (
                {
                    "src_inputs": torch.zeros((1, 3000, 128), dtype=torch.float32),
                    "mask": torch.ones((1, 1, 3000), dtype=torch.bool),
                },
                {},
            )
        }

    def get_adapter_inputs_750(self, model_config, **kwargs):
        del model_config, kwargs
        return {
            "audio_adapter_750": (
                {
                    "features": torch.zeros((1, 750, 1536), dtype=torch.float32),
                    "mask": torch.ones((1, 750), dtype=torch.bool),
                },
                {},
            )
        }

    audio_exportable.LiteRTExportableModuleForGemma4AudioEncoder.get_sample_inputs = get_encoder_inputs_750
    audio_exportable.LiteRTExportableModuleForGemma4AudioAdapter.get_sample_inputs = get_adapter_inputs_750

    # Keep the 9 MiB audio_adapter in unquantized float32; quantize only the 307M Conformer
    # audio_encoder with dynamic_wi8_afp32.
    orig_quantize = export_lib._quantize_and_cleanup
    def quantize_skip_audio_adapter(model_path, quantization_recipe, **kwargs):
        if os.path.basename(model_path) == "audio_adapter.tflite":
            return model_path
        return orig_quantize(model_path, quantization_recipe, **kwargs)
    export_lib._quantize_and_cleanup = quantize_skip_audio_adapter

    export_mod.export(
        sys.argv[1],
        output_dir=sys.argv[2],
        task="multimodal_lm",
        target="cpu_gpu",
        gemma4_vision_token_budgets="70,140,280",
        audio_encoder_quantization_recipe="dynamic_wi8_afp32",
        litert_lm_llm_metadata_override=sys.argv[3],
    )
    ' ${gemma-4-e2b-it-hf} "$TMPDIR/export" ${metadata} \
      2>&1 | grep -v '^W[0-9]* '
    mkdir -p "$out"
    find "$TMPDIR/export" -maxdepth 2 -type f -printf '%P %s\n' > "$out/export-files.txt"
    find "$TMPDIR/export" -maxdepth 2 -name '*.litertlm' -exec cp {} "$out/" \;
    python3 ${./fix_uuid.py} "$out"/model.litertlm
  ''
