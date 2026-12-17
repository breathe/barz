# Gemma 4 E2B, converted to a LiteRT-LM bundle (.litertlm) by litert-torch, in a build with
# no network. Every choice the exporter would otherwise make for itself is stated here:
#
# - task: text and images (the checkpoint also has an audio encoder, which this leaves out);
# - target: CPU and GPU, so weights are int4 in blocks of 32 with float activations
#   (`dynamic_wi4b32_afp32`, the exporter's default for this target);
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
    python3 -m litert_torch.generative.export_hf ${gemma-4-e2b-it-hf} \
      --output_dir="$TMPDIR/export" \
      --task=image_text_to_text \
      --target=cpu_gpu \
      --gemma4_vision_token_budgets=70,140,280 \
      --litert_lm_llm_metadata_override=${metadata} \
      2>&1 | grep -v '^W[0-9]* '
    mkdir -p "$out"
    find "$TMPDIR/export" -maxdepth 2 -type f -printf '%P %s\n' > "$out/export-files.txt"
    find "$TMPDIR/export" -maxdepth 2 -name '*.litertlm' -exec cp {} "$out/" \;
    python3 ${./fix_uuid.py} "$out"/model.litertlm
  ''
