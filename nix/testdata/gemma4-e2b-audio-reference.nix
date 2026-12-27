# Gemma 4 E2B audio front end, per-layer Conformer intermediates, causal-audio decoder
# distributions, greedy speech transcriptions, and two-prompt no-speech probes, computed by
# transformers 5.27.1 on Google's published weights in float32 on the CPU
# (hf_gemma4_e2b_audio_reference.py).
#
# Output includes:
# - clips/: all 20 WAVs (10 reused from 12B, 6 E2B boundary lengths, 4 new no-speech clips);
# - mel/: Gemma4AudioFeatureExtractor float32 spectrograms + masks for all 18 clips >= 161
#   samples (including real speech and all 2,999 frames of max_480000);
# - layers/: float32 intermediates after subsample_conv_projection, each Conformer layer
#   0..11, and output_proj on 6 representative clips (andrew_keen, len_321, silence_zero,
#   quiet_tone, chord_c_major, max_480000);
# - embeddings/: final embed_audio outputs (num_tokens x 1536 float32) for all 18 clips;
# - references/: teacher-forced top-64 next-token distributions (>= 200 post-prompt
#   positions total, including 512 sliding-window straddle and mixed image+audio);
# - index.json: deterministic metadata, processor/mask assertions, greedy transcriptions
#   and two-prompt no-speech probe outputs (no timings or host stats).
{
  lib,
  callPackage,
  runCommand,
  qwen4-transformers,
  gemma-4-e2b-it-hf,
  gemma4-e2b-audio-clips,
}:
let
  images = callPackage ./gemma4-vision-images.nix { };
  texts = ../../crates/barz-gen/testdata/gemma4-reference-texts.json;
  model = builtins.toFile "gemma4-e2b-audio-reference-model.json" (
    builtins.toJSON {
      inherit (gemma-4-e2b-it-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) gemma-4-e2b-it-hf.files;
    }
  );
in
runCommand "barz-gemma4-e2b-audio-reference-testdata" { nativeBuildInputs = [ qwen4-transformers ]; } ''
  mkdir -p "$out/images"
  cp -r ${gemma4-e2b-audio-clips} "$out/clips"
  chmod -R u+w "$out/clips"
  cp ${images}/coffee.png "$out/images/coffee.png"
  chmod u+w "$out/images/coffee.png"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_gemma4_e2b_audio_reference.py} ${gemma-4-e2b-it-hf} ${gemma4-e2b-audio-clips} ${images} ${texts} ${model} "$out"
''
