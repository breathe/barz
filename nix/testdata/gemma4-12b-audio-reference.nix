# Gemma 4 12B (`gemma4_unified`) audio input and causal-audio decoder reference,
# computed by transformers 5.27.1 on Google's published weights in float32 on the CPU
# (hf_gemma4_12b_audio_reference.py): for all 10 test clips (two CC0 speech recordings,
# silence, quiet float32 tone, 1/639/640/641 framing boundaries, 480,000-sample 30 s clip,
# and C-major triad), embedder outputs and measured RMS scales; greedy float32 speech
# transcriptions with WER and chord probe; plus teacher-forced top-64 next-token
# distributions (>= 200 post-prompt positions) including a 1,024 sliding-window straddle
# and a mixed image+audio prompt.
# Reads the 22.3 GiB BF16 weights (~68 GiB peak RSS in float32 on M5 Max).
{
  lib,
  callPackage,
  runCommand,
  qwen4-transformers,
  gemma-4-12b-it-hf,
}:
let
  clips = callPackage ./gemma4-12b-audio-clips.nix { };
  images = callPackage ./gemma4-vision-images.nix { };
  texts = ../../crates/barz-gen/testdata/gemma4-reference-texts.json;
  model = builtins.toFile "gemma4-12b-audio-reference-model.json" (
    builtins.toJSON {
      inherit (gemma-4-12b-it-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) gemma-4-12b-it-hf.files;
    }
  );
in
runCommand "barz-gemma4-12b-audio-reference-testdata" { nativeBuildInputs = [ qwen4-transformers ]; } ''
  mkdir -p "$out/images"
  cp -r ${clips} "$out/clips"
  chmod -R u+w "$out/clips"
  cp ${images}/coffee.png "$out/images/coffee.png"
  chmod u+w "$out/images/coffee.png"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_gemma4_12b_audio_reference.py} ${gemma-4-12b-it-hf} ${clips} ${images} ${texts} ${model} "$out"
''
