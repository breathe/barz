{ callPackage, runCommand, litert-torch, silero-vad }:
let
  clips = callPackage ./gemma4-12b-audio-clips.nix { };
in
runCommand "silero-stream-reference" { nativeBuildInputs = [ litert-torch ]; } ''
  export HOME=$TMPDIR
  mkdir "$out"
  ln -s ${silero-vad}/silero.bin "$out/model"
  python ${./silero.py} ${silero-vad.jit} ${clips} "$out"
''
