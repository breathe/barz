{ callPackage, runCommand, da2-small }:
let
  python = callPackage ./qwen4-transformers.nix { };
  images = callPackage ./gemma4-vision-images.nix { };
in
runCommand "da2-small-reference" { nativeBuildInputs = [ python ]; } ''
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1
  mkdir -p "$out"
  python3 ${./da2_reference.py} ${da2-small} ${images} "$out"
''
