# barz's test images for Gemma 4's image input (vision_images.py): scikit-image's public-domain
# and CC0 samples, from nixpkgs' pinned source of it, crops of them and two drawn ones, all as
# PNG, with images.json recording each one's source and licence.
{
  runCommand,
  python3,
}:
let
  python = python3.withPackages (ps: [
    ps.pillow
    ps.numpy
  ]);
in
runCommand "barz-gemma4-vision-images" { nativeBuildInputs = [ python ]; } ''
  mkdir -p "$out"
  python3 -I ${./vision_images.py} ${python3.pkgs.scikit-image.src}/src/skimage/data "$out"
''
