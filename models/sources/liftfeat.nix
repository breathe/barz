# LiftFeat (arXiv 2505.03422), a small local feature network, as its authors publish it on
# GitHub: the files barz reads, at one commit, each pinned by its sha256. Its README states
# the licence, Apache-2.0; the repository holds no LICENSE file, so the README is here too.
#
# Not the whole repository: its demonstration pictures are 20 MB, and the rest is training
# and evaluation code barz does not run.
{ fetchurl, linkFarm }:
let
  repo = "lyp-deeplearning/LiftFeat";
  commit = "ec73fa69b1b5a32d0153ef883c9613a9de1eaa5c";
  file =
    path: sha256:
    fetchurl {
      name = "liftfeat-${builtins.replaceStrings [ "/" ] [ "-" ] path}";
      url = "https://raw.githubusercontent.com/${repo}/${commit}/${path}";
      inherit sha256;
    };
  files = {
    "README.md" = "c8a3d4faf03b756af72a42d6e7b12e7b546ee55ded7803f1121c3a94ca15831c";
    # The network, and the attention it runs over every cell.
    "models/model.py" = "e5ee1e35230f7404366f2278b3fb272b29ce529288bcca08776392db9a2e30e1";
    "utils/featurebooster.py" = "f063b4f7587f4f7447e4ed6c4e6c913c5dac685dcd9af8b103a3910c18f576cc";
    "utils/config.py" = "ce9922b4c4ae559a8156da3f67ae5f631270a78201aefa4a2d0352514e73e362";
    # 8 MB of weights.
    "weights/LiftFeat.pth" = "0da33b2216bde964989f3d13e9b9c9cbdd65c98fb05fb4d4771b7d2f3a807c8b";
    # Its two sample photographs: one building, on different days and from different places.
    "assert/ref.jpg" = "140a4bb3b353c215e20d1abfa18e264669df3950e1933df8a26448c0d9900838";
    "assert/query.jpg" = "d49dd4628d36baaa8f47eedace5c6c45fd67e47bbf5aecf8ff8427fd82e5e463";
  };
in
(linkFarm "liftfeat" (builtins.mapAttrs file files)).overrideAttrs {
  passthru = {
    inherit repo commit;
  };
}
