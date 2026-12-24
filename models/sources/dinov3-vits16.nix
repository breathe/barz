# DINOv3 ViT-S/16 pretrained on LVD-1689M (Meta AI, DINOv3 License, gated on Hugging Face):
# facebook/dinov3-vits16-pretrain-lvd1689m at revision 114c1379950215c8b35dfcd4e90a5c251dde0d32.
#
# Each file is pinned by its sha256 via requireFile so no credentials or gated weights enter
# the repository, and LICENSE.md is linked beside the weights in the store output. Never add
# this package to provable.builds, testEnv, devShells, or any required gate target: every
# ordinary check evaluates and passes without the gated files.
{ requireFile, linkFarm }:
let
  repo = "facebook/dinov3-vits16-pretrain-lvd1689m";
  commit = "114c1379950215c8b35dfcd4e90a5c251dde0d32";
  url = "https://huggingface.co/${repo}";
  file =
    path: sha256:
    let
      name = "dinov3-vits16-${path}";
    in
    requireFile {
      inherit name sha256 url;
      message = ''
        DINOv3 ViT-S/16 weights are gated under Meta's DINOv3 License.
        1. Accept the licence terms at: ${url}
        2. Download ${path} at revision ${commit}
        3. Add it to the local Nix store:
             nix-prefetch-url --name ${name} file:///absolute/path/to/${path}
      '';
    };
  files = {
    "config.json" = "9481247be9f95a134a5599402b4bfc838eecdf9a7fffbf4debd1c70ec213898b";
    "preprocessor_config.json" = "960c41d1f3a7778b936365769a2d90550b318a6c0a53a0296957adacfe5e0dd7";
    "LICENSE.md" = "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e";
    # 86,406,384 bytes (211 float32 tensors).
    "model.safetensors" = "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d";
  };
  fetched = builtins.mapAttrs file files;
in
(linkFarm "dinov3-vits16" fetched).overrideAttrs {
  passthru = {
    inherit repo commit;
    files = fetched;
  };
}
