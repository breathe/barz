# Depth Anything V2 Small only (Apache-2.0). Larger models have separate terms.
{ fetchurl, linkFarm }:
let
  revision = "5426e4f0f36572d16453bbda7a8389317b1bef99";
  file = name: sha256: {
    inherit name;
    path = fetchurl {
      url = "https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/${revision}/${name}";
      inherit sha256;
    };
  };
in
linkFarm "da2-small" [
  (file "config.json" "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75")
  (file "preprocessor_config.json" "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84")
  (file "model.safetensors" "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70")
]
