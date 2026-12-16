# Gemma 4 E2B, instruction-tuned, as Google publishes it on Hugging Face (Apache-2.0, not
# gated): every file of the repository at one commit, each pinned by its sha256, assembled
# into the directory layout transformers and litert-torch read.
{ fetchurl, linkFarm }:
let
  repo = "google/gemma-4-E2B-it";
  commit = "4adf15748de9e1a0097b6274cee9c15836c41c37";
  file =
    path: sha256:
    fetchurl {
      name = "gemma-4-e2b-it-${builtins.replaceStrings [ "/" ] [ "-" ] path}";
      url = "https://huggingface.co/${repo}/resolve/${commit}/${path}";
      inherit sha256;
    };
  files = {
    "config.json" = "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330";
    "generation_config.json" = "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de";
    "processor_config.json" = "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c";
    "chat_template.jinja" = "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5";
    "tokenizer.json" = "ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2";
    "tokenizer_config.json" = "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633";
    # 10.2 GB of weights.
    "model.safetensors" = "2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550";
  };
  fetched = builtins.mapAttrs file files;
in
(linkFarm "gemma-4-e2b-it" fetched).overrideAttrs {
  # Each file on its own too, so what reads only the tokenizer does not fetch the weights.
  passthru = {
    inherit repo commit;
    files = fetched;
  };
}
