# A Python with torch and transformers 5.27.1, the first transformers that has Qwen4
# (`qwen4_moe`): what computes Qwen4's references. nixpkgs' transformers (5.22.1, the
# converter's) has only an experimental `qwen4_exp`, so this one is PyPI's wheel, pinned
# by the sha256 PyPI lists for it, over nixpkgs' torch and the rest.
{ python3, fetchurl }:
let
  py = python3.pkgs;
  transformers = py.transformers.overridePythonAttrs (_: {
    version = "5.27.1";
    format = "wheel";
    pyproject = null;
    src = fetchurl {
      url = "https://files.pythonhosted.org/packages/07/b3/ddfec4c96dec0665e71b5d3df9137959e934888d392fa491532b90e8ba12/transformers-5.27.1-py3-none-any.whl";
      sha256 = "fa82934c056b7cbec8f5db14b2a9ed6ea80ca9e61594f35e434ce208ed5f3ca8";
    };
    # Its requirement ranges lag nixpkgs. It asks for kernels too, which serves only
    # optional kernels from the hub, which a reference on the CPU does not load.
    pythonRelaxDeps = true;
    pythonRemoveDeps = [ "kernels" ];
    doCheck = false;
    pythonImportsCheck = [ "transformers.models.qwen4_moe" ];
  });
in
python3.withPackages (p: [
  transformers
  p.torch
  p.safetensors
  p.numpy
  # For the image processor.
  p.pillow
  p.torchvision
])
