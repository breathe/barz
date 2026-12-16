# The wheels nixpkgs lacks, or has at another version, for litert-torch 0.11.1: each pinned
# by the sha256 PyPI lists for it. The native ones (litert-converter, ai-edge-litert) are
# per system and per Python, here CPython 3.14, nixpkgs' python3. litert-converter has no
# aarch64-linux wheel. To move litert-torch, read its requires_dist on PyPI and move these
# together.
let
  pypi = path: sha256: {
    url = "https://files.pythonhosted.org/packages/${path}";
    inherit sha256;
  };
in
{
  litert-torch = {
    version = "0.11.1";
    src = pypi "c2/f9/341bdc56c0333aa45807ab0a3ed3964230ab7f7ea88b5ff9835a5776119d/litert_torch-0.11.1-py3-none-any.whl" "9069c77628c2ec6f8bd1e4661be4efbcf02195b1206669751a5298bc0631d5b9";
  };
  litert-quantizer = {
    version = "0.12.0";
    src = pypi "d4/84/3c53da6c4f6ce54f45997bdab1f08058baae1827cb6f3801711517f286a5/litert_quantizer-0.12.0-py3-none-any.whl" "3a4d702ed7054af4d6a5db597fa44b2115e7bceadf4a7c1bf8fa72846f5cbf86";
  };
  litert-lm-builder = {
    version = "0.20.1";
    src = pypi "5d/96/57e534a7b0d4d08e301cc57ee4597135f83b9f4d7a8a349a4946800828ee/litert_lm_builder-0.20.1-py3-none-any.whl" "94f8eae6aa9f9468b7b9d050e05ee8f90ca723fc131d55a66d321f355ba134b3";
  };
  xdsl = {
    version = "0.28.0";
    src = pypi "4e/8f/dc2ed0560ead5aacb2bdb2dc60df0b0429836a04b8dc96ed69ba533b83b4/xdsl-0.28.0-py3-none-any.whl" "3ce2427f23b45f60cdaad0204a4e6520aa4433bbbc4a9c7d16b1107c9750ef86";
  };
  # The MLIR → flatbuffer converter litert-torch lowers through.
  litert-converter = {
    version = "0.6.0";
    src = {
      aarch64-darwin = pypi "3b/cf/434972934505ce3b4e19292ee714f2e058245c25b0a7076808eabff822b4/litert_converter-0.6.0-cp314-cp314-macosx_12_0_arm64.whl" "3edc3c190b6a445f6c128f0c300bf56407f04d1712909fd061e6ccbd37e1bfa6";
      x86_64-linux = pypi "e4/9f/208e25c03a6077332b560c2932e982dc5f019dddc9c9cac076dccc91a7c2/litert_converter-0.6.0-cp314-cp314-manylinux_2_27_x86_64.whl" "719ec22fccf88d74bcc3d3f5286a4cbb2d6cd27b0356f9124599ead0305d46d1";
    };
  };
  # LiteRT's Python interpreter, which litert-torch imports for its schema and model utils.
  ai-edge-litert = {
    version = "2.4.1";
    src = {
      aarch64-darwin = pypi "33/d2/2b5e0142f06553c28791ed5b06c4c9468acb197d07c315de4e1f76e66572/ai_edge_litert-2.4.1-cp314-cp314-macosx_12_0_arm64.whl" "1c3c9300efe43ad7ea27341650b209f1182471990aed32d69d85323d9467a9ba";
      x86_64-linux = pypi "d1/ad/5b879afbca7b2999adb51ca4a18f68c0c9b2cef1425ae55bbcb91f5f48e9/ai_edge_litert-2.4.1-cp314-cp314-manylinux_2_27_x86_64.whl" "19716ebfd236841370fd150039d1a4e704699ce415e87f3449c4c12627edd67c";
    };
  };
}
