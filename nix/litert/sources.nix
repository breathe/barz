# Sources of LiteRT and of every dependency its CMake build would download while
# configuring, each at the revision LiteRT names (tflite/tools/cmake/modules,
# litert/CMakeLists.txt, XNNPACK's cmake/). A Nix build has no network, so they are fetched
# here, pinned by hash, and handed to CMake as directories.
#
# LiteRT is pinned at a commit of its main branch where Google refreshed its prebuilt GPU
# accelerators (2026-12-17, "Update prebuilt binaries of LiteRT"), not at a release tag:
# the accelerators are binaries that call into the runtime through C++ objects (its weight
# loader), so they must be built from the source the runtime is. The v2.4.2 tag ships
# accelerators from October, before the weight loader's methods stopped returning
# absl::Status, and the Metal one crashes calling them. To move LiteRT, move to another
# such commit, re-read every pin there, and change them together.
{
  fetchzip,
  fetchurl,
  runCommand,
  lib,
}:
let
  src =
    name: url: hash:
    fetchzip {
      name = "litert-dep-${name}";
      inherit url hash;
    };
  # The TensorFlow headers TFLite compiles against, each pinned by the sha256 that
  # tflite/tools/cmake/modules/Findtensorflow_headers.cmake names:
  # [ path in the repository, path under the include directory, sha256 ].
  tensorflowRef = "v2.21.0";
  tensorflowFiles = [
    [
      "third_party/fft2d/fft.h"
      "third_party/fft2d/fft.h"
      "2db045d17dfd4b4fa5201e86a1653f0c0b7741e14c927f0c426007127109e825"
    ]
    [
      "third_party/fft2d/fft2d.h"
      "third_party/fft2d/fft2d.h"
      "b24c63e77d5daf3affd7386085c41c046f3ad0c8dcab56a621fd8e84a5af5c1a"
    ]
    [
      "third_party/xla/xla/tsl/framework/convolution/eigen_convolution_helpers.h"
      "xla/tsl/framework/convolution/eigen_convolution_helpers.h"
      "3fd52ebb0f14b9c4f3b3e225d1e7b29c712c3046d34e07936bfec0e0c1f41152"
    ]
    [
      "third_party/xla/xla/tsl/framework/convolution/eigen_spatial_convolutions-inl.h"
      "xla/tsl/framework/convolution/eigen_spatial_convolutions-inl.h"
      "c0bec189723d52b4495dec62e197e2a4ffe7725bc313676984384e8b8fbb7a13"
    ]
    [
      "third_party/xla/xla/tsl/lib/random/philox_random.h"
      "xla/tsl/lib/random/philox_random.h"
      "7a7659f95c59419373261af305736311bfd839b281259703b23f4df9b391a43e"
    ]
    [
      "third_party/xla/xla/tsl/lib/random/random_distributions_utils.h"
      "xla/tsl/lib/random/random_distributions_utils.h"
      "1d65158a878510a1ec5835c5f26962b0ebe45bd56ecaec7e38314a8ac5e7a517"
    ]
    [
      "tensorflow/core/util/stat_summarizer_options.h"
      "tensorflow/core/util/stat_summarizer_options.h"
      "e91f94b2fbb7e3a8d8b99664a1ff2443088ca1433b4372b1fcd2477b78492b3b"
    ]
    [
      "tensorflow/core/util/stats_calculator.h"
      "tensorflow/core/util/stats_calculator.h"
      "8d80ca00444162a55a288b3b7369f314e5cf65a3258387aef4af1df39db08e0a"
    ]
    [
      "third_party/xla/xla/tsl/util/stat_summarizer_options.h"
      "xla/tsl/util/stat_summarizer_options.h"
      "9f7d7cc5de38ae6e97a8982dc386a012ed70144c768ef2525fd25054de41c2b2"
    ]
    [
      "third_party/xla/xla/tsl/util/stats_calculator.cc"
      "xla/tsl/util/stats_calculator.cc"
      "704c6d22240a521a7cbee591cd932121f0f6dcbaf179037758a7f3bd4d851e82"
    ]
    [
      "third_party/xla/xla/tsl/util/stats_calculator.h"
      "xla/tsl/util/stats_calculator.h"
      "f5628ba1fbf39e7c4d2b280ff78c8daba40d9d462a97f8aa2abc0c5371b9f241"
    ]
  ];
in
{
  # The commit, as Nix versions name an unreleased revision.
  version = "2.4.2-unstable-2026-12-17";
  commit = "727e05e58ba3779d6c7b35c6a2058ecf5cb903d7";
  litert =
    src "litert"
      "https://github.com/google-ai-edge/LiteRT/archive/727e05e58ba3779d6c7b35c6a2058ecf5cb903d7.tar.gz"
      "sha256-heIcSdNm+AhWh2NMoLp8obRhYNlIgFv0eG+kCG8o2Pc=";
  "abseil-cpp" =
    src "abseil-cpp" "https://github.com/abseil/abseil-cpp/archive/refs/tags/20260526.0.tar.gz"
      "sha256-O9ClnGm4WSTX3g1Q2VYTMhUtGG52XBwxzgHtWW9WSG0=";
  cpuinfo =
    src "cpuinfo"
      "https://github.com/pytorch/cpuinfo/archive/783a616b2197d7e48d6507210d1d0009fbf1f590.tar.gz"
      "sha256-U5m6rpfmIFTej+gYhNPgJY5gUO42idx2IZIQE8rytkg=";
  egl_headers =
    src "egl_headers"
      "https://github.com/KhronosGroup/EGL-Registry/archive/649981109e263b737e7735933c90626c29a306f2.tar.gz"
      "sha256-X1tK/WB+zm+Y+bYywt6sxUb1cVc4YMZluW+wtiYcjE8=";
  eigen =
    src "eigen"
      "https://gitlab.com/libeigen/eigen/-/archive/48f0b66cb2c41a392f88be7485205f71b97b1a16/eigen-48f0b66cb2c41a392f88be7485205f71b97b1a16.tar.gz"
      "sha256-S41bKTjJ9oCzpuAnyPkqfgKMpXb4H4APiVU0xhcuBZk=";
  farmhash =
    src "farmhash"
      "https://github.com/google/farmhash/archive/0d859a811870d10f53a594927d0d0b97573ad06d.tar.gz"
      "sha256-J0AhHVOvPFT2SqvQ+evFiBoVfdHthZSBXzAhUepARfA=";
  "fft2d" =
    src "fft2d"
      "https://storage.googleapis.com/mirror.tensorflow.org/github.com/petewarden/OouraFFT/archive/v1.0.tar.gz"
      "sha256-mkG6jWuMVzCB433qk2wW/HPA9vp/LivPTDa2c0hFir4=";
  flatbuffers =
    src "flatbuffers" "https://github.com/google/flatbuffers/archive/refs/tags/v25.9.23.tar.gz"
      "sha256-A9nWfgcuVW3x9MDFeviCUK/oGcWJQwadI8LqNR8BlQw=";
  "fp16_headers" =
    src "fp16_headers"
      "https://github.com/Maratyszcza/FP16/archive/0a92994d729ff76a58f692d3028ca1b64b145d91.tar.gz"
      "sha256-m2d9bqZoGWzuUPGkd29MsrdscnJRtuIkLIMp3fMmtRY=";
  gemmlowp =
    src "gemmlowp"
      "https://github.com/google/gemmlowp/archive/16e8662c34917be0065110bfcd9cc27d30f52fdf.tar.gz"
      "sha256-e6AeRhZioIiTG5R+IA9g2GBqI4o74wijJYmqINLOtQs=";
  ml_dtypes =
    src "ml_dtypes"
      "https://github.com/jax-ml/ml_dtypes/archive/00d98cd92ade342fef589c0470379abb27baebe9.tar.gz"
      "sha256-jY3g0+Uebdj+C2HLfXXq1fO/gnJMQQE/AE0RfxjI5f4=";
  "neon2sse" =
    src "neon2sse"
      "https://storage.googleapis.com/mirror.tensorflow.org/github.com/intel/ARM_NEON_2_x86_SSE/archive/a15b489e1222b2087007546b4912e21293ea86ff.tar.gz"
      "sha256-299ZptvdTmCnIuVVBkrpf5ZTxKPwgcGUob81tEI91F0=";
  opencl_headers =
    src "opencl_headers"
      "https://github.com/KhronosGroup/OpenCL-Headers/archive/dcd5bede6859d26833cd85f0d6bbcee7382dc9b3.tar.gz"
      "sha256-94rZeGuVvzQVBvwxpJWiiDs+RxTQqWKs0jeYzqBiQew=";
  opengl_headers =
    src "opengl_headers"
      "https://github.com/KhronosGroup/OpenGL-Registry/archive/0cb0880d91581d34f96899c86fc1bf35627b4b81.tar.gz"
      "sha256-pSONBYgBPhelflF0DA1Uf5jyqLhGU0jr7DF35ZrIYyY=";
  protobuf =
    src "protobuf"
      "https://github.com/protocolbuffers/protobuf/archive/90b73ac3f0b10320315c2ca0d03a5a9b095d2f66.tar.gz"
      "sha256-17WAhwUvxIQD/QCyQglPVElQ38D/J1FA32hZ8Q8kID0=";
  ruy =
    src "ruy" "https://github.com/google/ruy/archive/2af88863614a8298689cc52b1a47b3fcad7be835.tar.gz"
      "sha256-4To1BMUgzj2/sV7USN9W0CgHnpRmaktEspfhwWWeVBc=";
  vulkan_headers =
    src "vulkan_headers"
      "https://github.com/KhronosGroup/Vulkan-Headers/archive/32c07c0c5334aea069e518206d75e002ccd85389.tar.gz"
      "sha256-drdsTSvhhsWqit94G0Nkg5obCp3UaC5F/1/ZwjOmots=";
  xnnpack =
    src "xnnpack"
      "https://github.com/google/XNNPACK/archive/e445d90a182e292084e1dc6c6e6d28d4b8a133cb.tar.gz"
      "sha256-zWvJzvrvIzv9iNNA6zIUv58vIOAM8IaJjrYwHIve/cc=";
  # pthreadpool downloads FXdiv at `master`; FXdiv is archived, and this is its last commit.
  fxdiv =
    src "fxdiv"
      "https://github.com/Maratyszcza/FXdiv/archive/63058eff77e11aa15bf531df5dd34395ec3017c8.tar.gz"
      "sha256-LjX5kivfHbqCIA5pF9qUvswG1gjOFo3CMpX0VR+Cn38=";
  pthreadpool =
    src "pthreadpool"
      "https://github.com/google/pthreadpool/archive/29d52fac2d329118e0223a9348c5ca761bceda5e.tar.gz"
      "sha256-+nyW59Lxeaz8YdKvDFZIJKeOXF5YnzefThFN4uthFkI=";
  kleidiai =
    src "kleidiai"
      "https://gitlab.arm.com/kleidi/kleidiai/-/archive/0ec849c4ee7eecc8e79e6808d20bcdd10e8d137f/kleidiai-0ec849c4ee7eecc8e79e6808d20bcdd10e8d137f.tar.gz"
      "sha256-QFv5yDRL+MiYEUvu3tOJjJbIEHzDZqaj8IjLAorWQAU=";
  safeint =
    src "safeint"
      "https://github.com/dcleblanc/SafeInt/archive/72f0745e26091af6d1186fd91426377f16688ba7.tar.gz"
      "sha256-hLLlaQXZLHtsfkKnZB7KBYLhfFACJsIDOEHnur2iW3A=";
  ml_drift =
    src "ml_drift"
      "https://github.com/google-ai-edge/ml-drift/archive/22c0ba79714537e735efaa5cbb79589f066d5c95.tar.gz"
      "sha256-QauKZgAPQvJmIU/46bbD2TuuSjEb+eNH5Du/eU+Uk6Q=";
  # Google's prebuilt GPU accelerators, from the release's Git LFS objects. The runtime loads
  # one from the directory holding libLiteRt, and accepts only one built for its own ABI, so
  # they move with the release. Each sha256 is the LFS pointer's oid at the tag. Only macOS's
  # Metal one is still used: on Linux the WebGPU accelerator is built from this source
  # (./webgpu), as Google's crashed reading weights the runtime mapped.
  accelerators = {
    aarch64-darwin = fetchurl {
      name = "libLiteRtMetalAccelerator.dylib";
      url = "https://media.githubusercontent.com/media/google-ai-edge/LiteRT/727e05e58ba3779d6c7b35c6a2058ecf5cb903d7/litert/prebuilt/macos_arm64/libLiteRtMetalAccelerator.dylib";
      sha256 = "e2aa4c09fcff21f705332986d2411e782e90bb20bfb482a84feb34d52b95b9f7";
    };
  };
  # The same for iOS, a device and the simulator (Apple silicon), for libLiteRt built for iOS
  # (./build-ios.sh): Google's Metal accelerators of the same commit.
  iosAccelerators = {
    iphoneos = fetchurl {
      name = "libLiteRtMetalAccelerator.dylib";
      url = "https://media.githubusercontent.com/media/google-ai-edge/LiteRT/727e05e58ba3779d6c7b35c6a2058ecf5cb903d7/litert/prebuilt/ios_arm64/libLiteRtMetalAccelerator.dylib";
      sha256 = "a6557b3e52fbb439b625a70bce2c0ff2054f000b279776f1fcf77bd23d4366ad";
    };
    iphonesimulator = fetchurl {
      name = "libLiteRtMetalAccelerator.dylib";
      url = "https://media.githubusercontent.com/media/google-ai-edge/LiteRT/727e05e58ba3779d6c7b35c6a2058ecf5cb903d7/litert/prebuilt/ios_sim_arm64/libLiteRtMetalAccelerator.dylib";
      sha256 = "aaada78776569d797159ed05075cc11af7a69cfda2a17fc8755ed8791d41e823";
    };
  };
  # And for Android (arm64), for libLiteRt built with the NDK (./default.nix, `android`):
  # Google's OpenCL and OpenGL accelerator of the same commit.
  androidAccelerators = {
    arm64-v8a = fetchurl {
      name = "libLiteRtClGlAccelerator.so";
      url = "https://media.githubusercontent.com/media/google-ai-edge/LiteRT/727e05e58ba3779d6c7b35c6a2058ecf5cb903d7/litert/prebuilt/android_arm64/libLiteRtClGlAccelerator.so";
      sha256 = "dbdba227277b51a3f7d714992de0f6ff94b4071a9a293d1b633e04cf1da9ef2e";
    };
  };
  tensorflow_headers = runCommand "litert-dep-tensorflow-headers-${tensorflowRef}" { } (
    lib.concatMapStrings (
      f:
      let
        file = fetchurl {
          url = "https://raw.githubusercontent.com/tensorflow/tensorflow/${tensorflowRef}/${builtins.elemAt f 0}";
          sha256 = builtins.elemAt f 2;
        };
      in
      ''
        install -Dm444 ${file} "$out/${builtins.elemAt f 1}"
      ''
    ) tensorflowFiles
  );
}
