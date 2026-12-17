# Dawn, Chromium's WebGPU implementation, as one shared library (libwebgpu_dawn.so) with its
# headers: what LiteRT's WebGPU accelerator runs on (./default.nix). Linux only, Vulkan only.
#
# At the release LiteRT's Bazel build pins (third_party/dawn/workspace.bzl, _DAWN_VERSION),
# not the newer Chromium build ML Drift's CMake names: the accelerator's sources are LiteRT's,
# and its Bazel files are the reference for how it is built. Dawn's own dependencies are each
# at the revision Dawn's DEPS names; Dawn's CMake would fetch them with git
# (DAWN_FETCH_DEPENDENCIES), so here they are pinned and handed over as directories. Abseil
# is LiteRT's, the one the accelerator links: Dawn's DEPS names Chromium's mirror, of nearly
# the same date, and Dawn needs nothing newer.
#
# Shared, not static: the static bundle carries its own Abseil, which would meet LiteRT's in
# the accelerator. The shared one exports only the WebGPU C API (wgpu*) and keeps Abseil and
# Tint inside. Dawn opens libvulkan.so.1 at run time, as the accelerator's RUNPATH resolves it.
{
  lib,
  stdenv,
  fetchzip,
  cmake,
  ninja,
  python3,
  patchelf,
  vulkan-loader,
  abseil-src,
}:
let
  src =
    name: url: hash:
    fetchzip {
      name = "dawn-dep-${name}";
      inherit url hash;
    };
  version = "20260720.160313";
  deps = {
    # third_party/<directory> = source, at DEPS' revision.
    "spirv-headers/src" =
      src "spirv-headers"
        "https://github.com/KhronosGroup/SPIRV-Headers/archive/29981f65241605e08b0ede4cfeb999fe3b723c6a.tar.gz"
        "sha256-tGY4H3+5p9M5LBK/xxRdMT9CX+qq3e7fPkaftnpjU9I=";
    "spirv-tools/src" =
      src "spirv-tools"
        "https://github.com/KhronosGroup/SPIRV-Tools/archive/0d6fd73ca73830ccab5fa1f00ed5ed40124e2c55.tar.gz"
        "sha256-hmy+EbCdD9ec7T1dofPtlbUnZc/65x0T5OCaiEtWAOM=";
    "vulkan-headers/src" =
      src "vulkan-headers"
        "https://github.com/KhronosGroup/Vulkan-Headers/archive/e3b1eec08173d6b825cd3ac88c885a63b621504a.tar.gz"
        "sha256-tAYvYx/Mqvf/I177xmx7oLZVc7S7GK3MArY3i+FCYuw=";
    "vulkan-utility-libraries/src" =
      src "vulkan-utility-libraries"
        "https://github.com/KhronosGroup/Vulkan-Utility-Libraries/archive/c279fa4350059faac3d2365df0538977e7e5b097.tar.gz"
        "sha256-rzs1q5idVFebNVCB27knKA0EGRQMnRbK0dnD+yOUrIw=";
    "webgpu-headers/src" =
      src "webgpu-headers"
        "https://github.com/webgpu-native/webgpu-headers/archive/b3f67b89929c133403fd95638be4ef96b56ddca0.tar.gz"
        "sha256-pLsvlbh1BCEtfQNejm2XilpelZmNg1/NuLq0agIGqQI=";
  };
in
stdenv.mkDerivation {
  pname = "dawn";
  inherit version;
  src =
    src "dawn" "https://github.com/google/dawn/archive/v${version}.tar.gz"
      "sha256-2LdnML+2VmaTNU/QRkNCw8TIxj4jcJIVGahMr7IUS5o=";

  postUnpack = lib.concatStrings (
    lib.mapAttrsToList (dir: dep: ''
      rm -rf "$sourceRoot/third_party/${dir}"
      cp -R ${dep} "$sourceRoot/third_party/${dir}"
      chmod -R u+w "$sourceRoot/third_party/${dir}"
    '') deps
  );

  nativeBuildInputs = [
    cmake
    ninja
    # Dawn generates its API headers and dispatch code from JSON with Jinja templates.
    (python3.withPackages (p: [ p.jinja2 ]))
  ];

  cmakeFlags = [
    "-DCMAKE_BUILD_TYPE=Release"
    "-DCMAKE_CXX_STANDARD=20"
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
    "-DCMAKE_CXX_VISIBILITY_PRESET=hidden"
    "-DCMAKE_VISIBILITY_INLINES_HIDDEN=ON"
    "-DDAWN_BUILD_MONOLITHIC_LIBRARY=SHARED"
    "-DDAWN_ENABLE_INSTALL=ON"
    "-DDAWN_FETCH_DEPENDENCIES=OFF"
    "-DDAWN_ABSEIL_DIR=${abseil-src}"
    # System jinja2 (above), not Dawn's third_party copy, which DEPS would fetch.
    "-DDAWN_JINJA2_DIR="
    "-DDAWN_MARKUPSAFE_DIR="
    # Vulkan is the one backend: no GL, no windowing (the accelerator draws nothing).
    "-DDAWN_ENABLE_VULKAN=ON"
    "-DDAWN_ENABLE_DESKTOP_GL=OFF"
    "-DDAWN_ENABLE_OPENGLES=OFF"
    "-DDAWN_ENABLE_NULL=OFF"
    "-DDAWN_USE_X11=OFF"
    "-DDAWN_USE_WAYLAND=OFF"
    "-DDAWN_USE_GLFW=OFF"
    "-DDAWN_BUILD_SAMPLES=OFF"
    "-DDAWN_BUILD_TESTS=OFF"
    "-DDAWN_BUILD_BENCHMARKS=OFF"
    "-DDAWN_BUILD_PROTOBUF=OFF"
    "-DTINT_BUILD_TESTS=OFF"
    "-DTINT_BUILD_CMD_TOOLS=OFF"
    "-DTINT_BUILD_BENCHMARKS=OFF"
    "-DTINT_BUILD_IR_BINARY=OFF"
    # ML Drift hands Dawn WGSL; Vulkan takes SPIR-V. Nothing reads SPIR-V in.
    "-DTINT_BUILD_SPV_READER=OFF"
    "-DTINT_BUILD_GLSL_VALIDATOR=OFF"
  ];

  # Release keeps no debug information by default; -g1 keeps line tables, so a crash inside
  # Dawn has file and line (the library is not stripped).
  env.NIX_CFLAGS_COMPILE = "-g1";
  dontStrip = true;

  # Dawn opens libvulkan.so.1 itself, and glibc looks a dlopen up in the caller's RUNPATH:
  # nixpkgs' Vulkan loader, which finds the host's drivers (ICDs) under /run/opengl-driver, as
  # on NixOS.
  postFixup = ''
    ${patchelf}/bin/patchelf --add-rpath ${lib.getLib vulkan-loader}/lib "$out/lib/libwebgpu_dawn.so"
  '';

  meta = {
    description = "Dawn, Chromium's WebGPU implementation (Vulkan backend), as libwebgpu_dawn";
    homepage = "https://dawn.googlesource.com/dawn";
    license = lib.licenses.bsd3;
    platforms = lib.platforms.linux;
  };
}
