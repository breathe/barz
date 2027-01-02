# MLX + mlx-c built from upstream source on x86_64-linux with AMD ROCm (gfx1151),
# applying the MIT-licensed ROCm backend overlay from lablup/mlxcel (vendored from
# NripeshN/mlx rocm-support and retargeted to upstream ml-explore/mlx).
#
# Split into two derivations (`mlxLib` and `mlx-c-rocm`) so mlx-c rebuilds take seconds
# without recompiling MLX's HIP kernels. macOS continues to build pure upstream MLX via
# ./default.nix untouched.
{
  lib,
  stdenv,
  fetchFromGitHub,
  cmake,
  ninja,
  fmt,
  nlohmann_json,
  openblas,
  python3,
  rocm-therock,
  rocmArchitectures ? "gfx1151",
}:
let
  mlxSrc = fetchFromGitHub {
    owner = "ml-explore";
    repo = "mlx";
    rev = "de54280a69d82dbdb0e7394b696773e7961317cc";
    hash = "sha256-TRvZMdhIWpXb6ukKKiC5rD6/LlZ7oibdGRtyDM4b7q8=";
  };
  # MIT-licensed ROCm overlay (src/lib/mlxcelverse/overlays/rocm/) matching the mlx pin above.
  mlxcel = fetchFromGitHub {
    owner = "lablup";
    repo = "mlxcel";
    rev = "80332016d53a094f29c08bd9bb2924b8b30f2f09";
    hash = "sha256-IXLxKGGKClLlbFP6zK4qWY45ZtQNDCjn4h9U3otD8pc=";
  };
  mlxLib = stdenv.mkDerivation {
    pname = "mlx-rocm";
    version = "0.33.0-de54280a-rocm";
    src = mlxSrc;

    nativeBuildInputs = [
      cmake
      ninja
      python3
    ];

    buildInputs = [
      fmt
      openblas
      rocm-therock
    ];

    cmakeFlags = [
      "-DBUILD_SHARED_LIBS=ON"
      "-DMLX_BUILD_TESTS=OFF"
      "-DMLX_BUILD_EXAMPLES=OFF"
      "-DMLX_BUILD_BENCHMARKS=OFF"
      "-DMLX_BUILD_PYTHON_BINDINGS=OFF"
      "-DMLX_BUILD_METAL=OFF"
      "-DMLX_BUILD_CUDA=OFF"
      "-DMLX_BUILD_ACCELERATE=OFF"
      "-DMLX_BUILD_ROCM=ON"
      "-DMLX_BUILD_GGUF=OFF"
      "-DMLX_USE_CCACHE=OFF"
      "-DUSE_SYSTEM_FMT=ON"
      "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"
      "-DFETCHCONTENT_SOURCE_DIR_JSON=${nlohmann_json.src}"
      "-DROCM_PATH=${rocm-therock}"
      "-DCMAKE_PREFIX_PATH=${rocm-therock}"
      "-DCMAKE_HIP_COMPILER=${rocm-therock}/bin/hipcc"
      "-DCMAKE_HIP_ARCHITECTURES=${rocmArchitectures}"
      "-DMLX_ROCM_ARCHITECTURES=${rocmArchitectures}"
      "-DCMAKE_INSTALL_RPATH=${rocm-therock}/lib;$ORIGIN"
      "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"
    ];

    preConfigure = ''
      # Apply the MIT-licensed ROCm backend overlay (CMakeLists.txt + mlx/).
      cp -f "${mlxcel}/src/lib/mlxcelverse/overlays/rocm/CMakeLists.txt" ./CMakeLists.txt
      cp -R "${mlxcel}/src/lib/mlxcelverse/overlays/rocm/mlx/." ./mlx/
      chmod -R u+w .
      # Allow CPU-only MLX runs when no ROCm GPU is visible (e.g. GPU-less check sandboxes).
      patch -p1 < "${./rocm-cpu-allocator.patch}"
      # HIP's host_defines.h defines `__noinline__` to empty for non-HIPCC host compilers,
      # breaking GCC 16's `<format>` (`[[__gnu__::__noinline__]]`) included via `<chrono>`.
      sed -i 's|#include <rocblas/rocblas.h>|#include <rocblas/rocblas.h>\n#ifndef __HIPCC__\n#undef __noinline__\n#endif|' \
        ./mlx/backend/rocm/device.h
      export ROCM_PATH="${rocm-therock}"
      export HIP_PATH="${rocm-therock}"
    '';
  };
in
stdenv.mkDerivation {
  pname = "mlx-c-rocm";
  version = "0.8.0-rocm";

  src = fetchFromGitHub {
    owner = "ml-explore";
    repo = "mlx-c";
    tag = "v0.8.0";
    hash = "sha256-pgbWKWBY4ii+FPPpj4W79GXQjPT4EMZ8juJdn/Ug+5o=";
  };

  patches = [ ./mlxc-v0.33-compat.patch ];

  nativeBuildInputs = [
    cmake
    ninja
  ];

  buildInputs = [
    mlxLib
  ];

  cmakeFlags = [
    "-DBUILD_SHARED_LIBS=ON"
    "-DMLX_C_BUILD_EXAMPLES=OFF"
    "-DMLX_C_USE_SYSTEM_MLX=ON"
    "-DCMAKE_PREFIX_PATH=${mlxLib}"
    "-DCMAKE_INSTALL_RPATH=${mlxLib}/lib;${rocm-therock}/lib;$ORIGIN"
    "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"
  ];

  passthru = {
    inherit mlxLib;
  };

  meta = {
    description = "MLX with its C interface (libmlxc), built from source with AMD ROCm";
    homepage = "https://github.com/ml-explore/mlx-c";
    license = lib.licenses.mit;
    platforms = [ "x86_64-linux" ];
  };
}
