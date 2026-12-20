# MLX, Apple's array library for Apple silicon, with its C interface (mlx-c): libmlxc and
# libmlx, for the build host, a Mac.
#
# Built from source with CMake, the GPU included, but for one file. MLX's Metal kernels
# are compiled to a library of shaders (mlx.metallib) by Xcode's `metal`, which is not open
# source and which Nix does not have; nixpkgs' MLX is built without the GPU for that
# reason. Here the shaders are the ones Apple compiled for the same release, taken from
# its `mlx-metal` wheel and pinned by hash, as LiteRT's Metal accelerator is Google's; the
# C++ that calls them is built here, for the same macOS, so both have the same kernels.
#
# The build still asks `metal` two things that are not compilations: its language version,
# and the order a kernel's headers are included in (for the kernels MLX carries as source
# and has Metal compile when first used). ./xcrun.sh answers both, the second with clang's
# preprocessor, so the build needs no Xcode.
#
# mlx-c names the MLX it is written against; the three pins move together.
{
  lib,
  stdenv,
  fetchFromGitHub,
  fetchzip,
  cmake,
  ninja,
  zsh,
  fmt,
  nlohmann_json,
  apple-sdk_27,
  darwinMinVersionHook,
  writeShellScriptBin,
  runCommand,
  fetchurl,
  unzip,
}:
let
  # The oldest macOS it runs on, which is the one Apple's kernels below are built for: the
  # first whose Metal has the kernels MLX writes for the M5's GPU (its `nax` kernels).
  macos = "26.2";
  # Metal's language version for that macOS (`__METAL_VERSION__` as Xcode 27.3 gives it).
  metalVersion = "400";
  mlx = fetchFromGitHub {
    owner = "ml-explore";
    repo = "mlx";
    tag = "v0.32.4";
    hash = "sha256-Bs8c1+GvJuUsrB/KrW6Sjfe8noS8P+M7dwBQY0XJtaU=";
  };
  # The compiled kernels of that release, for macOS 26 (built for 26.2 and later).
  metallib =
    runCommand "mlx-metallib-0.32.4"
      {
        nativeBuildInputs = [ unzip ];
        wheel = fetchurl {
          url = "https://files.pythonhosted.org/packages/2a/d6/4340ed6e184f71693d7f531c9ae55d677451351245760d71f8dd714dcbe5/mlx_metal-0.32.4-py3-none-macosx_26_0_arm64.whl";
          sha256 = "514df92d41a286895d2564b4b18f4da45096bd7a4a0c47e1042f345ad5a7f936";
        };
      }
      ''
        unzip -q -j "$wheel" mlx/lib/mlx.metallib -d "$out"
      '';
  # Apple's C++ headers for Metal, which MLX's CMake would download.
  metal-cpp = fetchzip {
    url = "https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip";
    hash = "sha256-7n2eI2lw/S+Us6l7YPAATKwcIbRRpaQ8VmES7S8ZjY8=";
  };
  # The headers of Metal's shading language that the kernels include: empty here, since
  # the kernels are only preprocessed for the order of MLX's own headers.
  metalHeaders = runCommand "mlx-metal-header-stubs" { } ''
    mkdir -p "$out/MetalPerformancePrimitives"
    touch "$out/MetalPerformancePrimitives/MetalPerformancePrimitives.h"
    for name in atomic common compute integer logging math simdgroup simdgroup_matrix stdlib tensor; do
      touch "$out/metal_$name"
    done
  '';
  xcrun = writeShellScriptBin "xcrun" ''
    export BARZ_METAL_VERSION=${metalVersion}
    export BARZ_METAL_HEADERS=${metalHeaders}
    export BARZ_SDK_VERSION=${apple-sdk_27.version}
    export BARZ_CLANG=${stdenv.cc}/bin/clang++
    exec ${stdenv.shell} ${./xcrun.sh} "$@"
  '';
  sw_vers = writeShellScriptBin "sw_vers" ''
    echo ${macos}
  '';
in
stdenv.mkDerivation {
  pname = "mlx-c";
  version = "0.8.0";
  src = fetchFromGitHub {
    owner = "ml-explore";
    repo = "mlx-c";
    tag = "v0.8.0";
    hash = "sha256-pgbWKWBY4ii+FPPpj4W79GXQjPT4EMZ8juJdn/Ug+5o=";
  };

  nativeBuildInputs = [
    cmake
    ninja
    # MLX's CMake asks Metal's version through it.
    zsh
    xcrun
    sw_vers
  ];
  buildInputs = [
    fmt
    apple-sdk_27
    (darwinMinVersionHook macos)
  ];

  # MLX's build writes generated sources beside its own. In place of compiling the
  # kernels, the compiled ones are copied in: MLX finds mlx.metallib beside libmlx.
  preConfigure = ''
    cp -R ${mlx} "$NIX_BUILD_TOP/mlx"
    chmod -R u+w "$NIX_BUILD_TOP/mlx"
    cat > "$NIX_BUILD_TOP/mlx/mlx/backend/metal/kernels/CMakeLists.txt" <<'EOF'
    add_custom_command(
      OUTPUT ''${MLX_METAL_PATH}/mlx.metallib
      COMMAND ''${CMAKE_COMMAND} -E copy ${metallib}/mlx.metallib ''${MLX_METAL_PATH}/mlx.metallib)
    add_custom_target(mlx-metallib DEPENDS ''${MLX_METAL_PATH}/mlx.metallib)
    add_dependencies(mlx mlx-metallib)
    include(GNUInstallDirs)
    install(FILES ''${MLX_METAL_PATH}/mlx.metallib DESTINATION ''${CMAKE_INSTALL_LIBDIR} COMPONENT metallib)
    EOF
    cmakeFlagsArray+=("-DFETCHCONTENT_SOURCE_DIR_MLX=$NIX_BUILD_TOP/mlx")
  '';

  cmakeFlags = [
    "-DBUILD_SHARED_LIBS=ON"
    "-DMLX_C_BUILD_EXAMPLES=OFF"
    "-DMLX_BUILD_GGUF=OFF"
    "-DMLX_USE_CCACHE=OFF"
    "-DUSE_SYSTEM_FMT=ON"
    "-DCMAKE_OSX_DEPLOYMENT_TARGET=${macos}"
    "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"
    "-DFETCHCONTENT_SOURCE_DIR_METAL_CPP=${metal-cpp}"
    "-DFETCHCONTENT_SOURCE_DIR_JSON=${nlohmann_json.src}"
  ];

  passthru = {
    inherit mlx metal-cpp metallib;
  };

  meta = {
    description = "MLX with its C interface (libmlxc), built from source with Metal";
    homepage = "https://github.com/ml-explore/mlx-c";
    license = lib.licenses.mit;
    platforms = [ "aarch64-darwin" ];
  };
}
