# MLX, Apple's array library for Apple silicon, with its C interface (mlx-c): libmlxc and
# libmlx, for the build host, a Mac.
#
# Built from source with CMake, the GPU included. MLX's Metal kernels are compiled to a
# library of shaders (mlx.metallib) by Xcode's `metal`, which is not open source and which
# Nix does not have; nixpkgs' MLX is built without the GPU for that reason. Here the
# kernels are a derivation of their own (`metallib`), the only one that uses the machine's
# Xcode: built outside Nix's sandbox, and only by the Xcode it names. Its output is in the
# store like any other, so a machine without that Xcode takes it from the binary cache.
#
# The library itself is built inside the sandbox. Its build still asks `metal` two things
# that are not compilations: its language version, and the order a kernel's headers are
# included in (for the kernels MLX carries as source and has Metal compile when first
# used). ./xcrun.sh answers both, the second with clang's preprocessor.
#
# Apple's own compiled kernels of the same release (`appleMetallib`, from its `mlx-metal`
# wheel) are kept to measure against: `withAppleKernels` is the library on them.
#
# mlx-c names the MLX it is written against; the pins move together.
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
  # Apple's compiled kernels of that release, for macOS 26 (built for 26.2 and later).
  appleMetallib =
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
  # Keep ./xcrun.sh separate until the next MLX bump: inlining it here changes
  # `packages.mlx`'s derivation hash (which is rooted in `provable.builds`).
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
  # The Xcode whose `metal` compiles the kernels, by what it says of itself. Another one
  # is refused: Nix cannot see Xcode, so its version is checked in place of its hash.
  xcode = {
    version = "Xcode 27.3 (27C47)";
    metal = "Apple metal version 32023.928 (metalfe-32023.928.1)";
  };
  # The machine's own `xcrun`, away from the SDK and compiler settings of Nix's.
  xcodeXcrun = writeShellScriptBin "xcrun" ''
    exec /usr/bin/env -i HOME=/var/empty PATH=/usr/bin:/bin /usr/bin/xcrun "$@"
  '';
  common = {
    version = "0.8.0";
    src = fetchFromGitHub {
      owner = "ml-explore";
      repo = "mlx-c";
      tag = "v0.8.0";
      hash = "sha256-pgbWKWBY4ii+FPPpj4W79GXQjPT4EMZ8juJdn/Ug+5o=";
    };
    buildInputs = [
      fmt
      apple-sdk_27
      (darwinMinVersionHook macos)
    ];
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
  };
  # MLX's build writes generated sources beside its own, so it is given a copy.
  copyMlx = ''
    cp -R ${mlx} "$NIX_BUILD_TOP/mlx"
    chmod -R u+w "$NIX_BUILD_TOP/mlx"
    cmakeFlagsArray+=("-DFETCHCONTENT_SOURCE_DIR_MLX=$NIX_BUILD_TOP/mlx")
  '';
  # The Metal kernels, compiled: the one part of the build that is the machine's Xcode's,
  # and so the one derivation built outside Nix's sandbox (`__noChroot`, which a Nix whose
  # `sandbox` is `relaxed` allows). The same CMake tree as the library's, built as far as
  # the kernels.
  metallib = stdenv.mkDerivation (
    common
    // {
      pname = "mlx-metallib";
      __noChroot = true;
      nativeBuildInputs = [
        cmake
        ninja
        zsh
        xcodeXcrun
        sw_vers
      ];
      preConfigure = ''
        found="$(/usr/bin/env -i PATH=/usr/bin:/bin /usr/bin/xcodebuild -version | /usr/bin/paste -sd' ' - | /usr/bin/sed 's/ Build version \(.*\)/ (\1)/')"
        metal="$(xcrun -sdk macosx metal --version | /usr/bin/head -1)"
        if [ "$found" != ${lib.escapeShellArg xcode.version} ] || [ "$metal" != ${lib.escapeShellArg xcode.metal} ]; then
          echo "MLX's Metal kernels are compiled by ${xcode.version}, whose metal is" >&2
          echo "  ${xcode.metal}" >&2
          echo "and this machine has $found, whose metal is" >&2
          echo "  $metal" >&2
          echo "Install that Xcode, or move the pin (nix/mlx/default.nix, xcode)." >&2
          exit 1
        fi
        ${copyMlx}
      '';
      ninjaFlags = [ "mlx-metallib" ];
      installPhase = ''
        install -Dm444 _deps/mlx-build/mlx/backend/metal/kernels/mlx.metallib -t "$out"
      '';
      dontFixup = true;
    }
  );
  # The library on `kernels`, a folder holding mlx.metallib.
  library =
    kernels:
    stdenv.mkDerivation (
      common
      // {
        pname = "mlx-c";
        nativeBuildInputs = [
          cmake
          ninja
          # MLX's CMake asks Metal's version through it.
          zsh
          xcrun
          sw_vers
        ];
        # In place of compiling the kernels, the compiled ones are copied in: MLX finds
        # mlx.metallib beside libmlx.
        preConfigure = ''
          ${copyMlx}
          cat > "$NIX_BUILD_TOP/mlx/mlx/backend/metal/kernels/CMakeLists.txt" <<'EOF'
          add_custom_command(
            OUTPUT ''${MLX_METAL_PATH}/mlx.metallib
            COMMAND ''${CMAKE_COMMAND} -E copy ${kernels}/mlx.metallib ''${MLX_METAL_PATH}/mlx.metallib)
          add_custom_target(mlx-metallib DEPENDS ''${MLX_METAL_PATH}/mlx.metallib)
          add_dependencies(mlx mlx-metallib)
          include(GNUInstallDirs)
          install(FILES ''${MLX_METAL_PATH}/mlx.metallib DESTINATION ''${CMAKE_INSTALL_LIBDIR} COMPONENT metallib)
          EOF
        '';
        passthru = {
          inherit
            mlx
            metal-cpp
            metallib
            appleMetallib
            ;
          withAppleKernels = library appleMetallib;
        };
        meta = {
          description = "MLX with its C interface (libmlxc), built from source with Metal";
          homepage = "https://github.com/ml-explore/mlx-c";
          license = lib.licenses.mit;
          platforms = [ "aarch64-darwin" ];
        };
      }
    );
in
library metallib
