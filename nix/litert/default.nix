# LiteRT's C API runtime (libLiteRt) for the build host, macOS or Linux, with its headers.
#
# Built from source with CMake. Every dependency CMake would download is a pinned source in
# ./sources.nix, handed over as a directory, and FetchContent is told never to download.
#
# CPU through XNNPACK everywhere. GPU through an accelerator installed beside the library,
# where the runtime looks for it. On Linux it is LiteRT's WebGPU accelerator (Dawn over
# Vulkan), built here in the same CMake tree (./webgpu): it calls into the runtime's C++
# objects, so it must match the runtime's source and build. On macOS it is still Google's
# prebuilt Metal accelerator of the same commit.
{
  lib,
  stdenv,
  stdenvNoCC,
  callPackage,
  cmake,
  ninja,
  python3,
  pkg-config,
  fixDarwinDylibNames,
  runCommand,
}:
let
  sources = callPackage ./sources.nix { };
  accelerator = sources.accelerators.${stdenv.hostPlatform.system} or null;
  # LiteRT's WebGPU accelerator, built from source in this tree (./webgpu), on Dawn.
  webgpu = stdenv.hostPlatform.isLinux;
  dawn = callPackage ./webgpu/dawn.nix { abseil-src = sources."abseil-cpp"; };

  # flatc, run on the build host: it generates LiteRT's and ML Drift's schema headers.
  flatc = stdenv.mkDerivation {
    pname = "litert-flatc";
    version = "25.9.23";
    src = sources.flatbuffers;
    nativeBuildInputs = [
      cmake
      ninja
    ];
    cmakeFlags = [ "-DFLATBUFFERS_BUILD_TESTS=OFF" ];
    ninjaFlags = [ "flatc" ];
    installPhase = ''
      install -Dm755 flatc "$out/bin/flatc"
    '';
  };

  # Dependencies FetchContent declares, given as FETCHCONTENT_SOURCE_DIR_<NAME>.
  fetchContent = [
    "abseil-cpp"
    "cpuinfo"
    "eigen"
    "farmhash"
    "fft2d"
    "flatbuffers"
    "fp16_headers"
    "gemmlowp"
    "ml_dtypes"
    "ml_drift"
    "neon2sse"
    "opencl_headers"
    "opengl_headers"
    "egl_headers"
    "protobuf"
    "ruy"
    "safeint"
    "vulkan_headers"
    "xnnpack"
  ];
  # Dependencies TFLite and XNNPACK download by hand, given as <NAME>_SOURCE_DIR.
  sourceDirs = {
    PTHREADPOOL = "pthreadpool";
    FXDIV = "fxdiv";
    FP16 = "fp16_headers";
    KLEIDIAI = "kleidiai";
  };
  # Some of these write generated files into their source tree, so each is a writable copy.
  copyIn = name: ''
    cp -R ${sources.${name}} "$deps/${name}"
    chmod -R u+w "$deps/${name}"
  '';
  allCopied = lib.unique (fetchContent ++ lib.attrValues sourceDirs);
  cxxFlags = lib.concatStringsSep " " (
    [
      "-fpermissive"
      "-DLITERT_DISABLE_OPENGL_SUPPORT"
    ]
    ++ lib.optionals stdenv.hostPlatform.isLinux [
      "-DLITERT_DISABLE_OPENCL_SUPPORT"
      "-DLITERT_DISABLE_VULKAN_SUPPORT"
    ]
  );
  # The example applications download models while configuring; the runtime needs none of
  # them. barz's two C entry points (barz_external_weights.cc, barz_custom_ops.cc) are
  # compiled into libLiteRt with the rest of the runtime, from this same source, and with
  # the second the Gated Delta Net kernels it registers, which LiteRT builds as a library
  # of their own and leaves out of libLiteRt.
  barzPatch = ''
    rm -rf tensor/examples/segmentation tensor/examples/gemma3
    # Outside litert/c, whose sources LiteRT checks against a manifest.
    mkdir -p litert/barz
    cp ${./barz_external_weights.cc} litert/barz/barz_external_weights.cc
    cp ${./barz_external_weights.h} litert/barz/barz_external_weights.h
    cp ${./barz_custom_ops.cc} litert/barz/barz_custom_ops.cc
    cp ${./barz_custom_ops.h} litert/barz/barz_custom_ops.h
    cat >> litert/c/CMakeLists.txt <<'EOF'

    # barz: external weights by group, and the Gated Delta Net custom operations, each
    # through a C entry point (nix/litert).
    target_sources(litert_runtime_c_api_shared_lib PRIVATE
        ''${CMAKE_CURRENT_SOURCE_DIR}/../barz/barz_external_weights.cc
        ''${CMAKE_CURRENT_SOURCE_DIR}/../barz/barz_custom_ops.cc)
    target_link_libraries(litert_runtime_c_api_shared_lib PRIVATE litert_gated_delta_net)
    EOF
  '';

  commonCmakeFlags = [
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
    "-DCMAKE_CXX_STANDARD=20"
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
    "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"
    "-DTENSORFLOW_HEADERS_INCLUDE_DIR=${sources.tensorflow_headers}"
    "-DLITERT_AUTO_BUILD_TFLITE=ON"
    "-DLITERT_BUILD_TESTS=OFF"
    "-DLITERT_ENABLE_GPU=ON"
    "-DLITERT_ENABLE_NPU=OFF"
    "-DTFLITE_ENABLE_GPU=OFF"
    "-DTFLITE_ENABLE_METAL=OFF"
    "-DFLATBUFFERS_BUILD_FLATC=OFF"
    "-DTFLITE_HOST_TOOLS_DIR=${flatc}/bin"
    "-DLITERT_FLATC_EXECUTABLE=${flatc}/bin/flatc"
  ];

  # The same source, patched the same way, with its pinned dependencies beside it and the
  # CMake arguments that wire them, for a build with a compiler Nix does not have: Xcode's,
  # for iOS (./build-ios.sh). `@ROOT@` in `cmake-args` stands for where this tree is copied
  # to, writable, since some dependencies write generated files into their sources.
  iosSource = runCommand "litert-ios-source-${sources.version}" { } ''
    mkdir -p "$out/deps"
    cp -R ${sources.litert} "$out/src"
    chmod -R u+w "$out/src"
    (cd "$out/src" && ${barzPatch}
      # iOS has no OpenGL framework, which LiteRT's GPU build links on Apple platforms.
      grep -rl --include=CMakeLists.txt --include='*.cmake' -e '-framework OpenGL' . \
        | xargs -r sed -i 's/ "-framework OpenGL"//g; s/-framework OpenGL//g')
    ${lib.concatMapStrings (name: ''
      cp -R ${sources.${name}} "$out/deps/${name}"
    '') allCopied}
    for name in opengl_headers egl_headers; do
      chmod u+w "$out/deps/$name"
      cp ${sources.litert}/LICENSE "$out/deps/$name/''${name}_LICENSE.txt"
    done
    {
      ${lib.concatMapStrings (f: ''
        echo ${lib.escapeShellArg f}
      '') commonCmakeFlags}
      echo "-DCMAKE_CXX_FLAGS=${cxxFlags} -isystem @ROOT@/deps/fp16_headers/include"
      ${lib.concatMapStrings (name: ''
        echo "-DFETCHCONTENT_SOURCE_DIR_${lib.toUpper name}=@ROOT@/deps/${name}"
      '') fetchContent}
      ${lib.concatStrings (
        lib.mapAttrsToList (var: name: ''
          echo "-D${var}_SOURCE_DIR=@ROOT@/deps/${name}"
        '') sourceDirs
      )}
    } > "$out/cmake-args"
  '';

  # libLiteRt for Android (arm64), with Google's OpenCL and OpenGL accelerator beside it:
  # the same source, patches and dependencies, compiled by the NDK's own compiler through
  # its CMake toolchain file. `ndk` is the NDK's root (nixpkgs' androidenv, the flake's
  # `androidNdk`); `api` is the oldest Android it runs on.
  android =
    {
      ndk,
      abi ? "arm64-v8a",
      api ? 28,
    }:
    stdenvNoCC.mkDerivation {
      pname = "litert-android-${abi}";
      inherit (sources) version;
      src = sources.litert;
      postPatch = barzPatch;
      nativeBuildInputs = [
        cmake
        ninja
        python3
      ];
      dontUseCmakeConfigure = true;
      configurePhase = ''
        runHook preConfigure
        deps="$PWD/_deps_src"
        mkdir -p "$deps"
        ${lib.concatMapStrings copyIn allCopied}
        for name in opengl_headers egl_headers; do
          cp ${sources.litert}/LICENSE "$deps/$name/''${name}_LICENSE.txt"
        done
        cmake -S litert -B _build -G Ninja \
          -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_TOOLCHAIN_FILE=${ndk}/build/cmake/android.toolchain.cmake \
          -DANDROID_ABI=${abi} \
          -DANDROID_PLATFORM=android-${toString api} \
          ${lib.escapeShellArgs commonCmakeFlags} \
          "-DCMAKE_CXX_FLAGS=-fpermissive -isystem $deps/fp16_headers/include" \
          ${
            lib.concatMapStringsSep " " (
              name: ''"-DFETCHCONTENT_SOURCE_DIR_${lib.toUpper name}=$deps/${name}"''
            ) fetchContent
          } \
          ${lib.concatStringsSep " " (
            lib.mapAttrsToList (var: name: ''"-D${var}_SOURCE_DIR=$deps/${name}"'') sourceDirs
          )}
        runHook postConfigure
      '';
      buildPhase = ''
        runHook preBuild
        cmake --build _build --target litert_runtime_c_api_shared_lib -j "$NIX_BUILD_CORES"
        runHook postBuild
      '';
      installPhase = ''
        runHook preInstall
        install -Dm755 _build/c/libLiteRt.so -t "$out/lib"
        ${ndk}/toolchains/llvm/prebuilt/*/bin/llvm-strip --strip-unneeded "$out/lib/libLiteRt.so"
        install -Dm555 ${sources.androidAccelerators.${abi}} "$out/lib/libLiteRtClGlAccelerator.so"
        install -Dm644 LICENSE -t "$out/share/licenses/litert"
        runHook postInstall
      '';
      # An Android library: nothing of the build host's to patch or strip it with.
      dontFixup = true;
    };
in
stdenv.mkDerivation (
  {
    pname = "litert";
    inherit (sources) version;
    src = sources.litert;

    postPatch =
      barzPatch
      + lib.optionalString webgpu ''
        # The WebGPU accelerator, a target of LiteRT's own CMake tree (./webgpu/CMakeLists.txt).
        cp -R ${./webgpu} barz_webgpu
        chmod -R u+w barz_webgpu
        cat >> litert/CMakeLists.txt <<'EOF'

        # barz: LiteRT's WebGPU accelerator (nix/litert/webgpu).
        add_subdirectory(''${CMAKE_SOURCE_DIR}/../barz_webgpu barz_webgpu)
        EOF
        # Given mapped (external) weights, the WebGPU delegate's shared memory manager places
        # them only through a weights manager, which it creates only when weights are converted
        # on the GPU; without one it refuses them ("Externalized weights are not supported
        # without weights manager", shared_memory_manager.cc). The accelerator turns on
        # constant-tensor sharing for a weight loader but not conversion, which is off unless
        # GPU options ask for it: here it is on whenever there is a weight loader.
        substituteInPlace litert/runtime/accelerators/gpu/ml_drift_webgpu_accelerator.cc \
          --replace-fail \
            'delegate_options->enable_constant_tensors_sharing = true;' \
            'delegate_options->enable_constant_tensors_sharing = true;
              delegate_options->convert_weights_on_gpu = true;'
      '';

    nativeBuildInputs = [
      cmake
      ninja
      python3
      pkg-config
    ]
    ++ lib.optionals stdenv.hostPlatform.isDarwin [ fixDarwinDylibNames ];

    cmakeDir = "../litert";
    cmakeBuildDir = "_build";
    enableParallelBuilding = true;

    preConfigure = ''
      deps="$PWD/_deps_src"
      # ML Drift's headers include fp16.h, and LiteRT's OpenCL sources (built on Linux)
      # include ML Drift's without putting FP16 on the include path.
      cmakeFlagsArray+=("-DCMAKE_CXX_FLAGS=${cxxFlags} -isystem $deps/fp16_headers/include")
      mkdir -p "$deps"
      ${lib.concatMapStrings copyIn allCopied}
      ${lib.concatMapStrings (name: ''
        cmakeFlagsArray+=("-DFETCHCONTENT_SOURCE_DIR_${lib.toUpper name}=$deps/${name}")
      '') fetchContent}
      # Their FetchContent declarations name a license URL to download beside the sources.
      for name in opengl_headers egl_headers; do
        cp ${sources.litert}/LICENSE "$deps/$name/''${name}_LICENSE.txt"
      done
      ${lib.concatStrings (
        lib.mapAttrsToList (var: name: ''
          cmakeFlagsArray+=("-D${var}_SOURCE_DIR=$deps/${name}")
        '') sourceDirs
      )}
    '';

    cmakeFlags = commonCmakeFlags ++ lib.optionals webgpu [ "-DBARZ_DAWN_DIR=${dawn}" ];

    ninjaFlags = [
      "litert_runtime_c_api_shared_lib"
    ]
    ++ lib.optionals webgpu [ "litert_webgpu_accelerator" ];

    installPhase = ''
      runHook preInstall
      install -Dm755 c/libLiteRt${stdenv.hostPlatform.extensions.sharedLibrary} -t "$out/lib"
      mkdir -p "$out/include"
      cp -R ../litert "$out/include/"
      cp -R include/litert/* "$out/include/litert/" 2>/dev/null || true
      # Headers only: the source tree also holds implementation files and test models.
      find "$out/include" -type f ! \( -name '*.h' -o -name '*.hpp' -o -name '*.inc' \) -delete
      find "$out/include" -type d -empty -delete
      install -Dm644 ../LICENSE -t "$out/share/licenses/litert"
      runHook postInstall
    '';

    # macOS: the vendor binary is signed and has no room in its header for a store install
    # name, so it goes in after fixup, unmodified; it already names itself @rpath.
    postFixup = lib.optionalString (accelerator != null) ''
      install -Dm555 ${accelerator} "$out/lib/${accelerator.name}"
    '';

    passthru = {
      inherit
        sources
        flatc
        dawn
        iosSource
        android
        ;
      # LiteRT's own small test models, for barz's tests: simple_model.tflite adds two
      # float[2] inputs (test vectors in litert/test/testdata/simple_model_test_vectors.h).
      testdata = runCommand "litert-testdata-${sources.version}" { } ''
        mkdir -p "$out"
        cp ${sources.litert}/litert/test/testdata/simple_model.tflite "$out/"
      '';
    };

    meta = {
      description = "LiteRT C API runtime (libLiteRt), built from source";
      homepage = "https://github.com/google-ai-edge/LiteRT";
      license = lib.licenses.asl20;
      platforms = lib.platforms.darwin ++ lib.platforms.linux;
    };
  }
  # Linux only, and absent elsewhere, so that the macOS derivation does not change.
  // lib.optionalAttrs webgpu {
    # The accelerator, beside libLiteRt. It links libwebgpu_dawn.so from the store (by the
    # RUNPATH the linker gives it), which opens the Vulkan loader (./webgpu/dawn.nix).
    postInstall = ''
      install -Dm755 barz_webgpu/libLiteRtWebGpuAccelerator.so -t "$out/lib"
    '';
    # Built with line tables (./webgpu/CMakeLists.txt) and kept whole, so that a crash in it
    # has function names, files and lines.
    stripExclude = [ "lib/libLiteRtWebGpuAccelerator.so" ];
  }
)
