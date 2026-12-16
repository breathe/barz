# LiteRT's C API runtime (libLiteRt) for the build host, macOS or Linux, with its headers.
#
# Built from source with CMake. Every dependency CMake would download is a pinned source in
# ./sources.nix, handed over as a directory, and FetchContent is told never to download.
#
# CPU through XNNPACK everywhere; GPU through Google's prebuilt accelerator of the same
# release, installed beside the library, where the runtime looks for it: Metal on macOS,
# WebGPU (Dawn over Vulkan) on Linux.
{
  lib,
  stdenv,
  callPackage,
  cmake,
  ninja,
  python3,
  pkg-config,
  fixDarwinDylibNames,
  patchelf,
  vulkan-loader,
  runCommand,
}:
let
  sources = callPackage ./sources.nix { };
  accelerator = sources.accelerators.${stdenv.hostPlatform.system} or null;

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
in
stdenv.mkDerivation {
  pname = "litert";
  inherit (sources) version;
  src = sources.litert;

  # The example applications download models while configuring; the runtime needs none of
  # them. barz's one C entry point (barz_external_weights.cc) is compiled into libLiteRt
  # with the rest of the runtime, from this same source.
  postPatch = ''
    rm -rf tensor/examples/segmentation tensor/examples/gemma3
    # Outside litert/c, whose sources LiteRT checks against a manifest.
    mkdir -p litert/barz
    cp ${./barz_external_weights.cc} litert/barz/barz_external_weights.cc
    cp ${./barz_external_weights.h} litert/barz/barz_external_weights.h
    cat >> litert/c/CMakeLists.txt <<'EOF'

    # barz: external weights by group, through a C entry point (nix/litert).
    target_sources(litert_runtime_c_api_shared_lib PRIVATE
        ''${CMAKE_CURRENT_SOURCE_DIR}/../barz/barz_external_weights.cc)
    EOF
  '';

  nativeBuildInputs = [
    cmake
    ninja
    python3
    pkg-config
  ]
  ++ lib.optionals stdenv.hostPlatform.isDarwin [ fixDarwinDylibNames ]
  ++ lib.optionals stdenv.hostPlatform.isLinux [ patchelf ];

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

  cmakeFlags = [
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

  ninjaFlags = [ "litert_runtime_c_api_shared_lib" ];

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
  #
  # Linux: the WebGPU accelerator links only glibc (C++ and Dawn are inside it), and Dawn
  # dlopens libvulkan.so.1 at run time, which glibc looks up in the caller's RUNPATH. So the
  # RUNPATH names this glibc and nixpkgs' Vulkan loader; the loader finds the host's drivers
  # (ICDs) under /run/opengl-driver, as on NixOS.
  postFixup = lib.optionalString (accelerator != null) (
    ''
      install -Dm555 ${accelerator} "$out/lib/${accelerator.name}"
    ''
    + lib.optionalString stdenv.hostPlatform.isLinux ''
      chmod u+w "$out/lib/${accelerator.name}"
      patchelf --set-rpath ${
        lib.makeLibraryPath [
          stdenv.cc.libc
          vulkan-loader
        ]
      } "$out/lib/${accelerator.name}"
      chmod u-w "$out/lib/${accelerator.name}"
    ''
  );

  passthru = {
    inherit sources flatc;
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
