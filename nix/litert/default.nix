# LiteRT's C API runtime (libLiteRt) for the build host, macOS or Linux, with its headers.
#
# Built from source with CMake. Every dependency CMake would download is a pinned source in
# ./sources.nix, handed over as a directory, and FetchContent is told never to download.
#
# CPU (XNNPACK) only for now. GPU on macOS needs Google's prebuilt Metal accelerator beside
# the library, and on Linux the WebGPU one; both are next (docs/design.md, "Build").
{
  lib,
  stdenv,
  callPackage,
  cmake,
  ninja,
  python3,
  pkg-config,
  fixDarwinDylibNames,
}:
let
  sources = callPackage ./sources.nix { };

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
  # them.
  postPatch = ''
    rm -rf tensor/examples/segmentation tensor/examples/gemma3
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
    cmakeFlagsArray+=("-DCMAKE_CXX_FLAGS=${cxxFlags}")
    deps="$PWD/_deps_src"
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

  passthru = { inherit sources flatc; };

  meta = {
    description = "LiteRT C API runtime (libLiteRt), built from source";
    homepage = "https://github.com/google-ai-edge/LiteRT";
    license = lib.licenses.asl20;
    platforms = lib.platforms.darwin ++ lib.platforms.linux;
  };
}
