# AMD ROCm Core SDK 10.2.0 (TheRock, gfx1151 / Strix Halo) from AMD's official prebuilt
# tarball, patched for NixOS/Nix store paths.
#
# Used as the GPU compiler and runtime toolchain (`hipcc`, `amdclang++`, `hipRTC`,
# `rocBLAS`, `hipBLASLt`, `rocWMMA`, `hipFFT`, `libamdhip64`) for building MLX with ROCm
# on x86_64-linux.
{
  lib,
  stdenv,
  fetchurl,
  autoPatchelfHook,
  bzip2,
  elfutils,
  expat,
  glibc,
  gmp,
  libdrm,
  libedit,
  libffi,
  libglvnd,
  libxml2,
  mpfr,
  ncurses,
  numactl,
  openssl,
  pciutils,
  python3,
  sqlite,
  xz,
  zlib,
  zstd,
}:
stdenv.mkDerivation {
  pname = "rocm-therock-gfx1151";
  version = "10.2.0";

  src = fetchurl {
    url = "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.2.0.tar.gz";
    hash = "sha256-O8BPBN0Hoe/gbt6PUkMgAPNViwL1GV2YA5LSxEv8hXI=";
  };

  dontUnpack = true;
  dontConfigure = true;
  dontBuild = true;
  # Keep AMDGPU device code objects, bitcode, and Tensile/hipBLASLt kernel archives intact.
  dontStrip = true;
  # Run autoPatchelf explicitly in postFixup so we can restore .hip_fatbin shared libraries
  # untouched afterward (patchelf corrupts PHDR/LOAD layout on kpack/.hip_fatbin .so files).
  dontAutoPatchelf = true;

  nativeBuildInputs = [ autoPatchelfHook ];

  buildInputs = [
    stdenv.cc.cc.lib
    bzip2
    elfutils
    expat
    gmp
    libdrm
    libedit
    libffi
    libglvnd
    libxml2
    mpfr
    ncurses
    numactl
    openssl
    pciutils
    python3
    sqlite
    xz
    zlib
    zstd
  ];

  # Optional fabric/MPI plugins we do not use (rccl RDMA, rocshmem).
  autoPatchelfIgnoreMissingDeps = [
    "libibverbs.so.*"
    "libmlx5.so.*"
    "libionic.so*"
    "libmpi.so.*"
    "libucp.so.*"
    "libucs.so.*"
    "libefa.so.*"
    "libfabric.so.*"
  ];

  installPhase = ''
    runHook preInstall
    mkdir -p "$out"
    tar -xzf "$src" -C "$out"
    # Drop unused Python-versioned GDB wrappers (they link old libpython3.x / libcrypt.so.1).
    rm -f "$out"/bin/rocgdb-py* "$out"/bin/rocgcore-py*
    # Point AMD clang / hipcc at Nix's unwrapped GCC toolchain and glibc headers/libs.
    cat >> "$out/lib/llvm/bin/rocm.cfg" <<EOF

--gcc-toolchain=${stdenv.cc.cc}
-idirafter ${glibc.dev}/include
-B ${glibc}/lib
EOF
    runHook postInstall
  '';

  postFixup = ''
    # Save .hip_fatbin shared libraries before autoPatchelf: patchelf shifts PHDR out of LOAD
    # on kpack/.hip_fatbin libraries (e.g. libhipblaslt, librocblas, librocfft, librocrand),
    # causing ld-linux SIGSEGV at load time. They already carry $ORIGIN RUNPATHs and only need
    # sibling ROCm libs + standard C/C++ runtime libs from the caller's RPATH.
    mkdir -p "$TMPDIR/fatbin-backup"
    while IFS= read -r -d "" f; do
      if readelf -S "$f" 2>/dev/null | grep -q '\.hip_fatbin'; then
        rel="''${f#"$out"/}"
        mkdir -p "$TMPDIR/fatbin-backup/$(dirname "$rel")"
        cp -p "$f" "$TMPDIR/fatbin-backup/$rel"
      fi
    done < <(find "$out/lib" -maxdepth 2 -type f -name '*.so*' -print0)

    addAutoPatchelfSearchPath "$out/lib"
    for d in "$out"/lib/*/lib "$out"/lib/llvm/lib "$out"/lib/rocm_sysdeps/lib; do
      if [ -d "$d" ]; then
        addAutoPatchelfSearchPath "$d"
      fi
    done
    autoPatchelf -- "$out"

    # Restore untouched .hip_fatbin libraries and verify no corrupted PHDRs remain.
    cp -af "$TMPDIR/fatbin-backup/." "$out/"
    for f in "$out"/lib/*.so*; do
      [ -f "$f" ] && [ ! -L "$f" ] || continue
      if readelf -l "$f" 2>&1 | grep -q "PHDR segment is not covered"; then
        echo "ERROR: corrupted ELF PHDR in $f" >&2
        exit 1
      fi
    done
  '';

  meta = {
    description = "AMD ROCm Core SDK 10.2.0 (TheRock, gfx1151) prebuilt toolchain and runtime";
    homepage = "https://github.com/ROCm/TheRock";
    platforms = [ "x86_64-linux" ];
  };
}
