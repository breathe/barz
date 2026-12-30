# Silero Team, v6.3. The README at this revision explicitly licenses Silero VAD
# under MIT. The checkpoint and its embedded TorchScript reference code are
# from that same repository. Retain LICENSE when distributing extracted weights.
{ fetchurl, runCommand, python3 }:
let
  rev = "63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01";
  base = "https://raw.githubusercontent.com/snakers4/silero-vad/${rev}";
  jit = fetchurl {
    url = "${base}/src/silero_vad/data/silero_vad.jit";
    sha256 = "07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a";
  };
  license = fetchurl {
    url = "${base}/LICENSE";
    sha256 = "2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b";
  };
in
runCommand "silero-vad-6.3" { passthru = { inherit jit; }; } ''
  mkdir "$out"
  cp ${license} "$out/LICENSE"
  # This exact archive stores the 16 kHz state_dict in entries 2 through 16.
  ${python3}/bin/python3 - ${jit} "$out/silero.bin" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as archive, open(sys.argv[2], "wb") as out:
    out.write(b"SVAD6300")
    for i in range(2, 17):
        out.write(archive.read(f"silero_vad/data/{i}"))
PY
''
