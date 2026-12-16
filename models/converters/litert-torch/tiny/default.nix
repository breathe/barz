# The converter's end-to-end proof: ./convert.py's tiny module, converted to tiny.tflite on
# the CPU, with torch's outputs for fixed inputs beside it. barz-infer's tests run the
# .tflite and compare (BARZ_CONVERTED_TESTDATA). No network: the build reads only the script.
{
  runCommand,
  litert-torch,
}:
runCommand "litert-torch-tiny"
  {
    nativeBuildInputs = [ litert-torch ];
  }
  ''
    export HOME=$TMPDIR
    python ${./convert.py} $out
  ''
