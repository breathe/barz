# LiftFeat converted to LiteRT at 480 x 640, with what barz's tests compare it against, for
# the source's two sample photographs: the images as the network takes them, PyTorch's
# outputs for each (./convert.py), and what the reference post-processing makes of those:
# keypoints, matches, and three boxes followed from one photograph to the other (./track.py).
#
# barz-track's tests read it (BARZ_LIFTFEAT_TESTDATA): the steps against the reference
# exactly, and the converted network, run by barz-infer, against PyTorch. No network: the
# build reads the pinned source and the two scripts.
{
  runCommand,
  litert-torch,
  liftfeat-source,
}:
runCommand "liftfeat-litert"
  {
    nativeBuildInputs = [ litert-torch ];
  }
  ''
    export HOME=$TMPDIR
    python ${./convert.py} ${liftfeat-source} $out
    python ${./track.py} $out
  ''
