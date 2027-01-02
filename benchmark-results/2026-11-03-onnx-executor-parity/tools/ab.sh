#!/bin/bash
# usage: ab.sh <label> [shadow-jar...]  -- runs the released 0.5.12 arm on 50 Harvard sentences, af_heart
W="${ORTPROF_DIR:?set ORTPROF_DIR to the scratch directory holding cp.txt and harvard-50.json}"
A=~/Code/java-ai/projects/models-paradee/experiments/paradee-8m-tts/comparator/.artifacts
label=$1; shift; pre=""; for j in "$@"; do pre="$pre$j:"; done
out=$W/run-$label-$RANDOM; mkdir -p $out
java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Dmodels.version=0.5.12 $JOPTS \
  -Donnx.prof.out=$out/prof.json -cp "$pre$(cat $W/cp.txt | tr : "\n" | grep -v "${DROP:-NOTHING}" | paste -sd: -)" ParadeeLatencyArm \
  $A/onnx_paradee_int8.onnx $A/config.json $W/harvard-50.json af_heart 1 $out 2>&1 | grep PARADEE_ARM | sed "s/^/$label /"
echo "$out"
