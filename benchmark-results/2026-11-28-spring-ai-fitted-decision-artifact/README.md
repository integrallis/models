# Fitted DecisionArtifact through Spring AI (#490)

Raw output of `RealModelSealedSetCalibrationIntegrationTest`, from:

```
./gradlew :models-spring-ai:decisionCalibrationIntegrationTest \
    -Dmodels.fixtures.trecLabels=<TREC_10.label, sha256 033f22c0...0d0e8e> \
    -Dmodels.fixtures.calibrationLimit=50
```

- Model: Qwen3-1.7B-Q8_0.gguf, sha256 `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`,
  PureJavaBackend without a native kernel.
- Corpus: TREC 10 test set (Li and Roth 2002), seeded shuffle (seed 20261128), first 50 items, split
  60/20/20 into train/calibration/sealed (30/10/10).
- Host: an i7-9750H laptop (6 cores, AVX2), shared with other jobs at load average 6 to 8. The wall
  times show that machine under that load. They are not a performance result.

`before-fix-real-run-filtered.log`: the first run, on the code before the shared-prefix tokenization
fix. Only lines that matched a grep survived, and the summary line was lost. It is kept for its
shared-prefix line, which shows the defect: identical 0/10, max |diff| 0.423.

`after-fix-real-run.log`: the same test on the PR's code. It is complete.

Ten sealed items is far too few for any calibration claim. This run shows that the fitted path through
Spring AI reproduces the direct `DecisionArtifact` result exactly on a real backend, both alone and
beside a letter question.
