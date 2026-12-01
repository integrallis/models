GLiNER2: fastino/gliner2-base-v1 model.safetensors at f9634218e53580c56edf0de97ca1a7d3f1c2354e
(8 inference files pinned by size + SHA-256 in ../../tools/gliner2/snapshot.json; model.safetensors
833938108 bytes, 845fc4bd...c007, equal to the Hugging Face LFS digest).
Oracle: gliner2 2.2.0 from PyPI, CPU, float32, attested in reference.jsonl's ready record; full
environment in reference-pip-freeze.txt, hash lock in ../../tools/gliner2/requirements-macos-x86_64.lock.
Rule (frozen): identical predicted spans and labels on ten sentences, every score within 1e-3.
Host: i7-9750H, macOS 26.6.2, Temurin 25.0.3. Models at models-revision.txt (de5f6fdb). This
measures agreement, not time.

VERDICT: PASS. 10/10 sentences agree; max score delta 1.3709068298339844e-06 (comparison.json).

Models arm: RustGlinerClassificationModel.load(Path) with default native discovery, then the
public EntityExtractionModel.extract(Request) at threshold 0.5 (../../tools/gliner2/ModelsGlinerArm.java).
Both arms predict the same 33 spans across the ten sentences (reference.jsonl, models.jsonl). The
per-sentence maximum score deltas are in comparison.json; the largest, 1.37e-6, is on
wnut17-test-02. Scores of spans below the threshold are not recorded by either arm, so how close
a rejected span came to flipping is not part of this evidence.

What changed since the FAIL (kept unchanged under before/):
- Models accepts the publisher's legacy config (model_type "extractor", no architecture, no
  use_moe) as a span checkpoint, as gliner2 resolves it (configuration.py:670-672 in 2.2.0).
- Models implements the span route: count_pred, the count_lstm_v2 count embedding (instance 0),
  the markerV0 span scorer and the publisher's entity decode (inclusive threshold, character
  mapping, confidence-first greedy overlap per type), on the existing encoder path.
The reference arm was re-run by the driver; its ten case rows are byte-identical to
before/reference.jsonl.

Offsets: Models returns Java String (UTF-16) offsets; the arm converts each with
String.codePointCount to the reference's Python code-point offsets. None of the ten sentences
contains a supplementary character, so the conversion is the identity here; the set therefore
does not exercise UTF-16/code-point divergence (no data, not "no effect").

What this set cannot test: entity descriptions, thresholds other than 0.5, a predicted count of
zero (all ten predict 1), counting layers other than count_lstm_v2 (Models refuses extraction for
those), and inputs that exceed the encoder's 512-token limit.

Deviations from the protocol: as recorded in before/README.txt (sentence choice, the 0.5
threshold, the reference environment caps). No new deviation.

Reproduce (downloads 0.83 GB into WORK; needs uv, python3, JDK 25):
  experiments/architecture-parity/tools/gliner2/run_gliner2.sh /path/to/WORK
It verifies the snapshot, rebuilds the cases, creates a fresh uv venv from the hash lock, runs
both arms and rewrites reference.jsonl, models.jsonl, comparison.json and compare.log here.
The same ten predictions are replayed as a fixture-backed test:
  ./gradlew :backend-java:glinerEntityExtractionIntegrationTest
