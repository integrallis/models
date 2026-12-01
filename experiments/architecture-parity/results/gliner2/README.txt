GLiNER2: fastino/gliner2-base-v1 model.safetensors at f9634218e53580c56edf0de97ca1a7d3f1c2354e
(8 inference files pinned by size + SHA-256 in ../../tools/gliner2/snapshot.json; model.safetensors
833938108 bytes, 845fc4bd...c007, equal to the Hugging Face LFS digest).
Oracle: gliner2 2.2.0 from PyPI (the latest release on 2026-11-30), CPU, float32, attested in
reference.jsonl's ready record; full environment in reference-pip-freeze.txt, hash lock in
../../tools/gliner2/requirements-macos-x86_64.lock.
Rule (frozen): identical predicted spans and labels on ten sentences, every score within 1e-3.
Host: i7-9750H, macOS 26.6.2, Temurin 25.0.3. Models at models-revision.txt (Models code unchanged
by this branch).

VERDICT: FAIL. 0/10 sentences agree; no score delta exists (comparison.json).

Models refuses the artifact at load:
  java.lang.IllegalArgumentException: unsupported GLiNER classification graph
    at GlinerClassificationModel.validateConfig(GlinerClassificationModel.java:229)
    at GlinerClassificationModel.load(GlinerClassificationModel.java:74)
    at RustGlinerClassificationModel.load(RustGlinerClassificationModel.java:63)
(full trace in models.jsonl, loadStack). The loader requires model_type "gliner2", architecture
"span", token_pooling "first" and use_moe false (GlinerClassificationModel.java:225-229). This
checkpoint's config.json is the publisher's legacy form: model_type "extractor", no architecture
and no use_moe field. The publisher resolves a missing architecture to "span"
(gliner2/configuration.py:670-672 in 2.2.0), and the reference arm loads it as SpanExtractor.

The load refusal is not the whole gap. Models' only GLiNER2 surface is
SchemaClassificationModel.classify (models-api SchemaClassificationModel.java:23,95); it executes
the encoder and the classifier head (GlinerClassificationModel.java:84-87) and nothing else. This
checkpoint also carries span_rep.*, count_pred.* and count_embed.* tensors (read from the
safetensors header), which entity extraction needs and Models has no code for. Accepting the
legacy config would make classification run on this checkpoint; it would still produce no spans.
So the row cannot pass by a config fix: passing needs a span-extraction implementation.

Per the kill criterion the architecture is already refused at load, but the message names a
"classification graph", not the missing capability; a message that says entity/span extraction
is not implemented is still owed (a user-facing change, not made here).

Deviations from the protocol, and why:
1. Sentences. The task suggested parity-cases.jsonl from experiments/gliner25-decide; its nine
   cases are classification requests with no entity labels, so they cannot test spans. Chosen
   instead, before either arm ran: the first ten sentences of the WNUT-17 test split
   (leondz/emerging_entities_17 emerging.test.annotated at e52a2d2a71ac, SHA-256 2aa79b76...78f0,
   CC-BY 4.0), tokens joined by one space as stored, with the dataset's own six entity types as
   labels (person, location, group, creative work, corporation, product). Built by
   ../../tools/gliner2/build_cases.py into cases.jsonl, which the driver re-derives and cmp's.
2. Threshold. The protocol names none; both arms were to use extract_entities' default, 0.5.
3. Reference environment. torch 2.2.2 is the last PyTorch with macOS x86_64 wheels, so the lock
   caps numpy<2 (torch 2.2.2 is built against NumPy 1.x) and transformers<5 (5.x disables
   PyTorch below 2.6). The protocol pins only the gliner2 version; these caps are recorded, not
   chosen for effect.
4. The reference arm ran once before the driver existed, with the same script, snapshot and venv
   lock; that output was overwritten by the driver run committed here and was not compared.

Reproduce (downloads 0.83 GB into WORK; needs uv, python3, JDK 25):
  experiments/architecture-parity/tools/gliner2/run_gliner2.sh /path/to/WORK
It verifies the snapshot, rebuilds the cases, creates a fresh uv venv from the hash lock, runs
both arms and rewrites reference.jsonl, models.jsonl, comparison.json and compare.log here.
