# Home-path redaction (2027-01-01)

On 2027-01-01 the operator's home directory in this record's files was replaced with `~` (and
the account name inside a flattened temporary path with `<user>`) by
`scripts/integrity/check-home-paths.py scrub`; nothing else in any file changed, and a
gzip-compressed log was recompressed with its original timestamp. The redacted files' bytes
therefore differ from what the run wrote, and the hashes (and byte sizes, where recorded) that
cover them were updated to the redacted bytes:

- `ci-failure-review/huatuo-candidate-github-38316803282/verification-summary.json`: `ci-failure-review/huatuo-scalar/command.json`
- `generated-playbook-cleanup.json`: `vectors-final-integration-antora-playbook.worktree.yml`
- `local-validation.json`: `models-build-98093147.log`, `shim-evidence-validation.log`, `spring-ai-1.1.4-compat.log`
- `mobilemoe-validation.json`: `mobilemoe-fixture-authenticated.log`, `mobilemoe-fixture-download.log`
- `models-build-q51.json`: `models-build-q51.log`
- `vectors-build-d92aceb.json`: `vectors-build-d92aceb.log`
- `vectors-final-build-ae337eeb/receipt.json`: `vectors-final-build-ae337eeb/build.log`

`final-runtime-jars-d2d0fb4f.json` was redacted too. The q51 payload records
(`../2026-10-12-q51-final-protocol/payload-q5-final-v*.json`,
`../2026-10-12-q51-scratch-final/{arm,x86}/provenance.json` and `inputs.sha256`) keep the
SHA-256 of the `actual-runtime-jars.json` that was shipped to the boxes, which is the unredacted
original of that file, so the redacted copy here no longer hashes to it.
