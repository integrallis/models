# Home-path redaction (2027-01-01)

On 2027-01-01 the operator's home directory in this record's files was replaced with `~` (and
the account name inside a flattened temporary path with `<user>`) by
`scripts/integrity/check-home-paths.py scrub`; nothing else in any file changed, and a
gzip-compressed log was recompressed with its original timestamp. The redacted files' bytes
therefore differ from what the run wrote, and the hashes (and byte sizes, where recorded) that
cover them were updated to the redacted bytes:

- `SHA256SUMS`: `validation/flint-catalog-binding-gradle.log.gz`, `validation/flint-merged-evidence-tests.log.gz`, `validation/flint-modeljars-checks.log.gz`, `validation/flint-release-build.log.gz`, `validation/flint-release-metadata.log.gz`, `validation/flint-router-build.log.gz`, `validation/flint-router-tests.log.gz`, `validation/held-out-evidence-tests.log.gz`
