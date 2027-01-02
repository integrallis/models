# Home-path redaction (2027-01-01)

On 2027-01-01 the operator's home directory in this record's files was replaced with `~` (and
the account name inside a flattened temporary path with `<user>`) by
`scripts/integrity/check-home-paths.py scrub`; nothing else in any file changed, and a
gzip-compressed log was recompressed with its original timestamp. The redacted files' bytes
therefore differ from what the run wrote, and the hashes (and byte sizes, where recorded) that
cover them were updated to the redacted bytes:

- `SHA256SUMS`: `validation/build.json`, `validation/build.log.gz`, `validation/diagnostics-build.log.gz`, `validation/grammar-build-first.log.gz`, `validation/grammar-build-passed.log.gz`
- `validation/build.json`: `validation/build.log.gz (decompressed)`
