# Home-path redaction (2027-01-01)

On 2027-01-01 the operator's home directory in this record's files was replaced with `~` (and
the account name inside a flattened temporary path with `<user>`) by
`scripts/integrity/check-home-paths.py scrub`; nothing else in any file changed, and a
gzip-compressed log was recompressed with its original timestamp. The redacted files' bytes
therefore differ from what the run wrote, and the hashes (and byte sizes, where recorded) that
cover them were updated to the redacted bytes:

- `SHA256SUMS`: `deployment/prepare-flint-released-campaign.py`, `validation/catalog-marker-publication-graph.log.gz`, `validation/catalog-publication-guard.log.gz`, `validation/catalog-released-validation.log.gz`, `validation/catalog-sdk-publication-graph.log.gz`, `validation/flint-catalog-external-publication-graph.log.gz`, `validation/flint-catalog-final-timestamp-guard.log.gz`, `validation/flint-catalog-full-ci-validation.log.gz`, `validation/flint-catalog-remote-only-graph.log.gz`

A literal `~` is not expanded by Python, Node or Gradle, so the redacted scripts here build the
home directory at run time instead (`Path.home()`, `os.path.expanduser`, `os.homedir()`). On the
operator's machine each resolves to the same path the original literal named, and the hashes
above are those of the corrected scripts.
