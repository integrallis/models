# Home-path redaction (2027-01-01)

`kernel-ab/kernel_ab` is a compiled executable, and the build embedded the operator's home
directory in it as source paths. It is left as it was built: rewriting a compiled binary would
change the program the record measured. `scripts/integrity/check-home-paths.py` does not read
binary files, so this is the one tracked file in the repository that still carries the path.
