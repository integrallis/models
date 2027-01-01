#!/usr/bin/env python3
"""Prints an actions/cache key and path list for a named group of pinned model fixtures.

Usage: fixture-cache-key.py PROPERTIES NAME FIXTURE_ID...

PROPERTIES is backend-java/src/test/resources/model-fixtures.properties. The key is NAME plus a
digest of each fixture's id and pinned SHA-256, so it changes exactly when a member is added,
removed or re-pinned, and no version number ever has to be bumped by hand. The paths are the
fixtures' install locations under ~/.jvllm/models. Output is in GitHub's $GITHUB_OUTPUT format.

Standard library only. verifyGithubWorkflows reads these invocations to keep the total cached
bytes under the repository's budget.
"""

import hashlib
import sys


def fixtures(path):
    table = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            fields = value.split("|")
            if len(fields) >= 10:
                table[key] = {"file": fields[7], "sha256": fields[8], "bytes": int(fields[9])}
    return table


def main(arguments):
    if len(arguments) < 3:
        raise SystemExit("usage: fixture-cache-key.py PROPERTIES NAME FIXTURE_ID...")
    table = fixtures(arguments[0])
    name, ids = arguments[1], sorted(set(arguments[2:]))
    missing = [fixture for fixture in ids if fixture not in table]
    if missing:
        raise SystemExit("not a pinned fixture: " + ", ".join(missing))
    digest = hashlib.sha256()
    for fixture in ids:
        digest.update(("%s:%s\n" % (fixture, table[fixture]["sha256"])).encode("utf-8"))
    print("key=%s-%s" % (name, digest.hexdigest()[:24]))
    print("paths<<FIXTURE_PATHS")
    for fixture in ids:
        print("~/.jvllm/models/" + table[fixture]["file"])
    print("FIXTURE_PATHS")
    print("bytes=%d" % sum(table[fixture]["bytes"] for fixture in ids))


if __name__ == "__main__":
    main(sys.argv[1:])
