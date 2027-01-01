#!/usr/bin/env python3
"""Fails when a GitHub Actions workflow or composite action can save a cache outside the rules (#587).

Usage: verify-workflow-caches.py REPOSITORY_ROOT

The repository's Actions cache limit is 10 GB, and a cache saved from a pull request can be restored
only by that pull request. So every cache is restored anywhere and saved only from a push to main,
each key by exactly one step, and the model fixtures those saves hold stay inside a byte budget.

Scanned: .github/workflows/*.yml|*.yaml and .github/actions/**/action.yml|action.yaml.

Rules, checked step by step after normalising `uses:` (quotes and case stripped, ref dropped):
  1. The only cache actions allowed are actions/cache/restore and actions/cache/save. The combined
     actions/cache, and any other action whose name mentions "cache", are refused.
  2. Actions that cache by themselves must not: setup-java/-node/-python/-dotnet/-go with a `cache`
     input (setup-go also by default), setup-ruby `bundler-cache`, setup-uv unless `enable-cache:
     false`, and setup-gradle (or gradle-build-action) with `cache-read-only` set to anything but
     true, or `cache-write-only: true`. setup-gradle's default is read-only off the default branch.
  3. Every actions/cache/save step has an `if:` whose expression is a plain conjunction: no `||`, no
     always()/cancelled()/failure(), and both conjuncts `github.event_name == 'push'` and
     `github.ref == 'refs/heads/main'`.
  4. No key is saved by two steps. A key computed by scripts/fixture-cache-key.py is identified by its
     group name, a literal key by its text.
  5. Every model fixture a save step can store, whether named through fixture-cache-key.py or written
     as a literal path under .jvllm/models, is a pinned fixture, and together they stay within the
     budget. A literal model path that is not a pinned fixture cannot be sized and is refused.

Standard library only; the YAML subset read here is the one these files use, and
scripts/tests/test_verify_workflow_caches.py holds one fixture per known bypass.
"""

import pathlib
import re
import sys

BUDGET_BYTES = 4 * 1024 ** 3
PROPERTIES = "backend-java/src/test/resources/model-fixtures.properties"
ALLOWED_CACHE_ACTIONS = {"actions/cache/restore", "actions/cache/save"}
SELF_CACHING = {
    "actions/setup-java": "cache",
    "actions/setup-node": "cache",
    "actions/setup-python": "cache",
    "actions/setup-dotnet": "cache",
    "actions/setup-go": "cache",
    "ruby/setup-ruby": "bundler-cache",
}
GRADLE_SETUP = {"gradle/actions/setup-gradle", "gradle/gradle-build-action"}
STATUS_FUNCTIONS = ("always()", "cancelled()", "failure()")
REQUIRED_CONJUNCTS = {"github.event_name == 'push'", "github.ref == 'refs/heads/main'"}
STEP_START = re.compile(r"^(\s*)-\s+([A-Za-z0-9_-]+)\s*:")
KEY_LINE = re.compile(r"^(\s*)([A-Za-z0-9_-]+)\s*:\s?(.*)$")
KEY_SCRIPT = re.compile(r"scripts/fixture-cache-key\.py\s+\S+\s+(\S+)((?:\s+[a-z0-9_]+)+)")
STEP_OUTPUT = re.compile(r"steps\.([A-Za-z0-9_-]+)\.outputs\.([A-Za-z0-9_-]+)")


def fixtures(root):
    table = {}
    for line in (root / PROPERTIES).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        fields = value.split("|")
        if len(fields) >= 10 and fields[9].isdigit():
            table[key] = (fields[7], int(fields[9]))
    return table


def scalar(text):
    """A YAML scalar's value: inline comment dropped, surrounding quotes stripped."""
    text = text.strip()
    if text[:1] in ("'", '"'):
        quote = text[0]
        end = text.find(quote, 1)
        return text[1:end] if end > 0 else text[1:]
    return re.sub(r"\s+#.*$", "", text).strip()


def normalise_action(value):
    return scalar(value).lower().split("@", 1)[0].rstrip("/")


def steps(text):
    """Yields each list item that starts with a key, as its raw lines."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if STEP_START.match(line)]
    for position, start in enumerate(starts):
        indent = len(STEP_START.match(lines[start]).group(1))
        end = len(lines)
        for later in starts[position + 1:]:
            if len(STEP_START.match(lines[later]).group(1)) <= indent:
                end = later
                break
        yield lines[start:end]


def fields(step):
    """The step's top-level keys and its `with:` inputs, block scalars joined."""
    first = STEP_START.match(step[0])
    dash = len(first.group(1))
    # "  - uses: x" becomes "    uses: x", so the item's first key sits at the same indent as the rest.
    head = step[0][:dash] + " " + step[0][dash + 1:]
    base = len(head) - len(head.lstrip())
    body = [head] + step[1:]
    top, inputs = {}, {}
    index = 0
    while index < len(body):
        match = KEY_LINE.match(body[index])
        if not match or len(match.group(1)) != base:
            index += 1
            continue
        key, value = match.group(2), match.group(3)
        block = []
        index += 1
        while index < len(body) and (not body[index].strip() or len(body[index]) - len(body[index].lstrip()) > base):
            block.append(body[index])
            index += 1
        if key == "with":
            inner = [line for line in block if line.strip()]
            depth = min((len(line) - len(line.lstrip()) for line in inner), default=0)
            position = 0
            while position < len(inner):
                item = KEY_LINE.match(inner[position])
                position += 1
                if not item or len(item.group(1)) != depth:
                    continue
                extra = []
                while position < len(inner) and len(inner[position]) - len(inner[position].lstrip()) > depth:
                    extra.append(inner[position].strip())
                    position += 1
                inputs[item.group(2)] = "\n".join([item.group(3).strip()] + extra).strip()
        else:
            top[key] = "\n".join([value.strip()] + [line.strip() for line in block]).strip()
    for key, value in list(top.items()) + list(inputs.items()):
        target = top if key in top else inputs
        if value[:1] in (">", "|"):
            target[key] = " ".join(value.splitlines()[1:]).strip()
    return top, inputs


def expression(value):
    value = scalar(value) if value[:1] in ("'", '"') else value
    value = value.strip()
    if value.startswith("${{") and value.endswith("}}"):
        value = value[3:-2]
    return re.sub(r"\s+", " ", value.replace('"', "'")).strip()


def check(root):
    root = pathlib.Path(root)
    table = fixtures(root)
    by_file = {}
    for pattern in ("workflows/*.yml", "workflows/*.yaml", "actions/**/action.yml", "actions/**/action.yaml"):
        for path in sorted((root / ".github").glob(pattern)):
            by_file[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
    errors, saved, stored = [], {}, set()
    for name, text in by_file.items():
        parsed = [fields(step) for step in steps(text)]
        groups = {}
        for top, inputs in parsed:
            run = top.get("run", "")
            match = KEY_SCRIPT.search(run)
            if match and "id" in top:
                ids = match.group(2).split()
                for fixture in ids:
                    if fixture not in table:
                        errors.append("%s: %s is not a pinned fixture" % (name, fixture))
                groups[scalar(top["id"])] = (match.group(1), ids)
        for top, inputs in parsed:
            if "uses" not in top:
                continue
            action = normalise_action(top["uses"])
            where = "%s: %s" % (name, top.get("name", action))
            if "cache" in action and action not in ALLOWED_CACHE_ACTIONS:
                errors.append(where + ": %s can save from pull requests; use actions/cache/restore, and "
                              "actions/cache/save gated on main" % action)
            if action in SELF_CACHING:
                setting = scalar(inputs.get(SELF_CACHING[action], "")).lower()
                caches = setting not in ("", "false") or (action == "actions/setup-go" and setting != "false")
                if caches:
                    errors.append(where + ": %s caches by itself (%s: %s), saving from pull requests"
                                  % (action, SELF_CACHING[action], setting or "default"))
            if action == "astral-sh/setup-uv" and scalar(inputs.get("enable-cache", "")).lower() != "false":
                errors.append(where + ": setup-uv caches by default; set enable-cache: false")
            if action in GRADLE_SETUP:
                read_only = inputs.get("cache-read-only")
                if read_only is not None and scalar(read_only).lower() != "true":
                    errors.append(where + ": cache-read-only other than true lets pull requests save Gradle caches")
                if scalar(inputs.get("cache-write-only", "")).lower() == "true":
                    errors.append(where + ": cache-write-only saves from every branch")
            if action != "actions/cache/save":
                continue
            condition = expression(top.get("if", ""))
            conjuncts = {part.strip().strip("()").strip() for part in condition.split("&&")} if condition else set()
            if not condition or "||" in condition or any(f in condition for f in STATUS_FUNCTIONS) \
                    or not REQUIRED_CONJUNCTS <= conjuncts:
                errors.append(where + ": a save must be gated by the conjunction "
                              "github.event_name == 'push' && github.ref == 'refs/heads/main', "
                              "with no || and no always()/cancelled()/failure(): %r" % condition)
            key_text = scalar(inputs.get("key", ""))
            reference = STEP_OUTPUT.search(key_text)
            key = groups[reference.group(1)][0] if reference and reference.group(1) in groups else key_text
            if not key:
                errors.append(where + ": a save step has no key")
            elif key in saved:
                errors.append("cache key %s is saved by two steps (%s; %s)" % (key, saved[key], where))
            else:
                saved[key] = where
            path_text = inputs.get("path", "")
            for reference in STEP_OUTPUT.finditer(path_text):
                if reference.group(1) in groups:
                    stored.update(groups[reference.group(1)][1])
                else:
                    errors.append(where + ": path %s is not a fixture-cache-key.py group and cannot be sized"
                                  % reference.group(0))
            for line in path_text.splitlines():
                line = scalar(line)
                if ".jvllm/models" not in line:
                    continue
                local = line.split(".jvllm/models/", 1)[1].rstrip("/") if ".jvllm/models/" in line else ""
                matched = [f for f, (file, _) in table.items() if local and (file == local or file.startswith(local + "/"))]
                if not matched:
                    errors.append(where + ": %s is not a pinned fixture, so its size cannot be counted" % line)
                stored.update(matched)
    total = sum(table[f][1] for f in stored if f in table)
    if total > BUDGET_BYTES:
        errors.append("saved fixtures total %d bytes, over the %d-byte budget: %s"
                      % (total, BUDGET_BYTES, sorted(stored)))
    return errors, stored, total


def main(arguments):
    errors, stored, total = check(arguments[0] if arguments else ".")
    for error in errors:
        print("cache rule: " + error, file=sys.stderr)
    if not errors:
        print("  Fixture caches: %d fixtures, %.2f of %.2f GiB" % (len(stored), total / 1024 ** 3, BUDGET_BYTES / 1024 ** 3))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
