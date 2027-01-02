#!/usr/bin/env python3
"""Fails when a GitHub Actions workflow or action can save a cache outside the rules (#587).

Usage: verify-workflow-caches.py REPOSITORY_ROOT

Why: the repository's Actions cache limit is 10 GB, and a cache saved from a pull request can be
restored only by that pull request. So every cache is restored anywhere and saved only from a push to
main, each key by exactly one step, and the model fixtures those saves hold stay inside a byte budget.

Parsing. Every file is read by a real YAML parser (Ruby's standard library Psych, through `ruby`,
which GitHub's ubuntu runners and macOS both ship). The file is read with any UTF-8 byte order mark
stripped, and Psych's node tree is converted here so that the rules see what GitHub's YAML 1.2 reader
sees: aliases are resolved, every scalar stays a string (YAML 1.1's yes/no/on/off are not booleans),
and duplicate keys, merge keys (<<), explicit tags and more than one document are refused. If `ruby`
is missing or a file does not parse, the guard fails: it never passes a file it could not read. A
workflow without a `jobs` mapping, or an action without `runs`, is refused for the same reason.

Scanned: .github/workflows/*.yml|*.yaml, every .github/actions/**/action.yml|action.yaml, and every
local action a scanned file uses. The rules:
  1. Only actions/cache/restore and actions/cache/save may touch the cache. The combined
     actions/cache, and any other action or docker image whose name mentions "cache", are refused.
  2. Actions that cache by themselves must not: setup-java/-node/-python/-dotnet/-go with a `cache`
     input (setup-go also by default), setup-ruby `bundler-cache`, setup-uv unless `enable-cache:
     false`, and setup-gradle or gradle-build-action with `cache-read-only` other than true, or
     `cache-write-only: true`. setup-gradle's default is read-only off the default branch.
  3. A save step's own `if:` is one expression (bare, or wrapped whole in a single ${{ }}), a plain
     conjunction containing `github.event_name == 'push'` and `github.ref == 'refs/heads/main'`, with
     no `||` and no always()/cancelled()/failure(). A job-level `if:` does not count.
  4. A save step may not sit in a job with a `strategy:` (every leg would race for one key), in a
     composite action, or in a workflow triggered by `workflow_call` (each caller, and each caller's
     matrix leg, would run it): their callers cannot be checked from here.
  5. No key is saved by two steps. A key from scripts/fixture-cache-key.py is identified by its group
     name, a literal key by its text; a literal key may interpolate only hashFiles(...).
  6. A fixture-cache-key.py step is trusted only when its whole `run:` is one invocation against
     PROPERTIES writing to $GITHUB_OUTPUT, so it cannot add outputs or point at another table.
     A save path line is one of: the `paths` output of such a step in the same job;
     a literal ~/.jvllm/models/<pinned fixture file>; or a literal path in NON_FIXTURE_SAVE_PATHS.
     Any other ${{ }} in a save path, and any other path, is refused. The fixtures every save can
     store total at most BUDGET_BYTES.
  7. `uses: ./...` must point into .github/actions (directly, or under the `models/` checkout
     directory) with no `..` segment; those actions are scanned too. A reusable workflow from another repository is
     refused unless listed in ALLOWED_EXTERNAL_WORKFLOWS, which is empty.

Out of scope, and not detected: a `run:` step that calls the cache service's HTTP API itself (curl),
and actions/github-script (or any script) that uses the @actions/cache package.

scripts/tests/test_verify_workflow_caches.py holds one fixture per known bypass.
"""

import json
import pathlib
import re
import shutil
import subprocess
import sys

BUDGET_BYTES = 4 * 1024 ** 3
PROPERTIES = "backend-java/src/test/resources/model-fixtures.properties"
ALLOWED_CACHE_ACTIONS = {"actions/cache/restore", "actions/cache/save"}
NON_FIXTURE_SAVE_PATHS = {"~/.npm"}
ALLOWED_EXTERNAL_WORKFLOWS = set()
CHECKOUT_DIRECTORIES = ("", "models/")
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
KEY_SCRIPT = re.compile(r"scripts/fixture-cache-key\.py")
# A key step's whole run: one invocation, against the real properties file, into $GITHUB_OUTPUT.
KEY_STEP = re.compile(r"^python3 -I scripts/fixture-cache-key\.py\s+(\S+)\s+(\S+)((?:\s+[a-z0-9_]+)+)"
                      r"\s+>>\s+\"\$GITHUB_OUTPUT\"$")
WHOLE_OUTPUT = re.compile(r"^\$\{\{\s*steps\.([A-Za-z0-9_-]+)\.outputs\.(paths|key)\s*\}\}$")
INTERPOLATION = re.compile(r"\$\{\{(.*?)\}\}", re.S)
RUBY = "ruby"
# Converts Psych's node tree to JSON, keeping every scalar as the string GitHub's YAML 1.2 reader
# sees (YAML 1.1's yes/no/on/off stay strings), resolving aliases, and refusing what GitHub either
# rejects or reads differently: duplicate keys, merge keys, explicit tags, non-scalar keys and more
# than one document. Files are read with any UTF-8 byte order mark stripped.
RUBY_LOADER = r"""
require "psych"; require "json"
def convert(node, anchors, where)
  case node
  when Psych::Nodes::Alias
    raise "#{where}: alias *#{node.anchor} has no anchor" unless anchors.key?(node.anchor)
    return anchors[node.anchor]
  when Psych::Nodes::Scalar
    raise "#{where}: explicit tag #{node.tag} is not allowed" if node.tag
    value = node.value
  when Psych::Nodes::Sequence
    raise "#{where}: explicit tag #{node.tag} is not allowed" if node.tag
    value = node.children.each_with_index.map { |child, i| convert(child, anchors, "#{where}[#{i}]") }
  when Psych::Nodes::Mapping
    raise "#{where}: explicit tag #{node.tag} is not allowed" if node.tag
    value = {}
    node.children.each_slice(2) do |key, child|
      raise "#{where}: a mapping key must be a plain scalar" unless key.is_a?(Psych::Nodes::Scalar) && key.tag.nil?
      raise "#{where}: merge keys (<<) are not allowed" if key.value == "<<"
      raise "#{where}: duplicate key #{key.value}" if value.key?(key.value)
      value[key.value] = convert(child, anchors, "#{where}.#{key.value}")
    end
  else
    raise "#{where}: unexpected YAML node #{node.class}"
  end
  anchors[node.anchor] = value if node.respond_to?(:anchor) && node.anchor
  value
end
out = {}
begin
  ARGV.each do |path|
    stream = Psych.parse_stream(File.read(path, encoding: "bom|utf-8"))
    raise "#{path}: expected exactly one YAML document, found #{stream.children.size}" unless stream.children.size == 1
    out[path] = convert(stream.children[0].root, {}, path)
  end
rescue StandardError, Psych::SyntaxError => failure
  warn failure.message
  exit 1
end
puts JSON.generate(out)
"""


class ParserMissing(RuntimeError):
    pass


def load(paths):
    """Parses every file with Psych; raises ParserMissing or RuntimeError rather than guessing."""
    ruby = shutil.which(RUBY)
    if ruby is None:
        raise ParserMissing("ruby is not on PATH, so workflows cannot be parsed; refusing to pass them")
    if not paths:
        return {}
    result = subprocess.run([ruby, "-e", RUBY_LOADER, *map(str, paths)], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("YAML parse failed: " + result.stderr.strip())
    return json.loads(result.stdout)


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


def text(value):
    """A parsed scalar as text: None is empty, booleans are 'true'/'false'."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def normalise_action(value):
    return text(value).strip().lower().split("@", 1)[0].rstrip("/")


def gate(value):
    """The save condition as one normalised expression, or None if it is not a single expression."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    pieces = INTERPOLATION.findall(value)
    if pieces:
        if len(pieces) != 1 or not (value.startswith("${{") and value.endswith("}}")):
            return None  # partial interpolation yields a string, which is always truthy
        value = pieces[0]
    return re.sub(r"\s+", " ", value.replace('"', "'")).strip()


def steps_of(document):
    """Yields (job id, job, steps) for a workflow, or (None, None, steps) for an action."""
    if not isinstance(document, dict):
        return
    jobs = document.get("jobs")
    if isinstance(jobs, dict):
        for job_id, job in jobs.items():
            if isinstance(job, dict):
                yield job_id, job, [s for s in job.get("steps") or [] if isinstance(s, dict)]
    runs = document.get("runs")
    if isinstance(runs, dict):
        yield None, None, [s for s in runs.get("steps") or [] if isinstance(s, dict)]


def local_action(root, reference):
    """The action file a `uses: ./...` names, or None when it is outside .github/actions."""
    relative = reference[2:].rstrip("/")
    if ".." in relative.split("/"):
        return None
    for prefix in CHECKOUT_DIRECTORIES:
        if relative.startswith(prefix + ".github/actions/"):
            directory = root / relative[len(prefix):]
            for name in ("action.yml", "action.yaml"):
                if (directory / name).is_file():
                    return directory / name
            return directory / "action.yml"
    return None


def check(root):
    root = pathlib.Path(root)
    table = fixtures(root)
    files = []
    for pattern in ("workflows/*.yml", "workflows/*.yaml", "actions/**/action.yml", "actions/**/action.yaml"):
        files.extend(sorted((root / ".github").glob(pattern)))
    errors, saved, stored = [], {}, set()
    try:
        documents = load(files)
    except (ParserMissing, RuntimeError) as failure:
        return [str(failure)], stored, 0
    pending = list(documents.items())
    seen = set(documents)
    while pending:
        path, document = pending.pop(0)
        name = pathlib.Path(path).relative_to(root).as_posix()
        is_action = not name.startswith(".github/workflows/")
        if not isinstance(document, dict) or not isinstance(document.get("runs" if is_action else "jobs"), dict):
            errors.append("%s: has no %s mapping, so it cannot be checked" % (name, "runs" if is_action else "jobs"))
            continue
        triggers = document.get("on")
        reusable = (triggers == "workflow_call" or (isinstance(triggers, list) and "workflow_call" in triggers)
                    or (isinstance(triggers, dict) and "workflow_call" in triggers))
        for job_id, job, steps in steps_of(document):
            where_job = "%s: job %s" % (name, job_id) if job_id else name
            if job is not None and "uses" in job:
                reference = text(job["uses"]).strip()
                if not reference.startswith("./") and reference.split("@", 1)[0] not in ALLOWED_EXTERNAL_WORKFLOWS:
                    errors.append(where_job + ": reusable workflow %s from another repository is not allowed"
                                  % reference)
            groups = {}
            for step in steps:
                run = text(step.get("run"))
                if not KEY_SCRIPT.search(run):
                    continue
                whole = KEY_STEP.match(re.sub(r"\s+", " ", run).strip())
                if not whole or whole.group(1) != PROPERTIES or step.get("id") is None:
                    errors.append("%s: a fixture-cache-key.py step must have an id and run exactly one "
                                  "invocation against %s into $GITHUB_OUTPUT: %r" % (where_job, PROPERTIES, run))
                    continue
                ids = whole.group(3).split()
                for fixture in ids:
                    if fixture not in table:
                        errors.append("%s: %s is not a pinned fixture" % (where_job, fixture))
                groups[text(step["id"])] = (whole.group(2), ids)
            for step in steps:
                if "uses" not in step:
                    continue
                raw = text(step["uses"]).strip()
                action = normalise_action(raw)
                inputs = step.get("with") if isinstance(step.get("with"), dict) else {}
                where = "%s: %s" % (where_job, text(step.get("name")) or action)
                if raw.startswith("./"):
                    target = local_action(root, raw)
                    if target is None:
                        errors.append(where + ": local action %s is outside .github/actions" % raw)
                    elif str(target) not in seen:
                        seen.add(str(target))
                        try:
                            pending.extend(load([target]).items() if target.is_file() else [])
                        except (ParserMissing, RuntimeError) as failure:
                            errors.append(str(failure))
                    continue
                if "cache" in action and action not in ALLOWED_CACHE_ACTIONS:
                    errors.append(where + ": %s can save from pull requests; use actions/cache/restore, and "
                                  "actions/cache/save gated on main" % action)
                if action in SELF_CACHING:
                    setting = text(inputs.get(SELF_CACHING[action])).strip().lower()
                    if setting not in ("", "false") or (action == "actions/setup-go" and setting != "false"):
                        errors.append(where + ": %s caches by itself (%s: %s), saving from pull requests"
                                      % (action, SELF_CACHING[action], setting or "default"))
                if action == "astral-sh/setup-uv" and text(inputs.get("enable-cache")).strip().lower() != "false":
                    errors.append(where + ": setup-uv caches by default; set enable-cache: false")
                if action in GRADLE_SETUP:
                    if "cache-read-only" in inputs and text(inputs["cache-read-only"]).strip().lower() != "true":
                        errors.append(where + ": cache-read-only other than true lets pull requests save Gradle caches")
                    if text(inputs.get("cache-write-only")).strip().lower() == "true":
                        errors.append(where + ": cache-write-only saves from every branch")
                if action != "actions/cache/save":
                    continue
                if is_action:
                    errors.append(where + ": a save inside an action cannot be checked against its callers' jobs")
                if reusable:
                    errors.append(where + ": a save in a workflow_call workflow runs once per caller and matrix leg")
                if job is not None and "strategy" in job:
                    errors.append(where + ": a save in a job with a strategy races every leg for one key")
                condition = gate(step.get("if"))
                conjuncts = {part.strip().strip("()").strip() for part in condition.split("&&")} if condition else set()
                if not condition or "||" in condition or any(f in condition for f in STATUS_FUNCTIONS) \
                        or not REQUIRED_CONJUNCTS <= conjuncts:
                    errors.append(where + ": a save must be gated by one expression, the conjunction "
                                  "github.event_name == 'push' && github.ref == 'refs/heads/main', with no || "
                                  "and no always()/cancelled()/failure(): %r" % step.get("if"))
                key_text = text(inputs.get("key")).strip()
                whole = WHOLE_OUTPUT.match(key_text)
                if whole and whole.group(2) == "key" and whole.group(1) in groups:
                    key = groups[whole.group(1)][0]
                else:
                    key = key_text
                    for expression in INTERPOLATION.findall(key_text):
                        if not expression.strip().startswith("hashFiles("):
                            errors.append(where + ": a literal key may interpolate only hashFiles(): %s" % key_text)
                if not key:
                    errors.append(where + ": a save step has no key")
                elif key in saved:
                    errors.append("cache key %s is saved by two steps (%s; %s)" % (key, saved[key], where))
                else:
                    saved[key] = where
                for line in [l.strip() for l in text(inputs.get("path")).splitlines() if l.strip()]:
                    output = WHOLE_OUTPUT.match(line)
                    if output:
                        if output.group(2) == "paths" and output.group(1) in groups:
                            stored.update(groups[output.group(1)][1])
                        else:
                            errors.append(where + ": %s is not the paths output of a fixture-cache-key.py step" % line)
                        continue
                    if "${{" in line:
                        errors.append(where + ": a save path may not interpolate %s; its size cannot be counted" % line)
                        continue
                    if line.startswith("~/.jvllm/models/"):
                        local = line[len("~/.jvllm/models/"):]
                        matched = [f for f, (file, _) in table.items() if file == local]
                        if matched:
                            stored.update(matched)
                        else:
                            errors.append(where + ": %s is not a pinned fixture file" % line)
                        continue
                    if line not in NON_FIXTURE_SAVE_PATHS:
                        errors.append(where + ": save path %s is neither a pinned fixture nor an allowed path" % line)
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
