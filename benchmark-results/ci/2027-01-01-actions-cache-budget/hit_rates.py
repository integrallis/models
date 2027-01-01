"""Counts fixture-cache restores and misses in recent runs of each workflow (read-only, via gh)."""
import json
import re
import subprocess
import sys

REPO = "integrallis/models"
WORKFLOWS = ["model-integration.yml", "model-large-integration.yml", "model-determinism.yml", "reranker-canary.yml"]
FIXTURE = r"(purejava|bonsai|qwen3-8b|sqlcoder|deepseek|huatuo|qwen25|smollm3|reranker-canary|fin)"
HIT = re.compile(r"Cache restored from key: " + FIXTURE)
MISS = re.compile(r"Cache not found for input keys: " + FIXTURE)


def gh(*args):
    return subprocess.run(["gh", *args], capture_output=True, text=True).stdout


out = {}
for workflow in WORKFLOWS:
    runs = json.loads(gh("run", "list", "-R", REPO, "--workflow", workflow, "--limit", "15",
                         "--json", "databaseId,status,headBranch,event,createdAt") or "[]")
    rows = []
    for run in [r for r in runs if r["status"] == "completed"][:8]:
        view = json.loads(gh("run", "view", str(run["databaseId"]), "-R", REPO, "--json", "jobs") or "{}")
        hits = misses = 0
        for job in view.get("jobs", []):
            log = gh("run", "view", "-R", REPO, "--job", str(job["databaseId"]), "--log")
            hits += len(HIT.findall(log))
            misses += len(MISS.findall(log))
        rows.append({"run": run["databaseId"], "branch": run["headBranch"], "event": run["event"],
                     "created": run["createdAt"], "hits": hits, "misses": misses})
        print(workflow, rows[-1], flush=True)
    out[workflow] = rows
json.dump(out, open(sys.argv[1], "w"), indent=1)
