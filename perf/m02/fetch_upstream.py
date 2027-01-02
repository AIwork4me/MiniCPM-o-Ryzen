"""Fetch an upstream commit as a unified diff without git fetch (api.github.com is the only reliable
GitHub channel on this machine). Verifies every file carries a patch; GitHub omits it for huge or
binary files and the result is rejected rather than silently incomplete.

    python perf/m02/fetch_upstream.py AMD-Ecosystem/llama.cpp cc66d2c9 [--out perf/m02/patches/upstream/amd-cc66d2c9.patch]

The header carries the full SHA, author, date and subject so the origin stays auditable.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def api(path):
    run = subprocess.run(["gh", "api", path], capture_output=True, text=True, timeout=120, encoding="utf-8")
    if run.returncode:
        raise RuntimeError(run.stderr.strip()[:300])
    return json.loads(run.stdout)


def fetch(repo, sha, out):
    commit = api(f"repos/{repo}/commits/{sha}")
    files = commit["files"]
    missing = [f["filename"] for f in files if not f.get("patch")]
    if missing:
        raise RuntimeError("no patch text for: " + ", ".join(missing))
    message = commit["commit"]["message"].splitlines()
    head = [f"From {commit['sha']} Mon Sep 17 00:00:00 2001", f"From: {commit['commit']['author']['name']} <{commit['commit']['author']['email']}>",
            f"Date: {commit['commit']['author']['date']}", f"Subject: [PATCH] {message[0]}", ""]
    body = [l for l in message[1:]]
    text = "\n".join(head + (body + [""] if body else []) + ["---"] + [
        f"--- a/{f['filename']}\n+++ b/{f['filename']}\n{f['patch']}\n" for f in files]) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return {"sha": commit["sha"], "files": [f["filename"] for f in files], "additions": commit["stats"]["additions"],
            "deletions": commit["stats"]["deletions"], "bytes": len(text.encode("utf-8"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo")
    parser.add_argument("sha")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("perf/m02/patches/upstream") / (args.repo.split("/")[-1] + "-" + args.sha[:8] + ".patch")
    print(json.dumps(fetch(args.repo, args.sha, out) | {"out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
