"""Sanitized report for one or more replay run folders (perf_ryzen.py run).

Prints identity, a per-session metric table (P50/P95/n per metric), the backend
attribution lines and graph evidence found in server.log, and the loaded HIP/BLAS
modules. Absolute paths are stripped so the output can be pasted into a report.
Nothing here judges success: read `completed`, `committed`, `valid_acked` and the
attribution lines yourself.

    python perf/summarize_run.py .local/perf/runs/<stamp>-base [...] [--md]
"""
import argparse
import json
import re
from pathlib import Path

METRICS = ("commit_ms", "start_ms", "queue_wait_ms", "prefill_submit_ms", "generate_ms", "cost_llm_ms",
           "cost_tts_prep_ms", "cost_tts_ms", "cost_token2wav_ms", "pcm_ms", "signal_ms", "tool_ack_ms",
           "wall_clock_ms", "vision_tokens", "kv_cache_length", "non_spoken_steps")
COUNTS = ("expected", "sent", "committed", "metrics", "audio_chunks", "signal_chunks", "tool_calls",
          "valid_acked", "issues", "over_1s")
ATTRIBUTION = re.compile(r"(using \S+ backend|init_backend|weights loaded once|on gpu:\d|n_gpu_layers=\d+|"
                         r"HIP Library Path|omni version|model version|weights, \d+ params|KV cache initialized|"
                         r"optrace:|op trace|graph (warmup|capture|replay)|GGML_ASSERT|failed|error)", re.I)
PRIVATE_PATH = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\\s:]+[\\/]([^\s:\"',)]*)")


def san(text):
    return PRIVATE_PATH.sub(r"<home>/\1", text).strip()


def dist(cell):
    if not cell or not cell.get("n"):
        return "n=0"
    return f"p50={cell['p50']} p95={cell['p95']} n={cell['n']}"


def report(folder, md):
    ident = json.loads((folder / "identity.json").read_text(encoding="utf-8"))
    sessions = json.loads((folder / "summary.json").read_text(encoding="utf-8")) if (folder / "summary.json").exists() else []
    out = []
    add = out.append
    add(f"## {folder.name}")
    add(f"- case={ident['case']} scenario={ident['scenario']} binary={ident['binary'][:12]} patch={(ident['patch_sha256'] or 'none')[:12]} "
        f"compat={(ident['compat_sha256'] or 'none')[:12]} tool_device={ident['tool_device']} warmup={ident['warmup']} repeats={ident['repeats']} "
        f"input={ident['input_sha256'][:12]} engine={ident['engine'][:9]}")
    log = folder / "server.log"
    if log.exists():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        add(f"- server.log: {len(lines)} lines")
        for line in lines:
            if ATTRIBUTION.search(line):
                add(f"  - {san(line)[:200]}")
    modules = folder / "modules.txt"
    if modules.exists() and modules.stat().st_size:
        add("- modules: " + san(modules.read_text(encoding="utf-8", errors="replace").replace("\n", " "))[:600])
    if md:
        add("")
        add("| s | warm | completed | committed | signal | tools | acked | issues | >1s | " + " | ".join(METRICS) + " |")
        add("|" + "---|" * (9 + len(METRICS)))
        for s in sessions:
            cells = [str(s.get(k)) for k in COUNTS]
            add(f"| {s['index']} | {int(s['warmup'])} | {s['completed']} | {s.get('committed')}/{s.get('expected')} | {s.get('signal_chunks')} | "
                f"{s.get('tool_calls')} | {s.get('valid_acked')} | {s.get('issues')} | {s.get('over_1s')} | "
                + " | ".join(str(s[m]["p50"]) if s.get(m, {}).get("n") else "-" for m in METRICS) + " |")
        add("")
        add("Per-session P50 / P95 / n:")
        for s in sessions:
            add(f"- session {s['index']} ({'warmup' if s['warmup'] else 'measured'}, {s.get('completed')}, failure={s.get('failure')}): "
                + "; ".join(f"{m} {dist(s.get(m))}" for m in METRICS if m in s))
    else:
        for s in sessions:
            add(f"- session {s['index']} {'warmup' if s['warmup'] else 'measured'} completed={s['completed']} failure={s.get('failure')} "
                + " ".join(f"{k}={s.get(k)}" for k in COUNTS[1:]))
            for m in METRICS:
                if m in s:
                    add(f"    {m}: {dist(s[m])}")
    return "\n".join(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", nargs="+", type=Path)
    cli.add_argument("--md", action="store_true", help="markdown table of per-session P50s")
    args = cli.parse_args()
    for run in args.runs:
        print(report(run, args.md))
        print()
