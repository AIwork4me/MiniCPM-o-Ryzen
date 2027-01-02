"""Per-kernel timeline accounting from the attribution build's op trace (GGML_CUDA_OP_TRACE, run with
GGML_CUDA_DISABLE_GRAPHS=1 so every node is timed on its own).

    python perf/m02/decode/optrace_summary.py <optrace.csv> [--gap-ms 3] [--json out.json] [--self-test]

Rows: seq,t0_ns,t1_ns,op,name,a,b,c,gpu_us - one per eager ggml node, plus CALL (a graph compute
call, a = node count), GRAPH_REPLAY (a = node count), COPY_H2D/D2D/D2H (a = bytes) and SYNC.
Every row inside a CALL's time window belongs to that call. A call is classified by the tensor
names of its nodes (LLM / VPM / APM / TTS / T2W) and, for the LLM, by node count and GPU time into
prefill / spoken-or-non-spoken decode / other. For decode calls the accounting is
wall = gpu_active + idle (launch gaps and host work between kernels), with the top op types.
"""
import argparse
import csv
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

RULES = [
    ("VPM", re.compile(r"vit|merger|pos_embed|inp_raw|patch|window|mm\.|v\.blk|layer_inp|ffn_inp|post_ln|canvas", re.I)),
    ("APM", re.compile(r"whisper|encoder|mel|audition|conv[12]|mlp_|attn_ln", re.I)),
    ("TTS", re.compile(r"tts|talker|emb_code|emb_text|head_code|projector_semantic|condition", re.I)),
    ("T2W", re.compile(r"flow|hift|vocoder|causal|t2w|wav", re.I)),
    ("LLM", re.compile(r"^(blk|ffn|attn|knorm|qnorm|result_norm|output_norm|embed|rope|lout|token|ids|input|inp_|cache|kq|kqr|v_cur|q_cur|k_exp|scp|sparse|ssm|moe)", re.I)),
]


def classify(names):
    votes = Counter()
    for n in names:
        for tower, rx in RULES:
            if rx.search(n):
                votes[tower] += 1
                break
    return votes.most_common(1)[0][0] if votes else "unknown"


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({"seq": int(r["seq"]), "t0": int(r["t0_ns"]), "t1": int(r["t1_ns"]), "op": r["op"], "name": r["name"],
                             "a": int(float(r["a"] or 0)), "gpu_us": float(r["gpu_us"] or 0)})
            except (ValueError, KeyError):
                continue
    # a CALL row shares t0 with its first node: the call must come first so the node falls inside it
    rows.sort(key=lambda r: (r["t0"], 0 if r["op"] == "CALL" else 1, r["seq"]))
    return rows


def calls(rows):
    """Group rows into graph compute calls (CALL rows); rows outside any call form their own group."""
    out = []
    current = None
    for r in rows:
        if r["op"] == "CALL":
            if current:
                out.append(current)
            current = {"t0": r["t0"], "t1": r["t1"], "n_nodes": r["a"], "rows": []}
        elif current is not None and r["t0"] >= current["t0"] and r["t0"] <= current["t1"]:
            current["rows"].append(r)
        else:
            out.append({"t0": r["t0"], "t1": r["t1"], "n_nodes": 1 if r["op"] not in ("SYNC",) else 0, "rows": [r], "loose": True})
    if current:
        out.append(current)
    for c in out:
        c["wall_ms"] = (c["t1"] - c["t0"]) / 1e6
        c["gpu_ms"] = sum(r["gpu_us"] for r in c["rows"] if r["op"] not in ("CALL", "SYNC")) / 1000.0
        c["replayed"] = any(r["op"] == "GRAPH_REPLAY" for r in c["rows"])
        c["eager_nodes"] = sum(1 for r in c["rows"] if r["op"] not in ("CALL", "SYNC", "GRAPH_REPLAY") and not r["op"].startswith("COPY"))
        c["tower"] = classify([r["name"] for r in c["rows"] if r["name"]]) if c["rows"] else "unknown"
        c["ops"] = Counter(r["op"] for r in c["rows"] if not r["op"].startswith(("CALL", "SYNC", "GRAPH_REPLAY", "COPY")))
        c["op_ms"] = defaultdict(float)
        for r in c["rows"]:
            if not r["op"].startswith(("CALL", "SYNC", "GRAPH_REPLAY")):
                c["op_ms"][r["op"]] += r["gpu_us"] / 1000.0
    return out


def median(xs):
    return round(st.median(xs), 2) if xs else None


def summarize(groups):
    report = {"calls": len(groups), "by_tower": {}}
    for tower in sorted({g["tower"] for g in groups}):
        gs = [g for g in groups if g["tower"] == tower and not g.get("loose")]
        if not gs:
            continue
        walls = sorted(g["wall_ms"] for g in gs)
        # LLM calls split by node count / wall: decode steps have few nodes and short walls
        if tower == "LLM":
            decode = [g for g in gs if 50 <= g["n_nodes"] <= 2000 and g["wall_ms"] < 400]
            prefill = [g for g in gs if g["wall_ms"] >= 400 or g["n_nodes"] > 2000]
        else:
            decode, prefill = gs, []
        def block(items):
            if not items:
                return None
            ops = Counter()
            op_ms = defaultdict(float)
            for g in items:
                ops.update(g["ops"])
                for k, v in g["op_ms"].items():
                    op_ms[k] += v
            n = len(items)
            return {"calls": n, "wall_ms_median": median([g["wall_ms"] for g in items]), "wall_ms_p95": round(sorted(g["wall_ms"] for g in items)[int(0.95 * (n - 1))], 2),
                    "gpu_active_ms_median": median([g["gpu_ms"] for g in items]),
                    "idle_ms_median": median([g["wall_ms"] - g["gpu_ms"] for g in items]),
                    "eager_nodes_median": median([g["eager_nodes"] for g in items]), "replayed_calls": sum(g["replayed"] for g in items),
                    "op_count_median": median([sum(g["ops"].values()) for g in items]),
                    "top_ops_gpu_share": {k: round(v / sum(op_ms.values()), 3) for k, v in sorted(op_ms.items(), key=lambda kv: -kv[1])[:10]},
                    "top_ops_count": dict(ops.most_common(8))}
        report["by_tower"][tower] = {"decode_like": block(decode), "prefill_like": block(prefill), "all": block(gs)}
    return report


def self_test():
    import tempfile
    t = 1_000_000_000
    lines = ["seq,t0_ns,t1_ns,op,name,a,b,c,gpu_us"]
    seq = 0
    for step in range(5):  # five decode steps: 100 nodes x 0.5 ms GPU, 0.1 ms gap each
        c0 = t
        for i in range(100):
            lines.append(f"{seq},{t},{t+500000},MUL_MAT_ID,blk-{i}-ffn_gate_exps,1,1,1,480"); seq += 1; t += 600000
        lines.append(f"{seq},{c0},{t},CALL,,100,0,0,0"); seq += 1; t += 2_000_000
    for i in range(400):  # one prefill
        lines.append(f"{seq},{t},{t+900000},MUL_MAT_ID,blk-{i}-ffn,1,1,1,880"); seq += 1; t += 1_000_000
    lines.append(f"{seq},{t-400_000_000},{t},CALL,,400,0,0,0"); seq += 1; t += 2_000_000
    for i in range(30):  # a VPM call
        lines.append(f"{seq},{t},{t+2000000},MUL_MAT,v.blk.{i}.attn_q,1,1,1,1900"); seq += 1; t += 2_200_000
    lines.append(f"{seq},{t-66_000_000},{t},CALL,,30,0,0,0"); seq += 1
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n"); path = f.name
    rep = summarize(calls(load(path)))
    llm = rep["by_tower"]["LLM"]
    assert llm["decode_like"]["calls"] == 5 and llm["prefill_like"]["calls"] == 1, rep
    assert abs(llm["decode_like"]["gpu_active_ms_median"] - 48.0) < 1e-6 and abs(llm["decode_like"]["wall_ms_median"] - 60.0) < 1e-6, llm
    assert llm["decode_like"]["eager_nodes_median"] == 100 and llm["prefill_like"]["eager_nodes_median"] == 400, llm
    assert rep["by_tower"]["VPM"]["decode_like"]["calls"] == 1
    print("self-test ok:", json.dumps({"LLM decode": llm["decode_like"]["wall_ms_median"], "gpu": llm["decode_like"]["gpu_active_ms_median"]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test(); return
    if not args.csv:
        raise SystemExit("give an optrace.csv")
    rep = summarize(calls(load(args.csv)))
    print(f"calls: {rep['calls']}")
    for tower, b in rep["by_tower"].items():
        for kind in ("decode_like", "prefill_like"):
            x = b[kind]
            if not x:
                continue
            print(f"{tower:7s} {kind:13s} calls={x['calls']:4d} wall med/p95={x['wall_ms_median']}/{x['wall_ms_p95']} ms  gpu_active med={x['gpu_active_ms_median']}  "
                  f"idle med={x['idle_ms_median']}  nodes med={x['eager_nodes_median']}  replayed={x['replayed_calls']}  "
                  f"top={dict(list(x['top_ops_gpu_share'].items())[:5])}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
