"""Descriptive, per-session comparison of two matched O5 engine runs. Never a release verdict."""
import argparse
import json
from pathlib import Path
from statistics import median

FIXED = ("input_sha256", "scenario", "engine", "runner_sha256", "python_runner", "compiler_sha256",
         "scene_sha256", "manifest_sha256", "lock_sha256", "brief_sha256", "warmup", "repeats", "compat_sha256")
METRICS = ("commit_ms", "start_ms", "queue_wait_ms", "generate_ms", "cost_tts_ms",
           "cost_token2wav_ms", "pcm_ms", "signal_ms", "tool_ack_ms")


def read_run(folder):
    ident=json.loads((folder/"identity.json").read_text(encoding="utf-8"))
    data=json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    if (len(data)!=ident["warmup"]+ident["repeats"] or ident["repeats"]<1 or
            any(not x["completed"] or x["committed"]!=x["expected"] or x["sent"]!=x["expected"]
                or x["index"]!=i or x["warmup"]!=(i<ident["warmup"]) for i,x in enumerate(data))):
        raise ValueError(f"{folder.name}: incomplete sessions, inspect local evidence")
    return ident,data[ident["warmup"]:]


def compare(base, candidate):
    a,left=base
    b,right=candidate
    mismatch=[k for k in FIXED if a[k]!=b[k]]
    if mismatch:
        raise ValueError("Unmatched input/configuration: "+", ".join(mismatch))
    if a["case"]!="base" or b["case"]=="base":
        raise ValueError("Supply the stock base first, then one candidate")
    if b["case"] not in ("apm-igpu","projector-igpu","graphs-off") and a["binary"]!=b["binary"]:  # trace builds never pair
        raise ValueError("Runtime toggle must reuse the baseline executable")
    flags=[]
    for arm,rows in [("base",left),("candidate",right)]:
        for i,x in enumerate(rows):
            for reason,condition in [
                ("no_signal",x["signal_chunks"]==0),("tool_unconfirmed",not x["tool_calls"] or x["valid_acked"]!=x["tool_calls"]),
                ("partial_metrics",x["metrics"]!=x["expected"]),("warning",x["issues"]>0),
                ("late_send",x["send_late_ms"]["p95"]>100)]:
                if condition:
                    flags.append(f"{arm}[{i}]/{reason}")
    result={}
    for metric in METRICS:
        pairs=[(x[metric],y[metric]) for x,y in zip(left,right,strict=True)]
        same=all(x["n"]==y["n"] and x["n"]>0 for x,y in pairs)
        numbers={}
        for q in ["p50","p95"]:
            valid=all(x[q] is not None and y[q] is not None for x,y in pairs)
            numbers[q]={
                "base_session_median":median(x[q] for x,y in pairs) if valid else None,
                "candidate_session_median":median(y[q] for x,y in pairs) if valid else None,
                "median_saved_ms":median(x[q]-y[q] for x,y in pairs) if same and valid else None}
        result[metric]={"n_pairs":[[x["n"],y["n"]] for x,y in pairs], **numbers}
    return {"scope":"engine_only_descriptive", "candidate":b["case"], "scenario":a["scenario"],
            "manual_runtime_quality_and_alignment_review_required":True,
            "flags":flags, "metrics":result}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline",type=Path)
    cli.add_argument("candidate",type=Path)
    args=cli.parse_args()
    print(json.dumps(compare(read_run(args.baseline),read_run(args.candidate)),indent=2,allow_nan=False))
