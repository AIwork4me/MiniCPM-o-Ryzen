"""D00 / G03 - the main model alone on the 8060S with llama-bench: prompt processing (prefill) and
text generation (decode) for the shapes the real workload produces, from the same HIP build as the
engine (hip-m02-t03/bin/llama-bench.exe, staged next to the engine's R1 runtime).

    python perf/m02/decode/d00_llama_bench.py --bin .local/perf/hip-m02-t03 --stage .local/perf/e000/rt/R1-<t03> --out .local/m02/decode
        [--threads 4,16] [--prefill 1,16,81,203,224,512] [--gen 64] [--depth 0,1024,8192] [--reps 3] [--wait-idle 0]

Prompt sizes: 81 = our 64-vision-token unit, 203/224 = the Mac reference unit (203 vision tokens +
audio), 512 = ubatch. Depth = tokens already in the KV cache. Holds the BENCH lock while running.
"""
import argparse
import csv
import importlib.util
import io
import json
import os
import subprocess
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # perf/m02/decode/ -> repo root
spec = importlib.util.spec_from_file_location("run_e000", ROOT / "perf" / "e000" / "run_e000.py")
e000 = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(ROOT))
spec.loader.exec_module(e000)
perf, r = e000.perf, e000.r
sys.path.insert(0, str(ROOT / "perf" / "m02"))
import locks  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True, help="R1-<hash> directory holding the engine and the HIP runtime DLLs")
    ap.add_argument("--out", type=Path, default=r.HOME / "m02" / "decode")
    ap.add_argument("--sdk", type=Path, default=r.HOME / "toolchain" / "rocm")
    ap.add_argument("--models", type=Path, default=r.HOME / "models")
    ap.add_argument("--threads", default="4,16")
    ap.add_argument("--prefill", default="1,16,81,203,224,512")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--depth", default="0,1024,8192")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--wait-idle", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--label", default="D00")
    args = ap.parse_args()
    sdk = args.sdk.resolve()
    exe = args.bin / "bin" / "llama-bench.exe"
    if not exe.is_file():
        raise SystemExit(f"missing {exe}: build target llama-bench in that tree first")
    dest = args.stage.resolve() / "llama-bench.exe"
    if not dest.is_file() or perf.sha(dest) != perf.sha(exe):
        shutil.copy2(exe, dest)
    model = args.models.resolve() / "MiniCPM-o-5_5-Q4_K_M.gguf"
    env = e000.child_env(sdk, args.set, os.environ)
    deadline = time.monotonic() + args.wait_idle
    while time.monotonic() < deadline and (locks.wait_no_builders(0) or locks.screensavers() or locks.read("BENCH")):
        time.sleep(5)
    if locks.wait_no_builders(0) or locks.screensavers() or locks.read("BENCH"):
        raise SystemExit("GPU/CPU not idle for a measurement (compilers, screensaver or another benchmark present)")
    lock = locks.acquire("BENCH", args.label, wait_s=0, extra={"kind": "llama-bench"})
    rows = []
    try:
        for t in [int(x) for x in args.threads.split(",")]:
            cmd = [str(dest), "-m", str(model), "-ngl", "99", "-c", "16384", "-b", "2048", "-ub", "512", "-t", str(t),
                   "-p", args.prefill, "-n", str(args.gen), "-d", args.depth, "-r", str(args.reps), "-csv"]
            t0 = time.perf_counter()
            run = subprocess.run(cmd, cwd=str(dest.parent), env=env, capture_output=True, text=True, timeout=3600, encoding="utf-8", errors="replace")
            text = run.stdout + "\n" + run.stderr
            csv_text = "\n".join(l for l in text.splitlines() if l.startswith("model")) or "\n".join(l for l in text.splitlines() if "," in l and "t/s" not in l)
            for row in csv.DictReader(io.StringIO(csv_text)):
                rows.append({k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()})
                rows[-1]["threads_arg"] = t
            if run.returncode != 0 or not rows:
                (args.out / f"{args.label}-t{t}.log").write_text(text, encoding="utf-8")
                raise RuntimeError(f"llama-bench failed (exit {run.returncode}); log written")
            print(f"threads={t}: {len(rows)} rows in {time.perf_counter()-t0:.0f}s", flush=True)
    finally:
        locks.release(lock)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.label}.csv").write_text("\n".join(",".join(f'"{v}"' for v in row.values()) for row in rows) + "\n", encoding="utf-8")
    cache = r.HOME / "m02" / "model_hashes.json"
    digest = json.loads(cache.read_text(encoding="utf-8")).get(str(model), {}).get("sha256") if cache.is_file() else None
    report = {"stage": "D00 llama-bench on the 8060S (main model only, text)", "exe_sha256": perf.sha(dest), "model_sha256": digest,
              "rows": rows, "command": "-m MiniCPM-o-5_5-Q4_K_M.gguf -ngl 99 -c 16384 -b 2048 -ub 512 -p " + args.prefill + " -n " + str(args.gen) + " -d " + args.depth + " -r " + str(args.reps)}
    (args.out / f"{args.label}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "out": str(args.out / f'{args.label}.json')}))


if __name__ == "__main__":
    main()
