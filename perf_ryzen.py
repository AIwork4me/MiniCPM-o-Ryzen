"""Windows ROCm 10.2 experiments. No software installation or system PATH changes."""
import argparse
import array
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess as sp
import sys
import time
import wave

import ryzen as r

sys.path.insert(0, str(Path(__file__).resolve().parent / "perf" / "m02"))  # locks.py, shared with run_bench.py
import locks  # noqa: E402

PERF = r.HOME / "perf"
# Experiment patches live under perf/; values are paths relative to it (E000 ones under e000/).
PATCHED = {"apm-igpu":"apm-igpu.patch","projector-igpu":"projector-igpu.patch",
           "apm-fix":"e000/audio-6da8aec9.patch","encoders":"e000/encoder-order.patch","vision-fix":"e000/vision-708c31d7.patch",
           "apm-variants":"e000/apm-fix-hip-variants.patch",
           # M02 Phase 2: B0-fixed source plus one MoE kernel candidate each (hand ports of AMD-Ecosystem PRs).
           "m02-g01":"m02/patches/apm-fix+g01.patch","m02-g04a":"m02/patches/apm-fix+g04a.patch",
           "m02-g01-g04a":"m02/patches/apm-fix+g01+g04a.patch",
           # M02-T02/T03: the same sources plus the unit-metrics index fix (fc_unit_index read after
           # both decodes, PR #9 port). Every formal kernel comparison from here on carries it.
           "m02-t02":"m02/patches/apm-fix+metrics.patch","m02-t03":"m02/patches/apm-fix+g01+metrics.patch",
           # M02 attribution builds, never a comparison arm: metrics fix + segment device sync
           # (OMNI_ATTRIB_SYNC=1) + MMQ dispatch/expert-histogram trace (GGML_CUDA_MMQ_TRACE=<csv>).
           "m02-attrib-b0":"m02/patches/apm-fix+metrics+attrib.patch","m02-attrib-g01":"m02/patches/apm-fix+g01+metrics+attrib.patch",
           # G10a: T03 plus rocWMMA flash attention (GGML_HIP_ROCWMMA_FATTN=ON): the stock build runs the O5
           # vision tower's flash attention in F32 without WMMA on gfx1151.
           "m02-t03-wmma":"m02/patches/apm-fix+g01+metrics.patch",
           # Phase 8: T03 plus a fast fc_mode switch (the loaded weights survive the rebuild of the session context).
           "m02-fastswitch":"m02/patches/apm-fix+g01+metrics+fastswitch.patch",
           # Phase 2 G02: compacted MoE tiling (AMD PR 63, hand port fe58a4a) on G01, with the metrics fix.
           "m02-g01-g02":"m02/patches/apm-fix+g01+g02+metrics.patch",
           # Phase 3 decode A/B on one binary: GGML_M02_MMVQ_OFF=1 routes small batches through MMQ.
           "m02-t03-knobs":"m02/patches/apm-fix+g01+metrics+knobs.patch",
           # Phase 6 / V06: the vision tower through ONNX Runtime inside the engine (OMNI_VISION_ORT_MODEL).
           "m02-t03-ort":"m02/patches/apm-fix+g01+metrics+ort.patch",
           # Token2Wav attribution on top of the index fix (metrics-t2w.patch): per-unit vocoder time summed
           # over the unit's T2W events, metrics event released when the unit's T2W stream closes
           "m02-t02-t2w":"m02/patches/apm-fix+metrics+t2w.patch","m02-t03-t2w":"m02/patches/apm-fix+g01+metrics+t2w.patch",
           "m02-t03-ovapm":"m02/patches/apm-fix+g01+metrics+ovapm.patch",
           # M02.2 uniform measurement version (metrics-v2.patch, supersedes metrics-t2w): Token2Wav
           # attribution released through one path (close / timeout / overflow / interrupt, stamped
           # t2w_complete), a watchdog so the last unit does not wait for a successor, per-unit
           # stage timings (prefill, spoken / non-spoken decode, VPM / APM, Talker prefill + total)
           # and queue_depth on every plain-duplex event. m02-t02v2 = the formal baseline (no G01),
           # m02-t03v2 = the first candidate (G01). Every later candidate is composed on these.
           "m02-t02v2":"m02/patches/apm-fix+metrics+v2.patch","m02-t03v2":"m02/patches/apm-fix+g01+metrics+v2.patch",
           # The same two plus graph-stats.patch (ggml-cuda graph outcome counters printed per FC unit):
           # from here on every candidate and its baseline carry identical measurement code.
           "m02-t02v2-gs":"m02/patches/apm-fix+metrics+v2+gs.patch","m02-t03v2-gs":"m02/patches/apm-fix+g01+metrics+v2+gs.patch",
           # MMVQ / MMQ small-batch routing knob on the G01 measurement build (one-binary A/B, GGML_M02_MMVQ_OFF).
           "m02-t03v2-knobs":"m02/patches/apm-fix+g01+metrics+v2+gs+knobs.patch",
           # G02 compacted MoE tiling on G01, uniform measurement version.
           "m02-g01g02-v2":"m02/patches/apm-fix+g01+g02+metrics+v2+gs.patch",
           # G10a rocWMMA flash attention on the G01 measurement build (CMake flag below).
           "m02-t03v2-wmma":"m02/patches/apm-fix+g01+metrics+v2+gs.patch",
           # Attribution build, never a comparison arm: segment device sync (OMNI_ATTRIB_SYNC=1) + MMQ
           # dispatch / expert histogram trace (GGML_CUDA_MMQ_TRACE=<csv>) on the G01 measurement build.
           "m02-attrib-g01-v2":"m02/patches/apm-fix+g01+metrics+v2+gs+attrib+trace.patch",
           # Per-module graph switch (graph-module.patch): OMNI_O5_GRAPH_LLM=0 / OMNI_O5_GRAPH_SPEECH=0 run that
           # module thread eager; the four-arm graph comparison on one binary.
           "m02-t03v2-gs-gmod":"m02/patches/apm-fix+g01+metrics+v2+gs+gmod.patch",
           # v2 + graph-stats + graph-module + rocm-reg-name (the O5 graph variant switch finally finds the ROCm
           # registry on HIP; OMNI_O5_CUDA_GRAPH_VARIANTS=0 restores the old behaviour on the same binary).
           "m02-t03v2-gs2":"m02/patches/apm-fix+g01+metrics+v2+gs+gmod+regn.patch",
           "m02-g01g02-v2-gs2":"m02/patches/apm-fix+g01+g02+metrics+v2+gs+gmod+regn.patch",
           "m02-t02v2-gs2":"m02/patches/apm-fix+metrics+v2+gs+gmod+regn.patch",
           "m02-t03v2-gs2-wmma":"m02/patches/apm-fix+g01+metrics+v2+gs+gmod+regn.patch"}
CMAKE_EXTRA = {"m02-t03-wmma":"-DGGML_HIP_ROCWMMA_FATTN=ON",
               "m02-t03v2-wmma":"-DGGML_HIP_ROCWMMA_FATTN=ON",
               "m02-t03v2-gs2-wmma":"-DGGML_HIP_ROCWMMA_FATTN=ON",
               "m02-t03-ovapm":["-DENABLE_OV_APM=ON","-DOV_ROOT=" + (Path(__file__).resolve().parent / ".local/m02/venv-ov/Lib/site-packages/openvino").as_posix()],
               "m02-t03-ort":["-DENABLE_ORT_VISION=ON","-DORT_ROOT=C:/Program Files/RyzenAI/1.7.1/onnxruntime"]}
COMPAT = r.ROOT/"perf"/"windows-compat.patch"  # applied to B0 and every candidate when present
# Profiling build: per-op HIP event trace (ggml-cuda.cu). Never a comparison arm.
TRACE = {"trace": "op-trace.patch", "trace-eager": "op-trace.patch"}
TRACE_EAGER = {"trace-eager": {"GGML_CUDA_DISABLE_GRAPHS": "1"}}
TRACE_ENV = {"GGML_CUDA_OP_TRACE": "optrace.csv", "GGML_CUDA_GRAPH_TRACE": "1"}  # csv lands in the server cwd
# Build-time kernel-path experiments on the stock (compat) source: rocBLAS GEMM instead of
# the int8 MMQ kernels, and no FlashAttention. Same replay env as base.
KERNEL = {"cublas": "-DGGML_CUDA_FORCE_CUBLAS=ON", "nofa": "-DGGML_CUDA_NO_FA=ON"}
CASES = (*PATCHED, *TRACE, *KERNEL, "base", "graphs-off", "graphs-env-off", "apm-device", "apm-cpu", "vision-cpu", "vision-fa-off")
TOGGLES = ("OMNI_APM_CPU", "OMNI_VISION_CPU", "OMNI_O5_VPM_FLASH_ATTN", "MTMD_BACKEND_DEVICE",
           "OMNI_BACKEND_DEVICE", "OMNI_VISION_PREPROCESS", "GGML_CUDA_DISABLE_GRAPHS",
           "OMNI_O5_EAGER_PCM", "OMNI_O5_REQUIRE_PROMPT_CACHE")
ARCHIVE = "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-10.2.0.tar.gz"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fixture(folder):
    """Match the pinned FC test client. Each 1s unit has one JPEG and mono float32 audio."""
    wavs = sorted(folder.glob("*.wav"))
    expected = [f"{i:04d}" for i in range(len(wavs))]
    if not expected or [p.stem for p in wavs] != expected or sorted(p.stem for p in folder.glob("*.jpg")) != expected:
        raise ValueError("Provide consecutive 0000.wav + 0000.jpg pairs from the same scene")
    data = []
    for stem in expected:
        with wave.open(str(folder/(stem+".wav")), "rb") as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()) != (16000,1,2,16000):
                raise ValueError(stem+": need exactly one second of mono PCM16, 16 kHz")
            samples = array.array("h", f.readframes(16000))
        if sys.byteorder != "little":
            samples.byteswap()
        pcm = array.array("f", (s/32768.0 for s in samples))
        if sys.byteorder != "little":
            pcm.byteswap()
        img = (folder/(stem+".jpg")).read_bytes()
        if len(pcm)!=16000 or not img.startswith(b"\xff\xd8") or not img.endswith(b"\xff\xd9"):
            raise ValueError(stem+": truncated WAV or invalid JPEG framing")
        data.append({"audio":base64.b64encode(pcm.tobytes()).decode("ascii"),
                     "video_frames":[base64.b64encode(img).decode("ascii")], "input_id":"u"+stem})
    return data


def prepare_env(sdk, case, device, current):
    if case not in CASES:
        raise ValueError("Unknown experiment")
    if case=="apm-device" and not re.fullmatch(r"[A-Za-z0-9._:-]+", device or ""):
        raise ValueError("Supply the actual enumerated ggml name via --ggml-device")  # e.g. ROCm0
    if device and not re.fullmatch(r"[A-Za-z0-9._:-]+", device):
        raise ValueError("Invalid --ggml-device name")
    env = {k:v for k,v in current.items() if k.upper() not in TOGGLES}
    env.update(HIP_PATH=str(sdk), ROCM_PATH=str(sdk), OMNI_O5_REQUIRE_PROMPT_CACHE="1",
               OMNI_O5_EAGER_PCM="1")
    env["PATH"] = os.pathsep.join([str(sdk/"bin"), str(sdk/"lib"/"llvm"/"bin"), env.get("PATH","")])
    # On Windows the HIP backend compiles .cu as CXX through hip::device, which adds
    # -x hip / --offload-arch but no --rocm-path, so clang cannot locate the ROCm
    # device library (upstream docs/build.md). Point it at the SDK's bitcode dir.
    device_lib = sdk/"lib"/"llvm"/"amdgcn"/"bitcode"
    if os.name=="nt" and (device_lib/"oclc_abi_version_400.bc").is_file():
        env["HIP_DEVICE_LIB_PATH"] = str(device_lib)
    if case=="apm-device" or (device and case!="apm-cpu"):
        # every case may pin the APM/CLIP device: where the stock build cannot initialize O5
        # sessions (APM falls back to CPU and aborts), base + MTMD_BACKEND_DEVICE is the
        # runnable baseline B0' that the candidates are paired against.
        env["MTMD_BACKEND_DEVICE"] = device
    elif case=="graphs-env-off":
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    elif case=="apm-cpu":
        env["OMNI_APM_CPU"] = "1"
    elif case=="vision-cpu":
        env["OMNI_VISION_CPU"] = "1"
    elif case=="vision-fa-off":
        env["OMNI_O5_VPM_FLASH_ATTN"] = "0"
    if case in TRACE:
        env.update(TRACE_ENV)
        env.update(TRACE_EAGER.get(case, {}))
    return env


def tool(sdk, name):
    for subdir in ["lib/llvm/bin","bin"]:
        path = sdk/subdir/(name+".exe")
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {name}.exe under selected ROCm SDK root")


def build_dir(case):
    if case in PATCHED or case in TRACE or case in KERNEL:
        return PERF/("hip-"+case)
    return PERF/("hip-graphs-off" if case=="graphs-off" else "hip-base")


def patches(case):
    """Shared Windows compatibility fix first (every case), then the one experiment."""
    chain = [COMPAT] if COMPAT.is_file() else []
    if case in PATCHED:
        chain.append(r.ROOT/"perf"/PATCHED[case])
    elif case in TRACE:
        chain.append(r.ROOT/"perf"/TRACE[case])
    return chain


def expected_numstat(chain):
    total = {}
    for patch in chain:
        out = r.run(["git","apply","--numstat",str(patch)],capture_output=True,text=True).stdout
        for line in out.splitlines():
            added, deleted, path = line.split("\t", 2)
            total[path] = (total.get(path, (0, 0))[0] + int(added), total.get(path, (0, 0))[1] + int(deleted))
    return "".join(f"{a}\t{d}\t{p}\n" for p, (a, d) in sorted(total.items()))


def source(case, create=False):
    """Build from a detached worktree that carries the patches in order. Never patches the main engine.

    Returns (source dir, experiment patch sha256 or None, compat patch sha256 or None)."""
    chain = patches(case)
    if not chain:
        return r.ENGINE, None, None
    src = PERF/("src-"+case if case in PATCHED or case in TRACE else "src-compat")  # stock cases share the compat tree
    if create and not src.exists():
        r.run(["git","worktree","add","--detach",src,r.LOCK["engine"]],r.ENGINE)
        for patch in chain:
            r.run(["git","apply",patch],src)
        r.run(["git","add","-N","."],src)  # files a patch creates must show in git diff --numstat
    if r.git(src,"rev-parse","HEAD")!=r.LOCK["engine"] or r.git(src,"diff","--numstat","HEAD")!=expected_numstat(chain).strip():
        raise ValueError("Unexpected source changes. Retain the old worktree and inspect it.")
    for patch in reversed(chain):
        r.run(["git","apply","--reverse","--check",patch],src)
    return src, sha(chain[-1]) if case in PATCHED or case in TRACE else None, sha(COMPAT) if COMPAT.is_file() else None


def settings(sdk, case):
    flags = [opt for opt in r.flags("hip") if not opt.startswith(("-DCMAKE_C_COMPILER=", "-DCMAKE_CXX_COMPILER="))]
    flags += ["-DCMAKE_C_COMPILER="+tool(sdk,"clang").as_posix(),
              "-DCMAKE_CXX_COMPILER="+tool(sdk,"clang++").as_posix(),
              "-DCMAKE_PREFIX_PATH="+sdk.as_posix(), "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
              "-DGGML_STATIC=OFF", "-DGGML_HIP_GRAPHS="+("OFF" if case=="graphs-off" else "ON")]
    if case in KERNEL:
        flags.append(KERNEL[case])
    if case in CMAKE_EXTRA:
        extra = CMAKE_EXTRA[case]
        flags.extend([extra] if isinstance(extra, str) else extra)
    return flags


def audit(sdk, env):
    """Keep local inventory for a human comparison against the official tarball."""
    print("Expected distribution:", ARCHIVE)
    for name,args in [("clang++",["--version"]), ("hipinfo",[])]:
        path = tool(sdk,name)
        log = r.run([path,*args],env=env,capture_output=True).stdout.decode(errors="replace")
        (PERF/(name+".txt")).write_text(log,encoding="utf-8")
        print(name,sha(path))
        if name=="hipinfo" and ("gfx1151" not in log.lower() or "8060s" not in log.lower()):
            print("No unambiguous 8060S/gfx1151 match in hipinfo. Verify device manually.")
    print("Inventory only. Verify distribution and actual loaded DLLs before labelling results.")


def build(sdk, case, env, jobs):
    r.checkout(r.ENGINE,"llama.cpp-omni",r.LOCK["engine"])
    src, patch, compat = source(case,create=True)
    directory = build_dir(case)
    options = settings(sdk,case)
    marker = directory/"studio-build.json"
    if os.name=="nt" and "HIP_DEVICE_LIB_PATH" not in env:
        raise ValueError("ROCm device library lib/llvm/amdgcn/bitcode not found under the SDK root")
    bind = {"patch_sha256":patch,"compat_sha256":compat,"sdk":str(sdk),"engine":r.git(r.ENGINE,"rev-parse","HEAD"),"options":options,
            "compiler_sha256":sha(tool(sdk,"clang++")),"device_lib":env.get("HIP_DEVICE_LIB_PATH")}
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8"))!=bind:
        raise ValueError("SDK or source changed. Move aside that experiment build directory first.")
    if not marker.exists() and (directory/"CMakeCache.txt").exists():
        raise ValueError("Unidentified CMake cache. Move it aside first.")
    write(marker,bind)
    # Another agent may be measuring on the one GPU right now: a compile would skew it. Wait for
    # the BENCH lock (and for a build that holds BUILD) instead of starting on top of it.
    import locks
    lk=locks.wait_then_acquire_build(case)
    try:
        r.run(["cmake","-G","Ninja","-S",src,"-B",directory,*options],env=env)
        r.run(["cmake","--build",directory,"--target","llama-omni-server","--parallel",jobs],env=env)
    finally:
        locks.release(lk)
    cache = (directory/"CMakeCache.txt").read_text(encoding="utf-8")
    for option in ("GGML_HIP:BOOL=ON", "GGML_HIP_GRAPHS:BOOL="+("OFF" if case=="graphs-off" else "ON")):
        if option not in cache.splitlines():
            raise ValueError("Missing build evidence: "+option)
    if "gfx1151" not in (directory/"compile_commands.json").read_text(encoding="utf-8"):
        raise ValueError("gfx1151 not found in compile_commands.json")
    write(directory/"studio-exe.json",{"exe_sha256":sha(directory/"bin/llama-omni-server.exe"),
                                       "build_sha256":sha(marker)})


def modules(pid, folder):
    ps = (f"(Get-Process -Id {int(pid)} -ErrorAction Stop).Modules | "
          "Where-Object { $_.ModuleName -match 'amdhip|hipblas|rocblas|hiprtc|ggml|amd_comgr' } | "
          "Select-Object ModuleName,FileName,@{Name='Version';Expression={$_.FileVersionInfo.FileVersion}} | "
          "ConvertTo-Json -Compress")
    out = sp.run(["powershell.exe","-NoProfile","-Command",ps],capture_output=True,timeout=25)
    (folder/"modules.txt").write_bytes(out.stdout+out.stderr)
    if out.returncode or not out.stdout.strip():
        print("Module evidence missing. Inspect loaded modules manually.")


def bench(args, sdk, env):
    directory=build_dir(args.case)
    exe=directory/"bin/llama-omni-server.exe"
    ident=json.loads((directory/"studio-build.json").read_text(encoding="utf-8"))
    done=json.loads((directory/"studio-exe.json").read_text(encoding="utf-8"))
    src, patch, compat = source(args.case)
    if (ident["patch_sha256"]!=patch or ident["compat_sha256"]!=compat or str(sdk)!=ident["sdk"] or sha(tool(sdk,"clang++"))!=ident["compiler_sha256"]
            or sha(exe)!=done["exe_sha256"] or sha(directory/"studio-build.json")!=done["build_sha256"]
            or ident["engine"]!=r.LOCK["engine"] or r.git(r.ENGINE,"rev-parse","HEAD")!=ident["engine"]
            or r.git(r.ENGINE,"status","--porcelain","--untracked-files=no")):
        raise ValueError("SDK, binary or upstream checkout differs from build manifest")
    if not re.fullmatch(r"[0-9]{3}-[a-z][a-z0-9-]*",args.work):
        raise ValueError("Invalid work ID")
    brief=r.ROOT/"works"/args.work/"brief.json"
    if not args.fixture:
        raise ValueError("--fixture is required for run")
    raw=fixture(args.fixture)
    if len(raw)<2:
        raise ValueError("Include at least one input and trailing silence")
    r.weights(args.models, "modelscope", False)
    folder=PERF/"runs"/(str(time.time_ns())+"-"+args.case)
    folder.mkdir(parents=True)
    packet=folder/"inputs.json"
    write(packet,raw)
    command=[exe,"-m",args.models/r.MODEL,"-ngl","99","-c","16384","-b","2048","-ub","512",
             "--host",r.HOST,"--port","19095"]
    write(folder/"identity.json",{"scenario":args.work,"case":args.case,"input_sha256":sha(packet),
          "brief_sha256":sha(brief),"runner_sha256":sha(r.ROOT/"scripts/fc-bench.mjs"),
          "lock_sha256":sha(r.ROOT/"upstream.json"),"engine":ident["engine"],"binary":done["exe_sha256"],"patch_sha256":patch,
          "compat_sha256":compat,
          "compiler_sha256":ident["compiler_sha256"],"python_runner":sha(Path(__file__)),
          "scene_sha256":sha(r.ROOT/"scripts/scenes.mjs"),
          "manifest_sha256":sha(r.ROOT/"tools"/json.loads(brief.read_text(encoding="utf-8"))["tool"]/"manifest.json"),
          "tool_device":env.get("MTMD_BACKEND_DEVICE"),"warmup":args.warmup,"repeats":args.repeats,
          "requested_sdk":"10.2.0","runtime_verified":False})
    print("Private run directory:",folder,flush=True)
    with socket.socket() as sock:
        sock.bind((r.HOST,19095))
    with (folder/"server.log").open("wb") as log:
        proc=sp.Popen([str(x) for x in command],cwd=src,env=env,stdout=log,stderr=sp.STDOUT)
        try:
            r.wait_health(proc)
            r.run(["node","scripts/fc-bench.mjs",folder,args.work,args.warmup,args.repeats],env=env)
        finally:
            try:
                if proc.poll() is None:
                    modules(proc.pid,folder)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(12)
                    except sp.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    if (src/"optrace.csv").exists():  # after exit: the server held the csv open
        (src/"optrace.csv").replace(folder/"optrace.csv")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("audit","build","run","check-fixture"))
    parser.add_argument("--case",choices=CASES,default="base")
    parser.add_argument("--sdk",type=Path)
    parser.add_argument("--models",type=Path,default=r.HOME/"models")
    parser.add_argument("--fixture",type=Path)
    parser.add_argument("--work",default="001-backpack")
    parser.add_argument("--jobs",type=int,default=6)
    parser.add_argument("--ggml-device")
    parser.add_argument("--warmup",type=int,default=1)
    parser.add_argument("--repeats",type=int,default=3)
    args=parser.parse_args()
    if args.step=="check-fixture":
        if not args.fixture:
            parser.error("--fixture required")
        print(len(fixture(args.fixture)), "one-second units. Format check only.")
        return
    if os.name!="nt" or not args.sdk or not args.sdk.is_dir():
        parser.error("Use native Windows with --sdk pointing at the extracted ROCm 10.2.0 root")
    if args.warmup<0 or min(args.repeats,args.jobs)<1:
        parser.error("Invalid number of runs/jobs")
    sdk=args.sdk.resolve()
    args.models=args.models.resolve()
    PERF.mkdir(exist_ok=True,parents=True)
    env=prepare_env(sdk,args.case,args.ggml_device,os.environ)
    if args.step=="audit":
        audit(sdk,env)
    elif args.step=="build":
        build(sdk,args.case,env,args.jobs)
    else:
        bench(args,sdk,env)


if __name__=="__main__":
    main()
