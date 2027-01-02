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

PERF = r.HOME / "perf"
PATCHED = {"apm-igpu":"tools/omni/audition.cpp","projector-igpu":"tools/omni/omni.cpp"}
CASES = (*PATCHED, "base", "graphs-off", "graphs-env-off", "apm-device", "apm-cpu", "vision-cpu", "vision-fa-off")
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
        raise ValueError("Supply the actual enumerated ggml name via --ggml-device")
    env = {k:v for k,v in current.items() if k.upper() not in TOGGLES}
    env.update(HIP_PATH=str(sdk), ROCM_PATH=str(sdk), OMNI_O5_REQUIRE_PROMPT_CACHE="1",
               OMNI_O5_EAGER_PCM="1")
    env["PATH"] = os.pathsep.join([str(sdk/"bin"), str(sdk/"lib"/"llvm"/"bin"), env.get("PATH","")])
    if case=="apm-device":
        env["MTMD_BACKEND_DEVICE"] = device
    elif case=="graphs-env-off":
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    elif case=="apm-cpu":
        env["OMNI_APM_CPU"] = "1"
    elif case=="vision-cpu":
        env["OMNI_VISION_CPU"] = "1"
    elif case=="vision-fa-off":
        env["OMNI_O5_VPM_FLASH_ATTN"] = "0"
    return env


def tool(sdk, name):
    for subdir in ["lib/llvm/bin","bin"]:
        path = sdk/subdir/(name+".exe")
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {name}.exe under selected ROCm SDK root")


def build_dir(case):
    if case in PATCHED:
        return PERF/("hip-"+case)
    return PERF/("hip-graphs-off" if case=="graphs-off" else "hip-base")


def candidate_source(case, create=False):
    """Apply one change in its own detached worktree. Never patch the user's main engine."""
    if case not in PATCHED:
        return r.ENGINE, None
    patch=r.ROOT/"perf"/(case+".patch")
    src=PERF/("src-"+case)
    if create and not src.exists():
        r.run(["git","worktree","add","--detach",src,r.LOCK["engine"]],r.ENGINE)
        r.run(["git","apply","--check",patch],src)
        r.run(["git","apply",patch],src)
    if r.git(src,"rev-parse","HEAD")!=r.LOCK["engine"] or r.git(src,"diff","--numstat","HEAD")!="6\t0\t"+PATCHED[case]:
        raise ValueError("Unexpected candidate changes. Retain the old worktree and inspect it.")
    r.run(["git","apply","--reverse","--check",patch],src)
    return src, sha(patch)


def settings(sdk, case):
    flags = [opt for opt in r.flags("hip") if not opt.startswith(("-DCMAKE_C_COMPILER=", "-DCMAKE_CXX_COMPILER="))]
    return flags + ["-DCMAKE_C_COMPILER="+tool(sdk,"clang").as_posix(),
                    "-DCMAKE_CXX_COMPILER="+tool(sdk,"clang++").as_posix(),
                    "-DCMAKE_PREFIX_PATH="+sdk.as_posix(), "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                    "-DGGML_STATIC=OFF", "-DGGML_HIP_GRAPHS="+("OFF" if case=="graphs-off" else "ON")]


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
    src, patch = candidate_source(case,create=True)
    directory = build_dir(case)
    options = settings(sdk,case)
    marker = directory/"studio-build.json"
    bind = {"patch_sha256":patch,"sdk":str(sdk),"engine":r.git(r.ENGINE,"rev-parse","HEAD"),"options":options,
            "compiler_sha256":sha(tool(sdk,"clang++"))}
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8"))!=bind:
        raise ValueError("SDK or source changed. Move aside that experiment build directory first.")
    if not marker.exists() and (directory/"CMakeCache.txt").exists():
        raise ValueError("Unidentified CMake cache. Move it aside first.")
    write(marker,bind)
    r.run(["cmake","-G","Ninja","-S",src,"-B",directory,*options],env=env)
    r.run(["cmake","--build",directory,"--target","llama-omni-server","--parallel",jobs],env=env)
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
    src, patch = candidate_source(args.case)
    if (ident["patch_sha256"]!=patch or str(sdk)!=ident["sdk"] or sha(tool(sdk,"clang++"))!=ident["compiler_sha256"]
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
