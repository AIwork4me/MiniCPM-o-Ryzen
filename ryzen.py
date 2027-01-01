"""Portable bootstrap for the Windows source build. Python 3.10+, stdlib only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess as sp
import time
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "upstream.json").read_text(encoding="utf-8"))
HOME = ROOT / ".local"
DESK, ENGINE = HOME / "desktop", HOME / "engine"
HOST = "127.0.0.1"
MODEL = "MiniCPM-o-5_5-Q4_K_M.gguf"
GIB = 1024**3


def run(cmd, cwd=ROOT, **kw):
    return sp.run([str(c) for c in cmd], cwd=cwd, check=True, **kw)


def git(where, *args):
    return run(["git", *args], where, capture_output=True, text=True).stdout.strip()


def engine_patches(prefix):
    return sorted((ROOT / "patches").glob(prefix + "-*.patch")) if (ROOT / "patches").is_dir() else []


def checkout(dest, repo, ref, prefix):
    url = f"https://github.com/OpenBMB/{repo}.git"
    if not (dest / ".git").is_dir():
        if dest.exists() and any(dest.iterdir()):
            raise RuntimeError(f"Existing non-git directory: {dest}")
        dest.mkdir(exist_ok=True, parents=True)
        run(["git", "init", "-q"], dest)
        run(["git", "remote", "add", "origin", url], dest)
    if git(dest, "remote", "get-url", "origin") != url:
        raise RuntimeError(f"Unexpected origin for {dest}")
    if not (dest / ".git" / "HEAD").exists() or sp.run(["git","rev-parse","--verify","HEAD"],cwd=dest,capture_output=True).returncode != 0:
        run(["git", "fetch", "--depth=1", "origin", ref], dest)
        run(["git", "checkout", "--detach", "FETCH_HEAD"], dest)
    actual = git(dest, "rev-parse", "HEAD")
    if len(ref) == 40 and ref != actual:
        raise RuntimeError("Engine revision mismatch")
    marker = HOME / (repo + ".rev")
    if marker.exists() and marker.read_text().strip() != actual:
        raise RuntimeError(f"HEAD changed in {dest}. Review changes and pin explicitly.")
    if not marker.exists() and len(ref)!=40:
        # Handle a previously interrupted clone, including detached HEAD.
        # A tag mismatch or unreachable ls-remote is only tolerated when the
        # working tree hash equals the pinned upstream tree: every file is
        # then byte-identical even if the reconstructed commit object differs
        # in unverifiable metadata.
        expect_tree = LOCK.get("desktop_tree") if repo == "CPM-o-Desktop" else None
        head_tree = git(dest,"rev-parse","HEAD^{tree}")
        tag_ok = False
        try:
            line = git(dest,"ls-remote","--tags","origin","refs/tags/"+ref,"refs/tags/"+ref+"^{}")
            tag_ok = bool(line) and line.splitlines()[-1].split()[0]==actual
        except sp.CalledProcessError:
            print(f"{repo}: ls-remote unreachable, falling back to tree pin")
        if not tag_ok:
            if not (expect_tree and head_tree == expect_tree):
                raise RuntimeError("Desktop tag mismatch")
            print(f"{repo}: commit metadata differs, tree verified {head_tree}")
    marker.write_text(actual+"\n", encoding="ascii")
    print(repo, actual)
    patches = engine_patches(prefix)
    dirty = bool(git(dest,"status","--porcelain","--untracked-files=no"))
    if not dirty and patches:
        for patch in patches:
            run(["git","apply",str(patch)], dest)
        print("applied patches:", ", ".join(p.name for p in patches))
    elif dirty:
        # The only tolerated deviation from the pinned upstream commit is this
        # repository's reviewed patch set, i.e. the tree must revert cleanly.
        if not patches or any(sp.run(["git","apply","--check","-R",str(p)],
                                     cwd=dest, capture_output=True).returncode for p in patches):
            raise RuntimeError(f"Review tracked patches in {dest} before using a stock build.")


def hip_source():
    """Distinguish a real HIP install from unrelated conda hipconfig scripts."""
    path = os.environ.get("HIP_PATH") or ""
    if path and (Path(path)/"bin"/"hipconfig.exe").is_file():
        return path, "HIP_PATH"
    where = shutil.which("hipconfig")
    if where and "conda" not in where.lower() and (Path(where).parent.parent/"bin"/"hipcc.exe").exists():
        return str(Path(where).parent.parent), "PATH"
    return "", "missing"


def doctor():
    hip_path, hip_origin = hip_source()
    report = {"os":platform.system(), "arch":platform.machine(),
              "python": platform.python_version(),
              "free_GiB":round(shutil.disk_usage(ROOT).free/GIB, 1),
              "hip_path":hip_path, "hip_source":hip_origin,
              "found":{x:bool(shutil.which(x)) for x in
                       ("git","node","pnpm","cmake","ninja","cl","clang++","hipconfig","vulkaninfo","glslc","curl","gh")}}
    if os.name == "nt":
        ps = ("$ErrorActionPreference='Stop';"
              "[Console]::OutputEncoding=[Text.UTF8Encoding]::new();"
              "@{cpu=(Get-CimInstance Win32_Processor|Select-Object -First 1 -ExpandProperty Name);"
              "ram_GiB=[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB);"
              "gpu=@(Get-CimInstance Win32_VideoController|Select-Object Name,DriverVersion);"
              "build=(Get-CimInstance Win32_OperatingSystem).BuildNumber}|ConvertTo-Json -Compress")
        report.update(json.loads(run(["powershell.exe","-NoProfile","-Command",ps],
                                     capture_output=True,encoding="utf-8").stdout))
    report["weight_GiB"] = round(sum(f["size"] for f in LOCK["files"])/GIB, 3)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    (HOME/"doctor.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


def verify(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            return False
        f.seek(0)
        for block in iter(lambda:f.read(8*1024**2), b""):
            h.update(block)
    return h.hexdigest() == item["sha256"]


def weights(directory, hub, download):
    if download:
        directory.mkdir(parents=True, exist_ok=True)
        need = sum(x["size"] for x in LOCK["files"] if not (directory/x["path"]).exists())
        if shutil.disk_usage(directory).free < need + 2*GIB:
            print("Check free space. Existing partial files will be counted per file.")
    for item in LOCK["files"]:
        path = directory/item["path"]
        if not path.exists() and download:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".gguf.part")
            have = partial.stat().st_size if partial.exists() else 0
            if shutil.disk_usage(path.parent).free < item["size"]-have + GIB:
                raise RuntimeError("Insufficient disk space for "+item["path"])
            if have < item["size"]:
                run(["curl.exe" if os.name=="nt" else "curl","--fail","--location","--retry","3",
                     "--proto","=https","--proto-redir","=https","--continue-at","-","--output",partial,
                     LOCK["weights"][hub]+"/"+item["path"]])
            if not verify(partial,item):
                raise RuntimeError(f"Bad partial {partial}. Inspect and move aside before retry.")
            partial.rename(path)
        elif not verify(path,item):
            raise RuntimeError(f"Missing or mismatched: {path}. No existing weight overwritten.")
        print("Verified", item["path"])


def flags(backend):
    options=["-DCMAKE_BUILD_TYPE=Release","-DLLAMA_BUILD_UI=OFF","-DLLAMA_BUILD_TESTS=OFF",
             "-DLLAMA_OPENSSL=OFF","-DLLAMA_BUILD_SERVER=ON","-DBUILD_SHARED_LIBS=OFF",
             "-DGGML_NATIVE=ON","-DGGML_CUDA=OFF"]
    if backend=="hip":
        options+=["-DGGML_HIP=ON","-DGPU_TARGETS=gfx1151","-DCMAKE_C_COMPILER=clang",
                  "-DCMAKE_CXX_COMPILER=clang++"]
    if backend=="vulkan":
        options+=["-DGGML_VULKAN=ON"]
    return options


def build(backend, jobs):
    checkout(ENGINE,"llama.cpp-omni",LOCK["engine"],"engine")
    out = HOME / ("build-"+backend)
    env = os.environ.copy()
    if backend=="hip" and env.get("HIP_PATH"):
        env["ROCM_PATH"]=env["HIP_PATH"]
        env["PATH"]=str(Path(env["HIP_PATH"])/"bin")+os.pathsep+env["PATH"]
    run(["cmake","-G","Ninja","-S",ENGINE,"-B",out,*flags(backend)],env=env)
    run(["cmake","--build",out,"--target","llama-omni-server","--parallel",jobs],env=env)


def desktop():
    checkout(DESK,"CPM-o-Desktop",LOCK["desktop"],"desktop")
    pnpm=shutil.which("pnpm.cmd") or shutil.which("pnpm")
    if not pnpm:
        raise RuntimeError("Install pnpm 11.7.0 and Node 22.23.3 per upstream")
    # The upstream build scripts use POSIX shell syntax; emulate one on Windows.
    emulate=[] if os.name!="nt" else ["--config.shell-emulator=true"]
    run([pnpm,*emulate,"install","--frozen-lockfile"],DESK)
    run([pnpm,*emulate,"-r","build"],DESK)
    for path in ["packages/admin-server/dist/o55/gateway.js","packages/admin-server/dist/index.js",
                 "apps/admin-web/dist/index.html"]:
        if not (DESK/path).is_file():
            raise RuntimeError("Missing build output: "+path)


def wait_health(p, seconds=300):
    deadline=time.monotonic()+seconds
    http=build_opener(ProxyHandler({}))
    while time.monotonic()<deadline:
        if p.poll() is not None:
            raise RuntimeError("Engine exited. See .local/engine.log")
        try:
            with http.open("http://127.0.0.1:19095/health",timeout=2) as r:
                if r.status==200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("Engine health timeout")


def serve(args):
    run(["node","scripts/check.mjs",args.work])
    if not (DESK/"packages/admin-server/dist/o55/gateway.js").exists():
        raise RuntimeError("Run desktop first")
    exe = HOME / ("build-"+args.backend) / "bin" / ("llama-omni-server.exe" if os.name=="nt" else "llama-omni-server")
    if not exe.is_file():
        raise RuntimeError("Build the requested engine first")
    if args.backend=="hip" and os.name=="nt" and os.environ.get("HIP_PATH"):
        # Windows resolves DLLs from System32 before PATH, silently swapping
        # the driver's HIP runtime for the one this build targets. Ship the
        # matched runtime next to the executable.
        hip_bin = Path(os.environ["HIP_PATH"])/"bin"
        for dll in ("amdhip64_7.dll","rocblas.dll","hipblas.dll"):
            src, dst = hip_bin/dll, exe.parent/dll
            if src.is_file() and not dst.exists():
                shutil.copy2(src, dst)
    weights(args.models,args.hub,False)
    for port in (19095,8066,46300,8765):
        with socket.socket() as sock:
            sock.bind((HOST,port))
    cmd=[str(exe),"-m",str(args.models/MODEL),"-ngl",str(0 if args.backend=="cpu" else args.layers),
         "-c","16384","-b","2048","-ub","512","--host",HOST,"--port","19095"]
    env=dict(os.environ,OMNI_O5_REQUIRE_PROMPT_CACHE="1",OMNI_O5_EAGER_PCM="1")
    if args.backend=="hip" and env.get("HIP_PATH"):
        env["PATH"]=str(Path(env["HIP_PATH"])/"bin")+os.pathsep+env["PATH"]
    with (HOME/"engine.log").open("w",encoding="utf-8") as log:
        proc=sp.Popen(cmd,cwd=ENGINE,env=env,stdout=log,stderr=sp.STDOUT)
        try:
            wait_health(proc)
            print("HTTP ready. Testing gateway and full-duplex session (no media).",flush=True)
            run(["node","scripts/live.mjs",args.work,args.backend])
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
    parser.add_argument("step",choices=["doctor","desktop","build","weights","verify","serve","setup"])
    parser.add_argument("--backend",choices=["hip","vulkan","cpu"],default="hip")
    parser.add_argument("--models",type=Path,default=HOME/"models")
    parser.add_argument("--hub",choices=list(LOCK["weights"]),default="modelscope")
    parser.add_argument("--work",default="001-backpack")
    parser.add_argument("--jobs",type=int,default=6)
    parser.add_argument("--layers",type=int,default=99)
    args=parser.parse_args()
    args.models=args.models.resolve()
    HOME.mkdir(exist_ok=True)
    if args.step in ("doctor","setup"):
        doctor()
    if args.step in ("desktop","setup"):
        desktop()
    if args.step in ("build","setup"):
        build(args.backend,args.jobs)
    if args.step in ("weights","verify","setup"):
        weights(args.models,args.hub,args.step!="verify")
    if args.step=="serve":
        serve(args)


if __name__=="__main__":
    main()
