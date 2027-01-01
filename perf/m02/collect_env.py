"""M02 environment audit for the Ryzen AI Max+ 395 Windows target. Read-only: hardware, drivers,
SDK/runtime identity, compilers, NPU state, power plan, running engines (modules actually loaded),
model digests and the git state of every tree in play. Nothing is installed, changed or started.

    python perf/m02/collect_env.py [--hash-models] [--no-live] [--out perf/m02/environment.json]

The published JSON is scrubbed (<home>, <root>); the unscrubbed copy stays in .local/m02/.
Model digests are cached by path/size/mtime so repeat runs do not re-hash 23 GiB.
"""
import argparse
import ctypes
import hashlib
import json
import os
import re
import subprocess as sp
import sys
import time
from ctypes import wintypes as W
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / ".local"
LOCAL = HOME / "m02"
WATCH = re.compile(r"amdhip|hipblas|rocblas|hiprtc|comgr|kpack|tensile|rocsolver|libomp|amdxc|atidll|hsa"
                   r"|xrt|vitis|onnx|mlas|openvino|dnnl", re.I)
SDK_DLLS = ("bin/amdhip64_7.dll", "bin/rocm_kpack.dll", "bin/amd_comgr.dll", "bin/rocblas.dll",
            "bin/hipblas.dll", "bin/libhipblaslt.dll", "bin/rocsolver.dll", "bin/hiprtc.dll",
            "lib/llvm/bin/clang.exe", "lib/llvm/bin/lld.exe", "bin/hipcc", "bin/hipconfig",
            "lib/llvm/amdgcn/bitcode/oclc_abi_version_400.bc")
SYSTEM_DLLS = ("amdhip64_7.dll", "amd_comgr_3.dll", "libomp140.x86_64.dll", "amdxc64.dll", "atidxx64.dll",
               "xrt_coreutil.dll")
NPU_PATHS = (r"C:\Program Files\RyzenAI", r"C:\Program Files\AMD\RyzenAI", r"C:\Program Files\AMD\AI", r"C:\Program Files\Xilinx",
             r"C:\Program Files\AMDPackageManagement", r"C:\Program Files\ONNX Runtime", r"C:\ProgramData\AMD\RyzenAI")
ISA_PS7 = r'''$o=[ordered]@{}
foreach($n in "Sse2","Avx","Avx2","Fma","Avx512F","Avx512Bw","Avx512Dq","Avx512Vnni","AvxVnni","Avx10v1","Avx512Bf16","AvxVnniInt8","Bmi1","Bmi2","Lzcnt","Popcnt","Aes","F16c","Vaes","Vpclmulqdq"){
  $t=[type]::GetType("System.Runtime.Intrinsics.X86."+$n+", System.Private.CoreLib")
  if(-not $t){$t=[type]::GetType("System.Runtime.Intrinsics.X86."+$n+", mscorlib")}
  if($t){try{$o[$n]=$t.GetProperty("IsSupported").GetValue($null)}catch{$o[$n]=$null}}else{$o[$n]="n/a"}
}
$o | ConvertTo-Json -Compress
'''
ENV = r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"

PS = r'''
$ErrorActionPreference="SilentlyContinue"
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$isa=[ordered]@{}
foreach($n in "Sse2","Avx","Avx2","Fma","Avx512F","Avx512Bw","Avx512Vnni","AvxVnni","Bmi1","Bmi2","Lzcnt","Popcnt","Aes","F16c"){
  $t=[type]::GetType("System.Runtime.Intrinsics.X86."+$n+", System.Private.CoreLib")
  if(-not $t){$t=[type]::GetType("System.Runtime.Intrinsics.X86."+$n+", mscorlib")}
  if($t){try{$isa[$n]=$t::IsSupported}catch{$isa[$n]=$null}}else{$isa[$n]="unknown"}
}
$os=Get-CimInstance Win32_OperatingSystem
$cpu=Get-CimInstance Win32_Processor
$cs=Get-CimInstance Win32_ComputerSystem
$bb=Get-CimInstance Win32_BIOS
$gpu=Get-CimInstance Win32_VideoController
$npu=Get-PnpDevice -PresentOnly | ? {$_.Class -eq "ComputeAccelerator" -or $_.FriendlyName -match "NPU|XDNA"}
$npuDrv=Get-CimInstance Win32_PnPSignedDriver | ? {$_.DeviceName -match "NPU|XDNA"} | select DeviceName,DriverVersion,DriverDate,InfName,DriverProviderName
$gpuDrv=Get-CimInstance Win32_PnPSignedDriver | ? {$_.DeviceName -match "Radeon"} | select DeviceName,DriverVersion,DriverDate,InfName
$plan=(powercfg /getactivescheme) -join " "
$dg=Get-CimInstance -Namespace root\Microsoft\Windows\DeviceGuard -ClassName Win32_DeviceGuard | select VirtualizationBasedSecurityStatus,SecurityServicesRunning
$mem=Get-CimInstance Win32_PhysicalMemory | select Capacity,Speed,ConfiguredClockSpeed,Manufacturer,PartNumber
$pf=Get-CimInstance Win32_PageFileUsage | select Name,AllocatedBaseSize,CurrentUsage
$adapters=@()
$i=0
foreach($g in $gpu){
  $k=Get-ItemProperty ($env:adapters+"\0"+$i.ToString("0000"))
  $adapters+=[ordered]@{name=$g.Name;driver=$g.DriverVersion;driverDate=$g.DriverDate;adapterRAM=$g.AdapterRAM;pnp=$g.PNPDeviceID
    qwMemorySize=$k."HardwareInformation.qwMemorySize";dedicatedSegment=$k."DedicatedSegmentSize";sharedSegment=$k."SharedSegmentSize"}
  $i++
}
$engines=@()
try{
  $s=Get-Counter "\GPU Engine(*)\Utilization Percentage" -SampleInterval 1 -MaxSamples 2
  $engines=$s[-1].CounterSamples | ? {$_.CookedValue -gt 0} | % {
    $m=[regex]::Match($_.InstanceName,"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_(\d+).*engtype_(\w+)")
    [ordered]@{pid=[int]$m.Groups[1].Value;adapter=($m.Groups[2].Value+"_phys_"+$m.Groups[3].Value);engtype=$m.Groups[4].Value;pct=[math]::Round($_.CookedValue,2)}
  }
}catch{}
$therm=@()
try{$therm=Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature | % {[ordered]@{zone=$_.InstanceName;c=[math]::Round($_.CurrentTemperature/10-273.15,1)}}}catch{}
$tools=[ordered]@{}
foreach($t in "cmake","ninja","node","python","py","dotnet","git","cl","hipcc","clang","pwsh","powershell","onnxruntime","wpr","wpa","xperf","tracelog"){
  $c=Get-Command $t -ErrorAction SilentlyContinue | select -First 1
  $tools[$t]=if($c){$c.Source}else{$null}
}
$pwsh7=$null; if($tools["pwsh"]){try{$pwsh7=(& pwsh -NoProfile -Command '$PSVersionTable.PSVersion.ToString()') -join ""}catch{}}

$out=[ordered]@{
  os=[ordered]@{caption=$os.Caption;version=$os.Version;build=$os.BuildNumber;arch=$os.OSArchitecture
    totalVisibleGB=[math]::Round($os.TotalVisibleMemorySize/1MB,2);freePhysicalGB=[math]::Round($os.FreePhysicalMemory/1MB,2)}
  computer=[ordered]@{vendor=$cs.Manufacturer;model=$cs.Model;hypervisor=$cs.HypervisorPresent
    totalPhysicalGB=[math]::Round($cs.TotalPhysicalMemory/1GB,2);bios=$bb.SMBIOSBIOSVersion;biosDate=$bb.ReleaseDate}
  cpu=[ordered]@{name=$cpu.Name;cores=$cpu.NumberOfCores;threads=$cpu.NumberOfLogicalProcessors;maxMHz=$cpu.MaxClockSpeed;currentMHz=$cpu.CurrentClockSpeed
    socket=$cpu.SocketDesignation;l2KB=$cpu.L2CacheSize;l3KB=$cpu.L3CacheSize;isa=$isa}
  memory=$mem; pageFile=$pf
  gpuAdapters=$adapters; gpuDrivers=$gpuDrv
  npu=[ordered]@{present=($null -ne $npu);devices=@($npu | select Status,Class,FriendlyName,InstanceId);drivers=@($npuDrv)}
  power=[ordered]@{activeScheme=$plan;deviceGuard=$dg;thermalZones=@($therm)}
  gpuEnginesAtCollect=@($engines)
  tools=$tools; pwsh7=$pwsh7
}
$out | ConvertTo-Json -Depth 6 -Compress
'''.replace(r"env:adapters", "env:M02_ADAPTERS")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def file_version(path):
    size = ctypes.windll.version.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        return None
    data = ctypes.create_string_buffer(size)
    if not ctypes.windll.version.GetFileVersionInfoW(str(path), 0, size, data):
        return None
    buf, length = ctypes.c_void_p(), W.UINT()
    if not ctypes.windll.version.VerQueryValueW(data, "\\", ctypes.byref(buf), ctypes.byref(length)) or length.value < 16:
        return None
    import struct
    ms, ls = struct.unpack("<2I", ctypes.string_at(buf, 16)[8:])
    return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}" if (ms or ls) else None


def file_identity(path):
    path = Path(path)
    if not path.is_file():
        return None
    return {"bytes": path.stat().st_size, "sha256": sha256(path), "version": file_version(path)}


def powershell(script):
    ps1 = LOCAL / "_collect_env.ps1"
    ps1.write_text(script, encoding="utf-8")
    env = dict(os.environ, M02_ADAPTERS=ENV)
    run = sp.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
                 capture_output=True, text=True, timeout=180, encoding="utf-8", errors="replace", env=env)
    try:
        return json.loads(run.stdout), run.stderr.strip()
    except json.JSONDecodeError:
        return {"error": "powershell output not JSON", "stdout": run.stdout[-2000:]}, run.stderr.strip()


# ---------------------------------------------------------------- running engines (read-only)

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)
k32.OpenProcess.restype = W.HANDLE
k32.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
k32.CreateToolhelp32Snapshot.restype = W.HANDLE
k32.CreateToolhelp32Snapshot.argtypes = [W.DWORD, W.DWORD]
psapi.EnumProcessModulesEx.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD, ctypes.POINTER(W.DWORD), W.DWORD]
psapi.GetModuleFileNameExW.argtypes = [W.HANDLE, ctypes.c_void_p, W.LPWSTR, W.DWORD]
psapi.GetProcessMemoryInfo.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD]


class PE32W(ctypes.Structure):
    _fields_ = [("size", W.DWORD), ("usage", W.DWORD), ("pid", W.DWORD), ("heap", ctypes.c_size_t), ("module", W.DWORD),
                ("threads", W.DWORD), ("ppid", W.DWORD), ("pri", W.LONG), ("flags", W.DWORD), ("exe", W.WCHAR * 260)]


class PMC(ctypes.Structure):
    _fields_ = [("cb", W.DWORD), ("page_faults", W.DWORD), ("peak_wss", ctypes.c_size_t), ("wss", ctypes.c_size_t),
                ("peak_paged", ctypes.c_size_t), ("paged", ctypes.c_size_t), ("peak_nonpaged", ctypes.c_size_t),
                ("nonpaged", ctypes.c_size_t), ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]


def engine_processes():
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    entry = PE32W()
    entry.size = ctypes.sizeof(PE32W)
    out = []
    more = k32.Process32FirstW(snap, ctypes.byref(entry))
    while more:
        if entry.exe.lower().startswith(("llama", "omni")):
            out.append({"pid": entry.pid, "ppid": entry.ppid, "exe": entry.exe, "threads": entry.threads})
        more = k32.Process32NextW(snap, ctypes.byref(entry))
    k32.CloseHandle(snap)
    return out


def command_line(pid):
    run = sp.run(["powershell", "-NoProfile", "-Command",
                  f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"],
                 capture_output=True, text=True, timeout=30)
    return run.stdout.strip() or None


def loaded_modules(pid):
    """HIP/NPU-related modules a live engine actually mapped, with where they resolved from."""
    h = k32.OpenProcess(0x0400 | 0x0010, False, pid)  # QUERY_INFORMATION | VM_READ
    if not h:
        return None, None
    try:
        arr = (ctypes.c_void_p * 8192)()
        needed = W.DWORD()
        rows = []
        if psapi.EnumProcessModulesEx(h, arr, ctypes.sizeof(arr), ctypes.byref(needed), 0x03):
            for i in range(needed.value // ctypes.sizeof(ctypes.c_void_p)):
                path = ctypes.create_unicode_buffer(1024)
                if psapi.GetModuleFileNameExW(h, ctypes.c_void_p(arr[i]), path, 1024):
                    name = Path(path.value).name
                    if WATCH.search(name) or name.lower().startswith("llama"):
                        try:
                            ident = file_identity(path.value)
                        except OSError:
                            ident = {"bytes": None, "sha256": None, "version": None}
                        rows.append({"name": name, "path": path.value, **ident})
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        mem = None
        if psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            mem = {"ws_mb": round(c.wss / 2**20), "private_mb": round(c.pagefile / 2**20)}
        return sorted(rows, key=lambda m: m["name"].lower()), mem
    finally:
        k32.CloseHandle(h)


def live_engines():
    out = []
    for proc in engine_processes():
        modules, mem = loaded_modules(proc["pid"])
        exe_path = next((m["path"] for m in modules or [] if m["name"].lower().startswith("llama")), None)
        out.append({**proc, "command": command_line(proc["pid"]), "exe": exe_path,
                    "exe_sha256": next((m["sha256"] for m in modules or [] if m["name"].lower() == proc["exe"].lower()), None),
                    "memory": mem, "modules": modules})
    return out


# ---------------------------------------------------------------- files, SDK, models, git

def sdk_identity(sdk):
    out = {}
    for rel in SDK_DLLS:
        ident = file_identity(sdk / rel)
        if ident:
            out[rel] = ident
    blas = sorted(str(p.relative_to(sdk)).replace("\\", "/") for p in (sdk / "rocblas" / "library").glob("*.dat")) \
        if (sdk / "rocblas" / "library").is_dir() else []
    lazy = sorted(str(p.relative_to(sdk)).replace("\\", "/") for p in (sdk / "rocblas" / "library").rglob("*.dat"))
    out["rocblas/library"] = {"top": blas, "all": lazy[:40]}
    for name in ("bin/.hipVersion", "share/rocm/version", ".info/version", "share/.rocmversion", "lib/rocm_version"):
        if (sdk / name).is_file():
            out[name] = (sdk / name).read_text(encoding="utf-8", errors="replace").strip()[:200]
    run = sp.run([str(sdk / "bin" / "hipconfig.exe"), "--version"], capture_output=True, text=True, timeout=30)
    out["hipconfig --version"] = run.stdout.strip() or run.stderr.strip()
    return out


def system_identity():
    sysroot = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    out = {}
    for name in SYSTEM_DLLS:
        ident = file_identity(sysroot / "System32" / name)
        if ident:
            out["System32/" + name] = ident
    return out


def model_digests(do_hash):
    upstream = json.loads((ROOT / "upstream.json").read_text(encoding="utf-8"))
    cache_path = LOCAL / "model_hashes.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    rows = []
    for entry in upstream["files"]:
        path = HOME / "models" / entry["path"]
        row = {"path": entry["path"], "expected_sha256": entry["sha256"], "expected_bytes": entry["size"], "exists": path.is_file()}
        if path.is_file():
            st = path.stat()
            row["bytes"] = st.st_size
            key = str(path)
            hit = cache.get(key)
            if hit and hit.get("size") == st.st_size and hit.get("mtime_ns") == st.st_mtime_ns:
                row["sha256"], row["hash_source"] = hit["sha256"], "cache"
            elif do_hash:
                t = time.time()
                digest = sha256(path)
                cache[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}
                row.update(sha256=digest, hash_source="hashed", hash_s=round(time.time() - t, 1))
            else:
                row["sha256"] = None
            row["size_matches"] = st.st_size == entry["size"]
            row["sha256_matches"] = (row.get("sha256") == entry["sha256"]) if row.get("sha256") else None
        rows.append(row)
    if do_hash:
        LOCAL.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return {"weights_revision": {k: upstream["weights"].get(k) for k in ("modelscope", "huggingface")},
            "desktop": upstream["desktop"], "engine": upstream["engine"], "files": rows}


def git(where, *args):
    try:
        run = sp.run(["git", "-C", str(where), *args], capture_output=True, text=True, timeout=30, encoding="utf-8")
        return run.stdout.strip() if run.returncode == 0 else None
    except (OSError, sp.TimeoutExpired):
        return None


def git_state():
    trees = {"repo": ROOT, "engine": HOME / "engine"}
    out = {}
    for name, path in trees.items():
        if (path / ".git").exists():
            numstat = git(path, "diff", "--numstat", "HEAD") or ""
            out[name] = {"head": git(path, "rev-parse", "HEAD"), "branch": git(path, "rev-parse", "--abbrev-ref", "HEAD"),
                         "dirty_numstat_sha256": hashlib.sha256(numstat.encode()).hexdigest(),
                         "dirty_files": len([l for l in numstat.splitlines() if l.strip()])}
    out["worktrees"] = (git(ROOT, "worktree", "list") or "").splitlines()
    return out


def toolchain():
    out = {"python": sys.version, "python_exe": sys.executable}
    for label, cmd in (("cmake", ["cmake", "--version"]), ("ninja", ["ninja", "--version"]), ("node", ["node", "--version"]),
                       ("dotnet", ["dotnet", "--list-sdks"]), ("git", ["git", "--version"])):
        try:
            run = sp.run(cmd, capture_output=True, text=True, timeout=30)
            out[label] = (run.stdout or run.stderr).strip().splitlines()[0] if (run.stdout or run.stderr).strip() else None
        except (OSError, sp.TimeoutExpired, IndexError):
            out[label] = None
    msvc = Path(r"C:\BuildTools\VC\Tools\MSVC")
    out["msvc_versions"] = sorted(p.name for p in msvc.iterdir()) if msvc.is_dir() else []
    out["vcvars64"] = (Path(r"C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat")).is_file()
    # Windows PowerShell 5.1 runs on .NET Framework, whose mscorlib lacks the intrinsics classes; pwsh 7 does.
    try:
        run = sp.run(["pwsh", "-NoProfile", "-Command", ISA_PS7], capture_output=True, text=True, timeout=60,
                     encoding="utf-8", errors="replace")
        out["cpu_isa"] = json.loads(run.stdout) if run.stdout.strip().startswith("{") else {"error": run.stderr.strip()[-300:]}
    except (OSError, sp.TimeoutExpired, json.JSONDecodeError) as exc:
        out["cpu_isa"] = {"error": str(exc)[:200]}
    pip = sp.run([sys.executable, "-m", "pip", "list", "--format=json"], capture_output=True, text=True, timeout=120)
    try:
        wanted = re.compile(r"^(onnxruntime|onnxruntime-vitisai|openvino|torch|numpy|protobuf|quark|nndct|xrt|ryzenai|ml_dtypes)$", re.I)
        out["python_packages"] = sorted(f"{p['name']}=={p['version']}" for p in json.loads(pip.stdout) if wanted.match(p["name"]))
    except (json.JSONDecodeError, KeyError):
        out["python_packages"] = None
    return out


def npu_software():
    out = {"knownPaths": {p: Path(p).is_dir() for p in NPU_PATHS}}
    hits = []
    for root in (Path(r"C:\Program Files"), Path(r"C:\Program Files (x86)"), Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"):
        try:
            for pattern in ("onnxruntime_providers_vitisai*.dll", "xrt_coreutil*.dll", "vitis_ai_library*.dll", "ryzen_ai*.exe"):
                hits += [str(p) for p in root.rglob(pattern)][:20] if root.name != "System32" else [str(p) for p in root.glob(pattern)]
        except OSError:
            pass
    out["binaries"] = sorted(set(hits))[:60]
    for name in ("XLNX_VART_FIRMWARE", "VDI_L0_ENABLE", "RYZEN_AI_INSTALL_PATH", "XRT_PATH"):
        out.setdefault("env", {})[name] = os.environ.get(name)
    # Ryzen AI Software installs keep their wheels beside the XRT runtime; the wheel tags tell which
    # Python the VitisAI EP can be used from (cp312 = a private 3.12 venv, not the system interpreter).
    ryzen = Path(r"C:\Program Files\RyzenAI")
    if ryzen.is_dir():
        out["ryzenAI"] = {}
        for ver in sorted(p for p in ryzen.iterdir() if p.is_dir() and re.match(r"\d", p.name)):
            wheels = sorted(p.name for p in ver.glob("*.whl"))
            out["ryzenAI"][ver.name] = {
                "wheels": [w for w in wheels if re.search(r"onnxruntime|xrt|quark|aianalyzer|voe|vaie|vaitrace|waic|ryzen_ai", w)],
                "xrt_dll": file_identity(ver / "xrt" / "xrt_coreutil.dll") if (ver / "xrt" / "xrt_coreutil.dll").is_file() else None,
                "vitisai_ep_dll": file_identity(ver / "onnxruntime" / "bin" / "onnxruntime_providers_vitisai.dll")
                if (ver / "onnxruntime" / "bin" / "onnxruntime_providers_vitisai.dll").is_file() else None,
                "quicktest": (ver / "quicktest" / "quicktest.py").is_file()}
    return out


def scrub(value, roots):
    if isinstance(value, dict):
        return {k: scrub(v, roots) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v, roots) for v in value]
    if isinstance(value, str):
        for text, tag in roots:
            value = value.replace(text, tag)
        return value
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hash-models", action="store_true", help="SHA256 any model file whose cached digest is stale")
    parser.add_argument("--no-live", action="store_true", help="skip running-engine inspection")
    parser.add_argument("--out", type=Path, default=ROOT / "perf" / "m02" / "environment.json")
    args = parser.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    env = {"collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "collector_sha256": sha256(__file__)}
    env["system"], err = powershell(PS)
    if err:
        env["system_ps_stderr"] = err[-1500:]
    env["toolchain"] = toolchain()
    env["sdk"] = sdk_identity(HOME / "toolchain" / "rocm")
    env["system_runtime"] = system_identity()
    env["npu_software"] = npu_software()
    env["git"] = git_state()
    env["models"] = model_digests(args.hash_models)
    env["live_engines"] = [] if args.no_live else live_engines()
    env["live_engine_count_at_collect"] = len(env["live_engines"])
    full = LOCAL / "environment.full.json"
    full.write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    home = str(Path.home())
    fwd = home.replace(chr(92), "/")
    published = scrub(env, [(home, "<home>"), (str(ROOT), "<root>"), (fwd, "<home>"), ("/c" + fwd, "<home>")])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(published, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "full": str(full), "live_engines": env["live_engine_count_at_collect"],
                      "models_hashed": sum(1 for f in env["models"]["files"] if f.get("hash_source") == "hashed"),
                      "model_sha_mismatch": [f["path"] for f in env["models"]["files"] if f.get("sha256_matches") is False],
                      "ps_error": env["system"].get("error")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
