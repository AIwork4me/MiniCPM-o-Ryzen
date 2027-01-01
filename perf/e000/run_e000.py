"""E000 cold-start trials on native Windows HIP. One engine process per trial with an explicit
final environment, a dedicated loopback port, a listener PID check, loaded-module evidence and
optional crash capture. Nothing here touches System32 or the global environment.

    python perf/e000/run_e000.py <init-text|init|audio|omni|replay> --bin DIR --src DIR
        [--runtime R0|R1] [--set KEY=VALUE ...] [--port 19195] [--label NAME] [--debug]
        [--packet inputs.json] [--work 001-backpack] [--warmup 0 --repeats 1] [--dry-run]

R0 is the build directory as the loader sees it today (System32 HIP runtime first).
R1 copies the same exe bytes into a private directory with the matched HIP runtime beside it.
Evidence lands in .local/perf/e000/runs/<time>-<label>/ and stays local.
"""
import argparse
import ctypes
import hashlib
import json
import msvcrt
import os
import re
import shutil
import socket
import struct
import subprocess as sp
import sys
import threading
import time
from ctypes import wintypes as W
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import perf_ryzen as perf  # prepare_env strips the public toggles and points at the SDK
import ryzen as r

OUT = r.HOME / "perf" / "e000" / "runs"
RT = r.HOME / "perf" / "e000" / "rt"
EXE = "llama-omni-server.exe"
# The matched HIP runtime the AMD Windows notes ask to place beside the exe (same SDK as the build).
# rocBLAS/hipBLAS stay where the loader finds them on PATH: they need their rocblas/library data
# directory beside the DLL, and the module evidence below records which file they resolve to.
RUNTIME_DLLS = ("amdhip64_7.dll", "rocm_kpack.dll", "amd_comgr.dll")
VENDOR = re.compile(r"^(OMNI_|MTMD_|GGML_|CUDA|HIP|HSA|ROCM|AMD_|ROC[A-Z]|LLAMA_|TTS_|T2W|TOKEN2W"
                    r"|PYTHON_T2W|VISION_|MB_|GGML|GPU_)", re.I)
WATCH = re.compile(r"amdhip|hipblas|rocblas|hiprtc|comgr|kpack|tensile|rocsolver|libomp|amdxc|atidll|hsa", re.I)
STAGES = ("init-text", "init", "audio", "omni", "replay", "sniff")
REFERENCE = r.HOME / "engine/tools/omni/assets/default_ref_audio/default_ref_audio.wav"


def scrub(value):
    """Drop user paths from anything that may be published."""
    home = str(Path.home())
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    if isinstance(value, str):
        return value.replace(home, "<home>").replace(str(r.ROOT), "<root>")
    return value


# ---------------------------------------------------------------- environment

def child_env(sdk, sets, current):
    """Baseline child environment plus explicit toggles only. No inherited vendor variables."""
    base = {k: v for k, v in current.items() if not VENDOR.match(k)}
    env = perf.prepare_env(sdk, "base", None, base)
    for kv in sets:
        key, value = kv.split("=", 1)
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) or not VENDOR.match(key):
            raise ValueError("Only engine/HIP toggles may be set: " + key)
        env[key] = value
    return env


def vendor_keys(env):
    return {k: v for k, v in sorted(env.items()) if VENDOR.match(k)}


# ---------------------------------------------------------------- runtime sets

def stage_runtime(mode, build, sdk):
    """Return (directory holding the exe, identity of what sits beside it)."""
    exe = next((p for p in (build / "bin" / EXE, build / EXE) if p.is_file()), None)
    if not exe:
        raise FileNotFoundError(EXE)
    bin_dir = exe.parent
    if mode == "R0":
        beside = [p.name for p in bin_dir.glob("*.dll") if WATCH.search(p.name)]
        if beside:
            raise ValueError("R0 expects no HIP runtime DLLs beside the exe: " + ", ".join(beside))
        return bin_dir, {"mode": mode, "beside": {}}
    digest = perf.sha(exe)
    dest = RT / ("R1-" + digest[:12])
    if not dest.exists():
        dest.mkdir(parents=True)
        shutil.copy2(exe, dest / EXE)
        for name in RUNTIME_DLLS:
            src = next((sdk / part / name for part in ("bin", "lib/llvm/bin") if (sdk / part / name).is_file()), None)
            if src:
                shutil.copy2(src, dest / name)
        record = {p.name: {"sha256": perf.sha(p), "bytes": p.stat().st_size, "version": file_version(p)}
                  for p in sorted(dest.iterdir())}
        perf.write(dest / "runtime.json", record)
    record = json.loads((dest / "runtime.json").read_text(encoding="utf-8"))
    if perf.sha(dest / EXE) != digest or any(perf.sha(dest / n) != m["sha256"] for n, m in record.items()):
        raise ValueError("Staged runtime differs from its record: " + dest.name)
    missing = [n for n in RUNTIME_DLLS if n not in record]
    if missing:
        raise ValueError("SDK runtime incomplete, missing " + ", ".join(missing))
    return dest, {"mode": mode, "stage": dest.name, "beside": record}


# ---------------------------------------------------------------- Win32 helpers

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)
dbg = ctypes.WinDLL("dbghelp", use_last_error=True)
iphlp = ctypes.WinDLL("iphlpapi", use_last_error=True)
ole = ctypes.WinDLL("ole32")
ole.CoTaskMemFree.argtypes = [ctypes.c_void_p]
k32.OpenProcess.restype = W.HANDLE
k32.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
k32.CreateToolhelp32Snapshot.restype = W.HANDLE
k32.CreateToolhelp32Snapshot.argtypes = [W.DWORD, W.DWORD]
k32.CreateProcessW.argtypes = [W.LPWSTR, W.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, W.BOOL, W.DWORD, ctypes.c_void_p,
                               W.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p]
k32.WaitForDebugEvent.argtypes = [ctypes.c_void_p, W.DWORD]
k32.ContinueDebugEvent.argtypes = [W.DWORD, W.DWORD, W.DWORD]
k32.TerminateProcess.argtypes = [W.HANDLE, W.UINT]
psapi.EnumProcessModulesEx.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD, ctypes.POINTER(W.DWORD), W.DWORD]
psapi.GetModuleFileNameExW.argtypes = [W.HANDLE, ctypes.c_void_p, W.LPWSTR, W.DWORD]
psapi.GetModuleInformation.argtypes = [W.HANDLE, ctypes.c_void_p, ctypes.c_void_p, W.DWORD]
ver = ctypes.WinDLL("version", use_last_error=True)
ver.GetFileVersionInfoSizeW.argtypes = [W.LPCWSTR, ctypes.c_void_p]
ver.GetFileVersionInfoW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, ctypes.c_void_p]
ver.VerQueryValueW.argtypes = [ctypes.c_void_p, W.LPCWSTR, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(W.UINT)]
iphlp.GetExtendedTcpTable.argtypes = [ctypes.c_void_p, ctypes.POINTER(W.DWORD), W.BOOL, W.ULONG, W.ULONG, W.ULONG]
k32.OpenThread.restype = W.HANDLE
k32.OpenThread.argtypes = [W.DWORD, W.BOOL, W.DWORD]
k32.GetThreadContext.argtypes = [W.HANDLE, ctypes.c_void_p]
k32.GetThreadDescription.argtypes = [W.HANDLE, ctypes.POINTER(ctypes.c_void_p)]
dbg.SymInitializeW.argtypes = [W.HANDLE, W.LPCWSTR, W.BOOL]
dbg.SymSetOptions.argtypes = [W.DWORD]
dbg.SymFromAddrW.argtypes = [W.HANDLE, ctypes.c_ulonglong, ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_void_p]
dbg.SymGetLineFromAddrW64.argtypes = [W.HANDLE, ctypes.c_ulonglong, ctypes.POINTER(W.DWORD), ctypes.c_void_p]
dbg.StackWalk64.argtypes = [W.DWORD, W.HANDLE, W.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]


class MI(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("size", W.DWORD), ("entry", ctypes.c_void_p)]


class PE32W(ctypes.Structure):
    _fields_ = [("size", W.DWORD), ("usage", W.DWORD), ("pid", W.DWORD), ("heap", ctypes.c_size_t), ("module", W.DWORD),
                ("threads", W.DWORD), ("ppid", W.DWORD), ("pri", W.LONG), ("flags", W.DWORD), ("exe", W.WCHAR * 260)]


def file_version(path):
    size = ver.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        return None
    data = ctypes.create_string_buffer(size)
    if not ver.GetFileVersionInfoW(str(path), 0, size, data):
        return None
    buf, length = ctypes.c_void_p(), W.UINT()
    if not ver.VerQueryValueW(data, "\\", ctypes.byref(buf), ctypes.byref(length)) or length.value < 16:
        return None
    ms, ls = struct.unpack("<2I", ctypes.string_at(buf, 16)[8:])
    return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}" if (ms or ls) else None


def processes():
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    entry = PE32W()
    entry.size = ctypes.sizeof(PE32W)
    out = []
    more = k32.Process32FirstW(snap, ctypes.byref(entry))
    while more:
        out.append((entry.pid, entry.exe))
        more = k32.Process32NextW(snap, ctypes.byref(entry))
    k32.CloseHandle(snap)
    return out


def engines():
    return sorted(f"{pid}:{name}" for pid, name in processes() if name.lower().startswith(("llama", "omni")))


class MIB_TCPROW_OWNER_PID(ctypes.Structure):
    _fields_ = [("state", W.DWORD), ("local_addr", W.DWORD), ("local_port", W.DWORD),
                ("remote_addr", W.DWORD), ("remote_port", W.DWORD), ("pid", W.DWORD)]


def listeners(port):
    size = W.DWORD()
    iphlp.GetExtendedTcpTable(None, ctypes.byref(size), False, 2, 3, 0)
    buf = ctypes.create_string_buffer(size.value)
    if iphlp.GetExtendedTcpTable(buf, ctypes.byref(size), False, 2, 3, 0):
        return []
    count = ctypes.cast(buf, ctypes.POINTER(W.DWORD))[0]
    rows = ctypes.cast(ctypes.addressof(buf) + 4, ctypes.POINTER(MIB_TCPROW_OWNER_PID * count))[0]
    return sorted({row.pid for row in rows if row.state == 2 and socket.ntohs(row.local_port & 0xFFFF) == port})


def thread_name(tid):
    ht = k32.OpenThread(0x0800, False, tid)  # QUERY_LIMITED_INFORMATION
    if not ht:
        return None
    desc = ctypes.c_void_p()
    name = None
    if k32.GetThreadDescription(ht, ctypes.byref(desc)) and desc.value:
        name = ctypes.wstring_at(desc.value)
        ole.CoTaskMemFree(ctypes.c_void_p(desc.value))
    k32.CloseHandle(ht)
    return name


class PMC(ctypes.Structure):
    _fields_ = [("cb", W.DWORD), ("page_faults", W.DWORD), ("peak_wss", ctypes.c_size_t), ("wss", ctypes.c_size_t),
                ("peak_paged", ctypes.c_size_t), ("paged", ctypes.c_size_t), ("peak_nonpaged", ctypes.c_size_t),
                ("nonpaged", ctypes.c_size_t), ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]


psapi.GetProcessMemoryInfo.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD]


class Process:
    """Read-only view of another process: its modules and the HIP runtime they resolve to."""
    exit = None

    def memory_mb(self):
        """Working set and private (commit charge) in MiB; for long-run growth checks."""
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        if not psapi.GetProcessMemoryInfo(self.h, ctypes.byref(c), c.cb):
            return None
        return {"ws": round(c.wss / 2**20), "private": round(c.pagefile / 2**20)}

    def __init__(self, pid, handle=None):
        self.pid = pid
        self.h = handle or k32.OpenProcess(0x0400 | 0x0010, False, pid)  # QUERY_INFORMATION | VM_READ
        if not self.h:
            raise OSError(ctypes.get_last_error(), "OpenProcess " + str(pid))

    def pump(self, seconds):
        time.sleep(seconds)

    def modules(self):
        arr = (ctypes.c_void_p * 8192)()
        needed = W.DWORD()
        if not psapi.EnumProcessModulesEx(self.h, arr, ctypes.sizeof(arr), ctypes.byref(needed), 0x03):
            return []
        out = []
        for i in range(needed.value // ctypes.sizeof(ctypes.c_void_p)):
            path = ctypes.create_unicode_buffer(1024)
            info = MI()
            if psapi.GetModuleFileNameExW(self.h, ctypes.c_void_p(arr[i]), path, 1024):
                psapi.GetModuleInformation(self.h, ctypes.c_void_p(arr[i]), ctypes.byref(info), ctypes.sizeof(info))
                out.append((info.base or 0, info.size, path.value))
        return out

    def runtime(self, app_dir, sdk, phase):
        """HIP-related modules with path category, version and on-disk digest."""
        roots = {"system32": Path(os.environ["SystemRoot"]) / "System32", "windows": Path(os.environ["SystemRoot"]),
                 "sdk": Path(sdk).resolve(), "sdk-link": Path(sdk)}
        app_dir = Path(app_dir).resolve()
        rows = []
        for base, size, path in sorted(self.modules(), key=lambda m: m[0]):
            if not (WATCH.search(Path(path).name) or path.lower() == str(app_dir / EXE).lower()):
                continue
            resolved = Path(path).resolve()
            category = "appdir" if resolved.parent == app_dir else next(
                (name for name, root in roots.items() if path.lower().startswith(str(root).lower() + "\\")), "other")
            try:
                digest, version = perf.sha(resolved), file_version(resolved)
            except OSError:
                digest = version = None
            rows.append({"name": Path(path).name, "category": category, "path": path, "version": version,
                         "sha256": digest, "base": hex(base), "size": size})
        return {"phase": phase, "pid": self.pid, "modules": rows}

    def terminate(self):
        raise NotImplementedError


CTRL_C = """import ctypes, os, sys, time
k = ctypes.windll.kernel32
k.FreeConsole()
if not k.AttachConsole(%d):
    sys.exit(3)
k.SetConsoleCtrlHandler(None, True)  # the helper itself ignores the event it raises
sys.stdout = sys.stderr = open(os.devnull, "w")
sys.exit(0 if k.GenerateConsoleCtrlEvent(0, 0) else 4)
"""


def console_ctrl_c(pid):
    """Deliver a real Ctrl+C to a console-less child so its SIGINT handler can shut it down."""
    try:
        return sp.run([sys.executable, "-I", "-c", CTRL_C % pid], capture_output=True, timeout=10).returncode
    except (OSError, sp.TimeoutExpired):
        return -1


class Child(Process):
    """Plain engine started by Popen."""
    graceful = False

    def __init__(self, command, cwd, env, log):
        self.child = sp.Popen(command, cwd=cwd, env=env, stdout=log, stderr=sp.STDOUT)
        super().__init__(self.child.pid)

    def pump(self, seconds):
        time.sleep(seconds)
        self.exit = self.child.poll()

    def terminate(self):
        self.ctrl_c = console_ctrl_c(self.pid) if self.graceful and self.child.poll() is None else None
        if self.ctrl_c == 0:
            try:
                self.child.wait(self.graceful_wait)
            except sp.TimeoutExpired:
                pass
        if self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(10)
            except sp.TimeoutExpired:
                self.child.kill()
                self.child.wait()
        self.exit = self.child.poll()


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", W.DWORD), ("reserved", W.LPWSTR), ("desktop", W.LPWSTR), ("title", W.LPWSTR),
                ("x", W.DWORD), ("y", W.DWORD), ("xsize", W.DWORD), ("ysize", W.DWORD), ("xchars", W.DWORD),
                ("ychars", W.DWORD), ("fill", W.DWORD), ("flags", W.DWORD), ("show", W.WORD), ("reserved2", W.WORD),
                ("reserved3", ctypes.POINTER(ctypes.c_byte)), ("stdin", W.HANDLE), ("stdout", W.HANDLE), ("stderr", W.HANDLE)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("process", W.HANDLE), ("thread", W.HANDLE), ("pid", W.DWORD), ("tid", W.DWORD)]


class ADDRESS64(ctypes.Structure):
    _fields_ = [("offset", ctypes.c_ulonglong), ("segment", W.WORD), ("mode", ctypes.c_int)]


class KDHELP64(ctypes.Structure):
    _fields_ = [("thread", ctypes.c_ulonglong), ("callback_stack", W.DWORD), ("callback_bstore", W.DWORD),
                ("next_callback", W.DWORD), ("frame_pointer", W.DWORD), ("call_user_mode", ctypes.c_ulonglong),
                ("user_callback_dispatcher", ctypes.c_ulonglong), ("system_range_start", ctypes.c_ulonglong),
                ("user_exception_dispatcher", ctypes.c_ulonglong), ("stack_base", ctypes.c_ulonglong),
                ("stack_limit", ctypes.c_ulonglong), ("build_version", W.DWORD), ("repoline_size", W.DWORD),
                ("repoline_table", ctypes.c_ulonglong), ("repoline_offset", W.DWORD), ("repoline_stub", W.DWORD),
                ("reserved", ctypes.c_ulonglong * 2)]


class STACKFRAME64(ctypes.Structure):
    _fields_ = [("pc", ADDRESS64), ("ret", ADDRESS64), ("frame", ADDRESS64), ("stack", ADDRESS64), ("bstore", ADDRESS64),
                ("func", ctypes.c_void_p), ("params", ctypes.c_ulonglong * 4), ("far", ctypes.c_int), ("virt", ctypes.c_int),
                ("reserved", ctypes.c_ulonglong * 3), ("kdhelp", KDHELP64), ("tail", ctypes.c_byte * 64)]


REGS = {"rax": 0x78, "rcx": 0x80, "rdx": 0x88, "rbx": 0x90, "rsp": 0x98, "rbp": 0xA0, "rsi": 0xA8, "rdi": 0xB0,
        "r8": 0xB8, "r9": 0xC0, "r10": 0xC8, "r11": 0xD0, "r12": 0xD8, "r13": 0xE0, "r14": 0xE8, "r15": 0xF0, "rip": 0xF8}
# EXCEPTION_RECORD follows the debug-event header; dwFirstChance sits after the 152-byte record.
RECORD, NPARAM, INFO, FIRST = 16, 24, 32, 152


class Debuggee(Process):
    """The engine as a debugged child: a second-chance exception becomes a crash record with the
    faulting thread, raw RIP, access kind/target, module, RVA and matching symbols."""
    def __init__(self, command, cwd, env, log):
        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(si)
        si.flags = 0x100  # STARTF_USESTDHANDLES
        si.stdout = msvcrt.get_osfhandle(log.fileno())
        os.set_handle_inheritable(si.stdout, True)
        si.stderr = si.stdout
        pi = PROCESS_INFORMATION()
        block = ctypes.create_unicode_buffer("\0".join(f"{k}={v}" for k, v in env.items()) + "\0")
        line = ctypes.create_unicode_buffer(" ".join(f'"{c}"' if " " in c else c for c in command))
        if not k32.CreateProcessW(None, line, None, None, True, 0x2 | 0x400 | 0x08000000, block, str(cwd),
                                   ctypes.byref(si), ctypes.byref(pi)):
            raise OSError(ctypes.get_last_error(), "CreateProcessW")
        super().__init__(pi.pid, pi.process)
        self.event = ctypes.create_string_buffer(1600)
        self.cache = []
        self.first = {}
        self.symbols = False
        self.crash = None

    def modules(self):
        if not self.cache:
            self.cache = super().modules()
        return self.cache

    def where(self, address):
        for base, size, path in self.modules():
            if base <= address < base + size:
                return {"module": Path(path).name, "rva": hex(address - base), "base": hex(base)}
        return {"module": None, "rva": hex(address), "base": None}

    def symbol(self, address):
        if not self.symbols:
            search = ";".join(sorted({str(Path(m[2]).parent) for m in self.modules()}))
            dbg.SymSetOptions(0x2 | 0x4 | 0x10 | 0x200)  # UNDNAME | DEFERRED_LOADS | LOAD_LINES | FAIL_CRITICAL_ERRORS
            self.symbols = bool(dbg.SymInitializeW(self.h, search, True))
            if not self.symbols:
                return {}
        buffer = ctypes.create_string_buffer(88 + 2 * 1024)
        struct.pack_into("<I", buffer, 0, 88)  # SizeOfStruct; MaxNameLen
        struct.pack_into("<I", buffer, 80, 1024)
        disp = ctypes.c_ulonglong()
        out = {}
        if dbg.SymFromAddrW(self.h, address, ctypes.byref(disp), buffer):
            out["symbol"] = ctypes.wstring_at(ctypes.addressof(buffer) + 84, struct.unpack_from("<I", buffer, 76)[0])
            out["symbol_offset"] = hex(disp.value)
        line = ctypes.create_string_buffer(40 + 2 * 1024)
        struct.pack_into("<I", line, 0, 40)
        ctypes.c_void_p.from_buffer(line, 24).value = ctypes.addressof(line) + 40
        line_disp = W.DWORD()
        if out and dbg.SymGetLineFromAddrW64(self.h, address, ctypes.byref(line_disp), line):
            out["line"] = struct.unpack_from("<I", line, 16)[0]
            name = ctypes.c_void_p.from_buffer(line, 24).value
            out["file"] = ctypes.wstring_at(name) if name else None
        return out

    def stack(self, tid, event):
        # The thread is stopped for the debug event, so its context can be read directly.
        ht = k32.OpenThread(0x1F03FF, False, tid)
        buf = bytearray(1232)
        struct.pack_into("<I", buf, 0x30, 0x10000B)  # CONTEXT_AMD64 | CONTEXT_FULL
        context = (ctypes.c_char * 1232).from_buffer_copy(bytes(buf))
        if not k32.GetThreadContext(ht, ctypes.byref(context)):
            regs = {}
        else:
            regs = {name: hex(struct.unpack_from("<Q", bytes(context), off)[0]) for name, off in REGS.items()}
        frames = []
        frame = STACKFRAME64()
        frame.pc.offset, frame.pc.mode = int(regs.get("rip", "0"), 16), 3
        frame.stack.offset, frame.stack.mode = int(regs.get("rsp", "0"), 16), 3
        frame.frame.offset, frame.frame.mode = int(regs.get("rbp", "0"), 16), 3
        for _ in range(48):
            if not regs or not dbg.StackWalk64(0x8664, self.h, ht, ctypes.byref(frame), ctypes.byref(context), None,
                                               ctypes.cast(dbg.SymFunctionTableAccess64, ctypes.c_void_p),
                                               ctypes.cast(dbg.SymGetModuleBase64, ctypes.c_void_p), None) or not frame.pc.offset:
                break
            frames.append({**self.where(frame.pc.offset), **self.symbol(frame.pc.offset)})
        if ht:
            k32.CloseHandle(ht)
        return {"thread": tid, "thread_name": thread_name(tid), "registers": regs, "frames": frames}

    def handle(self):
        ev = self.event
        code, pid, tid = struct.unpack("<3I", ev.raw[:12])
        status = 0x10002  # DBG_CONTINUE
        if code == 5:  # EXIT_PROCESS_DEBUG_EVENT
            self.exit = struct.unpack("<I", ev.raw[16:20])[0]
        elif code in (3, 6, 7):  # CREATE_PROCESS, LOAD_DLL, UNLOAD_DLL
            self.cache = []
        elif code == 1:  # EXCEPTION_DEBUG_EVENT
            rec = ev.raw[RECORD:]
            ex_code = struct.unpack("<I", rec[:4])[0]
            ex_address = struct.unpack("<Q", rec[16:24])[0]
            first = bool(struct.unpack("<I", rec[FIRST:FIRST + 4])[0])
            count = struct.unpack("<I", rec[NPARAM:NPARAM + 4])[0]
            info = [struct.unpack("<Q", rec[INFO + 8 * i:INFO + 8 * i + 8])[0] for i in range(min(count, 2))]
            at = self.where(ex_address)
            key = f"0x{ex_code:08X} {at['module']}+{at['rva']}"
            if first:
                self.first[key] = self.first.get(key, 0) + 1
                if ex_code not in (0x80000003, 0x4000001F):
                    status = 0x80010001  # DBG_EXCEPTION_NOT_HANDLED: let SEH see it
            else:
                self.crash = {"code": f"0x{ex_code:08X}", "address": hex(ex_address), **at, **self.symbol(ex_address),
                              "access": ({"kind": {0: "read", 1: "write", 8: "execute"}.get(info[0], str(info[0])),
                                          "target": hex(info[1])} if ex_code == 0xC0000005 and len(info) == 2 else None),
                              **self.stack(tid, ev)}
                status = 0x80010001
        k32.ContinueDebugEvent(pid, tid, status)

    def pump(self, seconds):
        deadline = time.monotonic() + seconds
        while self.exit is None and time.monotonic() < deadline:
            if k32.WaitForDebugEvent(self.event, 100):
                self.handle()

    def terminate(self):
        if self.exit is None:
            k32.TerminateProcess(self.h, 1)
            self.pump(5)


# ---------------------------------------------------------------- trial

def command(app_dir, models, port, extra):
    return [str(app_dir / EXE), "-m", str(models / r.MODEL), "-ngl", "99", "-c", "16384", "-b", "2048", "-ub", "512",
            "--host", r.HOST, "--port", str(port), *extra]


def wait_health(proc, port, seconds):
    http = build_opener(ProxyHandler({}))
    started = time.monotonic()
    while proc.exit is None:
        if time.monotonic() - started > seconds:
            raise RuntimeError("Engine health timeout")
        try:
            with http.open(f"http://{r.HOST}:{port}/health", timeout=2) as res:
                if res.status == 200:
                    return round(time.monotonic() - started, 1)
        except OSError:
            pass
        proc.pump(0.5)
    return None


def client(stage, folder, port, work, packet, warmup, repeats, timeout, units):
    cmd = (["node", "perf/e000/probe.mjs", stage, work, str(port), str(packet)] if stage in ("audio", "omni") else
           ["node", "perf/e000/probe.mjs", stage, work, str(port)] if stage in ("init-text", "init") else
           ["node", "scripts/fc-bench.mjs", str(folder), work, str(warmup), str(repeats)] if stage == "replay" else
           ["node", "perf/e000/sniff.mjs", str(folder), str(folder / "inputs.json"), work, str(port), str(units or "")])
    with (folder / "client.log").open("wb") as log:
        try:
            return sp.run(cmd, cwd=ROOT, env=dict(os.environ, FC_BENCH_PORT=str(port)), stdout=log,
                          stderr=sp.STDOUT, timeout=timeout).returncode
        except sp.TimeoutExpired:
            return -1


def trial(args):
    if args.runtime not in ("R0", "R1") or args.port < 1024 or args.port > 65535:
        raise ValueError("Bad runtime or port")
    if args.stage != "replay" and args.stage != "init-text" and not REFERENCE.is_file():
        raise FileNotFoundError("default_ref_audio.wav")
    if args.stage in ("audio", "omni", "replay", "sniff") and not args.packet:
        raise ValueError("--packet inputs.json required for " + args.stage)
    sdk = args.sdk.resolve()
    app_dir, runtime = stage_runtime(args.runtime, args.bin.resolve(), sdk)
    env = child_env(sdk, args.set, os.environ)
    packet = args.packet.resolve() if args.packet else None
    identity = {
        "label": args.label or args.stage, "stage": args.stage, "runtime": runtime, "debug": args.debug,
        "exe_sha256": perf.sha(app_dir / EXE), "exe_bytes": (app_dir / EXE).stat().st_size,
        "src": {"head": r.git(args.src, "rev-parse", "HEAD"),
                "numstat_sha256": hashlib.sha256(r.git(args.src, "diff", "--numstat", "HEAD").encode()).hexdigest()},
        "command": command(Path("<bin>"), Path("<models>"), args.port, args.server_arg),
        "toggles": dict(kv.split("=", 1) for kv in args.set), "vendor_env": vendor_keys(env),
        "path_head_is_sdk": env["PATH"].split(os.pathsep)[:2] == [str(sdk / "bin"), str(sdk / "lib/llvm/bin")],
        "input_sha256": perf.sha(packet) if packet else None,
        "reference_sha256": perf.sha(REFERENCE) if REFERENCE.is_file() else None,
        "work": args.work, "warmup": args.warmup, "repeats": args.repeats, "port": args.port,
        "runner_sha256": perf.sha(Path(__file__)), "probe_sha256": perf.sha(ROOT / "perf/e000/probe.mjs"),
        "fc_bench_sha256": perf.sha(ROOT / "scripts/fc-bench.mjs"), "engines_running": engines()}
    if args.dry_run:
        print(json.dumps(scrub(identity), ensure_ascii=False, indent=2))
        return None
    if listeners(args.port):
        raise RuntimeError(f"Port {args.port} already has a listener: {listeners(args.port)}")
    deadline = time.monotonic() + args.wait_idle
    while engines() and time.monotonic() < deadline:
        time.sleep(5)
    identity["engines_running"] = engines()
    folder = OUT / (str(time.time_ns()) + "-" + re.sub(r"[^A-Za-z0-9._-]", "_", args.label or args.stage))
    folder.mkdir(parents=True)
    print("Private run directory:", folder, flush=True)
    if packet:
        shutil.copy2(packet, folder / "inputs.json")
    result = {"stage": args.stage, "label": args.label or args.stage, "phases": {}}
    perf.write(folder / "identity.json", scrub(identity))
    cmd = command(app_dir, args.models.resolve(), args.port, args.server_arg)
    with (folder / "server.log").open("wb") as log:
        proc = (Debuggee if args.debug else Child)(cmd, args.src, env, log)
        Child.graceful = args.graceful
        Child.graceful_wait = args.graceful_wait
        try:
            proc.pump(0.2)
            result["phases"]["spawn"] = proc.runtime(app_dir, sdk, "spawn")
            result["health_s"] = wait_health(proc, args.port, args.health)
            if result["health_s"] is None:
                result["failure"] = "engine exited before /health"
            else:
                proc.pump(0.2)
                result["listener_pids"] = listeners(args.port)
                result["phases"]["health"] = proc.runtime(app_dir, sdk, "health")
                if result["listener_pids"] != [proc.pid]:
                    result["failure"] = "listener is not the engine process"
                else:
                    started, box = time.monotonic(), {}
                    result["memory_mb"] = [{"t": 0, **(proc.memory_mb() or {})}]
                    worker = threading.Thread(target=lambda: box.update(code=client(
                        args.stage, folder, args.port, args.work, packet, args.warmup, args.repeats, args.timeout, args.units)))
                    worker.start()
                    while worker.is_alive() and proc.exit is None:
                        proc.pump(0.2)
                        if time.monotonic() - started >= 5 * len(result["memory_mb"]) and proc.exit is None:
                            result["memory_mb"].append({"t": 5 * len(result["memory_mb"]), **(proc.memory_mb() or {})})
                    worker.join(5)
                    result["client_s"] = round(time.monotonic() - started, 1)
                    result["client_exit"] = box.get("code", -1)
                    if proc.exit is None:
                        proc.pump(1.0)
                    result["phases"]["handshake"] = proc.runtime(app_dir, sdk, "handshake" if proc.exit is None else "exit")
                    result["events"] = [json.loads(line) for line in (folder / ("events.ndjson" if args.stage == "sniff" else "client.log")).read_text(
                        encoding="utf-8", errors="replace").splitlines() if line.startswith('{"ms"')]
                    result["stage_completed"] = result["client_exit"] == 0 and proc.exit is None
            proc.pump(args.settle if proc.exit is None else 0)
        finally:
            proc.terminate()
            result["exit_code"] = proc.exit
            if getattr(proc, "ctrl_c", None) is not None:
                result["ctrl_c_helper"] = proc.ctrl_c
            if proc.exit is not None and proc.exit > 0x7FFFFFFF:
                result["exit_hex"] = f"0x{proc.exit & 0xFFFFFFFF:08X}"
            if args.debug:
                result["first_chance"] = dict(sorted(proc.first.items(), key=lambda kv: -kv[1])[:40])
                result["crash"] = proc.crash
                if proc.crash:
                    result["phases"]["crash"] = proc.runtime(app_dir, sdk, "crash")
    perf.write(folder / "result.json", scrub(result))
    brief = dict(result, events=(result.get("events") or [])[-12:] if args.stage == "sniff" else result.get("events"),
                 memory_mb=(result.get("memory_mb") or [{}])[::max(1, len(result.get("memory_mb") or [1]) // 6)])
    print(json.dumps(scrub({k: v for k, v in brief.items() if k not in ("phases", "first_chance", "crash")}), ensure_ascii=False))
    for name, phase in result["phases"].items():
        print(name + ": " + ", ".join(f"{m['name']}[{m['category']} {m['version'] or '-'}]" for m in phase["modules"]
                                      if m["name"] != EXE))
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--bin", type=Path, required=True, help="build directory holding bin/" + EXE)
    parser.add_argument("--src", type=Path, required=True, help="engine source tree used as the server cwd")
    parser.add_argument("--runtime", default="R0", choices=("R0", "R1"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="explicit child toggle")
    parser.add_argument("--server-arg", action="append", default=[], help="extra engine argument")
    parser.add_argument("--port", type=int, default=19195)
    parser.add_argument("--label")
    parser.add_argument("--debug", action="store_true", help="run as a debugged child and capture crashes")
    parser.add_argument("--packet", type=Path, help="inputs.json from perf_ryzen (audio/omni/replay)")
    parser.add_argument("--work", default="001-backpack")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--units", type=int, help="sniff: only the first N units of the packet")
    parser.add_argument("--sdk", type=Path, default=r.HOME / "toolchain" / "rocm")
    parser.add_argument("--models", type=Path, default=r.HOME / "models")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--health", type=int, default=300)
    parser.add_argument("--settle", type=float, default=5)
    # Children of this process inherit the "ignore Ctrl+C" attribute on Windows, so the event is
    # delivered but no SIGINT handler runs; --graceful therefore falls back to TerminateProcess here.
    parser.add_argument("--graceful", action="store_true", help="try Ctrl+C before TerminateProcess (needs a child with Ctrl+C enabled)")
    parser.add_argument("--graceful-wait", type=int, default=20, help="seconds to wait after Ctrl+C before force-killing")
    parser.add_argument("--wait-idle", type=int, default=0, help="seconds to wait for other engine processes")
    parser.add_argument("--dry-run", action="store_true", help="print the final environment and runtime identity only")
    args = parser.parse_args()
    trial(args)


if __name__ == "__main__":
    main()
