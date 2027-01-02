"""Launch the first local Desktop conversation on the verified Windows E000 baseline."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import time
import webbrowser

import perf_ryzen as perf
import ryzen as r

DESKTOP_TREE = "36ea1bb05f88fd70be36ff935cabd7ed3686d0ac7f3fabd5a0340492ab6e1294"
BUILD = Path("perf/hip-apm-fix")
HOST = "127.0.0.1"
PORTS = (19095, 8066, 46300, 8765)
BLAS = ("rocblas.dll", "hipblas.dll")
CURRENT = r.HOME / "first" / "current.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def locate(explicit, candidates, marker, flag):
    if explicit:
        return explicit.resolve()
    matches = {path.resolve() for path in candidates if (path / marker).is_file()}
    if len(matches) != 1:
        raise ValueError(f"{len(matches)} matches for {marker}. Specify {flag}.")
    return matches.pop()


def desktop_check(path):
    if (r.git(path, "rev-parse", "HEAD^{tree}") != DESKTOP_TREE or
            r.git(path, "status", "--porcelain", "--untracked-files=no")):
        raise ValueError("Require clean CPM-o-Desktop v0.2.75 sources. See missions/01-desktop-first.md")
    for item in ("packages/admin-server/dist/o55/gateway.js", "packages/admin-server/dist/index.js",
                 "apps/admin-web/dist/index.html"):
        if not (path / item).is_file():
            raise FileNotFoundError(f"Build Desktop first (missing {item}). See missions/01-desktop-first.md")


def verify_build(home):
    build = home / BUILD
    marker = build / "studio-build.json"
    ident, done = read(marker), read(build / "studio-exe.json")
    sdk = Path(ident["sdk"]).resolve()
    exe = build / "bin/llama-omni-server.exe"
    src = home / "perf/src-apm-fix"
    chain = perf.patches("apm-fix")
    targets = [item.split("=", 1)[1] for item in ident["options"] if item.startswith("-DGPU_TARGETS=")]
    if len(targets) != 1 or ";" in targets[0]:
        raise ValueError("B0-fixed build must target one GPU architecture")
    if (len(chain) != 2 or ident["engine"] != r.LOCK["engine"] or
            r.git(src, "rev-parse", "HEAD") != ident["engine"] or
            r.git(src, "diff", "--numstat", "HEAD") != perf.expected_numstat(chain).strip() or
            [ident["compat_sha256"], ident["patch_sha256"]] != [perf.sha(p) for p in chain] or
            perf.sha(perf.tool(sdk, "clang++")) != ident["compiler_sha256"] or
            perf.sha(marker) != done["build_sha256"] or perf.sha(exe) != done["exe_sha256"]):
        raise ValueError("B0-fixed source, SDK or build differs from E000 manifests")
    for patch in reversed(chain):
        r.run(["git", "apply", "--reverse", "--check", patch], src)
    return sdk, src, build, targets[0]


def verify_runtime(app, sdk, names, gfx):
    if {p.name.lower() for p in app.iterdir() if p.suffix.lower() == ".dll"} != set(names):
        raise ValueError("Require exactly the three R1 runtime DLLs next to the executable")
    for name in names:
        original = next((sdk / part / name for part in ("bin", "lib/llvm/bin")
                         if (sdk / part / name).is_file()), None)
        if not original or perf.sha(app / name) != perf.sha(original):
            raise ValueError("R1 file differs from build SDK: " + name)
    for name in BLAS:
        if not (sdk / "bin" / name).is_file():
            raise FileNotFoundError("Incomplete SDK under bin: " + name)
    # rocBLAS reads its kernel tables from rocblas/library beside rocblas.dll: one
    # TensileLibrary.dat, or the lazy per-architecture files that gfx-only SDKs ship.
    library = sdk / "bin/rocblas/library"
    if not ((library / "TensileLibrary.dat").is_file() or
            (library / gfx / f"TensileLibrary_lazy_{gfx}.dat").is_file()):
        raise FileNotFoundError(f"Missing SDK rocblas/library Tensile data for {gfx}")


def verify_loaded(proc, app, sdk, names):
    expected = {name: (app / name).resolve() for name in names}
    expected.update({name: (sdk / "bin" / name).resolve() for name in BLAS})
    seen = set()
    for _, _, path in proc.modules():
        name = Path(path).name.lower()
        if name in expected:
            if Path(path).resolve() != expected[name]:
                raise RuntimeError("Unexpected loaded DLL path for " + name)
            seen.add(name)
    if not {"amdhip64_7.dll", *BLAS}.issubset(seen):
        raise RuntimeError("Cannot verify HIP and BLAS modules")
    return sorted(seen)


def packet(folder):
    manifest = read(folder / "manifest.json")
    if (manifest["fixture"] != "002-speed-main" or manifest["seconds"] != 19 or
            len(manifest["files"]) != 38):
        raise ValueError("Use the 19-second synthetic 002-speed-main fixture")
    for i in range(19):
        for suffix in ("wav", "jpg"):
            name = f"{i:04d}.{suffix}"
            if perf.sha(folder / name) != manifest["files"][name]["sha256"]:
                raise ValueError("Changed fixture: " + name)
    return perf.fixture(folder)


def node_env():
    # Keep OS/runtime essentials only. Never pass the calling shell's cloud credentials.
    keep = "SystemRoot WINDIR COMPUTERNAME USERNAME USERPROFILE LOCALAPPDATA APPDATA HOMEDRIVE HOMEPATH " \
           "PATH PATHEXT TEMP TMP ComSpec SystemDrive ProgramData ProgramFiles ProgramFiles(x86) NUMBER_OF_PROCESSORS"
    return {k: os.environ[k] for k in keep.split() if k in os.environ}


def stop(e):
    """Stop the launcher recorded in current.json, but only once its PIDs still own the ports."""
    if not CURRENT.is_file():
        print("No launcher run recorded. Nothing to stop.")
        return
    run = read(CURRENT)
    if e.listeners(PORTS[0]) != [run["engine"]] or e.listeners(PORTS[2]) != [run["ui"]]:
        raise RuntimeError("Recorded PIDs no longer own the engine/Desktop ports. No process stopped.")
    # Console Ctrl+C is not reliable here: a launcher started from an agent harness inherits the
    # "ignore Ctrl+C" flag. The launcher polls for this marker and runs its own shutdown instead.
    perf.write(CURRENT.parent / run["folder"] / "stop", {"pid": os.getpid(), "at": time.time_ns()})
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and any(e.listeners(port) for port in PORTS):
        time.sleep(0.5)
    left = [port for port in PORTS if e.listeners(port)]
    if left:
        raise RuntimeError(f"Launcher did not stop within 30 s; still listening: {left}. Close its window.")
    print("Launcher stopped. Ports", PORTS, "released.")


def serve(args, e, node, desk, sdk, src, app, models, voice, folder):
    cmd = e.command(app, models, PORTS[0], [])
    env = e.child_env(sdk, [], node_env())
    with (folder / "engine.log").open("wb") as engine_log, (folder / "desktop.log").open("wb") as ui_log:
        proc = e.Child(cmd, src, env, engine_log)
        ui = None
        try:
            if e.wait_health(proc, PORTS[0], 300) is None or e.listeners(PORTS[0]) != [proc.pid]:
                raise RuntimeError("Engine stopped or unexpected /health listener")
            loaded = verify_loaded(proc, app, sdk, e.RUNTIME_DLLS)
            print("Engine listener verified. Starting Desktop core, gateway and web UI...", flush=True)
            ui = sp.Popen([node, r.ROOT / "scripts/desktop-first.mjs", folder, voice,
                           "smoke" if args.smoke else "live"], env=node_env(), cwd=desk, stdin=sp.PIPE,
                          stdout=ui_log, stderr=sp.STDOUT, creationflags=sp.CREATE_NEW_PROCESS_GROUP)
            perf.write(CURRENT, {"launcher": os.getpid(), "engine": proc.pid, "ui": ui.pid, "folder": folder.name})
            opened = False
            start = time.monotonic()
            while ui.poll() is None:
                if (folder / "stop").is_file():
                    raise KeyboardInterrupt  # --stop asked; the finally below shuts everything down
                proc.pump(0.3)
                if proc.exit is not None:
                    raise RuntimeError(f"Engine exited with code {proc.exit}")
                if not opened and (folder / "ready.json").is_file():
                    if any(e.listeners(port) != [ui.pid] for port in PORTS[1:]):
                        raise RuntimeError("Desktop listener PID mismatch")
                    opened = True
                    print("Desktop UI + local tool ready. No human interaction verified.", flush=True)
                    if args.smoke:
                        print("Sending synthetic 002 through Desktop /ws/interaction ...", flush=True)
                    else:
                        urls = ["http://127.0.0.1:8765/speed", "http://127.0.0.1:8765/",
                                "http://127.0.0.1:46300/?onboarding=skip"]
                        print(*urls, sep="\n")
                        print("Desktop can save audio locally. Start media yourself. Ctrl+C stops services.", flush=True)
                        if not args.no_open:
                            for url in urls:
                                webbrowser.open_new_tab(url)
                elapsed = time.monotonic() - start
                if (not opened and elapsed > 180) or (args.smoke and elapsed > 660):
                    raise RuntimeError("Desktop startup or smoke timeout")
            summary = folder / "smoke.json"
            if args.smoke and summary.exists():
                print(summary.read_text(encoding="utf-8"))
            if not opened or ui.returncode or not args.smoke or not summary.exists() or not read(summary)["passed"]:
                raise RuntimeError(f"Desktop stopped (exit {ui.returncode}). Inspect private desktop.log")
            loaded = verify_loaded(proc, app, sdk, e.RUNTIME_DLLS)
            perf.write(folder / "verified.json", {"synthetic": True, "listener_pids_match": True,
                                                 "checked_modules": loaded, "human_verified": False})
            print("Synthetic Desktop interaction passed. Human listening is still pending.")
        finally:
            try:
                if ui:
                    ui.stdin.close()
                    try:
                        ui.wait(15)
                    except sp.TimeoutExpired:
                        ui.terminate()
                        ui.wait(10)
            finally:
                proc.terminate()
                if CURRENT.is_file() and read(CURRENT).get("folder") == folder.name:
                    CURRENT.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perf-home", type=Path, help="E000 worktree .local directory")
    parser.add_argument("--desktop", type=Path, help="Built upstream CPM-o-Desktop checkout")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--no-open", action="store_true", help="Print URLs without opening browser tabs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify inputs and stage R1 without starting services")
    mode.add_argument("--smoke", action="store_true", help="Test synthetic 002 via Desktop, then exit")
    mode.add_argument("--stop", action="store_true", help="Stop the launcher run recorded in .local/first/current.json")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Use native Windows x64 with the E000 B0-fixed build")
    from perf.e000 import run_e000 as e
    if args.stop:
        stop(e)
        return
    homes = [Path(line[9:]) / ".local" for line in r.git(r.ROOT, "worktree", "list", "--porcelain").splitlines()
             if line.startswith("worktree ")]
    home = locate(args.perf_home, homes, BUILD / "studio-exe.json", "--perf-home")
    desk = locate(args.desktop, [h / "desktop" for h in homes], "packages/admin-server/package.json", "--desktop")
    desktop_check(desk)
    node = shutil.which("node.exe")
    if not node or int(sp.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 22:
        raise ValueError("Use the Node 22.23.3 / 24.x installation used to build Desktop")
    sdk, src, build, gfx = verify_build(home)
    voice = home / "engine/tools/omni/assets/default_ref_audio/default_ref_audio.wav"
    if not voice.is_file():
        raise FileNotFoundError(voice)
    models = (args.models or home / "models").resolve()
    r.weights(models, "modelscope", False)
    app, _ = e.stage_runtime("R1", build, sdk)
    verify_runtime(app, sdk, e.RUNTIME_DLLS, gfx)
    if any(e.listeners(port) for port in PORTS):
        raise RuntimeError(f"One of {PORTS} is busy. No existing process stopped.")
    if args.check:
        print("Inputs and ports checked. Desktop has not been started.")
        return
    folder = r.HOME / "first" / str(time.time_ns())
    folder.mkdir(parents=True)
    print("Private run directory:", folder, flush=True)
    if args.smoke:
        perf.write(folder / "packet.json", packet(home / "fixtures/002-speed-main"))
    serve(args, e, node, desk, sdk, src, app, models, voice, folder)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopping this run.")
