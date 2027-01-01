import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import desktop_first as d


class DesktopFirst(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app, self.sdk = self.root / "R1", self.root / "sdk"
        self.names = ("amdhip64_7.dll", "rocm_kpack.dll", "amd_comgr.dll")
        self.app.mkdir()
        (self.sdk / "bin/rocblas/library").mkdir(parents=True)
        for name in (*self.names, *d.BLAS, "rocblas/library/TensileLibrary.dat"):
            (self.sdk / "bin" / name).write_bytes(b"fixture")
        for name in self.names:
            (self.app / name).write_bytes(b"fixture")

    def test_find_assets_without_guessing(self):
        paths = [self.app, self.sdk / "bin"]
        self.assertEqual(d.locate(None, paths, "rocblas.dll", "--a"), paths[1].resolve())
        for marker in ["missing", "amd_comgr.dll"]:
            with self.assertRaisesRegex(ValueError, "--a"):
                d.locate(None, paths, marker, "--a")
        self.assertEqual(d.locate(self.app, paths, "amd_comgr.dll", "--a"), self.app.resolve())

    def test_r1_never_relocates_blas(self):
        d.verify_runtime(self.app, self.sdk, self.names, "gfx1151")
        (self.app / "rocBLAS.DLL").touch()
        with self.assertRaisesRegex(ValueError, "exactly"):
            d.verify_runtime(self.app, self.sdk, self.names, "gfx1151")

    def test_sdk_changed_or_missing_data(self):
        legacy = self.sdk / "bin/rocblas/library/TensileLibrary.dat"
        legacy.unlink()
        # gfx-only SDKs ship the lazy per-architecture tables rocBLAS 5.x loads instead.
        with self.assertRaises(FileNotFoundError):
            d.verify_runtime(self.app, self.sdk, self.names, "gfx1151")
        lazy = self.sdk / "bin/rocblas/library/gfx1151/TensileLibrary_lazy_gfx1151.dat"
        lazy.parent.mkdir(parents=True)
        lazy.write_bytes(b"fixture")
        d.verify_runtime(self.app, self.sdk, self.names, "gfx1151")
        with self.assertRaisesRegex(FileNotFoundError, "gfx1103"):
            d.verify_runtime(self.app, self.sdk, self.names, "gfx1103")
        (self.app / "amdhip64_7.dll").write_bytes(b"driver")
        with self.assertRaisesRegex(ValueError, "differs"):
            d.verify_runtime(self.app, self.sdk, self.names, "gfx1151")

    def test_loaded_modules_must_come_from_right_paths(self):
        modules = [(0, 0, self.app / name) for name in self.names]
        proc = SimpleNamespace(modules=lambda: modules)
        with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
            d.verify_loaded(proc, self.app, self.sdk, self.names)
        modules.extend((0, 0, self.sdk / "bin" / name) for name in d.BLAS)
        self.assertEqual(len(d.verify_loaded(proc, self.app, self.sdk, self.names)), 5)
        modules.append((0, 0, self.root / "System32/AMDhip64_7.dll"))
        with self.assertRaisesRegex(RuntimeError, "Unexpected"):
            d.verify_loaded(proc, self.app, self.sdk, self.names)

    def test_no_inherited_profile_provider_or_node_injection(self):
        with patch.dict(os.environ, {"PATH": "node", "OPENAI_API_KEY": "example", "O5_BACKEND_TOKEN": "example",
                                    "NODE_OPTIONS": "example", "CPM_CONFIG_FILE": "other"}, clear=True):
            self.assertEqual(d.node_env(), {"PATH": "node"})

    def test_refuse_unrelated_media(self):
        (self.root / "manifest.json").write_text(json.dumps({"fixture": "other"}))
        with self.assertRaisesRegex(ValueError, "synthetic"):
            d.packet(self.root)

    def test_stop_signals_only_recorded_port_owners(self):
        current = self.root / "current.json"
        record = {"launcher": 1, "engine": 2, "ui": 3, "folder": "x"}
        marker = current.parent / "x" / "stop"
        owners, honours = {}, {"marker": False}

        def listeners(port):
            if honours["marker"] and marker.is_file():
                owners.clear()  # the launcher saw the marker and released its services
            return owners.get(port, [])

        e = SimpleNamespace(listeners=listeners)
        with patch.object(d, "CURRENT", current):
            d.stop(e)  # nothing recorded: nothing is written or signalled
            self.assertFalse(marker.exists())
            current.write_text(json.dumps(record))
            owners.update({19095: [99], 46300: [3]})
            with self.assertRaisesRegex(RuntimeError, "no longer own"):
                d.stop(e)
            self.assertFalse(marker.exists())
            owners[19095] = [2]
            honours["marker"] = True
            d.stop(e)
            self.assertTrue(marker.exists())
            honours["marker"] = False
            owners.update({19095: [2], 46300: [3]})
            with patch.object(d.time, "monotonic", side_effect=[0, 0, 31]), patch.object(d.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "did not stop"):
                    d.stop(e)
