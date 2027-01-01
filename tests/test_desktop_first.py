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
        d.verify_runtime(self.app, self.sdk, self.names)
        (self.app / "rocBLAS.DLL").touch()
        with self.assertRaisesRegex(ValueError, "exactly"):
            d.verify_runtime(self.app, self.sdk, self.names)

    def test_sdk_changed_or_missing_data(self):
        (self.sdk / "bin/rocblas/library/TensileLibrary.dat").unlink()
        with self.assertRaises(FileNotFoundError):
            d.verify_runtime(self.app, self.sdk, self.names)
        (self.app / "amdhip64_7.dll").write_bytes(b"driver")
        with self.assertRaisesRegex(ValueError, "differs"):
            d.verify_runtime(self.app, self.sdk, self.names)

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
