"""Ownership and browser-free startup, with no Windows device access."""
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch


DIR = Path(__file__).resolve().parents[1] / "windows-native"
SPEC = importlib.util.spec_from_file_location("native_host", DIR / "host.py")
host = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(host)


class NativeHost(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.current = home / "current.json"
        self.run = home / "100"
        self.run.mkdir()
        self.current.write_text(json.dumps({"launcher": 11, "engine": 22, "ui": 33, "folder": "100"}))
        self.info = {"mode": "live", "adminWeb": True, "localConfig": True, "toolActive": True}
        (self.run / "ready.json").write_text(json.dumps(self.info))
        self.pids = {p: [33] for p in host.PORTS}
        self.pids[19095] = [22]

    def test_requires_matching_identity(self):
        self.assertEqual(host.active(self.current, self.pids.get, 11), self.run)
        self.assertIsNone(host.active(self.current, self.pids.get, 12))
        for port in host.PORTS:
            with patch.dict(self.pids, {port: [99]}):
                self.assertIsNone(host.active(self.current, self.pids.get))

    def test_borrow_never_stops_existing_backend(self):
        close = threading.Event()
        close.set()
        host.supervise(self.current, self.pids.get, close, lambda: self.fail("spawned"))
        self.assertFalse((self.run / "stop").exists())

    def test_reject_partial_read_wrong_mode_or_foreign_port(self):
        for value in ("{", "null", json.dumps(dict(self.info, mode="smoke")),
                      json.dumps(dict(self.info, localConfig=False))):
            (self.run / "ready.json").write_text(value)
            with self.assertRaises(RuntimeError):
                host.supervise(self.current, self.pids.get, threading.Event(), lambda: self.fail("spawned"))
            self.assertFalse((self.run / "stop").exists())

    def test_marker_only_for_own_verified_child(self):
        listeners = {port: [] for port in host.PORTS}
        close = threading.Event()
        def start():
            listeners.update(self.pids)
            close.set()
            class Child:
                pid = 11
                def poll(child):
                    return 0 if (self.run / "stop").exists() else None
            return Child()
        with patch.object(host.time, "sleep", side_effect=lambda _: self.assertTrue((self.run / "stop").exists())):
            host.supervise(self.current, listeners.get, close, start)
        self.assertTrue((self.run / "stop").is_file())

    def test_never_writes_marker_when_owner_changes(self):
        listeners = {port: [] for port in host.PORTS}
        close = threading.Event()
        def start():
            listeners.update(self.pids)
            close.set()
            class Child:
                pid = 12
                status = iter([None, None, 0])
                def poll(child):
                    return next(child.status)
            return Child()
        with patch.object(host.time, "sleep"):
            host.supervise(self.current, listeners.get, close, start)
        self.assertFalse((self.run / "stop").exists())

    def test_marker_path_rejects_traversal(self):
        self.current.write_text(json.dumps({"launcher": 11, "engine": 22, "ui": 33, "folder": "../100"}))
        self.assertIsNone(host.active(self.current, self.pids.get))

    def test_no_browser_or_background_capture_on_start(self):
        app = (DIR / "App.cs").read_text(encoding="utf-8")
        sources = "\n".join(p.read_text(encoding="utf-8") for p in DIR.glob("*.cs"))
        self.assertNotRegex(sources.lower(), r"chrome\.exe|msedge\.exe|webview2|navigator\.mediadevices")
        self.assertIn('"/ws/interaction"', sources.replace('ws://127.0.0.1:46300', ''))
        self.assertIn('"--no-open"', (DIR / "host.py").read_text(encoding="utf-8"))
        self.assertNotIn("OpenMic", next(s for s in app.splitlines() if "Shown+=" in s))
