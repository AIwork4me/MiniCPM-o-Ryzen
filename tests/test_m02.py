"""M02 tooling: statistics are recomputed from unit rows, the bootstrap is reproducible, and the
environment audit never publishes a home path. No engine, model or device is touched."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyze = load("m02_analyze", "perf/m02/analyze_latency.py")
ledger = load("m02_ledger", "perf/m02/ledger.py")
env = load("m02_env", "perf/m02/collect_env.py")
metrics = load("m02_metrics", "perf/m02/collect_metrics.py")


class Dist(unittest.TestCase):
    def test_nearest_rank_percentiles_and_ci(self):
        d = analyze.dist([5, 1, 3, 2, 4])
        # nearest rank on 5 samples: p95 lands on the last sorted value
        self.assertEqual((d["n"], d["p50"], d["p95"], d["min"], d["max"]), (5, 3.0, 5.0, 1.0, 5.0))
        self.assertEqual(d["mean"], 3.0)
        self.assertEqual(d["ci95"][0] < 3.0 < d["ci95"][1], True)
        self.assertEqual(analyze.dist([]), {"n": 0})
        self.assertEqual(analyze.dist([None, "x", 7])["n"], 1)

    def test_bootstrap_is_seeded_and_directional(self):
        a, b = [10, 12, 11], [20, 22, 21]
        r1 = analyze.bootstrap_ratio(a, b, 200, 7)
        r2 = analyze.bootstrap_ratio(a, b, 200, 7)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["ratio_mean"], round(11 / 21, 4))  # ratio of session means, not of per-pair ratios
        self.assertTrue(r1["a_below_b"])
        self.assertIsNone(analyze.bootstrap_ratio([1], [0, 0], 10, 1))

    def test_chat_uses_echoed_rows_and_agent_uses_unit_rows(self):
        chat = {"mode": "chat", "units": [{"input": "u0", "signal_ms": 999}], "plain_units": [{"input": "u0", "signal_ms": 100}]}
        agent = {"mode": "agent", "units": [{"input": "u0", "commit_ms": 5, "metrics": {"generate_ms": 2500}}], "plain_units": []}
        self.assertEqual(analyze.values(chat, "signal_ms"), [100])
        self.assertEqual(analyze.values(agent, "commit_ms"), [5])
        self.assertEqual(analyze.values(agent, "generate_ms"), [2500])
        self.assertEqual(analyze.values(agent, "signal_ms"), [])

    def test_warm_sessions_are_excluded_from_pooling(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = lambda n: [{"input": f"u{i}", "commit_ms": n} for i in range(3)]
            (folder / "session-00-agent.json").write_text(json.dumps({"completed": True, "warm": True, "units": rows(1000)}), encoding="utf-8")
            (folder / "session-01-agent.json").write_text(json.dumps({"completed": True, "warm": False, "units": rows(10)}), encoding="utf-8")
            (folder / "session-02-agent.json").write_text(json.dumps({"completed": False, "warm": False, "failure": "x", "units": []}), encoding="utf-8")
            report = analyze.analyze([folder], "agent:agent", 50, 1)
            self.assertEqual(report["pooled"]["agent"]["sessions"], 1)
            self.assertEqual(report["pooled"]["agent"]["commit_ms"]["p50"], 10.0)
            text = analyze.table(report)
            self.assertIn("FAILED: x", text)
            self.assertNotIn("| 0 | agent", text)


class Ledger(unittest.TestCase):
    def test_dist_matches_analyze(self):
        self.assertEqual(ledger.dist([1, 2, 3])["p50"], analyze.dist([1, 2, 3])["p50"])

    def test_scrub_removes_home_and_root(self):
        home = str(Path.home())
        out = ledger.scrub({"a": home + "\\x", "b": [str(ROOT) + "/y", 5]})
        self.assertNotIn(home, json.dumps(out))
        self.assertNotIn(str(ROOT), json.dumps(out))
        self.assertEqual(out["b"][1], 5)


class Environment(unittest.TestCase):
    def test_scrub_covers_backslash_forward_slash_and_posix_forms(self):
        out = env.scrub({"p": ["C:\\Users\\someone\\a", "C:/Users/someone/b", "/c/Users/someone/c", "keep"]},
                        [("C:\\Users\\someone", "<home>"), ("C:/Users/someone", "<home>"), ("/c/Users/someone", "<home>")])
        self.assertEqual(out["p"], ["<home>\\a", "<home>/b", "<home>/c", "keep"])

    def test_file_identity_of_missing_file_is_none(self):
        self.assertIsNone(env.file_identity(ROOT / "does-not-exist.bin"))


class Metrics(unittest.TestCase):
    def test_summarize_from_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.csv"
            path.write_text(",".join(metrics.COLUMNS) + "\n" + "\n".join(
                f"{i},10.0,5.0,100,200,40,{g},1.0,3800,54000,123:compute:{g}" for i, g in enumerate((0, 50, 100, 120))) + "\n", encoding="utf-8")
            s = metrics.summarize(path)
            self.assertEqual(s["samples"], 4)
            self.assertEqual(s["gpu_engine_pct"]["median"], 75.0)
            self.assertEqual(s["gpu_engine_lt5_fraction"], 0.25)
            self.assertEqual(s["gpu_engine_gt80_fraction"], 0.5)


if __name__ == "__main__":
    unittest.main()
