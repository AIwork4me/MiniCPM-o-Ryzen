"""M02 tooling: statistics are recomputed from unit rows, the bootstrap is reproducible, pairings
refuse a broken contract, locks are exclusive, and the environment audit never publishes a home
path. No engine, model or device is touched."""
import importlib.util
import json
import tempfile
import unittest
import unittest.mock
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
pairing = load("m02_pairing", "perf/m02/pairing.py")
locks = load("m02_locks", "perf/m02/locks.py")

A, NPU = "0x00000000_0x000116f5", "0x00000000_0x000138e4"


class Dist(unittest.TestCase):
    def test_linear_is_the_formal_quantile_and_nearest_rank_is_kept(self):
        d = analyze.dist([5, 1, 3, 2, 4])
        # linear (numpy default, R type 7): p95 of 1..5 = 4 + 0.8 * (5 - 4)
        self.assertEqual((d["n"], d["p50"], d["p95"], d["min"], d["max"], d["quantile"]), (5, 3.0, 4.8, 1.0, 5.0, "linear"))
        self.assertEqual(d["mean"], 3.0)
        self.assertEqual(d["ci95"][0] < 3.0 < d["ci95"][1], True)
        legacy = analyze.dist([5, 1, 3, 2, 4], analyze.LEGACY_QUANTILE)
        self.assertEqual((legacy["p95"], legacy["quantile"]), (5.0, "nearest_rank"))  # every result before 2027-01-02
        self.assertEqual(analyze.quantile([1, 2, 3, 4], 0.5), 2.5)
        self.assertEqual(analyze.dist([])["n"], 0)
        self.assertEqual(analyze.dist([None, "x", 7])["n"], 1)

    def test_paired_bootstrap_resamples_sessions_and_keeps_statistics_apart(self):
        unit = lambda v: {"input": "u", "commit_ms": v}
        base = [{"mode": "agent", "units": [unit(10), unit(20)]}, {"mode": "agent", "units": [unit(12), unit(24)]}]
        cand = [{"mode": "agent", "units": [unit(5), unit(10)]}, {"mode": "agent", "units": [unit(6), unit(12)]}]
        r = analyze.paired_bootstrap(base, cand, "commit_ms", 300, 3)
        self.assertEqual(r["pairs"], 2)
        self.assertEqual(r["ratio"], {"mean": 0.5, "p50": 0.5, "p90": 0.5, "p95": 0.5, "p99": 0.5})
        self.assertTrue(all(r["candidate_below_baseline"][k] for k in ("mean", "p50", "p95")))
        self.assertTrue({"mean", "p50", "p95", "p99"} <= set(r["upper95_one_sided"]))  # a bound per statistic, never the mean's for p95
        self.assertIsNone(analyze.paired_bootstrap(base, cand[:1], "commit_ms", 10, 1))  # unequal counts: no silent truncation
        # the P95 evidence is its own: candidate wins on mean, loses on the tail
        base = [{"mode": "agent", "units": [unit(100)] * 10}, {"mode": "agent", "units": [unit(100)] * 10}]
        cand = [{"mode": "agent", "units": [unit(10)] * 9 + [unit(400)]}, {"mode": "agent", "units": [unit(10)] * 9 + [unit(400)]}]
        r = analyze.paired_bootstrap(base, cand, "commit_ms", 200, 1)
        self.assertLess(r["ratio"]["mean"], 1)
        self.assertGreater(r["ratio"]["p95"], 1)

    def test_evidence_grade_never_promotes_a_dirty_or_short_comparison(self):
        self.assertEqual(analyze.evidence_level(3), "PRELIMINARY")
        self.assertEqual(analyze.evidence_level(9), "PRELIMINARY")
        self.assertEqual(analyze.evidence_level(10), "AB_10")
        self.assertEqual(analyze.evidence_level(25), "FINAL")
        self.assertEqual(analyze.evidence_level(40, valid=False), "INVALID")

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
        self.assertEqual(ledger.dist([1, 2, 3, 4])["p95"], analyze.dist([1, 2, 3, 4])["p95"])

    def test_unit_values_read_the_metrics_block(self):
        # generate_ms lives under unit.metrics; the first version of unit_values missed it (n=0 in the ledger)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "session-01-agent.json").write_text(json.dumps({"completed": True, "units": [
                {"input": "u0", "commit_ms": 5}, {"input": "u1", "commit_ms": 6, "metrics": {"generate_ms": 2500, "wall_clock_ms": 2503}}]}), encoding="utf-8")
            self.assertEqual(ledger.unit_values(folder, {"n": 1, "mode": "agent"}, "commit_ms"), [5, 6])
            self.assertEqual(ledger.unit_values(folder, {"n": 1, "mode": "agent"}, "generate_ms"), [2500])
            self.assertEqual(ledger.unit_values(folder, {"n": 1, "mode": "agent"}, "wall_clock_ms"), [2503])
            self.assertEqual(ledger.unit_values(folder, {"n": 2, "mode": "agent"}, "generate_ms"), [])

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
    def test_summarize_from_csv_and_contamination_by_adapter(self):
        row = lambda t, g, foreign, other, busy: f"{t},10.0,5.0,100,200,40,{g},1.0,3800,54000,{A},{foreign},{other},{busy}"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.csv"
            path.write_text(",".join(metrics.COLUMNS) + "\n" + "\n".join([
                row(0, 0, 0, 0, ""),
                row(1, 50, 0, 0, f"7:{A}:compute:60"),             # the engine itself: not foreign
                row(2, 100, 2, 60, f"19384:{NPU}:compute:60"),     # WorkloadsSessionHost on the NPU
                row(3, 120, 3, 0, f"51804:{A}:3d:2.4"),
            ]) + "\n", encoding="utf-8")
            s = metrics.summarize(path, engine_pid=7)
            self.assertEqual(s["samples"], 4)
            self.assertEqual(s["gpu_engine_pct"]["median"], 75.0)
            self.assertEqual(s["gpu_engine_lt5_fraction"], 0.25)
            self.assertEqual(s["gpu_engine_gt80_fraction"], 0.5)
            self.assertEqual(s["engine_adapters"], [A])
            self.assertEqual(s["foreign_same_adapter_pct"]["samples_ge_threshold"], 0)
            self.assertEqual(s["other_adapter_pct"]["samples_ge_threshold"], 1)
            self.assertEqual(s["foreign_processes"][0]["pid"], "19384")
            self.assertEqual(s["foreign_processes"][0]["same_adapter_as_engine"], False)
            self.assertTrue(s["contaminated"])  # 60% on another adapter is above the 20% bar
            path.write_text(",".join(metrics.COLUMNS) + "\n" + row(0, 90, 1.5, 0, f"51804:{A}:3d:2.4") + "\n", encoding="utf-8")
            self.assertFalse(metrics.summarize(path, engine_pid=7)["contaminated"])


class Pairing(unittest.TestCase):
    def run_folder(self, root, name, inputs, bench, completed=True, session_config=None):
        folder = root / name
        folder.mkdir()
        (folder / "inputs.json").write_text(json.dumps([{"input_id": i} for i in inputs]), encoding="utf-8")
        (folder / "identity.json").write_text(json.dumps({"input_sha256": "packet", "work": "002-speed", "reference_sha256": "ref", "bench_sha256": bench,
            "fc_bench_sha256": "fc", "command": ["llama-omni-server"], "toggles": {}, "model_sha256": "model", "exe_sha256": name,
            "src": {"head": "de250a94", "numstat_sha256": name}}), encoding="utf-8")
        (folder / "result.json").write_text(json.dumps({"sessions": [{"n": 0, "mode": "agent", "warm": True, "completed": True, "session_config": {}},
                                                                  {"n": 1, "mode": "agent", "warm": False, "completed": completed, "failure": None if completed else "boom",
                                                                   "session_config": session_config or {}}]}), encoding="utf-8")
        if completed:
            (folder / "session-01-agent.json").write_text(json.dumps({"completed": True, "warm": False, "units": []}), encoding="utf-8")
        return folder

    def test_one_binary_env_ab_allows_exactly_the_variable_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.run_folder(root, "1000-A", ["u0", "u1"], "bench1")
            b = self.run_folder(root, "2000-B", ["u0", "u1"], "bench1")
            b_id = json.loads((b / "identity.json").read_text(encoding="utf-8"))
            b_id["toggles"] = {"GGML_M02_MMVQ_OFF": "1", "OTHER": "x"}
            (b / "identity.json").write_text(json.dumps(b_id), encoding="utf-8")
            a_id = json.loads((a / "identity.json").read_text(encoding="utf-8"))
            a_id["toggles"] = {"GGML_M02_MMVQ_OFF": "0", "OTHER": "x"}
            (a / "identity.json").write_text(json.dumps(a_id), encoding="utf-8")
            strict = pairing.pair_runs([a], [b], "agent")
            self.assertFalse(strict["ok"])                                    # toggles differ -> not a pair by default
            ab = pairing.pair_runs([a], [b], "agent", "GGML_M02_MMVQ_OFF")
            self.assertTrue(ab["ok"])
            self.assertEqual(ab["variable_toggle"]["values"], {"baseline": ["0"], "candidate": ["1"]})
            b_id["toggles"] = {"GGML_M02_MMVQ_OFF": "1", "OTHER": "y"}
            (b / "identity.json").write_text(json.dumps(b_id), encoding="utf-8")
            self.assertFalse(pairing.pair_runs([a], [b], "agent", "GGML_M02_MMVQ_OFF")["ok"])   # another toggle differs -> refused
            a_id["toggles"] = {"GGML_M02_MMVQ_OFF": "1", "OTHER": "x"}
            (a / "identity.json").write_text(json.dumps(a_id), encoding="utf-8")
            self.assertFalse(pairing.pair_runs([a], [b], "agent", "GGML_M02_MMVQ_OFF")["ok"])   # declared variable does not differ

    def test_contract_must_hold_and_nothing_is_truncated_or_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.run_folder(root, "1000-A", ["u0", "u1"], "bench1")
            b = self.run_folder(root, "2000-B", ["u0", "u1"], "bench1")
            ok = pairing.pair_runs([a], [b], "agent")
            self.assertTrue(ok["ok"])
            self.assertEqual(len(ok["pairs"]), 1)
            self.assertEqual(ok["schedule"], "alternating")
            self.assertTrue(ok["pairs"][0]["id"])
            self.assertEqual(ok["variable"]["baseline"]["exe_sha256"], "1000-A")
            c = self.run_folder(root, "3000-C", ["u0", "u1"], "bench2")                      # client changed mid-comparison
            self.assertFalse(pairing.pair_runs([a], [c], "agent")["ok"])
            d = self.run_folder(root, "4000-D", ["u1", "u0"], "bench1")                      # input order changed
            self.assertFalse(pairing.pair_runs([a], [d], "agent")["ok"])
            e = self.run_folder(root, "5000-E", ["u0", "u1"], "bench1", session_config={"x": 1})  # engine config differs
            self.assertFalse(pairing.pair_runs([a], [e], "agent")["ok"])
            f = self.run_folder(root, "6000-F", ["u0", "u1"], "bench1", completed=False)     # a failed session
            r = pairing.pair_runs([a], [f], "agent")
            self.assertFalse(r["ok"])
            self.assertEqual(len(r["failed"]), 1)
            self.assertTrue(any(m.startswith("measured session count") for m in pairing.pair_runs([a, b], [c], "agent")["mismatches"]))


class IdleCheck(unittest.TestCase):
    def test_unreadable_process_table_is_busy(self):
        with unittest.mock.patch.object(locks, "_tasklist", return_value=None):
            self.assertEqual(locks.builders(), [-1])
            self.assertEqual(locks.screensavers(), ["0:process table unreadable"])
        with unittest.mock.patch.object(locks, "_tasklist", return_value=[("clang++.exe", 5), ("OLED Care Screensaver.scr", 7), ("python.exe", 9)]):
            self.assertEqual(locks.builders(), [5])
            self.assertEqual(locks.screensavers(), ["7:OLED Care Screensaver.scr"])


class Locks(unittest.TestCase):
    def test_lock_is_exclusive_and_a_dead_holder_is_stale(self):
        saved = locks.DIR
        with tempfile.TemporaryDirectory() as tmp:
            locks.DIR = Path(tmp)
            try:
                lk = locks.acquire("BENCH", "unit test")
                self.assertEqual(locks.holders()["BENCH"]["purpose"], "unit test")
                with self.assertRaises(locks.Locked):
                    locks.acquire("BENCH", "someone else", wait_s=0)
                self.assertTrue(locks.release(lk))
                self.assertEqual(locks.holders(), {})
                (locks.DIR / "BENCH.lock").write_text(json.dumps({"resource": "BENCH", "pid": 999999, "purpose": "gone"}), encoding="utf-8")
                self.assertEqual(locks.acquire("BENCH", "next", wait_s=0).name, "BENCH.lock")  # stale lock removed
            finally:
                locks.DIR = saved

    def test_cpu_lock_names_a_live_heavy_job_and_forgets_a_dead_one(self):
        saved = locks.DIR
        with tempfile.TemporaryDirectory() as tmp:
            locks.DIR = Path(tmp)
            try:
                self.assertEqual(locks.cpu_jobs(), [])
                lk = locks.acquire("CPU", "quark XINT8 half A")
                self.assertEqual([j["purpose"] for j in locks.cpu_jobs()], ["quark XINT8 half A"])
                self.assertTrue(locks.release(lk))
                (locks.DIR / "CPU.lock").write_text(json.dumps({"resource": "CPU", "pid": 999999, "purpose": "gone"}), encoding="utf-8")
                self.assertEqual(locks.cpu_jobs(), [])  # the dead holder's lock is removed, not treated as busy forever
                self.assertFalse((locks.DIR / "CPU.lock").exists())
            finally:
                locks.DIR = saved


class FunctionalOnly(unittest.TestCase):
    """A run made during a running screensaver (--functional) answers correctness questions only."""

    def test_functional_only_run_is_never_a_timing_result(self):
        compare = load("m02_compare", "perf/m02/compare_results.py")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "7-F-T02-002-agent"
            folder.mkdir()
            (folder / "load.json").write_text(json.dumps({"contaminated": False, "hot_snapshots": []}), encoding="utf-8")
            (folder / "result.json").write_text(json.dumps({"functional_only": False}), encoding="utf-8")
            self.assertFalse(compare.contaminated(folder)["any"])
            (folder / "result.json").write_text(json.dumps({"functional_only": True}), encoding="utf-8")
            verdict = compare.contaminated(folder)
            self.assertTrue(verdict["any"])
            self.assertTrue(verdict["functional_only"])


if __name__ == "__main__":
    unittest.main()
