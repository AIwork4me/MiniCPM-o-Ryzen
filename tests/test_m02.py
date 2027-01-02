"""M02 tooling: statistics are recomputed from unit rows, the bootstrap is reproducible, pairings
refuse a broken contract, locks are exclusive, and the environment audit never publishes a home
path. No engine, model or device is touched."""
import importlib.util
import json
import sys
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
    def run_folder(self, root, name, inputs, bench, completed=True, session_config=None, exe=None):
        folder = root / name
        folder.mkdir()
        (folder / "inputs.json").write_text(json.dumps([{"input_id": i} for i in inputs]), encoding="utf-8")
        (folder / "identity.json").write_text(json.dumps({"input_sha256": "packet", "work": "002-speed", "reference_sha256": "ref", "bench_sha256": bench,
            "fc_bench_sha256": "fc", "command": ["llama-omni-server"], "toggles": {}, "model_sha256": "model", "exe_sha256": exe or name,
            "src": {"head": "de250a94", "numstat_sha256": exe or name}}), encoding="utf-8")
        (folder / "result.json").write_text(json.dumps({"sessions": [{"n": 0, "mode": "agent", "warm": True, "completed": True, "session_config": {}},
                                                                  {"n": 1, "mode": "agent", "warm": False, "completed": completed, "failure": None if completed else "boom",
                                                                   "session_config": session_config or {}}]}), encoding="utf-8")
        if completed:
            (folder / "session-01-agent.json").write_text(json.dumps({"completed": True, "warm": False, "units": []}), encoding="utf-8")
        return folder

    def edit_identity(self, folder, **changes):
        path = folder / "identity.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(changes)
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_one_binary_env_ab_allows_exactly_the_variable_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.run_folder(root, "1000-A", ["u0", "u1"], "bench1", exe="same")
            b = self.run_folder(root, "2000-B", ["u0", "u1"], "bench1", exe="same")
            self.edit_identity(b, toggles={"GGML_M02_MMVQ_OFF": "1", "OTHER": "x"})
            self.edit_identity(a, toggles={"GGML_M02_MMVQ_OFF": "0", "OTHER": "x"})
            strict = pairing.pair_runs([a], [b], "agent")
            self.assertFalse(strict["ok"])                                    # toggles differ -> not a pair by default
            ab = pairing.pair_runs([a], [b], "agent", "GGML_M02_MMVQ_OFF")
            self.assertTrue(ab["ok"], ab["mismatches"])
            self.assertEqual(ab["variable_toggle"]["values"], {"baseline": [{"GGML_M02_MMVQ_OFF": "0"}], "candidate": [{"GGML_M02_MMVQ_OFF": "1"}]})
            # two keys at once (the per-module graph switch): both may differ, everything else must match
            self.edit_identity(a, toggles={"GGML_M02_MMVQ_OFF": "0", "OMNI_O5_GRAPH_LLM": "1", "OMNI_O5_GRAPH_SPEECH": "1"})
            self.edit_identity(b, toggles={"GGML_M02_MMVQ_OFF": "1", "OMNI_O5_GRAPH_LLM": "0", "OMNI_O5_GRAPH_SPEECH": "0"})
            two = pairing.pair_runs([a], [b], "agent", "OMNI_O5_GRAPH_LLM,OMNI_O5_GRAPH_SPEECH")
            self.assertFalse(two["ok"])                                   # the MMVQ key also differs -> refused
            self.edit_identity(b, toggles={"GGML_M02_MMVQ_OFF": "0", "OMNI_O5_GRAPH_LLM": "0", "OMNI_O5_GRAPH_SPEECH": "0"})
            two = pairing.pair_runs([a], [b], "agent", "OMNI_O5_GRAPH_LLM,OMNI_O5_GRAPH_SPEECH")
            self.assertTrue(two["ok"], two["mismatches"])
            self.assertEqual(two["variable_toggle"]["values"]["candidate"], [{"OMNI_O5_GRAPH_LLM": "0", "OMNI_O5_GRAPH_SPEECH": "0"}])
            self.edit_identity(b, toggles={"GGML_M02_MMVQ_OFF": "1", "OTHER": "x"})
            self.edit_identity(b, toggles={"GGML_M02_MMVQ_OFF": "1", "OTHER": "y"})
            self.assertFalse(pairing.pair_runs([a], [b], "agent", "GGML_M02_MMVQ_OFF")["ok"])   # another toggle differs -> refused
            self.assertFalse(pairing.pair_runs([a], [b], "agent", "GGGL_M02_MMVQ_OFF")["ok"])   # a key nobody set differs nowhere
            self.edit_identity(a, toggles={"GGML_M02_MMVQ_OFF": "1", "OTHER": "x"})
            self.assertFalse(pairing.pair_runs([a], [b], "agent", "GGML_M02_MMVQ_OFF")["ok"])   # declared variable does not differ
            self.edit_identity(b, toggles={"GGML_M02_MMVQ_OFF": "1", "OTHER": "x"}, exe_sha256="other", src={"head": "de250a94", "numstat_sha256": "other"})
            r = pairing.pair_runs([a], [b], "agent", "GGML_M02_MMVQ_OFF")
            self.assertFalse(r["ok"])                                          # a one-binary experiment with two binaries
            self.assertTrue(any(m.startswith("variable_toggle: a one-binary") for m in r["mismatches"]))

    def test_three_counterexamples_that_used_to_pass(self):
        """Each of these changed exactly one field and pair_runs still returned ok (0300721)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.run_folder(root, "1000-A", ["u0", "u1"], "bench1")
            b = self.run_folder(root, "2000-B", ["u0", "u1"], "bench1")
            self.assertTrue(pairing.pair_runs([a], [b], "agent")["ok"])
            self.edit_identity(b, model_sha256="another-model")                # only the model hash
            r = pairing.pair_runs([a], [b], "agent")
            self.assertFalse(r["ok"]); self.assertTrue(any(m.startswith("model_sha256") for m in r["mismatches"]))
            self.edit_identity(b, model_sha256="model", interval_ms=500)       # only the cadence
            r = pairing.pair_runs([a], [b], "agent")
            self.assertFalse(r["ok"]); self.assertTrue(any(m.startswith("interval_ms") for m in r["mismatches"]))
            self.edit_identity(b, interval_ms=None, slices=2)                  # only the visual configuration
            r = pairing.pair_runs([a], [b], "agent")
            self.assertFalse(r["ok"]); self.assertTrue(any(m.startswith("slices") for m in r["mismatches"]))
            # and the model hash is checked with no variable toggle and with one that does differ
            self.edit_identity(b, slices=None, model_sha256="another-model", toggles={"GGML_M02_MMVQ_OFF": "1"})
            self.edit_identity(a, toggles={"GGML_M02_MMVQ_OFF": "0"}, exe="same")
            self.edit_identity(b, exe="same")
            r = pairing.pair_runs([a], [b], "agent", "GGML_M02_MMVQ_OFF")
            self.assertFalse(r["ok"]); self.assertTrue(any(m.startswith("model_sha256") for m in r["mismatches"]))

    def test_missing_fingerprint_downgrades_and_runtime_mismatch_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.run_folder(root, "1000-A", ["u0", "u1"], "bench1")
            b = self.run_folder(root, "2000-B", ["u0", "u1"], "bench1")
            self.edit_identity(b, model_sha256=None)                            # older runner: kept, never promoted
            r = pairing.pair_runs([a], [b], "agent")
            self.assertTrue(r["ok"]); self.assertEqual(r["downgraded"], [b.name]); self.assertTrue(r["warnings"])
            health = lambda hip: {"phases": {"health": {"modules": [{"name": "amdhip64_7.dll", "category": "appdir", "sha256": hip},
                                                                     {"name": "llama-omni-server.exe", "category": "appdir", "sha256": "x"}]}}}
            (a / "result.json").write_text(json.dumps({**health("sdk"), "sessions": json.loads((a / "result.json").read_text(encoding="utf-8"))["sessions"]}), encoding="utf-8")
            (b / "result.json").write_text(json.dumps({**health("system32"), "sessions": json.loads((b / "result.json").read_text(encoding="utf-8"))["sessions"]}), encoding="utf-8")
            r = pairing.pair_runs([a], [b], "agent")                            # System32 amdhip64_7 slipped in on one side
            self.assertFalse(r["ok"]); self.assertTrue(any(m.startswith("runtime_digest") for m in r["mismatches"]))

    def test_short_run_and_blocked_schedule_are_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = [{"mode": "agent", "warm": True}, {"mode": "agent", "warm": False}, {"mode": "agent", "warm": False}]
            a = self.run_folder(root, "1000-A", ["u0", "u1"], "bench1")
            b = self.run_folder(root, "2000-B", ["u0", "u1"], "bench1")
            self.edit_identity(a, sessions=plan); self.edit_identity(b, sessions=plan)
            r = pairing.pair_runs([a], [b], "agent")                            # two planned, one delivered
            self.assertFalse(r["ok"]); self.assertTrue(any(m.startswith("planned measured sessions") for m in r["mismatches"]))
            self.assertEqual(r["schedule"], "blocked")                         # one process of three sessions, then the other
            c = self.run_folder(root, "3000-C", ["u0", "u1"], "bench1")
            d = self.run_folder(root, "4000-D", ["u0", "u1"], "bench1")
            r = pairing.pair_runs([a, c], [b, d], "agent")
            self.assertEqual(r["schedule"], "alternating")                     # A B A B by process start time
            self.assertEqual(r["processes"], {"baseline": 2, "candidate": 2, "sessions_per_process": {"baseline": [1, 1], "candidate": [1, 1]}})

    def test_contract_must_hold_and_nothing_is_truncated_or_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.run_folder(root, "1000-A", ["u0", "u1"], "bench1")
            b = self.run_folder(root, "2000-B", ["u0", "u1"], "bench1")
            ok = pairing.pair_runs([a], [b], "agent")
            self.assertTrue(ok["ok"])
            self.assertEqual(len(ok["pairs"]), 1)
            self.assertEqual(ok["schedule"], "blocked")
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


class UnifiedVerdict(unittest.TestCase):
    """One verdict per run from everything the runner recorded; a run that fails any check is never
    a timing result, and compare_results exits non-zero on INVALID (it used to return 0)."""

    def valid_run(self, root, name="7-T02-002-agent"):
        folder = root / name
        folder.mkdir()
        plan = [{"mode": "agent", "warm": True}, {"mode": "agent", "warm": False}]
        (folder / "identity.json").write_text(json.dumps({"sessions": plan, "gpu_busy_before": [], "exe_sha256": "x"}), encoding="utf-8")
        (folder / "result.json").write_text(json.dumps({"functional_only": False, "load_during_build": False, "stage_completed": True, "gpu_busy_after": [],
            "sessions": [{"n": 0, "mode": "agent", "warm": True, "completed": True}, {"n": 1, "mode": "agent", "warm": False, "completed": True}]}), encoding="utf-8")
        (folder / "load.json").write_text(json.dumps({"contaminated": False, "hot_snapshots": [], "monitoring_complete": True,
            "phases": {"before": True, "during": True, "after": True}}), encoding="utf-8")
        # one input, one unit, every event present, the unit's own index, no speech (so no T2W needed)
        (folder / "session-01-agent.json").write_text(json.dumps({"completed": True, "warm": False,
            "units": [{"input": "u0", "unit": 0}], "audio": [], "tools": [], "issues": [],
            "events": [[1, "response.unit.started", 0, "u0"], [2, "response.unit.committed", 0, None], [3, "response.unit.metrics", 0, "u0"]]}), encoding="utf-8")
        return folder

    def rewrite(self, path, **changes):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(changes)
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_clean_run_is_valid_and_each_defect_invalidates(self):
        compare = load("m02_compare", "perf/m02/compare_results.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self.valid_run(root)
            self.assertFalse(compare.run_verdict(folder)["any"])
            self.assertTrue(compare.contaminated(folder)["any"] is False)
            self.edit = lambda p, **c: self.rewrite(folder / p, **c)
            self.edit("result.json", functional_only=True)                       # --functional: correctness only
            self.assertTrue(compare.run_verdict(folder)["any"])
            self.assertTrue(compare.run_verdict(folder)["functional_only"])
            self.edit("result.json", functional_only=False, load_during_build=True)  # a compile overlapped
            self.assertFalse(compare.run_verdict(folder)["checks"]["no_build_overlap"])
            self.edit("result.json", load_during_build=False, stage_completed=False)  # cut short
            self.assertTrue(compare.run_verdict(folder)["any"])
            self.edit("result.json", stage_completed=True)
            self.edit("load.json", monitoring_complete=False, phases={"before": True, "during": True, "after": False})
            v = compare.run_verdict(folder)                                      # the after snapshot never existed
            self.assertTrue(v["any"]); self.assertFalse(v["checks"]["monitoring_complete"]); self.assertTrue(v["checks"]["load_clean"])
            self.edit("load.json", monitoring_complete=True, phases={"before": True, "during": True, "after": True},
                      contaminated=True, hot_snapshots=[{"pid": "51804", "pct": 9.0}])
            self.assertFalse(compare.run_verdict(folder)["checks"]["load_clean"])  # foreign load on the adapter
            self.edit("load.json", contaminated=False, hot_snapshots=[])
            data = json.loads((folder / "session-01-agent.json").read_text(encoding="utf-8"))
            data["events"] = data["events"][:2]                                  # a unit without its metrics event
            (folder / "session-01-agent.json").write_text(json.dumps(data), encoding="utf-8")
            v = compare.run_verdict(folder)
            self.assertTrue(v["any"]); self.assertFalse(v["checks"]["validate_metrics"])
            self.assertTrue(v["validate"]["sessions"][0]["errors"])              # count mismatch and a missing metrics id

    def test_invalid_exits_non_zero_even_with_force(self):
        compare = load("m02_compare", "perf/m02/compare_results.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.valid_run(root, "1000-A"); b = self.valid_run(root, "2000-B")
            for f in (a, b):
                self.rewrite(f / "identity.json", sessions=[{"mode": "agent", "warm": False}], input_sha256="p", input_ids=None, work="w",
                             reference_sha256="r", bench_sha256="c", fc_bench_sha256="f", command=["e"], toggles={}, model_sha256="m",
                             interval_ms=1000, slices=0, vendor_env={}, runtime_digest="rt", planned_measured=1)
            self.rewrite(a / "result.json", sessions=[{"n": 1, "mode": "agent", "warm": False, "completed": True}])
            self.rewrite(b / "result.json", sessions=[{"n": 1, "mode": "agent", "warm": False, "completed": True}])
            self.rewrite(b / "result.json", **{"functional_only": True})       # the candidate is a --functional run
            out = root / "r.json"
            code = self.run_compare(compare, [str(a), str(b), "--json", str(out)])
            self.assertEqual(code, 3)                                           # used to be 0 with the report saying INVALID
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["evidence"], "INVALID")
            self.rewrite(b / "result.json", functional_only=False)
            code = self.run_compare(compare, [str(a), str(b), "--json", str(out)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["evidence"], "PRELIMINARY")
            self.assertTrue(json.loads(out.read_text(encoding="utf-8"))["caps"])  # one process per side is not alternating

    @staticmethod
    def run_compare(compare, argv):
        import contextlib, io
        saved = sys.argv
        sys.argv = ["compare_results.py", *argv]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                compare.main()
            return 0
        except SystemExit as e:
            return e.code
        finally:
            sys.argv = saved


if __name__ == "__main__":
    unittest.main()
