import datetime
import json
import tempfile
import unittest
from pathlib import Path

from medassistant import stats

NOW = datetime.datetime(2026, 10, 2, 12, 0, tzinfo=datetime.timezone.utc)


def ts(minutes_ago):
    return (NOW - datetime.timedelta(minutes=minutes_ago)).isoformat()


class TestNewFormatWindow(unittest.TestCase):
    # the audit format ("2026/10/17-14:33:45" Moscow local) must round-trip
    # through _parse_ts, and legacy ISO lines still inside the rotation
    # window must mixed-parse unchanged
    KILO_DAY = datetime.datetime(2026, 10, 17, 14, 33, 45)

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = Path(self.tmp) / "audit.jsonl"

    def write(self, recs):
        self.path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8")

    def test_new_format_counts_and_window(self):
        from medassistant.audit import TS_FMT
        msk_now = datetime.datetime.now()
        self.write([
            {"ts": msk_now.strftime(TS_FMT), "stage": "question", "question": "q"},
            {"ts": (msk_now - datetime.timedelta(
                days=3)).strftime(TS_FMT), "stage": "question", "question": "old"},
        ])
        s = stats.collect(self.path, days=1)
        self.assertEqual(s["turns"], 1)
        s = stats.collect(self.path, days=None)
        self.assertEqual(s["turns"], 2)

    def test_mixed_new_and_legacy_iso(self):
        from medassistant.audit import TS_FMT
        msk_now = datetime.datetime.now()
        self.write([
            {"ts": msk_now.strftime(TS_FMT), "stage": "question", "question": "new"},
            {"ts": (datetime.datetime.now(datetime.timezone.utc)
                    - datetime.timedelta(minutes=30)).isoformat(timespec="seconds"),
             "stage": "question", "question": "legacy"},
        ])
        s = stats.collect(self.path, days=1)
        self.assertEqual(s["turns"], 2)
        self.assertEqual(stats._parse_ts({"ts": "not-a-date"}), None)
        parsed = stats._parse_ts({"ts": self.KILO_DAY.strftime(TS_FMT)})
        self.assertEqual(parsed, self.KILO_DAY)


class TestCollect(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = Path(self.tmp) / "audit.jsonl"

    def write(self, recs):
        self.path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8")

    def rec(self, minutes_ago, **kw):
        return {"ts": ts(minutes_ago), **kw}

    def test_counters_and_window(self):
        self.write([
            self.rec(60, stage="question", question="q1"),
            self.rec(59, stage="raw_answer", answer="a1", dur_s=41.0),
            self.rec(58, stage="labeler_extract", raw="{}", dur_s=2.5),
            self.rec(57, stage="diseases", diseases=["ХСН"]),
            self.rec(56, stage="search", disease="ХСН", cards=["156_2"], dur_s=1.0),
            self.rec(55, stage="picks", disease="ХСН", picks=["156_2"], auto=True),
            self.rec(54, stage="appendix_done", status="ok"),
            self.rec(10, stage="question", question="q2"),
            self.rec(9, stage="stage_stop", stop_stage="labeler_select",
                     error="no JSON"),
            self.rec(8, stage="appendix_crash", error="boom"),
            # outside a 1-day window by 8 days
            self.rec(60 * 24 * 8, stage="question", question="old"),
        ])
        s = stats.collect(self.path, days=1, now=NOW)
        self.assertEqual(s["turns"], 2)
        self.assertEqual(s["answers"], 1)
        self.assertEqual(s["appendix_status"], {"ok": 1})
        self.assertEqual(s["stage_stop"], {"labeler_select": 1})
        self.assertEqual(s["appendix_crash"], 1)
        self.assertEqual(s["picks"], {"calls": 1, "auto": 1})
        self.assertEqual(s["latency_s"]["answerer"], {"n": 1, "mean": 41.0, "max": 41.0})
        self.assertEqual(s["latency_s"]["extract"], {"n": 1, "mean": 2.5, "max": 2.5})
        self.assertEqual(s["latency_s"]["select"], {"n": 0, "mean": None, "max": None})
        self.assertEqual(len(s["last_errors"]), 2)
        self.assertEqual(s["last_errors"][0]["stage"], "appendix_crash")
        self.assertEqual(s["last_errors"][1]["stop_stage"], "labeler_select")

    def test_legacy_stage_stop_without_stop_stage(self):
        # pre-fix stage_stop records were never actually written (the old
        # duplicate-kwarg call raised TypeError), but if one ever appears it
        # must not crash aggregation
        self.write([self.rec(5, stage="stage_stop", error="x")])
        s = stats.collect(self.path, days=1, now=NOW)
        self.assertEqual(s["stage_stop"], {"?": 1})

    def test_reads_rotated_generations(self):
        old = [self.rec(60 * 24 * 3, stage="question", question="old-day3"),
               self.rec(60 * 24 * 2, stage="stage_stop", stop_stage="search",
                        error="e1")]
        new = [self.rec(30, stage="question", question="recent")]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        (self.path.parent / "audit.jsonl.2").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in old) + "\n",
            encoding="utf-8")
        (self.path.parent / "audit.jsonl.1").write_text("", encoding="utf-8")
        self.write(new)
        s = stats.collect(self.path, days=7, now=NOW)
        self.assertEqual(s["turns"], 2)
        self.assertEqual(s["stage_stop"], {"search": 1})
        self.assertEqual(s["last_errors"][0]["stop_stage"], "search")

    def test_skipped_records_counted(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        (self.path.parent / "audit.jsonl.1").write_text(
            "{broken\n" + json.dumps({"stage": "question", "ts": "not-a-date"})
            + "\n", encoding="utf-8")
        self.write([self.rec(5, stage="question", question="ok")])
        s = stats.collect(self.path, days=7, now=NOW)
        self.assertEqual(s["turns"], 1)
        self.assertEqual(s["skipped_records"], 2)

    def test_bad_lines_and_missing_file(self):
        self.path.write_text("{broken\n\n" + json.dumps(
            {"ts": ts(1), "stage": "question"}) + "\n", encoding="utf-8")
        s = stats.collect(self.path, days=1, now=NOW)
        self.assertEqual(s["turns"], 1)
        empty = stats.collect(Path(self.tmp) / "nope.jsonl", days=1, now=NOW)
        self.assertEqual(empty["turns"], 0)
        self.assertEqual(empty["last_errors"], [])

    def test_the_example_conversations_errors_come_from_their_own_log(self):
        # their log is read whole (old by design); its errors are listed
        # newest first and move no other figure
        self.write([self.rec(5, stage="question", question="q")])
        example = Path(self.tmp) / "example_audit.jsonl"
        example.write_text(
            json.dumps({"ts": "2026/12/01-13:49:06", "stage": "question",
                        "session_id": 118, "question": "old by design"},
                       ensure_ascii=False) + "\n"
            + json.dumps({"ts": "2026/12/01-13:55:00",
                          "stage": "answerer_loop_abort", "error": "recovered"},
                         ensure_ascii=False) + "\n"
            + json.dumps({"ts": "2026/12/01-13:56:33", "stage": "stage_stop",
                          "stop_stage": "labeler_select", "disease": "гипергликемия",
                          "error": "no JSON object"}, ensure_ascii=False) + "\n",
            encoding="utf-8")
        live = stats.collect(self.path, days=1, now=NOW)
        s = stats.collect(self.path, days=1, now=NOW, example_path=example)
        self.assertEqual(s["example_errors"], [{
            "ts": "2026/12/01-13:56:33", "stage": "stage_stop",
            "stop_stage": "labeler_select", "disease": "гипергликемия",
            "error": "no JSON object"}, {
            "ts": "2026/12/01-13:55:00", "stage": "answerer_loop_abort",
            "stop_stage": None, "disease": None, "error": "recovered"}])
        without = lambda d: {k: v for k, v in d.items() if k != "example_errors"}
        self.assertEqual(without(s), without(live))
        # not asked for, or not there: nothing
        self.assertEqual(live["example_errors"], [])
        self.assertEqual(stats.example_errors(Path(self.tmp) / "nope.jsonl"), [])

    def test_a_loop_is_an_error_too(self):
        # owner: «why зацикливание размышлений is not in Последние ошибки» -
        # a loop the watchdog cut is listed and counted like any other
        # failure, saved answer or not
        self.write([
            self.rec(5, stage="question", question="q"),
            self.rec(4, stage="answerer_loop_abort", error="degenerate reasoning loop: unit x3"),
            self.rec(3, stage="labeler_select_loop", disease="гипергликемия",
                     reason="cycle x3 (p=8): …", dropped=["290_2"]),
        ])
        s = stats.collect(self.path, days=1, now=NOW)
        self.assertEqual(s["loops"], {"answerer": 1, "select": 1})
        self.assertEqual([(e["stage"], e["disease"], e["error"]) for e in s["last_errors"]],
                         [("labeler_select_loop", "гипергликемия", "cycle x3 (p=8): …"),
                          ("answerer_loop_abort", None, "degenerate reasoning loop: unit x3")])


if __name__ == "__main__":
    unittest.main()


class TestParseCache(unittest.TestCase):
    # /api/stats re-parsed the WHOLE audit trail per request (30 s admin
    # refresh) — parsed records are memoized per file by (size, mtime_ns);
    # the days filter still runs per call.
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "audit.jsonl"
        stats._PARSE_CACHE.clear()
        self.addCleanup(stats._PARSE_CACHE.clear)

    def write(self, recs):
        self.path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8")

    def test_unchanged_file_parses_once(self):
        from unittest.mock import patch
        self.write([{"ts": ts(5), "stage": "question"}])
        recs, skipped = stats.read_records(self.path, days=1, now=NOW)
        self.assertEqual(len(recs), 1)
        self.assertEqual(skipped, 0)
        with patch.object(stats, "json") as json_mod:
            # the cached second read must not touch json.loads at all
            recs2, skipped2 = stats.read_records(self.path, days=1, now=NOW)
            json_mod.loads.assert_not_called()
        self.assertEqual(len(recs2), 1)
        self.assertEqual(skipped2, 0)

    def test_window_filter_still_runs_per_call(self):
        self.write([
            {"ts": ts(5), "stage": "question"},
            {"ts": ts(90), "stage": "question"},
        ])
        stats.read_records(self.path, days=1, now=NOW)
        # a wider window over the SAME unchanged file uses the cached parse
        # but re-filters: both records are inside now
        recs, _ = stats.read_records(self.path, days=2, now=NOW)
        self.assertEqual(len(recs), 2)

    def test_append_invalidates_and_reparses(self):
        from unittest.mock import patch
        self.write([{"ts": ts(5), "stage": "question"}])
        stats.read_records(self.path, days=1, now=NOW)
        self.write([
            {"ts": ts(5), "stage": "question"},
            {"not": "json"},
        ])
        recs, skipped = stats.read_records(self.path, days=1, now=NOW)
        self.assertEqual(len(recs), 1)
        self.assertEqual(skipped, 1, "the bad-JSON line is still counted")

    def test_collect_uses_the_cache(self):
        from unittest.mock import patch
        self.write([
            {"ts": ts(5), "stage": "question"},
            {"ts": ts(4), "stage": "raw_answer", "dur_s": 1.5},
        ])
        s1 = stats.collect(self.path, days=1, now=NOW)
        self.assertEqual(s1["turns"], 1)
        with patch.object(stats, "json") as json_mod:
            s2 = stats.collect(self.path, days=1, now=NOW)
            json_mod.loads.assert_not_called()
        self.assertEqual(s2["turns"], 1)
        self.assertEqual(s2["latency_s"]["answerer"]["mean"], 1.5)
