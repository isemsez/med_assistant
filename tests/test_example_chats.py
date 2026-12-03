"""The example chats: docs/example_chats/*.json are the single source of the
chat list a fresh install opens on. The setup button writes it for a
developer (where no chat list exists yet), the zip build for the doctor's
archive."""

import importlib.util
import json
import re
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote

from medassistant import appendix, config
from medassistant.store import Store

REPO = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        name[:-3], REPO / "deploy" / "internal" / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


example_chats = load_script("example_chats.py")


def rows(path, sql, params=()):
    conn = sqlite3.connect(f"file:{Path(path).resolve().as_posix()}?mode=ro",
                           uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return [tuple(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


class TestShippedExamples(unittest.TestCase):
    """The six shipped conversations build into one self-contained chat list
    whose every reference resolves. They are copied unedited from real turns
    (owner decision: ship with faults), so nothing here judges what the
    conversations say."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "sessions.sqlite"
        _, cls.n_sessions, cls.n_messages = example_chats.build(
            example_chats.DEFAULT_DIR, cls.db, config.DOCS_META_PATH,
            config.CARD_DIR)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_one_self_contained_chat_list(self):
        self.assertEqual(rows(self.db, "PRAGMA integrity_check"), [("ok",)])
        self.assertEqual(rows(self.db, "PRAGMA journal_mode"), [("delete",)],
                         "one self-contained file: the archive ships it as is")
        sessions = rows(self.db, "SELECT * FROM sessions ORDER BY id")
        self.assertEqual(len(sessions), self.n_sessions)
        self.assertEqual([s[0] for s in sessions],
                         list(range(1, len(sessions) + 1)),
                         "sessions are renumbered from 1")
        messages = rows(self.db, "SELECT * FROM messages ORDER BY id")
        self.assertEqual([m[0] for m in messages],
                         list(range(1, len(messages) + 1)))
        self.assertEqual(len(messages), self.n_messages)

    def test_every_chat_opens_with_a_question_and_has_valid_references(self):
        docs = config.load_docs_meta()
        # the PDF corpus is a local asset, never in git (a fresh checkout has
        # none): the disk is checked only where a corpus is
        corpus = any(config.CLINREC_DIR.glob("*.pdf"))
        ts = re.compile(r"^\d{4}/\d{2}/\d{2}-\d{2}:\d{2}:\d{2}$"
                        r"|^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00$")
        sessions = rows(self.db, "SELECT * FROM sessions ORDER BY id")
        for s in sessions:
            msgs = rows(self.db, "SELECT * FROM messages WHERE session_id=? "
                                 "ORDER BY id", (s[0],))
            self.assertGreaterEqual(len(msgs), 2, s[0])
            self.assertEqual(msgs[0][2], "user", s[0])
            for t in [s[2], s[3]] + [m[8] for m in msgs]:
                self.assertIsNotNone(ts.match(t), f"odd timestamp {t!r}")
            if s[4]:
                self.assertTrue((config.CARD_DIR / s[4]).is_file(), s[4])
            for m in msgs:
                if not m[4]:
                    continue
                a = json.loads(m[4])
                for r in ([p for g in a["by_disease"] for p in g["picks"]]
                          + a["filtered_out"]):
                    meta = docs[r["code_version"]]   # every pdf is in the register
                    # the link is the one the app writes where the PDF is on
                    # disk: under the register's file name in a checkout, under
                    # the short one in an unpacked archive — a shipped chat may
                    # come from either; the server relinks both when it reads
                    self.assertIn(unquote(r["url"]), (
                        "/data/pdf/" + meta["file"],
                        "/data/pdf/" + appendix.short_pdf_name(r["code_version"])))
                    if corpus:
                        self.assertTrue(
                            (config.CLINREC_DIR / meta["file"]).is_file(),
                            r["code_version"])

    def test_the_examples_are_ordinary_chats(self):
        # the doctor's first session lands after them, in the same list
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "copy.sqlite"
            shutil.copy2(self.db, db)
            store = Store(db)
            own = store.create_session("вопрос врача")
            store.close()
            self.assertGreater(own, len(rows(self.db, "SELECT id FROM sessions")))

    def test_the_files_are_the_source(self):
        files = sorted(example_chats.DEFAULT_DIR.glob("*.json"))
        self.assertEqual(len(files), self.n_sessions)
        # nothing but the conversations lives in the folder, and the logs
        # some of them ship with, each beside its own conversation
        names = {p.name for p in example_chats.DEFAULT_DIR.iterdir()}
        self.assertEqual(names - {f.name for f in files} - {
            f.name[:-len(".json")] + example_chats.AUDIT_SUFFIX for f in files},
            set())
        codes = set(config.load_docs_meta())
        for f in files:
            data = json.loads(f.read_text(encoding="utf-8"))
            example_chats.check(data, f.name, codes, config.CARD_DIR)

    def test_the_shipped_logs_gather_into_one_file_for_admin(self):
        sidecars = sorted(example_chats.DEFAULT_DIR.glob(
            "*" + example_chats.AUDIT_SUFFIX))
        out = Path(self.tmp.name) / "example_audit.jsonl"
        _, n = example_chats.audit(example_chats.DEFAULT_DIR, out)
        lines = [line for f in sidecars
                 for line in f.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        self.assertEqual(n, len(lines))
        self.assertEqual([json.loads(line)["stage"] for line in
                          out.read_text(encoding="utf-8").splitlines()
                          if line.strip()],
                         [json.loads(line)["stage"] for line in lines])
        # every shipped log names a conversation that ships, and its errors
        # are what /admin lists
        from medassistant import stats
        errors = stats.example_errors(out)
        self.assertTrue(all(e["error"] for e in errors), errors)


class Fixture:
    """A tiny register, a card and a chat list with two conversations."""

    def __init__(self, tmp):
        self.tmp = Path(tmp)
        self.docs = self.tmp / "docs_meta.json"
        self.docs.write_text(json.dumps(
            [{"code_version": "1_1", "name": "Грипп", "url": "https://x/1",
              "file": "1_1_Грипп.pdf"},
             {"code_version": "2_1", "name": "ХСН", "url": "https://x/2",
              "file": "2_1_ХСН.pdf"}], ensure_ascii=False), encoding="utf-8")
        self.cards = self.tmp / "cards"
        self.cards.mkdir()
        (self.cards / "Тестов_ТТ.амбулаторная_карта.md").write_text(
            "## Диагнозы\n- тест", encoding="utf-8")
        self.src = self.tmp / "dev.sqlite"
        store = Store(self.src)
        sid = store.create_session("Патогенез гриппа.")
        store.add_message(sid, "user", "Патогенез гриппа.")
        store.add_message(
            sid, "assistant", "Грипп — это …", reasoning="думаю",
            appendix_payload={"by_disease": [{"disease": "грипп", "picks": [
                {"code_version": "1_1", "name": "Грипп",
                 "url": "/data/pdf/1_1_%D0%93.pdf",
                 "path": "C:\\dev\\data\\1_1_Грипп.pdf"}]}],
                "filtered_out": [], "notes": [], "appendix_text": "x",
                "status": "ok", "diseases": ["грипп"], "dropped": []})
        sid2 = store.create_session("Аспирин?")
        store.add_message(sid2, "user", "Аспирин?", drug_map=[{"trade": "Аспирин",
                                                              "inn": "ацетилсалициловая кислота"}])
        store.add_message(sid2, "assistant", "Да.")
        store.set_session_card(sid2, "Тестов_ТТ.амбулаторная_карта.md")
        store.close()

    def build(self, out, folder=None):
        return example_chats.build(folder or self.tmp / "out", out, self.docs,
                                   self.cards)


class TestBuild(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, name, data):
        folder = self.fx.tmp / "examples"
        folder.mkdir(exist_ok=True)
        (folder / name).write_text(json.dumps(data, ensure_ascii=False),
                                   encoding="utf-8")
        return folder

    def _valid(self):
        return {"title": "Пример", "created_at": "2026-10-06T15:48:41+00:00",
                "updated_at": "2026-10-06T15:51:27+00:00", "card_file": None,
                "messages": [{"role": "user", "content": "вопрос",
                              "created_at": "2026-10-06T15:49:01+00:00",
                              "kind": "chat", "drug_map": None,
                              "reasoning": None, "appendix": None}]}

    def test_nothing_to_build_from(self):
        with self.assertRaises(SystemExit):
            example_chats.build(self.fx.tmp / "empty", self.fx.tmp / "x.sqlite",
                                self.fx.docs, self.fx.cards)
        self.assertFalse((self.fx.tmp / "x.sqlite").exists())

    def test_refuses_malformed_and_dead(self):
        out = self.fx.tmp / "x.sqlite"
        bad = self._valid()
        bad["extra"] = 1
        with self.assertRaises(SystemExit):
            self.fx.build(out, self._write("01-a.json", bad))
        bad = self._valid()
        bad["messages"][0]["role"] = "assistant"
        with self.assertRaises(SystemExit):
            self.fx.build(out, self._write("01-a.json", bad))
        bad = self._valid()
        bad["card_file"] = "Нет_такой_карты.амбулаторная_карта.md"
        with self.assertRaises(SystemExit):
            self.fx.build(out, self._write("01-a.json", bad))
        bad = self._valid()
        bad["messages"].append({**bad["messages"][0], "role": "assistant",
                                "appendix": {"by_disease": [{"disease": "x", "picks": [
                                    {"code_version": "9_9", "name": "?"}]}],
                                    "filtered_out": []}})
        with self.assertRaises(SystemExit):
            self.fx.build(out, self._write("01-a.json", bad))
        self.assertFalse(out.exists(), "a refused build leaves no file")

    def test_builds_in_file_order_and_is_repeatable(self):
        example_chats.export(self.fx.src, [1, 2], self.fx.tmp / "out",
                             self.fx.docs, self.fx.cards)
        first, second = self.fx.tmp / "a.sqlite", self.fx.tmp / "b.sqlite"
        self.fx.build(first)
        self.fx.build(second)
        q = "SELECT * FROM sessions ORDER BY id"
        self.assertEqual(rows(first, q), rows(second, q))
        self.assertEqual([r[0] for r in rows(first, q)], [1, 2])
        self.assertEqual(second.read_bytes(), first.read_bytes(),
                         "the same source gives the same file")
        self.assertFalse(first.with_name("a.sqlite.tmp").exists())


class TestExport(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self._tmp.name)
        self.out = self.fx.tmp / "examples"

    def tearDown(self):
        self._tmp.cleanup()

    def test_round_trip_is_verbatim(self):
        written = example_chats.export(self.fx.src, [1, 2], self.out,
                                       self.fx.docs, self.fx.cards)
        self.assertEqual([p.name for p, _ in written],
                         ["01-патогенез_гриппа.json", "02-аспирин.json"])
        self.assertEqual(json.loads((self.out / "01-патогенез_гриппа.json")
                                    .read_text(encoding="utf-8"))["messages"][1]
                         ["appendix"]["by_disease"][0]["picks"][0]["path"],
                         "C:\\dev\\data\\1_1_Грипп.pdf")
        built = self.fx.tmp / "rebuilt.sqlite"
        example_chats.build(self.out, built, self.fx.docs, self.fx.cards)
        for sql in ("SELECT * FROM sessions ORDER BY id",
                    "SELECT * FROM messages ORDER BY id"):
            self.assertEqual(rows(built, sql), rows(self.fx.src, sql))

    def test_the_ids_give_the_order(self):
        # --ids names the conversations oldest first; the files and the
        # rebuilt chat list follow that order
        example_chats.export(self.fx.src, [2, 1], self.out, self.fx.docs,
                             self.fx.cards)
        self.assertEqual([p.name for p in self.out.iterdir()],
                         ["01-аспирин.json", "02-патогенез_гриппа.json"])
        built = self.fx.tmp / "rebuilt.sqlite"
        example_chats.build(self.out, built, self.fx.docs, self.fx.cards)
        self.assertEqual([r[1] for r in rows(built, "SELECT * FROM sessions ORDER BY id")],
                         ["Аспирин?", "Патогенез гриппа."])
        self.assertEqual(rows(built, "SELECT card_file FROM sessions ORDER BY id"),
                         [("Тестов_ТТ.амбулаторная_карта.md",), (None,)])

    def test_a_dropped_conversation_does_not_linger(self):
        self.out.mkdir()
        (self.out / "99-stale.json").write_text("{}", encoding="utf-8")
        example_chats.export(self.fx.src, [1], self.out, self.fx.docs, self.fx.cards)
        self.assertEqual([p.name for p in self.out.iterdir()],
                         ["01-патогенез_гриппа.json"])

    def test_unknown_id_and_dead_reference_are_refused(self):
        with self.assertRaises(SystemExit):
            example_chats.export(self.fx.src, [7], self.out, self.fx.docs,
                                 self.fx.cards)
        self.assertEqual(list(self.out.glob("*.json")), [],
                         "nothing is written on a refusal")
        # a pinned card that no longer exists
        (self.fx.cards / "Тестов_ТТ.амбулаторная_карта.md").unlink()
        with self.assertRaises(SystemExit):
            example_chats.export(self.fx.src, [2], self.out, self.fx.docs,
                                 self.fx.cards)
        self.assertEqual(list(self.out.glob("*.json")), [])

    def test_slug(self):
        self.assertEqual(example_chats._slug("Патогенез гриппа."), "патогенез_гриппа")
        self.assertEqual(example_chats._slug("Не размышляй, ответь коротко!\n"
                                              "Что такое аспирин?"),
                         "не_размышляй_ответь_коротко_что_такое_аспирин")
        self.assertEqual(example_chats._slug("..."), "chat")


def trail(*stages, path):
    """An audit trail of (stage, session id or None) records, one a minute."""
    Path(path).write_text("".join(json.dumps({
        "ts": f"2026/12/01-{13 + i // 60:02d}:{i % 60:02d}:00", "stage": stage,
        **({"session_id": sid} if sid is not None else {})}) + "\n"
        for i, (stage, sid) in enumerate(stages)), encoding="utf-8")
    return Path(path)


def stages(path):
    return [json.loads(line)["stage"] for line
            in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def records(*stages, path):
    """Parsed records of a trail written by trail()."""
    trail(*stages, path=path)
    return [json.loads(line) for line
            in Path(path).read_text(encoding="utf-8").splitlines()]


def questions_stand_apart(text):
    """Every question record has a blank line before it, as in the audit
    trail (the file opens with that blank line)."""
    lines = text.split("\n")
    return all(i == 0 or lines[i - 1] == "" for i, line in enumerate(lines)
               if line.startswith('{"ts"') and json.loads(line)["stage"] == "question")


class TestExportedLogs(unittest.TestCase):
    """A conversation the audit trail still knows leaves with its logs: the
    records of its turns, verbatim, beside its file."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self._tmp.name)
        self.out = self.fx.tmp / "examples"
        self.log = self.fx.tmp / "audit.jsonl"

    def tearDown(self):
        self._tmp.cleanup()

    def export(self, ids):
        return example_chats.export(self.fx.src, ids, self.out, self.fx.docs,
                                    self.fx.cards, self.log)

    def test_the_turns_records_including_the_unmarked_ones(self):
        # a rewound first attempt whose appendix stopped, then the kept one;
        # another conversation's turn and a record outside every turn
        trail(("question", 1), ("answerer_loop_abort", None), ("raw_answer", 1),
              ("labeler_select_invalid", None), ("stage_stop", 1), ("rewind", 1),
              ("question", 1), ("raw_answer", 1), ("labeler_select", None),
              ("labeler_select_loop", None), ("picks", 1), ("appendix_done", 1),
              ("backup_failed", None),
              ("question", 9), ("raw_answer", 9), ("appendix_done", 9),
              path=self.log)
        self.export([1, 2])
        self.assertEqual([p.name for p in self.out.iterdir()],
                         ["01-патогенез_гриппа.audit.jsonl", "01-патогенез_гриппа.json",
                          "02-аспирин.json"],
                         "a conversation the trail never knew ships without logs")
        sidecar = self.out / "01-патогенез_гриппа.audit.jsonl"
        self.assertEqual(stages(sidecar), [
            "question", "answerer_loop_abort", "raw_answer", "labeler_select_invalid",
            "stage_stop", "rewind", "question", "raw_answer", "labeler_select",
            "labeler_select_loop", "picks", "appendix_done"])
        text = sidecar.read_text(encoding="utf-8")
        self.assertTrue(questions_stand_apart(text))
        self.assertNotIn("\r", text)
        live = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([json.loads(line) for line in text.splitlines() if line.strip()],
                         live[:12], "verbatim, the record as it was written")
        # the chat itself is untouched by the logs
        self.assertEqual(json.loads((self.out / "01-патогенез_гриппа.json")
                                    .read_text(encoding="utf-8"))["messages"][0]["content"],
                         "Патогенез гриппа.")

    def test_while_turns_overlap_an_unmarked_record_goes_to_the_newer(self):
        overlap = (("question", 1), ("question", 9), ("labeler_select", None),
                   ("appendix_done", 9), ("labeler_select", None),
                   ("appendix_done", 1))
        for sid, expected in ((1, ["question", "labeler_select", "appendix_done"]),
                              (9, ["question", "labeler_select", "appendix_done"])):
            with self.subTest(session=sid):
                self.assertEqual(
                    [r["stage"] for r in example_chats.session_records(
                        records(*overlap, path=self.log), sid)], expected)
        # a turn that never ended (a crash) stays under the newer ones
        crashed = (("question", 1), ("question", 9), ("labeler_select", None),
                   ("appendix_done", 9))
        self.assertEqual(
            [r["stage"] for r in example_chats.session_records(
                records(*crashed, path=self.log), 1)], ["question"])
        # what the server writes outside every turn is nobody's, even over a
        # turn that never ended
        orphan = (("question", 1), ("backup_failed", None), ("select_cache_reset", None))
        self.assertEqual(
            [r["stage"] for r in example_chats.session_records(
                records(*orphan, path=self.log), 1)], ["question"])

    def test_without_a_trail_nothing_is_written_and_a_stale_log_goes(self):
        (self.out / "examples").mkdir(parents=True)
        (self.out / "examples" / "01-stale.audit.jsonl").write_text("{}\n", encoding="utf-8")
        example_chats.export(self.fx.src, [1], self.out / "examples", self.fx.docs,
                             self.fx.cards, self.fx.tmp / "no-such-log.jsonl")
        self.assertEqual([p.name for p in (self.out / "examples").iterdir()],
                         ["01-патогенез_гриппа.json"])


class TestAudit(unittest.TestCase):
    """`audit` (and `build --audit-out`) gather the shipped logs into the one
    file /admin reads."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self._tmp.name)
        self.folder = self.fx.tmp / "examples"

    def tearDown(self):
        self._tmp.cleanup()

    def _chat(self, name):
        self.folder.mkdir(exist_ok=True)
        (self.folder / name).write_text(json.dumps({
            "title": "Пример", "created_at": "2026-10-06T15:48:41+00:00",
            "updated_at": "2026-10-06T15:51:27+00:00", "card_file": None,
            "messages": [{"role": "user", "content": "вопрос",
                          "created_at": "2026-10-06T15:49:01+00:00", "kind": "chat",
                          "drug_map": None, "reasoning": None, "appendix": None}]}),
            encoding="utf-8")
        return self.folder / name

    def test_gathers_the_shipped_logs_in_file_order(self):
        for name, sids in (("01-a.json", (1, 1)), ("02-b.json", (2,))):
            self._chat(name)
            trail(*[("question", sid) for sid in sids] + [("stage_stop", sids[-1])],
                 path=self.folder / (name[:-len(".json")] + example_chats.AUDIT_SUFFIX))
        out = self.fx.tmp / "example_audit.jsonl"
        _, n = example_chats.audit(self.folder, out)
        self.assertEqual(n, 5)
        text = out.read_text(encoding="utf-8")
        self.assertEqual([json.loads(line)["session_id"] for line in text.splitlines() if line.strip()],
                         [1, 1, 1, 2, 2])
        self.assertTrue(questions_stand_apart(text))

    def test_no_shipped_log_no_file(self):
        self._chat("01-a.json")
        out = self.fx.tmp / "example_audit.jsonl"
        out.write_text("stale\n", encoding="utf-8")
        self.assertEqual(example_chats.audit(self.folder, out), (out, 0))
        self.assertFalse(out.exists())

    def test_build_writes_the_chat_list_and_the_one_log(self):
        self._chat("01-a.json")
        trail(("question", 1), ("raw_answer", 1), ("appendix_done", 1),
              path=self.folder / "01-a.audit.jsonl")
        db, log = self.fx.tmp / "list.sqlite", self.fx.tmp / "example_audit.jsonl"
        example_chats.build(self.folder, db, self.fx.docs, self.fx.cards, log)
        self.assertEqual(stages(log), ["question", "raw_answer", "appendix_done"])
        self.assertEqual(rows(db, "SELECT id, title FROM sessions"), [(1, "Пример")])

    def test_a_bad_shipped_log_stops_the_build_before_the_chat_list(self):
        self._chat("01-a.json")
        (self.folder / "01-a.audit.jsonl").write_text("{not json\n", encoding="utf-8")
        db, log = self.fx.tmp / "list.sqlite", self.fx.tmp / "example_audit.jsonl"
        with self.assertRaises(ValueError):
            example_chats.build(self.folder, db, self.fx.docs, self.fx.cards, log)
        self.assertFalse(db.exists())


if __name__ == "__main__":
    unittest.main()
