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

from medassistant import config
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
    """The five shipped conversations build into one self-contained chat list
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
                    self.assertEqual(unquote(r["url"]),
                                     "/data/pdf/" + meta["file"])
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
        # nothing but the conversations lives in the folder
        self.assertEqual(sorted(p.name for p in example_chats.DEFAULT_DIR.iterdir()),
                         [f.name for f in files])
        codes = set(config.load_docs_meta())
        for f in files:
            data = json.loads(f.read_text(encoding="utf-8"))
            example_chats.check(data, f.name, codes, config.CARD_DIR)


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


if __name__ == "__main__":
    unittest.main()
