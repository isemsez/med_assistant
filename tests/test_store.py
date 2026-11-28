import tempfile
import unittest
from pathlib import Path

from medassistant.store import Store


class TestStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "s.db")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_create_and_list(self):
        sid = self.store.create_session("Вопрос о ХСН")
        sessions = self.store.list_sessions()
        self.assertEqual(sessions[0]["id"], sid)
        self.assertEqual(sessions[0]["title"], "Вопрос о ХСН")
        self.assertEqual(sessions[0]["n_messages"], 0)
        self.assertTrue(self.store.session_exists(sid))
        self.assertFalse(self.store.session_exists(999))

    def test_messages_roundtrip_with_appendix(self):
        sid = self.store.create_session()
        self.store.add_message(sid, "user", "вопрос")
        mid = self.store.add_message(sid, "assistant", "ответ",
                                     appendix_payload={"status": "ok",
                                                       "appendix_text": "блок"})
        msgs = self.store.get_messages(sid)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        self.assertEqual(msgs[1]["appendix"]["status"], "ok")

        self.store.set_appendix(mid, {"status": "no_disease"})
        self.assertEqual(self.store.get_messages(sid)[1]["appendix"]["status"],
                         "no_disease")

    def test_reasoning_roundtrip(self):
        sid = self.store.create_session()
        self.store.add_message(sid, "user", "вопрос")
        self.store.add_message(sid, "assistant", "ответ", reasoning="думал…")
        self.store.add_message(sid, "assistant", "без размышлений")
        msgs = self.store.get_messages(sid)
        self.assertEqual(msgs[1]["reasoning"], "думал…")
        self.assertIsNone(msgs[2]["reasoning"])

    def test_drug_map_roundtrip(self):
        # МНН matches persist on USER rows: the .sources.drug block
        # survives reloads
        sid = self.store.create_session()
        self.store.add_message(
            sid, "user", "что есть в сорбифере",
            drug_map=[{"trade": "Сорбифер Дурулес",
                       "inn": "железа сульфат + аскорбиновая кислота"}])
        self.store.add_message(sid, "assistant", "ответ")
        self.store.add_message(sid, "user", "вопрос без лекарств")
        msgs = self.store.get_messages(sid)
        self.assertEqual(msgs[0]["drug_map"],
                         [{"trade": "Сорбифер Дурулес",
                           "inn": "железа сульфат + аскорбиновая кислота"}])
        self.assertIsNone(msgs[1]["drug_map"])
        self.assertIsNone(msgs[2]["drug_map"])

    def test_session_card_pin_roundtrip(self):
        a = self.store.create_session()
        b = self.store.create_session()
        self.assertIsNone(self.store.get_session_card(a))
        self.store.set_session_card(a, "Иванов_ИИ.амбулаторная_карта.md")
        self.assertEqual(self.store.get_session_card(a),
                         "Иванов_ИИ.амбулаторная_карта.md")
        self.assertIsNone(self.store.get_session_card(b), "pin is per session")
        self.store.set_session_card(a, "Петрова_АП.амбулаторная_карта.md")
        self.assertEqual(self.store.get_session_card(a),
                         "Петрова_АП.амбулаторная_карта.md")
        self.store.set_session_card(a, None)
        self.assertIsNone(self.store.get_session_card(a))
        self.assertIsNone(self.store.get_session_card(999))

    def test_migrates_legacy_db_without_reasoning_column(self):
        import sqlite3
        p = Path(self.tmp.name) / "legacy.db"
        conn = sqlite3.connect(p)
        conn.executescript("""
            CREATE TABLE sessions (id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL);
            CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES sessions(id),
                role TEXT NOT NULL, content TEXT NOT NULL, appendix_json TEXT,
                created_at TEXT NOT NULL);
        """)
        conn.commit()
        conn.close()
        store = Store(p)  # must add the missing column, not crash
        sid = store.create_session()
        store.add_message(sid, "assistant", "ответ", reasoning="r")
        self.assertEqual(store.get_messages(sid)[0]["reasoning"], "r")
        store.close()

    def test_migrates_legacy_db_without_kind_column(self):
        import sqlite3
        p = Path(self.tmp.name) / "legacy-kind.db"
        conn = sqlite3.connect(p)
        conn.executescript("""
            CREATE TABLE sessions (id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL);
            CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES sessions(id),
                role TEXT NOT NULL, content TEXT NOT NULL, appendix_json TEXT,
                reasoning TEXT, created_at TEXT NOT NULL);
        """)
        conn.execute("INSERT INTO sessions (title, created_at, updated_at) "
                     "VALUES ('', 't', 't')")
        conn.execute("INSERT INTO messages (session_id, role, content, "
                     "created_at) VALUES (1, 'user', 'старый вопрос', 't')")
        conn.commit()
        conn.close()
        store = Store(p)
        msgs = store.get_messages(1)
        self.assertEqual(msgs[0]["kind"], "chat", "legacy rows default to chat")
        store.close()

    def test_kind_roundtrip_and_history_exclusion(self):
        sid = self.store.create_session()
        self.store.add_message(sid, "user", "q1")
        self.store.add_message(sid, "assistant", "a1")
        self.store.add_message(sid, "user", "pdf ХСН", kind="pdf")
        self.store.add_message(sid, "assistant", "Подбор pdf: «ХСН»", kind="pdf")
        self.store.add_message(sid, "user", "q2")
        h = self.store.history_window(sid, 10)
        self.assertEqual([m["content"] for m in h], ["q1", "a1", "q2"],
                         "pdf turns never enter the answerer history")
        self.assertEqual([m["kind"] for m in self.store.get_messages(sid)],
                         ["chat", "chat", "pdf", "pdf", "chat"])

    def test_last_message_skips_pdf_rows(self):
        sid = self.store.create_session()
        self.assertIsNone(self.store.last_message(sid, "assistant"))
        self.store.add_message(sid, "user", "pdf ХСН", kind="pdf")
        self.store.add_message(sid, "assistant", "Подбор pdf", kind="pdf")
        self.assertIsNone(self.store.last_message(sid, "assistant"),
                          "caption rows are not selection context")
        self.store.add_message(sid, "user", "q")
        self.store.add_message(sid, "assistant", "ответ")
        self.assertEqual(self.store.last_message(sid, "assistant"), "ответ")
        self.assertEqual(self.store.last_message(sid, "user"), "q")

    def test_history_window_order_and_limit(self):
        sid = self.store.create_session()
        for i in range(5):
            self.store.add_message(sid, "user", f"q{i}")
            self.store.add_message(sid, "assistant", f"a{i}")
        h = self.store.history_window(sid, 4)
        self.assertEqual([m["content"] for m in h], ["q3", "a3", "q4", "a4"])
        self.assertEqual(h[0]["role"], "user")

    def test_touch_title_only_when_empty(self):
        sid = self.store.create_session("")
        self.store.touch(sid, title="первый вопрос")
        self.assertEqual(self.store.list_sessions()[0]["title"], "первый вопрос")
        self.store.touch(sid, title="второй не должен попасть")
        self.assertEqual(self.store.list_sessions()[0]["title"], "первый вопрос")

    def test_new_session_titled_truncates(self):
        sid = self.store.new_session_titled("д" * 100)
        title = self.store.list_sessions()[0]["title"]
        self.assertEqual(sid, self.store.list_sessions()[0]["id"])
        self.assertLessEqual(len(title), 60)
        self.assertTrue(title.endswith("…"))

    def test_truncate_from_deletes_suffix_only(self):
        sid = self.store.create_session()
        other = self.store.create_session()
        ids = []
        for i in range(3):
            ids.append(self.store.add_message(sid, "user", f"q{i}"))
            ids.append(self.store.add_message(sid, "assistant", f"a{i}"))
        other_mid = self.store.add_message(other, "user", "other")
        self.assertEqual(self.store.truncate_from(sid, ids[2]), 4)  # q1..a2
        self.assertEqual([m["content"] for m in self.store.get_messages(sid)],
                         ["q0", "a0"])
        self.assertEqual(len(self.store.get_messages(other)), 1)
        self.assertGreater(other_mid, 0)

    def test_truncate_from_rejects_foreign_or_unknown_message(self):
        s1 = self.store.create_session()
        s2 = self.store.create_session()
        mid = self.store.add_message(s1, "user", "q")
        self.assertIsNone(self.store.truncate_from(s2, mid))
        self.assertIsNone(self.store.truncate_from(s1, 999))
        self.assertEqual(len(self.store.get_messages(s1)), 1)

    def test_delete_message_removes_exactly_one_row(self):
        # stop cleanup is an exact-id delete — a late-unwinding stopped turn
        # must never eat a newer turn's rows
        sid = self.store.create_session()
        m1 = self.store.add_message(sid, "user", "вопрос 1")
        m2 = self.store.add_message(sid, "user", "вопрос 2 (re-send)")
        self.assertTrue(self.store.delete_message(sid, m1))
        msgs = self.store.get_messages(sid)
        self.assertEqual([m["id"] for m in msgs], [m2])

    def test_delete_message_rejects_foreign_row(self):
        sid1 = self.store.create_session()
        sid2 = self.store.create_session()
        mid = self.store.add_message(sid1, "user", "чужой")
        self.assertFalse(self.store.delete_message(sid2, mid))
        self.assertEqual(len(self.store.get_messages(sid1)), 1)

    def test_truncate_all_leaves_empty_titled_session(self):
        sid = self.store.create_session("t")
        mid = self.store.add_message(sid, "user", "q")
        self.assertEqual(self.store.truncate_from(sid, mid), 1)
        self.assertEqual(self.store.get_messages(sid), [])
        row = self.store.list_sessions()[0]
        self.assertEqual(row["n_messages"], 0)
        self.assertEqual(row["title"], "t")

    def test_delete_session_removes_messages_only_own(self):
        sid = self.store.create_session("t")
        self.store.add_message(sid, "user", "q")
        other = self.store.create_session("o")
        self.store.add_message(other, "user", "keep")
        self.assertTrue(self.store.delete_session(sid))
        self.assertFalse(self.store.session_exists(sid))
        self.assertEqual([s["id"] for s in self.store.list_sessions()], [other])
        self.assertEqual(len(self.store.get_messages(other)), 1)
        self.assertFalse(self.store.delete_session(999))

    def test_persistence_across_reopen(self):
        sid = self.store.create_session("t")
        self.store.add_message(sid, "user", "вопрос")
        self.store.close()
        store2 = Store(Path(self.tmp.name) / "s.db")
        self.assertEqual(store2.list_sessions()[0]["title"], "t")
        self.assertEqual(store2.get_messages(sid)[0]["content"], "вопрос")
        store2.close()


class TestDocsMeta(unittest.TestCase):
    def test_real_docs_meta(self):
        from medassistant import config
        if not config.DOCS_META_PATH.exists():
            self.skipTest("docs_meta.json not present")
        docs = config.load_docs_meta()
        self.assertEqual(len(docs), 757)
        for cv, meta in list(docs.items())[:20]:
            self.assertTrue(meta["name"].strip())
            self.assertTrue(meta["url"].startswith("https://"))


class TestShippedSeed(unittest.TestCase):
    """data/sessions_seed.sqlite ships inside every deploy zip and becomes
    the sessions DB of a fresh install: it must open as one self-contained
    file, and every conversation, link and card it names must resolve."""

    def test_real_seed(self):
        import json
        import re
        import sqlite3
        from datetime import datetime
        from urllib.parse import unquote

        from medassistant import config
        from medassistant.audit import TS_FMT
        from medassistant.store import title_from_question

        seed = config.SESSIONS_SEED_DB
        if not seed.is_file():
            self.skipTest("sessions_seed.sqlite not present")
        docs = config.load_docs_meta()
        conn = sqlite3.connect(f"file:{seed.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            self.assertEqual(
                conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(
                conn.execute("PRAGMA journal_mode").fetchone()[0], "delete",
                "one self-contained file: the app copies it as-is")
            sessions = conn.execute("SELECT * FROM sessions ORDER BY id").fetchall()
            self.assertGreaterEqual(len(sessions), 1)
            self.assertEqual([s["id"] for s in sessions],
                             list(range(1, len(sessions) + 1)),
                             "sessions are renumbered from 1")
            # a legacy ISO timestamp would show in the chat list in another
            # format than the rows the app writes
            machine_path = re.compile(r"(?i)(?<![a-z])[a-z]:[\\/]")
            picked_all = set()
            for s in sessions:
                msgs = conn.execute(
                    "SELECT * FROM messages WHERE session_id=? ORDER BY id",
                    (s["id"],)).fetchall()
                self.assertGreaterEqual(len(msgs), 2)
                self.assertEqual(msgs[0]["role"], "user")
                self.assertEqual(s["title"], title_from_question(msgs[0]["content"]))
                stamps = [s["created_at"], s["updated_at"]] + [m["created_at"] for m in msgs]
                for t in stamps:
                    datetime.strptime(t, TS_FMT)
                self.assertLess(s["created_at"], msgs[-1]["created_at"])
                self.assertGreaterEqual(s["updated_at"], msgs[-1]["created_at"])
                if s["card_file"]:
                    self.assertTrue((config.CARD_DIR / s["card_file"]).is_file(),
                                    s["card_file"])
                for m in msgs:
                    for col in ("content", "reasoning", "appendix_json", "drug_map"):
                        text = m[col] or ""
                        self.assertIsNone(machine_path.search(text),
                                          f"{col} carries a machine path")
                        self.assertNotIn(str(Path.home()), text)
                    if not m["appendix_json"]:
                        continue
                    a = json.loads(m["appendix_json"])
                    for g in a["by_disease"]:
                        self.assertEqual(g["cache_key"],
                                         g["disease"].strip().lower().replace("ё", "е"))
                        self.assertIn(g["audience"], ("none", "child", "adult", "child,adult"))
                        self.assertFalse(g.get("cached"), "an example was judged live")
                    picked_all |= {p["code_version"] for g in a["by_disease"]
                                   for p in g["picks"]}
                    rows = ([p for g in a["by_disease"] for p in g["picks"]]
                            + a["filtered_out"])
                    for r in rows:
                        meta = docs[r["code_version"]]
                        self.assertEqual(unquote(r["url"]), "/data/pdf/" + meta["file"])
                        if config.CLINREC_DIR.is_dir():  # the PDF corpus is not in git
                            self.assertTrue(
                                (config.CLINREC_DIR / meta["file"]).is_file(),
                                r["code_version"])
            # «Мигрень» (дети + взрослые) was rubber-stamped onto грипп; on the
            # dev machine only a 👎 verdict, which is not shipped, grays it out
            self.assertFalse(picked_all & {"169_2", "295_4"},
                             "the migraine guidelines must ship filtered")
        finally:
            conn.close()


class TestBackup(unittest.TestCase):
    def test_backup_copies_and_prunes(self):
        import time

        from medassistant import store as store_mod
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "s.db"
            s = Store(db)
            sid = s.create_session()
            s.add_message(sid, "user", "вопрос")
            s.close()
            made = []
            for _ in range(3):
                made.append(store_mod.backup(db, keep=2))
                time.sleep(0.02)
            backups = sorted((Path(tmp) / "backups").glob("sessions-*.sqlite"))
            self.assertEqual(len(backups), 2, "keep=2 prunes older backups")
            self.assertIn(made[-1], backups)
            restored = Store(backups[-1])
            self.assertEqual(restored.get_messages(sid)[0]["content"], "вопрос")
            restored.close()

    def test_backup_missing_db(self):
        from medassistant import store as store_mod
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(store_mod.backup(Path(tmp) / "nope.db"))


class TestSeed(unittest.TestCase):
    def _make_seed(self, tmp):
        """A seed file: one session, one question."""
        seed = Path(tmp) / "seed.sqlite"
        s = Store(seed)
        sid = s.new_session_titled("пример вопроса")
        s.add_message(sid, "user", "пример вопроса")
        s.close()
        return seed, sid

    def test_seed_copies_when_db_missing(self):
        from medassistant import store as store_mod
        with tempfile.TemporaryDirectory() as tmp:
            seed, sid = self._make_seed(tmp)
            db = Path(tmp) / "data" / "sessions.sqlite"
            self.assertEqual(store_mod.seed_if_missing(db, seed), db)
            s = Store(db)
            self.assertEqual([x["id"] for x in s.list_sessions()], [sid])
            self.assertEqual(s.get_messages(sid)[0]["content"], "пример вопроса")
            # the examples are ordinary chats: the doctor's first session
            # continues after them
            self.assertGreater(s.create_session("вопрос врача"), sid)
            s.close()
            self.assertEqual([p.name for p in db.parent.iterdir()],
                             ["sessions.sqlite"], "no temp file is left behind")

    def test_seed_never_overwrites_existing_db(self):
        # the copy runs only when the DB file is missing: extracting a zip
        # over an installed copy leaves the physician's conversations alone
        from medassistant import store as store_mod
        with tempfile.TemporaryDirectory() as tmp:
            seed, _ = self._make_seed(tmp)
            db = Path(tmp) / "sessions.sqlite"
            s = Store(db)
            own = s.create_session("вопрос врача")
            s.close()
            self.assertIsNone(store_mod.seed_if_missing(db, seed))
            s = Store(db)
            self.assertEqual([x["id"] for x in s.list_sessions()], [own])
            s.close()

    def test_seed_missing_seed_file(self):
        # a checkout without the seed starts empty, as before
        from medassistant import store as store_mod
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "sessions.sqlite"
            self.assertIsNone(
                store_mod.seed_if_missing(db, Path(tmp) / "nope.sqlite"))
            self.assertFalse(db.exists())


if __name__ == "__main__":
    unittest.main()
