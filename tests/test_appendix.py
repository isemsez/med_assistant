import tempfile
import unittest
from pathlib import Path
from urllib.parse import quote

from medassistant import appendix

DOCS = {
    "1_1": {"name": "Грипп", "url": "https://x/1", "file": "1_1_Грипп.pdf"},
    "2_1": {"name": "ХСН", "url": "https://x/2", "file": "2_1_ХСН.pdf"},
    "3_1": {"name": "Сахарный диабет: ретинопатия", "url": "https://x/3",
            "file": "3_1_Сахарный диабет ретинопатия.pdf"},
    "4_1": {"name": "Старая запись", "url": "https://x/4"},
    "5_1": {"name": "Головная боль напряжения", "url": "https://x/5",
            "file": "5_1_Головная боль напряжения.pdf", "age": "Дети"},
    "6_1": {"name": "Мигрень", "url": "https://x/6",
            "file": "6_1_Мигрень.pdf", "age": "Взрослые"},
}


class TestFileTitle(unittest.TestCase):
    def test_strips_prefix_and_extension(self):
        self.assertEqual(
            appendix.file_title("3_1_Сахарный диабет ретинопатия.pdf", "3_1"),
            "Сахарный диабет ретинопатия")

    def test_stem_without_known_prefix(self):
        self.assertEqual(appendix.file_title("имя.pdf", "7_1"), "имя")


class TestResolvePicks(unittest.TestCase):
    def test_resolves_in_order_without_dir(self):
        picks = appendix.resolve_picks(["2_1", "1_1"], DOCS)
        self.assertEqual([p["code_version"] for p in picks], ["2_1", "1_1"])
        self.assertEqual(picks[0]["name"], "ХСН")
        self.assertEqual(picks[0]["url"],
                         "/data/pdf/" + quote("2_1_ХСН.pdf"))
        self.assertNotIn("path", picks[0])

    def test_name_comes_from_file_not_meta(self):
        picks = appendix.resolve_picks(["3_1"], DOCS)
        self.assertEqual(picks[0]["name"], "Сахарный диабет ретинопатия")

    def test_row_without_file_falls_back_to_meta(self):
        self.assertEqual(appendix.resolve_picks(["4_1"], DOCS),
                         [{"code_version": "4_1", "name": "Старая запись",
                           "url": "https://x/4"}])

    def test_unknown_dropped(self):
        self.assertEqual(appendix.resolve_picks(["nope"], DOCS), [])

    def test_empty(self):
        self.assertEqual(appendix.resolve_picks([], DOCS), [])

    def test_dir_adds_path_or_the_register_link(self):
        # the link follows the machine: a PDF on disk is served locally, a
        # missing one links to the Ministry's copy (owner decision: a
        # developer's checkout does not download the corpus)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "2_1_ХСН.pdf").write_bytes(b"")
            found, missing = appendix.resolve_picks(["2_1", "1_1"], DOCS, root)
            self.assertEqual(found["path"], str(root / "2_1_ХСН.pdf"))
            self.assertEqual(found["url"],
                             "/data/pdf/" + quote("2_1_ХСН.pdf"))
            self.assertEqual(missing["url"], "https://x/1")
            self.assertNotIn("path", missing)
            self.assertEqual(missing["name"], "Грипп")

    def test_nothing_to_link_to_is_dropped(self):
        docs = {"9_1": {"name": "Без ссылки", "url": "", "file": "9_1.pdf"}}
        self.assertEqual(appendix.resolve_picks(["9_1"], docs, Path("nowhere")), [])
        # without a corpus folder there is no disk access: the local link shape
        self.assertEqual(appendix.resolve_picks(["9_1"], docs),
                         [{"code_version": "9_1", "name": "9_1",
                           "url": "/data/pdf/9_1.pdf"}])

    def test_age_rides_on_the_pick(self):
        # same-NAME adult/pediatric register pairs (owner catch) — the
        # audience must travel with the pick so the renderer can mark it;
        # rows without age (old payloads/fakes) stay bare
        kids = appendix.resolve_picks(["5_1"], DOCS)[0]
        self.assertEqual(kids["age"], "Дети")
        self.assertNotIn("age", appendix.resolve_picks(["2_1"], DOCS)[0])

    def test_pdf_under_the_short_name_links_locally(self):
        # an install from the deploy archive: the PDFs are <code_version>.pdf
        # (owner decision: Windows Explorer refuses an archive in which one
        # entry name reaches 260 bytes, which Ministry names reach). The
        # title shown to the doctor still comes from the register's name.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "1_1.pdf").write_bytes(b"")
            pick = appendix.resolve_picks(["1_1"], DOCS, tmp)[0]
            self.assertEqual(pick["url"], "/data/pdf/1_1.pdf")
            self.assertEqual(pick["path"], str(Path(tmp) / "1_1.pdf"))
            self.assertEqual(pick["name"], "Грипп")

    def test_the_register_name_wins_over_the_short_one(self):
        # a checkout that also holds a short-named copy links the register's
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "2_1_ХСН.pdf").write_bytes(b"")
            (Path(tmp) / "2_1.pdf").write_bytes(b"")
            pick = appendix.resolve_picks(["2_1"], DOCS, tmp)[0]
            self.assertEqual(pick["path"], str(Path(tmp) / "2_1_ХСН.pdf"))

    def test_neither_name_on_disk_links_to_the_register(self):
        with tempfile.TemporaryDirectory() as tmp:
            pick = appendix.resolve_picks(["3_1"], DOCS, tmp)[0]
            self.assertEqual(pick["url"], "https://x/3")
            self.assertNotIn("path", pick)

    def test_row_without_file_never_looks_for_the_short_name(self):
        # nothing was ever downloaded for such a row: the register link
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "4_1.pdf").write_bytes(b"")
            pick = appendix.resolve_picks(["4_1"], DOCS, tmp)[0]
            self.assertEqual(pick["url"], "https://x/4")
            self.assertNotIn("path", pick)


class TestShortPdfName(unittest.TestCase):
    def test_plain_id(self):
        self.assertEqual(appendix.short_pdf_name("129_3"), "129_3.pdf")

    def test_anything_that_is_not_a_plain_file_name_gives_none(self):
        # the name is built into a path and a URL: only an id that is one
        for bad in ("", None, "../x", "a/b", "1 2", "1_1.pdf", ".", 7):
            self.assertIsNone(appendix.short_pdf_name(bad), bad)

    def test_every_real_guideline_gets_one(self):
        # the archive names each guideline's PDF this way
        import json
        rows = json.loads((Path(__file__).resolve().parents[1] / "data" / "docs_meta.json")
                          .read_text(encoding="utf-8"))
        names = [appendix.short_pdf_name(row["code_version"]) for row in rows]
        self.assertTrue(rows)
        self.assertNotIn(None, names)
        self.assertEqual(len(set(names)), len(names))


class TestRelink(unittest.TestCase):
    """A stored appendix is relinked for the machine that reads it: the
    example chats and older turns carry the links of where they were made."""

    def _payload(self):
        return {
            "by_disease": [{"disease": "грипп", "picks": [
                {"code_version": "1_1", "name": "Грипп", "url": "/data/pdf/old",
                 "path": r"D:\elsewhere\1_1_Грипп.pdf"}]}],
            "filtered_out": [
                {"code_version": "2_1", "name": "ХСН", "url": "/data/pdf/old2"},
                {"code_version": "ghost", "name": "ghost", "url": "/data/pdf/g"}],
        }

    def test_pdf_on_disk_links_locally(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "1_1_Грипп.pdf").write_bytes(b"")
            (Path(tmp) / "2_1_ХСН.pdf").write_bytes(b"")
            p = appendix.relink(self._payload(), DOCS, tmp)
        pick = p["by_disease"][0]["picks"][0]
        self.assertEqual(pick["url"], "/data/pdf/" + quote("1_1_Грипп.pdf"))
        self.assertEqual(pick["path"], str(Path(tmp) / "1_1_Грипп.pdf"))
        self.assertEqual(p["filtered_out"][0]["url"],
                         "/data/pdf/" + quote("2_1_ХСН.pdf"))

    def test_pdf_missing_links_to_the_register(self):
        p = appendix.relink(self._payload(), DOCS, Path("nowhere"))
        pick = p["by_disease"][0]["picks"][0]
        self.assertEqual(pick["url"], "https://x/1")
        self.assertNotIn("path", pick, "a path of another machine must not survive")
        self.assertEqual(pick["name"], "Грипп", "names stay as stored")
        self.assertEqual(p["filtered_out"][0]["url"], "https://x/2")
        # a row the register does not know is left exactly as stored
        self.assertEqual(p["filtered_out"][1]["url"], "/data/pdf/g")

    def test_pdf_under_the_short_name_links_locally(self):
        # the archive's chat list is read on the doctor's machine, where the
        # PDFs carry their short names
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "1_1.pdf").write_bytes(b"")
            (Path(tmp) / "2_1.pdf").write_bytes(b"")
            p = appendix.relink(self._payload(), DOCS, tmp)
            pick = p["by_disease"][0]["picks"][0]
            self.assertEqual(pick["url"], "/data/pdf/1_1.pdf")
            self.assertEqual(pick["path"], str(Path(tmp) / "1_1.pdf"))
            self.assertEqual(pick["name"], "Грипп", "names stay as stored")
            self.assertEqual(p["filtered_out"][0]["url"], "/data/pdf/2_1.pdf")


class TestRenderAppendix(unittest.TestCase):
    def test_pediatric_pick_marked(self):
        text = appendix.render_appendix([{
            "disease": "головная боль",
            "picks": [{"code_version": "5_1", "name": "Головная боль "
                      "напряжения", "url": "u", "age": "Дети"}],
        }])
        self.assertIn("«Головная боль напряжения» (5_1, дети): u", text)

    def test_adult_and_mixed_picks_unmarked(self):
        text = appendix.render_appendix([{
            "disease": "мигрень",
            "picks": [{"code_version": "6_1", "name": "Мигрень", "url": "u",
                       "age": "Взрослые"},
                      {"code_version": "7_1", "name": "Астма", "url": "u",
                       "age": "Взрослые, дети"}],
        }])
        self.assertIn("«Мигрень» (6_1): u", text)
        self.assertIn("«Астма» (7_1): u", text)
        self.assertNotIn("дети", text.replace("Астма", ""))

    def test_prefers_local_path_over_url(self):
        text = appendix.render_appendix([{
            "disease": "хроническая сердечная недостаточность",
            "picks": [{"code_version": "2_1", "name": "ХСН",
                       "url": "/data/pdf/2_1_%D0%A5.pdf",
                       "path": r"C:\pdf\2_1_ХСН.pdf"}],
        }])
        self.assertIn("«ХСН» (2_1): C:\\pdf\\2_1_ХСН.pdf", text)
        self.assertNotIn("/data/pdf", text)
        self.assertNotIn("«хроническая", text.replace("Клинические", ""))

    def test_falls_back_to_url_without_path(self):
        text = appendix.render_appendix([{
            "disease": "А",
            "picks": [{"code_version": "2_1", "name": "ХСН",
                       "url": "/data/pdf/2_1_%D0%A5.pdf"}],
        }])
        self.assertIn("«ХСН» (2_1): /data/pdf/2_1_%D0%A5.pdf", text)

    def test_multi_disease_headers(self):
        text = appendix.render_appendix([
            {"disease": "А", "picks": [{"code_version": "1_1", "name": "Грипп",
                                        "url": "u1"}]},
            {"disease": "Б", "picks": [{"code_version": "2_1", "name": "ХСН",
                                        "url": "u2"}]},
        ])
        self.assertIn("«А»:", text)
        self.assertIn("«Б»:", text)

    def test_none_when_no_picks(self):
        self.assertIsNone(appendix.render_appendix([{"disease": "А", "picks": []}]))
        self.assertIsNone(appendix.render_appendix([]))


class TestFilteredOut(unittest.TestCase):
    @staticmethod
    def _c(cv):
        return {"code_version": cv, "name": cv, "url": f"/data/pdf/{cv}.pdf"}

    def test_picked_anywhere_is_verified(self):
        by_disease = [{"disease": "А", "picks": [self._c("2_1")]}]
        cands = [("А", [self._c("2_1"), self._c("1_1")]),
                 ("Б", [self._c("2_1"), self._c("3_1")])]
        out = appendix.filtered_out(by_disease, cands)
        self.assertEqual([(c["code_version"], c["disease"]) for c in out],
                         [("1_1", "А"), ("3_1", "Б")])

    def test_dedup_across_diseases(self):
        out = appendix.filtered_out(
            [], [("А", [self._c("1_1")]), ("Б", [self._c("1_1")])])
        self.assertEqual([(c["code_version"], c["disease"]) for c in out],
                         [("1_1", "А")])

    def test_empty(self):
        self.assertEqual(appendix.filtered_out([], []), [])


class TestNotes(unittest.TestCase):
    def test_note_constants(self):
        for note in (appendix.NOTE_EXTRACT_ERROR, appendix.NOTE_NO_DISEASE,
                     appendix.NOTE_SEARCH_ERROR, appendix.NOTE_SELECT_ERROR):
            self.assertTrue(note.strip().endswith((".", "!")) or note.strip())


if __name__ == "__main__":
    unittest.main()


class TestFilteredOutCacheKey(unittest.TestCase):
    # rows ship the server's verdict-key form so the client does not
    # re-implement norm_disease
    def test_cache_key_normalized(self):
        cands = [("ХСН Ёлка", [{"code_version": "1_1", "name": "n",
                                "url": "/x"}])]
        out = appendix.filtered_out([], cands)
        self.assertEqual(out[0]["cache_key"], "хсн елка")
