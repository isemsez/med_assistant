"""Server API/SSE integration tests: fully offline.

config caches paths at import time, so this module reloads config+server with
env overrides pointing SESSIONS_DB/AUDIT_LOG/CLINREC_DIR at a temp dir, and
patches load_pipeline with a fake — no real data assets or endpoints loaded.
"""

import importlib
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote

from fastapi.testclient import TestClient

from medassistant import llm

PDF_FILE = "777_1_Тестовая рекомендация.pdf"
DOCS = {"777_1": {"code_version": "777_1", "name": "Тестовая рекомендация",
                  "url": "https://x/1", "file": PDF_FILE}}
TMP = None
srv = None


def setUpModule():
    global TMP, srv
    TMP = Path(tempfile.mkdtemp())
    (TMP / "pdf").mkdir()
    (TMP / "pdf" / PDF_FILE).write_bytes(b"%PDF-1.4 test")
    # docs_meta + index fixtures so /api/health stays fully offline
    (TMP / "docs_meta.json").write_text(
        json.dumps([{"code_version": "777_1", "name": "Тестовая рекомендация",
                     "url": "https://x/1", "file": PDF_FILE}], ensure_ascii=False),
        encoding="utf-8")
    index_dir = TMP / "index"
    index_dir.mkdir()
    docs = DOCS
    from medassistant import gindex
    (index_dir / "meta.json").write_text(
        json.dumps({"dim": 4, "rows": [{"code_version": "777_1",
                                        "name": "Тестовая рекомендация",
                                        "text": "тест"}],
                    "docs_meta_sha1": gindex.docs_hash(docs),
                    "docs_meta_count": 1}, ensure_ascii=False),
        encoding="utf-8")
    os.environ["SESSIONS_DB"] = str(TMP / "sessions.sqlite")
    os.environ["AUDIT_LOG"] = str(TMP / "audit.jsonl")
    # the shipped examples' log: absent unless a test writes it
    os.environ["EXAMPLE_AUDIT"] = str(TMP / "example_audit.jsonl")
    os.environ["CLINREC_DIR"] = str(TMP / "pdf")
    os.environ["DOCS_META"] = str(TMP / "docs_meta.json")
    os.environ["INDEX_DIR"] = str(index_dir)
    # no drugs.sqlite in TMP: the МНН lookup starts disabled (None) — tests
    # that want it set app.state.drugmap explicitly
    os.environ["DRUGS_DB"] = str(TMP / "no-drugs.sqlite")
    cards_dir = TMP / "cards"
    cards_dir.mkdir()
    (cards_dir / "Тестов_ТТ.амбулаторная_карта.md").write_text(
        "## Диагнозы\n- тест", encoding="utf-8")
    os.environ["CARD_DIR"] = str(cards_dir)
    import medassistant.config
    # reload BEFORE the first server import: at import time the server reads
    # the cached config (it mounts /data/pdf where the corpus folder exists)
    importlib.reload(medassistant.config)
    import medassistant.server
    importlib.reload(medassistant.server)
    srv = medassistant.server


def tearDownModule():
    for k in ("SESSIONS_DB", "AUDIT_LOG", "EXAMPLE_AUDIT", "CLINREC_DIR",
              "DOCS_META", "INDEX_DIR", "CARD_DIR", "DRUGS_DB"):
        os.environ.pop(k, None)
    import medassistant.config
    importlib.reload(medassistant.config)
    import medassistant.server
    importlib.reload(medassistant.server)
    shutil.rmtree(TMP, ignore_errors=True)


def parse_sse(text):
    """'event: x\\ndata: {...}\\n\\n...' -> [(event, data_dict), ...]."""
    out = []
    for block in text.split("\n\n"):
        event, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if event is not None:
            out.append((event, data))
    return out


class FakePipe:
    """Stands in for the pipeline: two recordable generators."""

    def __init__(self, answer_events=None, appendix_events=None,
                 appendix_error=None):
        self.answer_events = answer_events or [
            {"type": "reasoning", "text": "размышление"},
            {"type": "content", "text": "Ответ про ХСН."},
        ]
        self.appendix_events = appendix_events
        self.appendix_error = appendix_error
        self.calls = []
        self.select_cache = None  # pair-verdict cache (TestVerdicts fills it)
        self.docs = DOCS  # the register stored pdf links are relinked with
        # "events" (default) | "endless" (streams forever; the server's stop
        # flag breaks the loop) | "cancel_sim" (waits for the flag, then
        # raises LLMCancelled — the instant-drop path)
        self.answer_mode = "events"
        self.answer_yields = 0  # events yielded by the endless stream so far

    def stream_answer(self, question, history=None, card=None, drug=None,
                      cancel=None):
        self.calls.append(("stream", question, list(history or []), card, drug))
        if isinstance(self.answer_events, Exception):
            raise self.answer_events
        if self.answer_mode == "endless":
            while True:
                self.answer_yields += 1
                yield {"type": "reasoning", "text": "мысль "}
                time.sleep(0.005)
        if self.answer_mode == "cancel_sim":
            self.answer_yields += 1
            yield {"type": "reasoning", "text": "мысль"}
            while cancel is None or not cancel.is_set():
                time.sleep(0.005)
            raise llm.LLMCancelled("cancelled by user")
        yield from self.answer_events

    def iter_appendix(self, question, raw_answer, session_id=None, manual=False):
        from medassistant.pipeline import AppendixResult
        self.calls.append(("appendix", question, raw_answer, {"manual": manual}))
        if self.appendix_error is not None:
            raise self.appendix_error
        result = AppendixResult(
            "ok", diseases=["ХСН"],
            by_disease=[{"disease": "ХСН",
                         "picks": [{"code_version": "777_1", "name": "Тестовая рекомендация",
                                    "url": "/data/pdf/" + quote(PDF_FILE)}],
                         "auto_pick": False}],
            appendix_text="Клинические рекомендации Минздрава России (для проверки):")
        yield {"stage": "extract"}
        yield {"stage": "search", "disease": "ХСН"}
        yield {"stage": "done", "result": result}


def make_client(pipe):
    """Entered TestClient (startup ran) + its context manager for teardown."""
    orig = srv.load_pipeline
    srv.load_pipeline = lambda audit=None, with_index=True: pipe
    try:
        cm = TestClient(srv.app)
        client = cm.__enter__()
    finally:
        srv.load_pipeline = orig
    return client, cm


class Base(unittest.TestCase):
    def setUp(self):
        self.pipe = FakePipe()
        self.client, self._cm = make_client(self.pipe)

    def tearDown(self):
        self._cm.__exit__(None, None, None)

    def chat(self, question="Вопрос про ХСН?", session_id=None, card=None):
        if session_id is None:
            session_id = self.client.post("/api/sessions",
                                          json={"title": ""}).json()["id"]
        payload = {"session_id": session_id, "question": question}
        if card is not None:
            payload["card"] = card
        r = self.client.post("/api/chat", json=payload)
        self.assertEqual(r.status_code, 200)
        return session_id, parse_sse(r.text)


class TestSessions(Base):
    def test_create_list_delete(self):
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        sessions = self.client.get("/api/sessions").json()
        self.assertIn(sid, [s["id"] for s in sessions])
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/messages").json(), [])
        self.assertEqual(self.client.delete(f"/api/sessions/{sid}").json(), {"ok": True})
        self.assertEqual(self.client.delete(f"/api/sessions/{sid}").status_code, 404)

    def test_unknown_session_404(self):
        self.assertEqual(
            self.client.get("/api/sessions/999/messages").status_code, 404)
        self.assertEqual(
            self.client.post("/api/chat",
                             json={"session_id": 999, "question": "q"}).status_code, 404)


class TestChat(Base):
    def test_happy_path_event_order(self):
        sid, events = self.chat()
        names = [e for e, _ in events]
        self.assertEqual(names[0], "reasoning")
        self.assertIn("token", names)
        i_done = names.index("done")
        self.assertGreater(names.index("stage"), i_done)  # composer unblocks first
        self.assertGreater(names.index("appendix"), names.index("stage"))
        done = dict(events)[ "done"]
        self.assertIsNotNone(done["message_id"])
        self.assertIsNotNone(done["user_message_id"])
        appendix = dict(events)["appendix"]
        self.assertEqual(appendix["status"], "ok")

    def test_thought_prefix_dropped_across_deltas(self):
        self.pipe.answer_events = [
            {"type": "reasoning", "text": "thou"},
            {"type": "reasoning", "text": "ght\nмысль"},
            {"type": "content", "text": "Ответ."},
        ]
        sid, events = self.chat()
        reasoning = "".join(d["t"] for e, d in events if e == "reasoning")
        self.assertEqual(reasoning, "мысль")
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual(msgs[1]["reasoning"], "мысль")

    def test_spaced_thought_prefix_dropped_across_deltas(self):
        # the live llama-server shape of stored rows: the model opens
        # <think> itself and its first token carries the leading space, so
        # the marker is " thought\n"
        self.pipe.answer_events = [
            {"type": "reasoning", "text": " tho"},
            {"type": "reasoning", "text": "ught\nмысль"},
            {"type": "content", "text": "Ответ."},
        ]
        sid, events = self.chat()
        reasoning = "".join(d["t"] for e, d in events if e == "reasoning")
        self.assertEqual(reasoning, "мысль")
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual(msgs[1]["reasoning"], "мысль")

    def test_markerless_reasoning_untouched_by_stray_filter(self):
        # a marker-less stream loses nothing, even one that shares the
        # marker's first byte and is held across the delta boundary
        self.pipe.answer_events = [
            {"type": "reasoning", "text": " "},
            {"type": "reasoning", "text": "Обычная мысль."},
            {"type": "content", "text": "Ответ."},
        ]
        sid, events = self.chat()
        reasoning = "".join(d["t"] for e, d in events if e == "reasoning")
        self.assertEqual(reasoning, " Обычная мысль.")
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual(msgs[1]["reasoning"], " Обычная мысль.")

    def test_reasoning_reset_clears_thinking(self):
        # watchdog aborted a looped stream upstream; the retry restarts
        # reasoning (stray "thought\n" prefix dropped again) and only the
        # fresh reasoning is streamed and stored (owner decision); the
        # reset carries a visible note
        self.pipe.answer_events = [
            {"type": "reasoning", "text": "loop"},
            {"type": "reasoning_reset"},
            {"type": "reasoning", "text": "thought\nзаново"},
            {"type": "content", "text": "Ответ."},
        ]
        sid, events = self.chat()
        self.assertIn(("reasoning_reset",
                       {"note": "Зациклились размышления — перезапускаю."}),
                      events)
        # reasoning before a reset is cleared (client-side semantics): only
        # post-reset reasoning counts (owner decision)
        reasoning_parts = []
        for e, d in events:
            if e == "reasoning_reset":
                reasoning_parts = []
            elif e == "reasoning":
                reasoning_parts.append(d["t"])
        reasoning = "".join(reasoning_parts)
        self.assertEqual(reasoning, "заново")
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual(msgs[1]["reasoning"], "заново")

    def test_double_loop_fails_honestly(self):
        self.pipe.answer_events = llm.LLMLoopError(
            "degenerate reasoning loop: unit x3")
        sid, events = self.chat()
        names = [e for e, _ in events]
        # the fatal loop's garbage is dropped with its own note before the
        # honest failure
        self.assertIn(("reasoning_reset",
                       {"note": "Зациклились размышления — генерация "
                                "прервана."}), events)
        self.assertLess(events.index(("reasoning_reset",
                                      {"note": "Зациклились размышления — "
                                               "генерация прервана."})),
                        names.index("error"))
        self.assertIn("error", names)
        done = dict(events)["done"]
        self.assertIsNone(done["message_id"])

    def test_fatal_loop_stage_stop_carries_tail(self):
        # the looped thinking survives in the fatal stage_stop row (`tail`
        # = last LOOP_TAIL_CHARS chars of the looped reasoning)
        looped = "негиперкератотические, негиперпигментационные, " * 4
        self.pipe.answer_events = llm.LLMLoopError(
            "degenerate reasoning loop: unit x3", tail=looped)
        sid, _ = self.chat()
        recs = [json.loads(l) for l in
                (TMP / "audit.jsonl").read_text(encoding="utf-8")
                .splitlines() if l.strip()]
        rows = [r for r in recs if r.get("stage") == "stage_stop"
                and r.get("stop_stage") == "answerer"
                and r.get("session_id") == sid]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["tail"], looped)
        self.assertIn("degenerate reasoning loop", rows[0]["error"])

    def test_history_passed_to_answerer(self):
        sid, _ = self.chat("Первый вопрос?")
        self.chat("Второй вопрос?", session_id=sid)
        stream_calls = [c for c in self.pipe.calls if c[0] == "stream"]
        self.assertEqual(len(stream_calls), 2)
        second_history = stream_calls[1][2]
        self.assertEqual([m["role"] for m in second_history], ["user", "assistant"])
        self.assertEqual(second_history[0]["content"], "Первый вопрос?")

    def test_messages_and_appendix_persisted(self):
        sid, _ = self.chat()
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        self.assertEqual(msgs[0]["content"], "Вопрос про ХСН?")
        self.assertEqual(msgs[1]["appendix"]["status"], "ok")
        self.assertEqual(msgs[1]["appendix"]["by_disease"][0]["picks"][0]
                         ["code_version"], "777_1")

    def test_answerer_error(self):
        self.pipe.answer_events = llm.LLMError("HTTP 500 from http://x")
        sid, events = self.chat()
        names = [e for e, _ in events]
        self.assertIn("error", names)
        done = dict(events)["done"]
        self.assertIsNone(done["message_id"])
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual([m["role"] for m in msgs], ["user"])  # no assistant row

    def test_empty_answer(self):
        self.pipe.answer_events = [{"type": "reasoning", "text": "только мысль"}]
        sid, events = self.chat()
        done = dict(events)["done"]
        self.assertIsNone(done["message_id"])
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual(len(msgs), 1)

    def test_appendix_crash_streams_error(self):
        self.pipe.appendix_error = RuntimeError("machinery bug")
        sid, events = self.chat()
        names = [e for e, _ in events]
        self.assertIn("error", names)
        self.assertNotIn("appendix", names)
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual(msgs[1]["appendix"], None)  # answer itself survived

    def test_empty_question_400(self):
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        r = self.client.post("/api/chat", json={"session_id": sid,
                                                "question": "   "})
        self.assertEqual(r.status_code, 400)

    def test_rewind(self):
        sid, _ = self.chat()
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        assistant_id = msgs[1]["id"]
        r = self.client.delete(f"/api/sessions/{sid}/messages/{assistant_id}")
        self.assertEqual(r.json(), {"deleted": 1})
        self.assertEqual(
            len(self.client.get(f"/api/sessions/{sid}/messages").json()), 1)
        self.assertEqual(self.client.delete(
            f"/api/sessions/{sid}/messages/{assistant_id}").status_code, 404)


class TestStop(Base):
    """User stop of the answerer (owner decision): POST
    /api/sessions/{id}/stop drops the llama-server connection, the stream ends
    with a `stopped` event, and the half-finished turn's rows are deleted
    (undo send). Answerer phase only — completed turns are untouchable."""

    def _turns(self, sid):
        with srv.app.state.turns_lock:
            return list(srv.app.state.turns.get(sid, []))

    def _chat_in_thread(self, sid, question="Вопрос про ХСН?"):
        out = {}

        def run():
            out["r"] = self.client.post(
                "/api/chat", json={"session_id": sid, "question": question})

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t, out

    def _wait_registered(self, sid, timeout=5):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._turns(sid):
                return
            time.sleep(0.01)
        self.fail("the in-flight turn never registered")

    def _wait_answer_events(self, n, timeout=5):
        # deterministic stop point: the turn must actually be streaming (the
        # stop may legitimately land before the first event otherwise — the
        # first two deltas die in the "thought\n" prefix drop)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.pipe.answer_yields >= n:
                return
            time.sleep(0.01)
        self.fail("the answerer never streamed")

    def _stop(self, sid, n=5):
        t, out = self._chat_in_thread(sid)
        self._wait_registered(sid)
        self._wait_answer_events(n)
        r = self.client.post(f"/api/sessions/{sid}/stop")
        t.join(timeout=10)
        self.assertFalse(t.is_alive(), "the stream must end after a stop")
        return r, out

    def test_stop_mid_answerer_undoes_the_turn(self):
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        self.pipe.answer_mode = "endless"
        r, out = self._stop(sid)
        self.assertEqual(r.json(), {"ok": True, "stopped": 1})
        names = [e for e, _ in parse_sse(out["r"].text)]
        self.assertIn("reasoning", names)
        self.assertEqual(names[-1], "stopped")
        self.assertNotIn("done", names, "an undone turn is never completed")
        self.assertEqual(
            self.client.get(f"/api/sessions/{sid}/messages").json(), [])
        self.assertEqual(self._turns(sid), [], "registry cleaned up")

    def test_stop_via_llm_cancelled_exception(self):
        # the instant path: the dropped connection surfaces in the streaming
        # thread as llm.LLMCancelled — same undo-send semantics
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        self.pipe.answer_mode = "cancel_sim"
        r, out = self._stop(sid, n=1)  # one event, then the flag wait
        self.assertEqual(r.json(), {"ok": True, "stopped": 1})
        names = [e for e, _ in parse_sse(out["r"].text)]
        self.assertEqual(names[-1], "stopped")
        self.assertEqual(
            self.client.get(f"/api/sessions/{sid}/messages").json(), [])

    def test_stop_audited(self):
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        self.pipe.answer_mode = "endless"
        r, _ = self._stop(sid)
        self.assertEqual(r.json()["stopped"], 1)
        recs = [json.loads(l) for l in (TMP / "audit.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        stops = [r for r in recs if r["stage"] == "user_stop"
                 and r.get("session_id") == sid]
        self.assertEqual(len(stops), 1)

    def test_stop_idle_session_is_noop(self):
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        self.assertEqual(self.client.post(f"/api/sessions/{sid}/stop").json(),
                         {"ok": True, "stopped": 0})

    def test_stop_after_done_keeps_turn(self):
        # stop is answerer-phase only (owner decision): a completed turn
        # and its appendix are untouchable
        sid, _ = self.chat()
        self.assertEqual(self.client.post(f"/api/sessions/{sid}/stop").json(),
                         {"ok": True, "stopped": 0})
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])

    def test_stop_unknown_session_404(self):
        self.assertEqual(
            self.client.post("/api/sessions/999/stop").status_code, 404)

    def test_stopped_turn_cleanup_spares_a_resent_turn(self):
        # the stopped turn owns ONLY its user row — cleanup is an exact-id
        # delete, so an immediately re-sent turn survives even when the old
        # stream thread unwinds late (e.g. from a transport-retry sleep,
        # where the stop flag has no connection to drop and the finally
        # runs seconds after the stop)
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        self.pipe.answer_mode = "endless"
        r, _ = self._stop(sid)
        self.assertEqual(r.json()["stopped"], 1)
        # the doctor re-sends at once and the new turn completes
        self.pipe.answer_mode = "events"
        _, events = self.chat("Повторный вопрос про ХСН?", session_id=sid)
        self.assertIn("done", [e for e, _ in events])
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        self.assertEqual(msgs[0]["content"], "Повторный вопрос про ХСН?")


class TestPdfTurn(Base):
    def test_event_order_kind_done_stage_appendix(self):
        sid, events = self.chat("pdf ХСН")
        names = [e for e, _ in events]
        self.assertEqual(names[0], "kind")
        self.assertEqual(names[1], "done")
        self.assertLess(names.index("done"), names.index("stage"),
                        "composer must unblock before the machinery streams")
        self.assertEqual(names[-1], "appendix")
        kind = dict(events)["kind"]
        self.assertEqual(kind, {"turn": "pdf", "payload": "ХСН"})
        self.assertEqual(dict(events)["appendix"]["status"], "ok")
        done = dict(events)["done"]
        self.assertIsNotNone(done["message_id"])
        self.assertIsNotNone(done["user_message_id"])

    def test_no_answerer_call_and_manual_flag(self):
        sid, _ = self.chat("pdf ХСН")
        self.assertEqual([c[0] for c in self.pipe.calls], ["appendix"])
        question, raw_answer, kw = self.pipe.calls[0][1:]
        self.assertEqual(question, "ХСН")
        self.assertEqual(raw_answer, "")
        self.assertTrue(kw["manual"])

    def test_pdf_turn_is_input_only(self):
        sid, _ = self.chat("Первый вопрос?")
        sid, _ = self.chat("pdf ХСН", session_id=sid)
        appendix_calls = [c for c in self.pipe.calls if c[0] == "appendix"]
        self.assertEqual(appendix_calls[1][2], "",
                         "manual pdf turns must not use earlier answers")

    def test_messages_persisted_with_kind_and_caption(self):
        sid, _ = self.chat("pdf ХСН")
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        self.assertEqual([m["kind"] for m in msgs], ["pdf", "pdf"])
        self.assertEqual(msgs[0]["content"], "pdf ХСН")
        self.assertEqual(msgs[1]["content"], "Подбор pdf: «ХСН»")
        self.assertEqual(msgs[1]["appendix"]["status"], "ok")

    def test_pdf_turn_excluded_from_answerer_history(self):
        sid, _ = self.chat("Вопрос 1?")
        self.chat("pdf ХСН", session_id=sid)
        self.chat("Вопрос 2?", session_id=sid)
        stream_calls = [c for c in self.pipe.calls if c[0] == "stream"]
        self.assertEqual(len(stream_calls), 2)
        self.assertEqual([m["content"] for m in stream_calls[1][2]],
                         ["Вопрос 1?", "Ответ про ХСН."])

    def test_bare_pdf_400(self):
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        for q in ("pdf", "пдф   "):
            r = self.client.post("/api/chat", json={"session_id": sid,
                                                    "question": q})
            self.assertEqual(r.status_code, 400)

    def test_cyrillic_prefix_routed(self):
        sid, events = self.chat("ПДФ ХСН")
        self.assertIn("kind", [e for e, _ in events])
        self.assertEqual(dict(events)["kind"]["payload"], "ХСН")

    def test_no_space_prefix_goes_to_answerer(self):
        sid, events = self.chat("pdfхсн — что это?")
        self.assertNotIn("kind", [e for e, _ in events])
        self.assertEqual(self.pipe.calls[0][0], "stream")

    def test_appendix_crash_streams_error_keeps_assistant_row(self):
        self.pipe.appendix_error = RuntimeError("machinery bug")
        sid, events = self.chat("pdf ХСН")
        names = [e for e, _ in events]
        self.assertIn("error", names)
        self.assertNotIn("appendix", names)
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        self.assertEqual(msgs[1]["kind"], "pdf")
        self.assertIsNone(msgs[1]["appendix"])


CARD_FILE = "Тестов_ТТ.амбулаторная_карта.md"
CARD_TEXT = "## Диагнозы\n- тест"


class TestCards(Base):
    def _post_card(self, card, question="Вопрос про ХСН?", session_id=None):
        if session_id is None:
            session_id = self.client.post("/api/sessions",
                                          json={"title": ""}).json()["id"]
        return session_id, self.client.post(
            "/api/chat", json={"session_id": session_id,
                               "question": question, "card": card})

    def test_cards_listed(self):
        body = self.client.get("/api/cards").json()
        self.assertEqual([c["file"] for c in body], [CARD_FILE])
        self.assertEqual(body[0]["name"], "Тестов ТТ")
        self.assertGreater(body[0]["size"], 0)

    def test_cards_missing_dir_empty(self):
        with patch.object(srv.cards.config, "CARD_DIR", Path("nowhere")):
            self.assertEqual(self.client.get("/api/cards").json(), [])

    def test_card_reaches_answerer_question_stored_plain(self):
        sid, _ = self.chat(card=CARD_FILE)
        stream = [c for c in self.pipe.calls if c[0] == "stream"][0]
        self.assertEqual(stream[1], "Вопрос про ХСН?")
        self.assertEqual(stream[3], ("Тестов ТТ", CARD_TEXT))
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual(msgs[0]["content"], "Вопрос про ХСН?")

    def test_card_never_leaks_into_history(self):
        sid, _ = self.chat(card=CARD_FILE)
        self.chat("Второй вопрос?", session_id=sid)
        second = [c for c in self.pipe.calls if c[0] == "stream"][1]
        self.assertEqual([m["content"] for m in second[2]],
                         ["Вопрос про ХСН?", "Ответ про ХСН."])
        self.assertIsNone(second[3], "the next question carries no card")

    def test_invalid_card_400_question_not_sent(self):
        for bad in ("Нет_такого.амбулаторная_карта.md", "..\\evil.амбулаторная_карта.md",
                    "../evil.амбулаторная_карта.md", "Тестов_ТТ.md", ".."):
            sid, r = self._post_card(bad)
            self.assertEqual(r.status_code, 400, bad)
            self.assertEqual(self.pipe.calls, [], bad)

    def test_oversize_card_400(self):
        with patch.object(srv.cards.config, "CARD_MAX_CHARS", 5):
            sid, r = self._post_card(CARD_FILE)
        self.assertEqual(r.status_code, 400)

    def test_pdf_turn_ignores_card_entirely(self):
        # an INVALID card must not even be validated on the pdf path
        sid, r = self._post_card("ghost.амбулаторная_карта.md", question="pdf ХСН")
        self.assertEqual(r.status_code, 200)
        self.assertEqual([c[0] for c in self.pipe.calls], ["appendix"])

    def test_card_used_audit_no_content(self):
        sid, _ = self.chat(card=CARD_FILE)
        sid, r = self._post_card("ghost.амбулаторная_карта.md", session_id=sid)
        self.assertEqual(r.status_code, 400)
        recs = [json.loads(l) for l in (TMP / "audit.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        used = [r for r in recs if r["stage"] == "card_used"]
        self.assertGreaterEqual(len(used), 1)  # the file is shared across tests
        self.assertEqual(used[-1]["file"], CARD_FILE)
        self.assertGreater(used[-1]["chars"], 0)
        rejected = [r for r in recs if r["stage"] == "card_rejected"]
        self.assertEqual(rejected[-1]["file"], "ghost.амбулаторная_карта.md")
        # audit carries filename + char count only, never the card content
        self.assertNotIn(CARD_TEXT.splitlines()[-1],
                         json.dumps(recs, ensure_ascii=False))

    def test_pin_saved_on_send_and_returned(self):
        sid, _ = self.chat(card=CARD_FILE)
        r = self.client.get(f"/api/sessions/{sid}/card")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"file": CARD_FILE, "name": "Тестов ТТ"})

    def test_pin_absent_without_card_use(self):
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/card").json(),
                         {"file": None})
        self.assertEqual(self.client.get("/api/sessions/999/card").status_code,
                         404)

    def test_pin_survives_cardless_and_pdf_turns(self):
        sid, _ = self.chat(card=CARD_FILE)
        self.chat("Без карты?", session_id=sid)
        self.chat("pdf ХСН", session_id=sid)
        r = self.client.get(f"/api/sessions/{sid}/card").json()
        self.assertEqual(r["file"], CARD_FILE, "pin = last used card, kept")

    def test_pin_on_pick_post(self):
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        r = self.client.post(f"/api/sessions/{sid}/card",
                             json={"file": CARD_FILE})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(
            self.client.get(f"/api/sessions/{sid}/card").json(),
            {"file": CARD_FILE, "name": "Тестов ТТ"})

    def test_pin_post_rejects_unknown_file(self):
        sid = self.client.post("/api/sessions", json={"title": ""}).json()["id"]
        r = self.client.post(f"/api/sessions/{sid}/card",
                             json={"file": "ghost.амбулаторная_карта.md"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(
            self.client.get(f"/api/sessions/{sid}/card").json(), {"file": None})

    def test_pin_post_clears_with_empty_file(self):
        sid, _ = self.chat(card=CARD_FILE)
        r = self.client.post(f"/api/sessions/{sid}/card", json={"file": ""})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(
            self.client.get(f"/api/sessions/{sid}/card").json(), {"file": None})

    def test_pin_post_unknown_session_404(self):
        self.assertEqual(
            self.client.post("/api/sessions/999/card",
                             json={"file": CARD_FILE}).status_code, 404)

    def test_pin_with_missing_file_dropped(self):
        sid, _ = self.chat(card=CARD_FILE)
        srv.app.state.store.set_session_card(sid, "ghost.амбулаторная_карта.md")
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/card").json(),
                         {"file": None})
        self.assertIsNone(srv.app.state.store.get_session_card(sid))


class TestStatic(Base):
    def test_index_served(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Мед. ассистент", r.text)

    def test_js_css_served_no_cache(self):
        # stale-asset fix (owner decision): every reload must revalidate —
        # a cached old index.html paired with fresh app.js wedged the
        # composer
        for path in ("/", "/admin", "/app.js", "/util.js", "/style.css"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, path)
            self.assertEqual(r.headers.get("cache-control"), "no-cache", path)

    def test_pdf_served(self):
        r = self.client.get("/data/pdf/" + quote(PDF_FILE))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content[:8], b"%PDF-1.4")


class TestDrugMapHint(Base):
    """Register-grounded МНН lookup: the SSE event fires before the first
    token, the P.S. reaches the answerer, the stored question stays plain,
    usable matches persist on the user row; placeholder-МНН rows are not
    keyed, so such names never match."""

    def setUp(self):
        super().setUp()
        from medassistant.drugmap import DrugMap
        self.assertIsNone(srv.app.state.drugmap, "TMP has no drugs.sqlite")
        srv.app.state.drugmap = DrugMap([
            ("Сорбифер Дурулес", "Железа сульфат+[Аскорбиновая кислота]"),
            ("Кагоцел®", "~"),
        ])

    def tearDown(self):
        srv.app.state.drugmap = None
        super().tearDown()

    def test_event_before_tokens_and_ps_passed(self):
        sid, events = self.chat("Что содержится в сорбифер дурулес")
        names = [e for e, _ in events]
        self.assertIn("drug_map", names)
        self.assertLess(names.index("drug_map"), names.index("reasoning"))
        payload = dict(events)["drug_map"]
        self.assertEqual(payload["matches"],
                         [{"trade": "Сорбифер Дурулес",
                           "inn": "железа сульфат + аскорбиновая кислота",
                           "token": "сорбифер"}])
        # the answerer got the register matches; the stored question stays
        # plain while the matches persist on the user row (history payload)
        stream = [c for c in self.pipe.calls if c[0] == "stream"][-1]
        self.assertEqual(stream[4][0]["trade"], "Сорбифер Дурулес")
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertEqual(msgs[0]["content"], "Что содержится в сорбифер дурулес")
        self.assertEqual(msgs[0]["drug_map"],
                         [{"trade": "Сорбифер Дурулес",
                           "inn": "железа сульфат + аскорбиновая кислота",
                           "token": "сорбифер"}])
        self.assertIsNone(msgs[1]["drug_map"])

    def test_no_event_without_match(self):
        sid, events = self.chat("Просто вопрос про ХСН?")
        self.assertNotIn("drug_map", [e for e, _ in events])
        stream = [c for c in self.pipe.calls if c[0] == "stream"][-1]
        self.assertEqual(stream[4], [])
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertIsNone(msgs[0]["drug_map"])

    def test_placeholder_rows_never_match(self):
        # «Кагоцел®» carries placeholder МНН ~ → not keyed → no match, no
        # event, no P.S., no stored drug_map
        sid, events = self.chat("про кагоцел безопасен")
        self.assertNotIn("drug_map", [e for e, _ in events])
        stream = [c for c in self.pipe.calls if c[0] == "stream"][-1]
        self.assertEqual(stream[4], [])
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertIsNone(msgs[0]["drug_map"])

    def test_pdf_turn_skips_lookup(self):
        sid, events = self.chat("pdf сорбифер дурулес")
        self.assertNotIn("drug_map", [e for e, _ in events])
        self.assertEqual([c[0] for c in self.pipe.calls], ["appendix"])
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        self.assertIsNone(msgs[0]["drug_map"])

    def test_disabled_map_changes_nothing(self):
        srv.app.state.drugmap = None
        sid, events = self.chat("Что содержится в сорбифер дурулес")
        self.assertNotIn("drug_map", [e for e, _ in events])
        stream = [c for c in self.pipe.calls if c[0] == "stream"][-1]
        self.assertEqual(stream[4], [])


class TestHealthRoute(Base):
    def test_health_shape_and_local_checks(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(sorted(body["checks"]),
                         ["answerer", "corpus", "embed", "index", "labeler"])
        self.assertTrue(body["checks"]["index"]["ok"])
        self.assertTrue(body["checks"]["index"]["fresh"])
        self.assertTrue(body["checks"]["corpus"]["ok"])
        self.assertEqual(body["checks"]["corpus"]["pdfs"], 1)


class TestStatsAndAdmin(Base):
    def test_startup_creates_sessions_backup(self):
        backups = list((TMP / "backups").glob("sessions-*.sqlite"))
        self.assertGreaterEqual(len(backups), 1,
                                "server startup must checkpoint+copy the DB")
        audit_lines = (TMP / "audit.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("backup_failed", audit_lines)

    def test_stats_reflects_chats(self):
        self.chat()
        r = self.client.get("/api/stats?days=7")
        self.assertEqual(r.status_code, 200)
        s = r.json()
        self.assertGreaterEqual(s["turns"], 1)
        self.assertGreaterEqual(s["answers"], 1)
        self.assertGreaterEqual(s["latency_s"]["answerer"]["n"], 1)

    def test_admin_page_served(self):
        r = self.client.get("/admin")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Состояние системы", r.text)

    def test_the_example_conversations_errors_are_listed_apart(self):
        # the example chats ship with their own log: its errors are shown
        # beside the live ones and count in no other figure
        from medassistant import stats as stats_mod
        path = TMP / "example_audit.jsonl"
        path.write_text(
            json.dumps({"ts": "2026/12/01-13:49:06", "stage": "question",
                        "session_id": 118, "question": "q"}, ensure_ascii=False)
            # the trail's own order: the invalid answer is logged, then the stop
            + "\n" + json.dumps({
                "ts": "2026/12/01-13:56:33", "stage": "labeler_select_invalid",
                "disease": "гипергликемия", "error": "no JSON object in response"},
                ensure_ascii=False) + "\n" + json.dumps({
                "ts": "2026/12/01-13:56:33", "stage": "stage_stop",
                "stop_stage": "labeler_select", "session_id": 118,
                "disease": "гипергликемия", "error": "no JSON object in response"},
                ensure_ascii=False) + "\n",
            encoding="utf-8")
        try:
            s = self.client.get("/api/stats?days=7").json()
        finally:
            path.unlink()
        live = stats_mod.collect(srv.config.AUDIT_LOG_PATH, days=7)
        for key in ("turns", "answers", "stage_stop", "invalid", "last_errors"):
            self.assertEqual(s[key], live[key], key)
        self.assertEqual(
            [(e["ts"], e["stop_stage"] or e["stage"], e["disease"])
             for e in s["example_errors"]],
            [("2026/12/01-13:56:33", "labeler_select", "гипергликемия"),
             ("2026/12/01-13:56:33", "labeler_select_invalid", "гипергликемия")],
            "newest first, like the live list")
        page = self.client.get("/admin").text
        self.assertIn("Ошибки в примерах бесед", page)
        self.assertIn("s.example_errors", page)


class TestVerdicts(unittest.TestCase):
    """Pair-verdict revision endpoints (owner decision): GET dumps the cache
    for the appendix row rendering, POST applies 👎 (negate/toggle) or 👍
    (one-time confirm) and audits `select_verdict`."""

    def setUp(self):
        from medassistant.select_cache import SelectCache
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pipe = FakePipe()
        self.pipe.select_cache = SelectCache(
            Path(tmp.name) / "select_cache.yaml", "stamp")
        self.client, self._cm = make_client(self.pipe)

    def tearDown(self):
        self._cm.__exit__(None, None, None)

    def _post(self, **kw):
        body = {"disease": "ХСН", "audience": "none", "code_version": "2_1",
                "current": "right", "action": "negate"}
        body.update(kw)
        return self.client.post("/api/verdicts", json=body)

    def test_negate_then_get(self):
        self.assertEqual(self.client.get("/api/verdicts").json(),
                         {"entries": {}})
        r = self._post()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"verdict": "wrong", "human": True})
        got = self.client.get("/api/verdicts").json()["entries"]
        self.assertEqual(got["хсн"]["none"]["2_1"],
                         {"verdict": "wrong", "human": True})

    def test_confirm(self):
        r = self._post(action="confirm")
        self.assertEqual(r.json(), {"verdict": "right", "human": True})

    def test_audit_row_written(self):
        self._post()
        rows = [json.loads(l) for l in
                Path(os.environ["AUDIT_LOG"]).read_text(encoding="utf-8")
                .splitlines() if l.strip()]
        row = [r for r in rows if r["stage"] == "select_verdict"][-1]
        self.assertEqual(row["action"], "negate")
        self.assertEqual(row["code_version"], "2_1")
        self.assertEqual(row["verdict"], "wrong")

    def test_bad_values_400(self):
        self.assertEqual(self._post(current="maybe").status_code, 400)
        self.assertEqual(self._post(action="like").status_code, 400)

    def test_forget_action(self):
        # forget («· из кэша»): action=forget removes ONE pair's verdict —
        # no `current` needed — and the next turn's live selector re-judges
        # exactly it; siblings stay cached
        self._post()                                  # seeds 2_1 human-wrong
        self._post(code_version="1_1", current="right",
                   action="confirm")                  # seeds 1_1 human-right
        r = self._post(action="forget")              # `current` stays ""
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"removed": True})
        entries = self.client.get("/api/verdicts").json()["entries"]
        self.assertNotIn("2_1", entries["хсн"]["none"])
        self.assertEqual(entries["хсн"]["none"]["1_1"],
                         {"verdict": "right", "human": True})
        rows = [json.loads(l) for l in
                Path(os.environ["AUDIT_LOG"]).read_text(encoding="utf-8")
                .splitlines() if l.strip()]
        row = [r_ for r_ in rows
               if r_["stage"] == "select_verdict"
               and r_["action"] == "forget"][-1]
        self.assertEqual(row["code_version"], "2_1")
        self.assertEqual(row["removed"], True)
        # forgetting an unknown pair is an honest no-op
        self.assertEqual(self._post(action="forget").json(),
                         {"removed": False})

    def test_disabled_cache(self):
        pipe = FakePipe()  # no select_cache -> feature off
        client, cm = make_client(pipe)
        try:
            self.assertEqual(client.get("/api/verdicts").json(),
                             {"entries": {}})
            r = client.post("/api/verdicts", json={
                "disease": "ХСН", "audience": "none", "code_version": "2_1",
                "current": "right", "action": "negate"})
            self.assertEqual(r.status_code, 503)
        finally:
            cm.__exit__(None, None, None)


class TestStoredLinks(Base):
    """A stored appendix keeps the links of the machine it was made on: the
    example chats and older turns are relinked for THIS one when read, the
    stored payload itself is never rewritten."""

    PAYLOAD = {
        "by_disease": [{"disease": "ХСН", "picks": [
            {"code_version": "777_1", "name": "Тестовая рекомендация",
             "url": "https://elsewhere/1", "path": "D:\\other\\777_1.pdf"}]}],
        "filtered_out": [
            {"code_version": "777_1", "name": "Тестовая рекомендация",
             "url": "/data/pdf/old"}],
    }

    def _store_turn(self):
        store = srv.app.state.store
        sid = store.create_session("Пример")
        store.add_message(sid, "assistant", "Пример ответа.",
                          appendix_payload=self.PAYLOAD)
        return sid

    def test_pdf_on_disk_is_linked_locally(self):
        sid = self._store_turn()
        picks = self.client.get(f"/api/sessions/{sid}/messages").json()[0][
            "appendix"]["by_disease"][0]["picks"]
        local = "/data/pdf/" + quote(PDF_FILE)
        self.assertEqual(picks[0]["url"], local)
        self.assertEqual(picks[0]["path"],
                         str(Path(srv.config.CLINREC_DIR) / PDF_FILE))
        # the stored row is not rewritten: the next machine relinks again
        stored = srv.app.state.store.get_messages(sid)[0]["appendix"]
        self.assertEqual(stored["by_disease"][0]["picks"][0]["url"],
                         "https://elsewhere/1")

    def test_pdf_missing_links_to_the_register(self):
        import medassistant.config as config
        sid = self._store_turn()
        saved = config.CLINREC_DIR
        config.CLINREC_DIR = TMP / "no-pdf"
        try:
            msg = self.client.get(f"/api/sessions/{sid}/messages").json()[0]
        finally:
            config.CLINREC_DIR = saved
        picks = msg["appendix"]["by_disease"][0]["picks"]
        self.assertEqual(picks[0]["url"], "https://x/1")
        self.assertNotIn("path", picks[0])
        self.assertEqual(msg["appendix"]["filtered_out"][0]["url"], "https://x/1")


class TestWithoutPdfFolder(unittest.TestCase):
    """A machine without the local corpus (a developer's checkout): the app
    starts and serves its pages; a local pdf link is simply not served."""

    def setUp(self):
        import medassistant.config as config
        from medassistant import health
        self._saved = os.environ.get("CLINREC_DIR")
        os.environ["CLINREC_DIR"] = str(TMP / "no-pdf")
        importlib.reload(config)
        importlib.reload(srv)
        health._cache.clear()
        self.client, self._cm = make_client(FakePipe())

    def tearDown(self):
        self._cm.__exit__(None, None, None)
        import medassistant.config as config
        from medassistant import health
        os.environ["CLINREC_DIR"] = self._saved
        importlib.reload(config)
        importlib.reload(srv)
        health._cache.clear()

    def test_app_starts_and_pages_work(self):
        from medassistant import health
        self.assertFalse((TMP / "no-pdf").exists())
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/admin").status_code, 200)
        self.assertEqual(
            self.client.get("/data/pdf/" + quote(PDF_FILE)).status_code, 404)
        corpus = health.check_corpus()
        self.assertTrue(corpus["ok"])
        self.assertEqual(corpus["pdfs"], 0)


if __name__ == "__main__":
    unittest.main()


class TestPdfPayloadAnnotation(Base):
    # pdf user rows ship the server-parsed payload (split_pdf_prefix is
    # the single authority) — reload rendering does not re-implement the
    # pdf-token grammar client-side
    def test_pdf_user_row_carries_payload(self):
        sid, events = self.chat("pdf Тестовая рекомендация")
        self.assertIn("kind", [e for e, _ in events])
        msgs = self.client.get(f"/api/sessions/{sid}/messages").json()
        user_rows = [m for m in msgs if m["role"] == "user"]
        self.assertEqual(user_rows[0]["pdf_payload"], "Тестовая рекомендация")
        assistant_rows = [m for m in msgs if m["role"] == "assistant"]
        self.assertNotIn("pdf_payload", assistant_rows[0])

    def test_chat_rows_have_no_pdf_payload_key(self):
        sid, _ = self.chat()
        for m in self.client.get(f"/api/sessions/{sid}/messages").json():
            self.assertNotIn("pdf_payload", m)
