import json
import socket
import threading
import time
import unittest

import httpx

from medassistant import llm


class FakeResp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=None, response=None)

    def json(self):
        return self._payload


def ok(content):
    return FakeResp(payload={"choices": [{"message": {"content": content}}]})


class TestSchemaToGrammar(unittest.TestCase):
    def test_multi_property_object_has_comma(self):
        g = llm.schema_to_grammar({
            "type": "object",
            "properties": {"reasoning": {"type": "string"},
                           "picks": {"type": "array",
                                     "items": {"type": "string", "enum": ["a", "b"]},
                                     "maxItems": 2}},
            "required": ["reasoning", "picks"],
            "additionalProperties": False,
        })
        self.assertIn('ws "," ws', g)
        self.assertIn('\\"reasoning\\"', g)
        self.assertIn('\\"picks\\"', g)

    def test_property_order_is_dict_order(self):
        # the select schema puts "reasoning" FIRST so the grammar makes the
        # model reason inside the JSON before picks (owner decision)
        for props, expected in (
            ({"reasoning": {"type": "string"},
              "picks": {"type": "string"}}, ["reasoning", "picks"]),
            ({"picks": {"type": "string"},
              "reasoning": {"type": "string"}}, ["picks", "reasoning"]),
        ):
            g = llm.schema_to_grammar({
                "type": "object", "properties": props,
                "required": list(props), "additionalProperties": False,
            })
            root_line = g.splitlines()[0]
            self.assertLess(root_line.index(f'\\"{expected[0]}\\"'),
                            root_line.index(f'\\"{expected[1]}\\"'),
                            f"expected {expected} in order")

    def test_bounded_string_max_length(self):
        # the select reasoning field is capped IN the grammar (maxLength ->
        # bounded repetition) — an unbounded string can absorb the whole
        # token budget and leave the JSON unclosed
        g = llm.schema_to_grammar({
            "type": "object",
            "properties": {"reasoning": {"type": "string", "maxLength": 700},
                           "picks": {"type": "string"}},
            "required": ["reasoning", "picks"],
            "additionalProperties": False,
        })
        self.assertIn("{0,700}", g)
        # unbounded strings keep the shared `string` rule reference
        g2 = llm.schema_to_grammar({
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
            "additionalProperties": False,
        })
        self.assertIn("ws string", g2.splitlines()[0])

    def test_bounded_string_above_llamacpp_repeat_limit_splits(self):
        # the pinned llama.cpp build refuses a GBNF {0,N} repeat with
        # N > 1000 — SELECT_REASONING_MAXLEN 1400 is emitted as two adjacent
        # bounded repeats summing to the cap
        g = llm.schema_to_grammar({
            "type": "object",
            "properties": {"reasoning": {"type": "string",
                                         "maxLength": 1400},
                           "picks": {"type": "string"}},
            "required": ["reasoning", "picks"],
            "additionalProperties": False,
        })
        root_line = g.splitlines()[0]
        self.assertIn("{0,1000}", root_line)
        self.assertIn("{0,400}", root_line)
        self.assertLess(root_line.index("{0,1000}"),
                        root_line.index("{0,400}"),
                        "splits sum to the cap in emission order")
        g2 = llm.schema_to_grammar({
            "type": "object",
            "properties": {"reasoning": {"type": "string",
                                         "maxLength": 1000},
                           "picks": {"type": "string"}},
            "required": ["reasoning", "picks"],
            "additionalProperties": False,
        })
        self.assertIn("{0,1000}", g2.splitlines()[0])

    def test_single_property_object_has_no_comma(self):
        g = llm.schema_to_grammar({
            "type": "object",
            "properties": {"picks": {"type": "string"}},
            "required": ["picks"],
            "additionalProperties": False,
        })
        self.assertNotIn('ws "," ws', g)

    def test_bounded_array_and_enum(self):
        g = llm.schema_to_grammar({
            "type": "object",
            "properties": {"picks": {"type": "array",
                                     "items": {"type": "string", "enum": ["a", "b"]},
                                     "maxItems": 2}},
            "required": ["picks"],
            "additionalProperties": False,
        })
        self.assertIn('{0,1}', g)
        self.assertIn('\\"a\\"', g)


class TestParseJsonObject(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(llm.parse_json_object('{"a": 1}'), {"a": 1})

    def test_fenced(self):
        self.assertEqual(llm.parse_json_object('```json\n{"a": 1}\n```'), {"a": 1})

    def test_prose_wrapped(self):
        self.assertEqual(llm.parse_json_object('Вот: {"a": 1} — конец.'), {"a": 1})

    def test_none_and_empty(self):
        with self.assertRaises(llm.LLMError):
            llm.parse_json_object(None)
        with self.assertRaises(llm.LLMError):
            llm.parse_json_object("no json here")

    def test_invalid_json(self):
        with self.assertRaises(llm.LLMError):
            llm.parse_json_object("{broken")


class TestChat(unittest.TestCase):
    EP = {"base_url": "http://x", "api_key": "k", "model": "m", "extra_body": {}}

    def setUp(self):
        self._orig_sleep = llm._sleep
        llm._sleep = lambda i: None
        self._orig_post = httpx.post
        self.requests = []

    def tearDown(self):
        llm._sleep = self._orig_sleep
        httpx.post = self._orig_post

    def _patch(self, responses):
        seq = list(responses)

        def fake_post(url, **kw):
            self.requests.append((url, kw))
            return seq.pop(0)

        httpx.post = fake_post

    def test_content(self):
        self._patch([ok("привет")])
        self.assertEqual(llm.chat(self.EP, [{"role": "user", "content": "q"}]), "привет")

    def test_payload_fields(self):
        self._patch([ok("x")])
        llm.chat(self.EP, [{"role": "user", "content": "q"}],
                 max_tokens=7, json_mode=True)
        url, kw = self.requests[0]
        self.assertEqual(url, "http://x/chat/completions")
        body = json.loads(kw["content"])
        self.assertEqual(body["model"], "m")
        self.assertEqual(body["max_tokens"], 7)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(kw["headers"]["Authorization"], "Bearer k")

    def _body(self):
        url, kw = self.requests[0]
        self.assertEqual(url, "http://x/chat/completions")
        return json.loads(kw["content"])

    def test_json_schema_sends_grammar(self):
        self._patch([ok('{"diseases": []}')])
        llm.chat(self.EP, [{"role": "user", "content": "q"}],
                 json_schema={"type": "object",
                              "properties": {"diseases": {
                                  "type": "array",
                                  "items": {"type": "string"}}},
                              "required": ["diseases"]})
        body = self._body()
        self.assertIn("root ::=", body["grammar"])
        self.assertNotIn("response_format", body)

    def test_json_schema_falls_back_when_grammar_cannot_express_it(self):
        # optional property = a construct schema_to_grammar does not cover
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        self._patch([ok('{"a": "x"}')])
        llm.chat(self.EP, [{"role": "user", "content": "q"}], json_schema=schema)
        body = self._body()
        self.assertNotIn("grammar", body)
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertEqual(body["response_format"]["json_schema"]["schema"], schema)

    def test_retry_on_429_then_ok(self):
        self._patch([FakeResp(429), ok("after retry")])
        self.assertEqual(llm.chat(self.EP, []), "after retry")
        self.assertEqual(len(self.requests), 2)

    def test_non_retryable_status_raises(self):
        self._patch([FakeResp(400, text="bad format")])
        with self.assertRaises(llm.LLMError):
            llm.chat(self.EP, [])

    def test_error_carries_http_status(self):
        # classification by attribute, not by substring-matching the message
        self._patch([FakeResp(400, text="bad format")])
        try:
            llm.chat(self.EP, [])
        except llm.LLMError as e:
            self.assertEqual(e.status, 400)
        else:
            self.fail("expected LLMError")

    def test_exhausted_429_carries_status(self):
        self._patch([FakeResp(429)] * 4)
        try:
            llm.chat(self.EP, [], attempts=4)
        except llm.LLMError as e:
            self.assertEqual(e.status, 429)
        else:
            self.fail("expected LLMError")

    def test_malformed_raises(self):
        self._patch([FakeResp(payload={"no": "choices"})])
        with self.assertRaises(llm.LLMError):
            llm.chat(self.EP, [])

    def test_exhausted_retries(self):
        self._patch([FakeResp(500)] * 4)
        with self.assertRaises(llm.LLMError):
            llm.chat(self.EP, [], attempts=4)


class TestChatStream(unittest.TestCase):
    EP = {"base_url": "http://x", "api_key": "k", "model": "m", "extra_body": {}}

    def setUp(self):
        self._orig_sleep = llm._sleep
        llm._sleep = lambda i: None
        self._orig_stream = httpx.stream
        self.last_kw = {}
        self.calls = []

    def tearDown(self):
        llm._sleep = self._orig_sleep
        httpx.stream = self._orig_stream

    def _patch(self, lines, status=200):
        class FakeStreamResp:
            def __init__(self):
                self.status_code = status
                self.text = "err body" if status >= 400 else ""
                self._lines = list(lines)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b""

            def iter_lines(self):
                return iter(self._lines)

        def fake(method, url, **kw):
            self.last_kw = kw
            self.calls.append(url)
            return FakeStreamResp()

        httpx.stream = fake

    def test_reasoning_and_content_events(self):
        self._patch([
            'data: {"choices":[{"delta":{"reasoning":"думаю "}}]}',
            ': keep-alive comment',
            'data: {"choices":[{"delta":{"reasoning":"ещё"}}]}',
            'data: {"choices":[{"delta":{"content":"Привет"}}]}',
            'data: {"choices":[{"delta":{}}]}',
            'data: [DONE]',
        ])
        events = list(llm.chat_stream(self.EP, []))
        self.assertEqual(events, [
            {"type": "reasoning", "text": "думаю "},
            {"type": "reasoning", "text": "ещё"},
            {"type": "content", "text": "Привет"},
        ])

    def test_non_retryable_status_raises_immediately(self):
        # a deterministic 4xx must not burn the whole retry budget:
        # chat_stream fast-fails non-retryable rejections like chat()
        self._patch([], status=400)
        with self.assertRaises(llm.LLMError):
            list(llm.chat_stream(self.EP, []))
        self.assertEqual(len(self.calls), 1, "a 4xx is never retried")

    def test_retry_on_429_then_ok(self):
        # 429 stays retryable in the streaming path
        states = iter([{"status": 429, "lines": []},
                       {"status": 200,
                        "lines": ['data: {"choices":[{"delta":{"content":"x"}}]}',
                                  'data: [DONE]']}])

        class FakeSeqResp:
            def __init__(self, spec):
                self.status_code = spec["status"]
                self.text = "rate limited"
                self._lines = spec["lines"]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b""

            def iter_lines(self):
                return iter(self._lines)

        def fake(method, url, **kw):
            self.calls.append(url)
            return FakeSeqResp(next(states))

        httpx.stream = fake
        events = list(llm.chat_stream(self.EP, []))
        self.assertEqual(events, [{"type": "content", "text": "x"}])
        self.assertEqual(len(self.calls), 2)

    def test_reasoning_content_fallback_key(self):
        self._patch([
            'data: {"choices":[{"delta":{"reasoning_content":"rc"}}]}',
            'data: [DONE]',
        ])
        self.assertEqual(list(llm.chat_stream(self.EP, [])),
                         [{"type": "reasoning", "text": "rc"}])

    # -- thinking-loop watchdog (owner decision) ----------------

    def _loop_lines(self):
        phrase = "негиперпигментационные, негиперкератотические, "
        lines = ['data: {"choices":[{"delta":{"reasoning":"мысль. "}}]}']
        for _ in range(8):
            lines.append("data: " + json.dumps(
                {"choices": [{"delta": {"reasoning": phrase}}]},
                ensure_ascii=False))
        lines.append("data: [DONE]")
        return lines

    def test_loop_aborts_pre_content(self):
        self._patch(self._loop_lines())
        events = []
        with self.assertRaises(llm.LLMLoopError):
            for ev in llm.chat_stream(self.EP, []):
                events.append(ev)
        self.assertTrue(events)  # some reasoning streamed before the trip

    def test_loop_error_carries_reasoning_tail(self):
        # the audit rows keep the looped thinking via e.tail — the raise
        # site is its only producer. The tail is everything fed to the
        # guard: the streamed reasoning plus the delta that tripped (feed
        # runs before the yield, so the tripping delta never streams)
        from medassistant import config
        self._patch(self._loop_lines())
        events = []
        with self.assertRaises(llm.LLMLoopError) as cm:
            for ev in llm.chat_stream(self.EP, []):
                events.append(ev)
        streamed = "".join(e["text"] for e in events
                           if e["type"] == "reasoning")
        phrase = "негиперпигментационные, негиперкератотические, "
        self.assertEqual(cm.exception.tail, streamed + phrase)
        self.assertIn("негиперпигментационные", cm.exception.tail)
        # str(e) is unchanged — the reason string stays the row's `error`
        self.assertTrue(str(cm.exception).startswith(
            "degenerate reasoning loop: unit x"))
        self.assertTrue(config.LOOP_TAIL_CHARS >= len(cm.exception.tail))

    def test_no_abort_after_content(self):
        # a loop after the first answer token must not abort the stream
        lines = ['data: {"choices":[{"delta":{"content":"Ответ"}}]}']
        lines += self._loop_lines()[1:]
        self._patch(lines)
        events = list(llm.chat_stream(self.EP, []))
        self.assertEqual(events[0], {"type": "content", "text": "Ответ"})
        self.assertEqual(len([e for e in events
                              if e["type"] == "reasoning"]), 8)

    def test_loop_guard_disabled(self):
        from medassistant import config
        orig = config.LOOP_GUARD
        config.LOOP_GUARD = False
        try:
            self._patch(self._loop_lines())
            events = list(llm.chat_stream(self.EP, []))
        finally:
            config.LOOP_GUARD = orig
        self.assertEqual(len(events), 9)

    def test_freq_penalty_in_payload_and_overrides_extra_body(self):
        self._patch(["data: [DONE]"])
        list(llm.chat_stream(self.EP, [], freq_penalty=0.5))
        self.assertEqual(json.loads(self.last_kw["content"])
                         ["frequency_penalty"], 0.5)
        ep = {**self.EP, "extra_body": {"frequency_penalty": 0.1}}
        self._patch(["data: [DONE]"])
        list(llm.chat_stream(ep, [], freq_penalty=0.5))
        self.assertEqual(json.loads(self.last_kw["content"])
                         ["frequency_penalty"], 0.5)

    def test_no_freq_penalty_by_default(self):
        self._patch(["data: [DONE]"])
        list(llm.chat_stream(self.EP, []))
        self.assertNotIn("frequency_penalty",
                         json.loads(self.last_kw["content"]))

    def test_dry_in_payload_and_overrides_extra_body(self):
        # the loop-retry dry_* dict lands in the payload and overrides any
        # same-named extra_body key (retry nudge semantics)
        dry = {"dry_multiplier": 0.8, "dry_base": 1.75,
               "dry_allowed_length": 2, "dry_penalty_last_n": 64,
               "dry_sequence_breakers": ["\u241e"]}
        self._patch(["data: [DONE]"])
        list(llm.chat_stream(self.EP, [], dry=dry))
        self.assertEqual(json.loads(self.last_kw["content"]), {
            "model": "m", "messages": [], "temperature": 0.0,
            "max_tokens": 2048, "stream": True, **dry})
        ep = {**self.EP, "extra_body": {"dry_multiplier": 0.0}}
        self._patch(["data: [DONE]"])
        list(llm.chat_stream(ep, [], dry=dry))
        self.assertEqual(
            json.loads(self.last_kw["content"])["dry_multiplier"], 0.8)

    def test_no_dry_by_default(self):
        # attempt-0 payload stays byte-identical: dry=None puts zero dry_*
        # keys in the payload
        self._patch(["data: [DONE]"])
        list(llm.chat_stream(self.EP, []))
        payload = json.loads(self.last_kw["content"])
        self.assertFalse([k for k in payload if k.startswith("dry_")])


class _SSEServer:
    """Minimal real HTTP/SSE server on 127.0.0.1 for the cancel tests: sends
    response headers, then either stays silent (the prefill window) or
    streams `data:` lines on a chunked body. Sets .client_gone when the peer
    (httpx) drops the connection; counts accepted requests (no-retry check).
    """

    LINE = 'data: {"choices":[{"delta":{"content":"ток"}}]}\n\n'.encode()

    def __init__(self, silent_s=0.0, line_interval_s=0.03, lines=400):
        self.silent_s = silent_s
        self.line_interval_s = line_interval_s
        self.n_lines = lines
        self.requests = 0
        self.client_gone = threading.Event()
        self._sock = socket.socket()
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self.port = self._sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def close(self):
        self._sock.close()

    def _serve(self):
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return  # listener closed — test over
            self.requests += 1
            try:
                self._handle(conn)
            except OSError:  # reset while idle — the drop we watch for
                self.client_gone.set()
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle(self, conn):
        conn.settimeout(20)
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = conn.recv(4096)
            if not chunk:
                return
            head += chunk
        head, _, rest = head.partition(b"\r\n\r\n")
        # drain the request body: leftover body bytes must not leak into the
        # silence phase's EOF watch below
        clen = 0
        for line in head.split(b"\r\n"):
            if line.lower().startswith(b"content-length:"):
                clen = int(line.split(b":", 1)[1])
        while len(rest) < clen:
            chunk = conn.recv(4096)
            if not chunk:
                return
            rest += chunk
        conn.sendall(b"HTTP/1.1 200 OK\r\n"
                     b"Content-Type: text/event-stream\r\n"
                     b"Transfer-Encoding: chunked\r\n\r\n")
        if self.silent_s:
            # prefill window: nothing flows; a FIN from the client shows up
            # as an empty recv, a reset as OSError — either is the drop
            conn.settimeout(self.silent_s + 15)
            if conn.recv(1) == b"":
                self.client_gone.set()
            return
        for _ in range(self.n_lines):
            if self.client_gone.is_set():
                return
            try:
                conn.sendall(b"%x\r\n" % len(self.LINE) + self.LINE + b"\r\n")
            except OSError:
                self.client_gone.set()
                return
            time.sleep(self.line_interval_s)
        conn.sendall(b"0\r\n\r\n")  # end of the chunked body


class TestStreamCancel(unittest.TestCase):
    """StreamCancel + LLMCancelled: set() drops the live connection so a
    reader blocked in prefill wakes at once, and a cancelled request is
    never retried."""

    def _endpoint(self, port):
        return {"base_url": f"http://127.0.0.1:{port}", "api_key": "",
                "model": "m", "extra_body": {}}

    def _stream_in_thread(self, port, cancel):
        out = {}

        def run():
            try:
                out["events"] = list(llm.chat_stream(
                    self._endpoint(port), [{"role": "user", "content": "q"}],
                    attempts=4, cancel=cancel))
            except Exception as e:  # the expected LLMCancelled lands here
                out["error"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t, out

    def test_cancel_wakes_blocked_reader_and_drops_connection(self):
        # prefill window: headers, then silence; cancel must raise
        # LLMCancelled long before the silence ends, and the server-side
        # peer must see the connection drop (llama-server then cancels generation)
        srv = _SSEServer(silent_s=8.0)
        try:
            cancel = llm.StreamCancel()
            t, out = self._stream_in_thread(srv.port, cancel)
            time.sleep(0.5)  # the request reached the silent read
            t0 = time.monotonic()
            cancel.set()
            t.join(timeout=5)
            self.assertFalse(t.is_alive(), "cancel must wake the blocked reader")
            self.assertLess(time.monotonic() - t0, 4)
            self.assertIsInstance(out.get("error"), llm.LLMCancelled)
            self.assertTrue(srv.client_gone.wait(timeout=10),
                            "the generation-side peer must see the drop")
        finally:
            srv.close()

    def test_cancel_between_lines_not_retried(self):
        # lines flow; a cancel between two events stops at once and the
        # transport makes exactly one request — no retry after a stop
        srv = _SSEServer()
        try:
            cancel = llm.StreamCancel()
            t, out = self._stream_in_thread(srv.port, cancel)
            time.sleep(0.3)  # a few events yielded already
            cancel.set()
            t.join(timeout=5)
            self.assertFalse(t.is_alive())
            self.assertIsInstance(out.get("error"), llm.LLMCancelled)
            self.assertEqual(srv.requests, 1)
            self.assertTrue(srv.client_gone.wait(timeout=10))
        finally:
            srv.close()

    def test_set_before_attach_fires_on_attach(self):
        cancel = llm.StreamCancel()
        cancel.set()
        fired = []
        cancel.attach(lambda: fired.append(1))
        self.assertEqual(fired, [1])

    def test_detach_removes_close(self):
        cancel = llm.StreamCancel()
        fired = []
        cancel.attach(lambda: fired.append(1))
        cancel.detach()
        cancel.set()
        self.assertEqual(fired, [])
        self.assertTrue(cancel.is_set())


class TestPayload(unittest.TestCase):
    EP = {"model": "m", "extra_body": {}}

    def test_extra_body_merge(self):
        p = llm._payload({"model": "m", "extra_body": {"thinking": {"type": "disabled"}}},
                         messages=[], temperature=0.0, max_tokens=5)
        self.assertEqual(p["thinking"], {"type": "disabled"})
        self.assertEqual(p["max_tokens"], 5)

    def test_json_schema_kw(self):
        schema = {"type": "object"}
        p = llm._payload(
            self.EP, messages=[],
            response_format={"type": "json_schema",
                             "json_schema": {"name": "out", "schema": schema}})
        self.assertEqual(p["response_format"]["json_schema"]["schema"], schema)


def _sse(piece, finish=None):
    return "data: " + json.dumps(
        {"choices": [{"delta": {"content": piece}, "finish_reason": finish}]},
        ensure_ascii=False)


class TestChatWatched(unittest.TestCase):
    """The labeler's select is read as a stream so a watch can judge the
    text WHILE it is generated (fail fast): a reason abandons the request at
    once - the response is closed, which makes llama-server cancel
    generation - nothing is replayed, and an unstopped call still hands back
    one text with its finish reason."""

    EP = {"base_url": "http://x", "api_key": "k", "model": "m", "extra_body": {}}
    SCHEMA = {"type": "object",
              "properties": {"picks": {"type": "array",
                                       "items": {"type": "string",
                                                 "enum": ["a"]},
                                       "maxItems": 1}},
              "required": ["picks"], "additionalProperties": False}

    def setUp(self):
        self._orig_sleep = llm._sleep
        llm._sleep = lambda i: None
        self._orig_stream = httpx.stream
        self.calls, self.responses, self.closed = [], [], 0

    def tearDown(self):
        llm._sleep = self._orig_sleep
        httpx.stream = self._orig_stream

    def _patch(self, plan):
        """One response per request in order: {"status", "lines", "raise",
        "after"} - SSE lines, with `raise` thrown once `after` lines were
        served - or an exception thrown instead of a response. The last
        entry serves every further request; each response counts the lines
        it served before it was closed."""
        test = self

        class Resp:
            def __init__(self, spec):
                self.status_code = spec.get("status", 200)
                self.text = "err body" if self.status_code >= 400 else ""
                self._lines = spec.get("lines", [])
                self._raise, self._after = spec.get("raise"), spec.get("after")
                self.served = 0

            def __enter__(self):
                return self

            def __exit__(self, *a):
                test.closed += 1
                return False

            def read(self):
                return b""

            def iter_lines(self):
                for line in self._lines:
                    self.served += 1
                    yield line
                    if self._after == self.served and self._raise is not None:
                        raise self._raise

        def fake(method, url, **kw):
            test.calls.append(kw)
            step = plan[min(len(test.calls) - 1, len(plan) - 1)]
            if isinstance(step, BaseException):
                raise step
            resp = Resp(step)
            test.responses.append(resp)
            return resp

        httpx.stream = fake

    def test_one_text_and_its_finish_reason(self):
        self._patch([{"lines": [_sse("\n\n{"), _sse('"a"'), _sse("}", "stop"),
                                "data: [DONE]"]}])
        out = llm.chat_watched(self.EP, [], json_schema=self.SCHEMA)
        self.assertEqual(out, ('\n\n{"a"}', "stop"))
        body = json.loads(self.calls[0]["content"].decode("utf-8"))
        self.assertIs(body["stream"], True)
        self.assertIn("grammar", body, "the select schema travels as a grammar")

    def test_json_mode_payload(self):
        self._patch([{"lines": [_sse("{}"), "data: [DONE]"]}])
        self.assertEqual(llm.chat_watched(self.EP, [], json_mode=True),
                         ("{}", None))
        body = json.loads(self.calls[0]["content"].decode("utf-8"))
        self.assertEqual(body["response_format"], {"type": "json_object"})

    def test_watch_stops_and_closes_the_request(self):
        lines = [_sse(p) for p in ("x", "y", "z")] + [_sse("never")] * 500
        self._patch([{"lines": lines}])
        seen = []

        def watch(text):
            seen.append(text)
            return "cycle x3" if text.endswith("xyz") else None

        with self.assertRaises(llm.LLMLoopError) as cm:
            llm.chat_watched(self.EP, [], watch=watch)
        self.assertEqual(str(cm.exception), "cycle x3")
        self.assertEqual(cm.exception.tail, "xyz")
        self.assertEqual(seen, ["x", "xy", "xyz"])
        self.assertEqual(self.responses[0].served, 3,
                         "abandoned at the stop, not drained")
        self.assertEqual(self.closed, 1,
                         "closing the response is what cancels generation")
        self.assertEqual(len(self.calls), 1,
                         "a stopped request is never replayed")

    def test_retried_only_before_the_first_piece(self):
        self._patch([httpx.ConnectError("down"),
                     {"lines": [_sse("a"), "data: [DONE]"]}])
        self.assertEqual(llm.chat_watched(self.EP, [], attempts=4),
                         ("a", None))
        self.assertEqual(len(self.calls), 2)

    def test_transport_error_after_a_piece_is_final(self):
        self._patch([{"lines": [_sse("a"), _sse("b")],
                     "raise": httpx.ReadTimeout("slow"), "after": 1}])
        with self.assertRaises(llm.LLMError) as cm:
            llm.chat_watched(self.EP, [], attempts=4)
        self.assertIn("mid-stream", str(cm.exception))
        self.assertEqual(len(self.calls), 1)

    def test_rejection_raises_at_once_with_its_status(self):
        self._patch([{"status": 400, "lines": []}])
        with self.assertRaises(llm.LLMError) as cm:
            llm.chat_watched(self.EP, [])
        self.assertEqual(cm.exception.status, 400)
        self.assertEqual(len(self.calls), 1)

    def test_429_is_retried(self):
        self._patch([{"status": 429, "lines": []},
                     {"lines": [_sse("a"), "data: [DONE]"]}])
        self.assertEqual(llm.chat_watched(self.EP, []), ("a", None))
        self.assertEqual(len(self.calls), 2)

    def test_exhaustion_raises_the_last_error(self):
        self._patch([{"status": 503, "lines": []}])
        with self.assertRaises(llm.LLMError) as cm:
            llm.chat_watched(self.EP, [], attempts=3)
        self.assertEqual(cm.exception.status, 503)
        self.assertEqual(len(self.calls), 3)


if __name__ == "__main__":
    unittest.main()

