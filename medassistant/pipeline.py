"""Orchestrator: answerer -> labeler 1 (extract) -> tool -> labeler 2 (select)
-> renderer, with stage-stops and honest notes (architecture.md §3, §5).

No semantic retries: an invalid/empty labeler output or a dead embed endpoint
stops the pipeline with an error note; the raw answer is never modified.
Stage functions are injectable for offline tests and CLI mock runs.
"""

import json
import re
import time
from functools import partial

from . import appendix, config, llm, loopguard, prompts
from .select_cache import norm_disease

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {"diseases": {"type": "array", "items": {"type": "string"}}},
    "required": ["diseases"],
    "additionalProperties": False,
}
SELECT_SCHEMA = {
    "type": "object",
    "properties": {"picks": {"type": "array", "items": {"type": "string"}}},
    "required": ["picks"],
    "additionalProperties": False,
}
# Grammar cap on the per-candidate "reasoning" string in the per-call select
# schema (_real_select) — single source of truth for the schema dict and the
# audit reasoning_truncated check below. Must fit a whole 5-candidate
# enumeration of terse verdicts: a clamp that lands mid-list ships picks
# contradicting the verdicts that were cut off.
SELECT_REASONING_MAXLEN = 1400


PDF_PREFIX_TOKENS = {"pdf", "пдф"}


def split_pdf_prefix(text):
    """'pdf ХСН' / 'пдф ХСН' -> 'ХСН'; '' when the prefix stands alone;
    None when the text is not a pdf query."""
    parts = text.strip().split(None, 1)
    if parts and parts[0].lower() in PDF_PREFIX_TOKENS:
        return parts[1] if len(parts) > 1 else ""
    return None


class AppendixResult:
    def __init__(self, status, diseases=None, dropped=None, by_disease=None,
                 notes=None, appendix_text=None, filtered_out=None):
        self.status = status  # ok | extract_error | no_disease | search_error | select_error
        self.diseases = diseases or []
        self.dropped = dropped or []
        self.by_disease = by_disease or []
        self.notes = notes or []
        self.appendix_text = appendix_text
        self.filtered_out = filtered_out or []

    def to_payload(self):
        return {
            "status": self.status,
            "diseases": self.diseases,
            "dropped": self.dropped,
            "by_disease": self.by_disease,
            "notes": self.notes,
            "appendix_text": self.appendix_text,
            "filtered_out": self.filtered_out,
        }


def _title_key(text):
    """Lowercase, ё→е, punctuation collapsed — for title containment checks."""
    text = (text or "").lower().replace("ё", "е")
    return " ".join(re.sub(r"[^\w]+", " ", text).split())


def _dedup_key(name, age=None):
    """Identity for true-duplicate collapse: (title with parentheticals
    stripped, register audience). Same-NAME pairs are adult/pediatric
    versions of one guideline and must NEVER merge — collapsing by title
    alone kept the higher-scoring children's doc and attached it to an
    adult question. The register currently has no same-(title, audience)
    duplicates; the audience key keeps the collapse armed for refreshes."""
    return _title_key(re.sub(r"\([^)]*\)", " ", name or "")), (age or "").strip()


_AGE_MARKERS = {appendix.AGE_ADULT: "взрослые", appendix.AGE_CHILD: "дети",
                appendix.AGE_BOTH: "взрослые и дети"}


def _extract_user(question, answer):
    return f"Вопрос врача:\n{question}\n\nОтвет ассистента:\n{answer}"


def _select_user(question, answer, disease, cards):
    lines = [f"Вопрос врача:\n{question}"]
    if answer:
        lines.append(f"\nОтвет ассистента:\n{answer}")
    lines.append(f"\nЗаболевание: «{disease}»\n"
                 "\nКандидаты (идентификатор — название клинической рекомендации):")
    # `matched` (the indexed МКБ variant that pulled the candidate in,
    # when different from its name) lets the labeler see through
    # sound-alike noise instead of rubber-stamping every candidate. A term
    # SHARED by several candidates is printed on none of them: identical
    # parentheticals cannot pick one over another, and the 4B echoes such
    # a repeated hook verbatim until its reasoning loops.
    shown = [c.get("matched") for c in cards
             if c.get("matched") and c["matched"] != c["name"]]
    unique = {m for m in shown if shown.count(m) == 1}
    for i, c in enumerate(cards, 1):
        m = c.get("matched")
        extra = (f" (совпавший термин: «{m}»)"
                 if m and m != c["name"] and m in unique else "")
        # the audience marker (docs_meta `age`, enriched onto the card by
        # iter_appendix) is load-bearing: same-NAME pairs carry no age cue
        # in the title, so without it rule 4 cannot fire and the children's
        # version reaches adult questions
        marker = _AGE_MARKERS.get((c.get("age") or "").strip())
        age_part = f" ({marker})" if marker else ""
        lines.append(f"{i}. {c['code_version']} — {c['name']}{age_part}{extra}")
    # the skeleton tail is load-bearing: with it the model enumerates every
    # candidate with a verdict and picks correctly; an instruction-only tail
    # reasoned right but still emitted picks=[], and a prose example value
    # was echoed verbatim into the reasoning. Verdicts stay terse by design
    # («подходит или не подходит»): explained ones overflow the reasoning cap
    lines.append("\nВыведи JSON: {\"reasoning\": \"1. <идентификатор> — "
                 "<подходит или не подходит>. 2. …"
                 "\", "
                 "\"picks\": [идентификаторы подходящих кандидатов]}.")
    return "\n".join(lines)


def _select_reasoning_loop(reasoning):
    """Degenerate select reasoning -> short reason, else None.

    Two shapes, both loops in the answerer-watchdog sense: (a) a verbatim
    tail-spin — caught by reusing loopguard.LoopGuard on the complete
    string; (b) a numbered echo or cycle — the same item bodies under
    «1.», «2.»… prefixes, which the numbers hide from LoopGuard (and a
    cap-clamped tail chops the final copy mid-word). Item bodies are
    compared with the number stripped, and the TAIL must not end with
    >= 3 back-to-back copies of the same p-item block (p=1 is the plain
    echo, a whole list re-enumerated is p=3): a healthy list of distinct
    candidates never repeats a whole block, each body carries its id.
    A looped reasoning judged nothing — its picks are dropped by the
    caller, the title guard is the net."""
    if not isinstance(reasoning, str) or not reasoning.strip():
        return None
    spin = loopguard.LoopGuard().feed(reasoning)
    if spin:
        return spin
    bodies = []
    for part in re.split(r"(?<=[.!?])\s+", reasoning):
        body = re.sub(r"^\s*\d+[.)]\s*", "", part.strip())
        if body:
            bodies.append(body)
    n = len(bodies)
    # largest period first (the maximal cycle reads cleanest in audit);
    # up to p-1 trailing bodies may be a partial block — a cap-clamped
    # tail chops the final copy mid-item and must not hide the cycle
    for p in range(min(8, n // 3), 0, -1):
        for drop in range(p):
            m = n - drop
            if m < 3 * p:
                break
            block = bodies[m - p:m]
            reps = 1
            while (reps * p + p <= m
                   and bodies[m - (reps + 1) * p:m - reps * p] == block):
                reps += 1
            if reps >= 3:
                sample = " | ".join(b[:40] for b in block)[:80]
                return f"cycle x{reps} (p={p}): …{sample}"
    return None


# the reasoning string of a select answer that is still streaming: from the
# key's opening quote up to the first unescaped quote after it
_REASONING_SO_FAR = re.compile(r'"reasoning"\s*:\s*"((?:[^"\\]|\\.)*)', re.S)
# a candidate id as the select prompt writes them: digits, underscore, digits
_CANDIDATE_ID = re.compile(r"(?<!\d)(\d{1,4}_\d{1,3})(?!\d)")
# the reasoning cap as a safety net, counted on the raw stream: room for
# the closed string's tail (its quote, the picks of a whole group) and for
# a stream that has not even opened its reasoning string
_SELECT_RAW_MARGIN = 128


def _select_watch(text, ids):
    """Judge a select answer WHILE it streams, so a degenerate one fails
    fast (owner decision). Three signs, each a group that judged nothing:
    an item naming a candidate the prompt never showed (the model invents
    candidates - with rising ids a drift no repeat check can see; on the dev
    journal no sound answer ever did it), the loop check of
    _select_reasoning_loop on the reasoning string so far, and the grammar
    cap as the safety net - the grammar closes the string at
    SELECT_REASONING_MAXLEN, so a longer one means a looping model made
    llama-server drop the constraint (counted on the raw text from where
    the string opens: once the constraint is gone a stray quote must not
    blind the check). Returns the reason to stop for (it becomes the audit
    `reason`), else None."""
    m = _REASONING_SO_FAR.search(text)
    start = m.start(1) if m else 0
    reasoning = m.group(1) if m else text
    # an id that ends the stream may still grow a digit (ids stream a
    # digit at a time): only a delimited one counts
    invented = sorted({hit.group(0) for hit in _CANDIDATE_ID.finditer(text[start:])
                       if hit.end() < len(text) - start
                       and hit.group(0) not in ids})
    if invented:
        return "invented candidates: " + ", ".join(invented[:5])
    reason = _select_reasoning_loop(reasoning)
    if reason:
        return reason
    # the string itself past the cap, or - once a stray quote has ended it
    # early - the raw stream still running past the cap a whole tail later
    if (len(reasoning) > SELECT_REASONING_MAXLEN
            or len(text) - start > SELECT_REASONING_MAXLEN + _SELECT_RAW_MARGIN):
        return (f"reasoning passed the {SELECT_REASONING_MAXLEN}-char cap "
                "without closing")
    return None


def _retry_dry():
    """Per-request DRY sampler params for the loop-retry attempt (None = off)."""
    if config.LOOP_RETRY_DRY_MULTIPLIER <= 0:
        return None
    d = {"dry_multiplier": config.LOOP_RETRY_DRY_MULTIPLIER,
         "dry_base": config.LOOP_RETRY_DRY_BASE,
         "dry_allowed_length": config.LOOP_RETRY_DRY_ALLOWED_LENGTH,
         "dry_penalty_last_n": config.LOOP_RETRY_DRY_PENALTY_LAST_N}
    if config.LOOP_RETRY_DRY_BREAKERS:
        d["dry_sequence_breakers"] = [config.LOOP_RETRY_DRY_BREAKERS]
    return d


class Pipeline:
    def __init__(self, docs=None, index=None, abbr_map=None, audit=None,
                 candidate=None, labeler=None, embed=None,
                 extract_fn=None, search_fn=None, select_fn=None,
                 clinrec_dir=None, select_cache=None):
        self.docs = docs
        self.index = index
        self.abbr_map = abbr_map
        self.audit = audit
        self.candidate = candidate or config.CANDIDATE
        self.labeler = labeler or config.LABELER
        self.embed = embed or config.EMBED
        self.clinrec_dir = clinrec_dir or config.CLINREC_DIR
        self.extract_fn = extract_fn
        self.search_fn = search_fn
        self.select_fn = select_fn
        self.select_cache = select_cache

    # -- answerer ---------------------------------------------------------

    def _messages(self, question, history, card=None, drug=None):
        """Answerer prompt; `card=(display_name, text)` appends the
        patient-card block to the user message (architecture.md §9), and
        `drug=[{trade, inn}, ...]` the register-grounded МНН note
        (architecture.md §3[1]). The system prompt, history and the stored
        question are unaffected.

        The МНН note goes BEFORE the question: the 4B's thinking paraphrases
        the question into English on its first lines and phonetically
        re-identifies «валидол» as valium there — diazepam pharmacology then
        leaks into the answer under a correct МНН label. With the anchor in
        front of the question the binding wins."""
        drug_text = prompts.drug_block(drug)
        content = f"{drug_text}\n\n{question}" if drug_text else question
        if card is not None:
            display_name, text = card
            content = f"{content}\n\n{prompts.card_block(display_name, text)}"
        return ([{"role": "system", "content": prompts.SYSTEM_ANSWERER}]
                + list(history or [])
                + [{"role": "user", "content": content}])

    def stream_answer(self, question, history=None, max_tokens=None, card=None,
                      drug=None, cancel=None):
        """Yield answerer events: {"type": "reasoning"|"content", "text": ...},
        plus {"type": "reasoning_reset"} when a degenerate thinking loop was
        aborted and the stream restarted (one anti-repetition retry, then the
        error surfaces — see llm.chat_stream). `cancel` (llm.StreamCancel)
        aborts the stream with llm.LLMCancelled (user stop — dropped
        connection, never retried).
        Raises llm.LLMError on transport failure."""
        config.require(self.candidate, "CANDIDATE")
        for attempt in range(1 + config.LOOP_RETRIES):
            try:
                yield from llm.chat_stream(
                    self.candidate,
                    self._messages(question, history, card, drug),
                    max_tokens=max_tokens or config.ANSWERER_MAX_TOKENS,
                    freq_penalty=(config.LOOP_RETRY_FREQ_PENALTY
                                  if attempt else None),
                    dry=(_retry_dry() if attempt else None),
                    cancel=cancel)
                return
            except llm.LLMLoopError as e:
                if attempt >= config.LOOP_RETRIES:
                    raise
                if self.audit:
                    self.audit.log("answerer_loop_abort",
                                   attempt=attempt + 1, error=str(e),
                                   tail=getattr(e, "tail", None),
                                   retry_dry=config.LOOP_RETRY_DRY_MULTIPLIER)
                yield {"type": "reasoning_reset"}

    def answer(self, question, history=None, max_tokens=None, card=None,
               drug=None):
        """Non-streaming answer (whole string). Diagnostic probe for budget/
        timeout experiments — the product paths stream via stream_answer."""
        config.require(self.candidate, "CANDIDATE")
        return llm.chat(
            self.candidate, self._messages(question, history, card, drug),
            max_tokens=max_tokens or config.ANSWERER_MAX_TOKENS)

    # -- labeler calls ----------------------------------------------------

    def _labeler_chat(self, system, user, max_tokens, schema, watch=None):
        """One labeler call, json_schema with a json_object compatibility
        fallback. With `watch` the answer is read as a stream and judged
        while it generates (llm.chat_watched): the call then returns
        (text, finish_reason), and a watched stop raises LLMLoopError."""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        kw = {"watch": watch} if watch is not None else {}
        call = llm.chat_watched if watch is not None else llm.chat
        try:
            return call(self.labeler, messages, max_tokens=max_tokens,
                        json_schema=schema, **kw)
        except llm.LLMError as e:
            # server rejected the json_schema response format — one fallback
            # attempt. Only a 4xx REJECTION qualifies (status-based, not a
            # substring match): 429 is transport exhaustion, and re-issuing
            # an unconstrained call there would silently bypass the schema
            if not (e.status is not None and 400 <= e.status < 500
                    and e.status != 429):
                raise
            if self.audit:
                self.audit.log("labeler_schema_fallback", error=str(e),
                               status=e.status)
            return call(self.labeler, messages, max_tokens=max_tokens,
                        json_mode=True, **kw)

    @staticmethod
    def _parse_diseases(raw):
        """Labeler extract output -> clean deduped disease list."""
        try:
            data = llm.parse_json_object(raw)
            diseases = data["diseases"]
            if not isinstance(diseases, list) or not all(
                    isinstance(d, str) for d in diseases):
                raise llm.LLMError("diseases is not a list of strings")
        except (llm.LLMError, KeyError, TypeError) as e:
            raise llm.LLMError(str(e))
        seen, out = set(), []
        for d in diseases:
            d = d.strip()
            if d and d not in seen:
                seen.add(d)
                out.append(d)
        return out

    def _apply_extract_denylist(self, diseases):
        """The 4B extract often echoes its own prompt examples on
        administrative answers — an echo must never reach search /
        auto-pick / select (an echoed ХСН auto-picked a guideline at
        0.867). The examples are register-absent, so denying them loses
        nothing. Normalized exact match (lowercase, ё->е); dropped terms
        audited as `extract_denied`. Applied inside _extract_call so every
        pass is covered: answer-anchored, question fallback, manual (pdf)."""
        if not diseases:
            return diseases
        norm = lambda d: d.strip().lower().replace("ё", "е")
        dropped = [d for d in diseases if norm(d) in prompts.EXTRACT_DENYLIST]
        if dropped and self.audit:
            self.audit.log("extract_denied", dropped=dropped)
        if not dropped:
            return diseases
        return [d for d in diseases if norm(d) not in prompts.EXTRACT_DENYLIST]

    def _extract_call(self, system, user, manual=False, fallback=False):
        t0 = time.monotonic()
        raw = self._labeler_chat(system, user,
                                 config.LABELER_EXTRACT_MAX_TOKENS,
                                 EXTRACT_SCHEMA)
        if self.audit:
            kw = {"manual": True} if manual else {}
            if fallback:
                kw["fallback"] = True
            self.audit.log("labeler_extract", raw=raw,
                           dur_s=round(time.monotonic() - t0, 2), **kw)
        try:
            return self._apply_extract_denylist(self._parse_diseases(raw))
        except llm.LLMError as e:
            if self.audit:
                self.audit.log("labeler_extract_invalid", raw=raw, error=str(e))
            raise

    def _real_extract(self, question, answer):
        # answer-anchored; the bare question is a FALLBACK for empty answers
        # only (owner decision): analyzing both on every turn doubled the
        # extract calls, and near-form duplicates («инфаркт миокарда» from
        # the answer + «инфаркт» from the question) attached the wrong pdf.
        # A drifted non-empty answer is not covered — the doctor re-asks.
        # Empty-after-denylist counts as empty (all-denied == no_disease);
        # an LLMError in the answer pass is a transport failure, not
        # emptiness — no fallback, the turn stops honestly.
        answer_diseases = self._extract_call(prompts.SYSTEM_LABELER_EXTRACT,
                                             _extract_user(question, answer))
        if answer_diseases:
            return answer_diseases
        return self._extract_call(prompts.SYSTEM_LABELER_EXTRACT_QUESTION,
                                  question, fallback=True)

    def extract_manual(self, payload):
        """Labeler 1 in direct mode: parse a doctor-typed «pdf » payload
        into a clean disease list — labeler 1 normalizes the manual input
        and decides one vs several diseases."""
        return self._extract_call(prompts.SYSTEM_LABELER_EXTRACT_QUESTION,
                                  payload, manual=True)

    def _real_search(self, variants):
        config.require(self.embed, "EMBED")
        if self.index is None:
            from .gindex import load_index
            self.index = load_index()
        return self.index.search(variants, self.embed, top_k=config.TOP_K)

    def _real_select(self, question, answer, disease, cards, looped_out=None):
        """One select call PER RECOMMENDATION TITLE GROUP (owner decision):
        the 4B cannot enumerate a 5-candidate mixed list without
        degenerating, but judges 1-2 items reliably. Same-NAME adult/
        pediatric versions share ONE call — the audience choice is
        comparative, splitting the pair would hide the twin (owner
        constraint). Picks are unioned; a looped or invalid group fails
        only itself, and the title guard remains the net over the union.
        `looped_out` (a list) collects the ids of groups whose reasoning
        looped — the verdict cache must not freeze a degenerate judgment."""
        # no answer -> a manual pdf turn: the direct prompt matches what the
        # user message actually contains (no «ответ ассистента» section)
        system = (prompts.SYSTEM_LABELER_SELECT_DIRECT if not answer
                  else prompts.SYSTEM_LABELER_SELECT)
        groups = {}
        for c in cards:
            groups.setdefault(_dedup_key(c["name"])[0], []).append(c)
        picked = []
        for group in groups.values():
            picked += self._select_group(system, question, answer, disease,
                                         group, looped_out=looped_out)
        return picked

    def _select_group(self, system, question, answer, disease, group,
                      looped_out=None):
        """One labeler call over one title group (see _real_select)."""
        t0 = time.monotonic()
        # per-call schema: the pickable ids are exactly the group's
        # code_versions and the array is bounded by the group size — an
        # unbounded free-string array let a degenerate labeler loop ids
        # until truncation, and the unclosed object failed to parse.
        # "reasoning" comes FIRST: grammar mode forces the first generated
        # token to be "{", so the model cannot re-open think, and the GBNF
        # property order makes it reason per candidate inside the JSON
        # before picks (schema_to_grammar emits required properties in dict
        # order). The reasoning string is capped inside the grammar
        # (SELECT_REASONING_MAXLEN); at the cap it still parses
        schema = {"type": "object",
                  "properties": {
                      "reasoning": {"type": "string",
                                    "maxLength": SELECT_REASONING_MAXLEN},
                      "picks": {
                          "type": "array",
                          "items": {"type": "string",
                                    "enum": [c["code_version"]
                                             for c in group]},
                          "maxItems": len(group)}},
                  "required": ["reasoning", "picks"],
                  "additionalProperties": False}
        ids = [c["code_version"] for c in group]
        try:
            resp = self._labeler_chat(system,
                                      _select_user(question, answer, disease,
                                                   group),
                                      config.LABELER_SELECT_MAX_TOKENS,
                                      schema,
                                      watch=partial(_select_watch, ids=set(ids)))
        except llm.LLMLoopError as e:
            # judged nothing while it streamed: the connection was closed at
            # the first loop, or past the reasoning cap - the fate of a loop
            # found after a complete answer, seconds in instead of at the
            # token cap
            return self._select_looped(disease, ids, str(e), e.tail, t0,
                                       looped_out, aborted=True)
        # a stand-in without the watch answers with the bare text
        raw, finish = resp if isinstance(resp, tuple) else (resp, None)
        try:
            data = llm.parse_json_object(raw)
        except (llm.LLMError, KeyError, TypeError) as e:
            if finish == "length":
                # cut by the token cap before the object closed: a complete
                # answer always closes under the grammar, so this is a loop
                # the watch did not recognise - judged nothing as well
                return self._select_looped(
                    disease, ids,
                    f"cut at the token cap ({config.LABELER_SELECT_MAX_TOKENS})"
                    " before the object closed", raw, t0, looped_out)
            if self.audit:
                self.audit.log("labeler_select", disease=disease, group=ids,
                               raw=raw,
                               dur_s=round(time.monotonic() - t0, 2))
                self.audit.log("labeler_select_invalid", disease=disease,
                               group=ids, raw=raw, error=str(e))
            raise llm.LLMError(str(e))
        # a reasoning string exactly at the grammar cap means the clamp
        # landed mid-enumeration — the flag is purely observational, both
        # clamped shapes still parse the same
        r = data.get("reasoning") if isinstance(data, dict) else None
        if self.audit:
            kw = ({"reasoning_truncated": True}
                  if isinstance(r, str)
                  and len(r) == SELECT_REASONING_MAXLEN else {})
            self.audit.log("labeler_select", disease=disease, group=ids,
                           raw=raw, dur_s=round(time.monotonic() - t0, 2),
                           **kw)
        try:
            picks = data["picks"]
            if not isinstance(picks, list) or not all(
                    isinstance(p, str) for p in picks):
                raise llm.LLMError("picks is not a list of strings")
        except (llm.LLMError, KeyError, TypeError) as e:
            if self.audit:
                self.audit.log("labeler_select_invalid", disease=disease,
                               group=ids, raw=raw, error=str(e))
            raise llm.LLMError(str(e))
        # the lenient parse (picks-only fakes, CLI answer files) may emit
        # ids from other groups — a pick is kept only when it belongs to
        # THIS call's group, mirroring what the grammar would have forced
        seen, out = set(), []
        for p in picks:
            p = p.strip()
            if p and p in ids and p not in seen:
                seen.add(p)
                out.append(p)
        loop_reason = _select_reasoning_loop(r)
        if loop_reason:
            return self._select_looped(disease, ids, loop_reason, None, t0,
                                       looped_out, dropped=out)
        return out

    def _select_looped(self, disease, ids, reason, raw, t0, looped_out=None,
                       dropped=None, aborted=False):
        """A group whose reasoning looped judged nothing: its picks are
        dropped, NOT retried (invalid labeler output is never retried); only
        this group's picks die — the other groups and the title guard remain.
        `raw` is the partial text of a stream the watch stopped (`aborted`)
        or of one the token cap cut; a loop found in a complete answer is
        already logged whole by its `labeler_select` row."""
        if looped_out is not None:
            looped_out.extend(ids)
        if self.audit:
            kw = ({"raw": raw, "dur_s": round(time.monotonic() - t0, 2)}
                  if raw is not None else {})
            if aborted:
                kw["aborted"] = True
            self.audit.log("labeler_select_loop", disease=disease,
                           group=ids, reason=reason, dropped=dropped or [],
                           **kw)
        return []

    # -- appendix machinery -----------------------------------------------

    # audience markers (owner doctrine): when the turn names NO audience, a
    # same-NAME adult/pediatric pair must attach BOTH versions — the doctor
    # chooses himself; any marker (child OR adult wording) means the turn
    # states its audience and the guard stands down, leaving the choice to
    # the selector's rule 4
    _CHILD_MARKERS = ("ребен", "ребён", "детск", "младен", "новорожд",
                      "подростк", "педиатр")

    def _audience_bucket(self, question, answer):
        """Which audience words the turn names: "none" | "child" | "adult" |
        "child,adult" — the same marker family the audience guard stands
        down on. Part of the pair-verdict cache key: a «а у ребёнка?»
        follow-up must judge under its own key, not reuse the adult-flow
        verdict — with the register's same-NAME adult/pediatric pairs,
        audience is the one piece of turn context that legitimately changes
        the answer."""
        text = f"{question} {answer or ''}".lower()
        found = []
        if any(m in text for m in self._CHILD_MARKERS):
            found.append("child")
        if "взросл" in text:
            found.append("adult")
        return ",".join(found) if found else "none"

    def _audience_complete(self, question, answer, cards, picks):
        """Complete a half-picked adult/pediatric pair (owner doctrine:
        unclear audience -> BOTH versions, the doctor chooses). The 4B
        stamps one side unpredictably; when one side of a pair is picked,
        the missing side's best-scored twin is added. Fires only with ZERO
        audience markers in question+answer; «Взрослые, дети» docs cover
        both audiences and never need completion."""
        if self._audience_bucket(question, answer) != "none":
            return picks, None
        by_title = {}
        for c in cards:
            by_title.setdefault(_dedup_key(c["name"])[0], []).append(c)
        picked = set(picks)
        added = []
        for group in by_title.values():
            sides = {appendix.AGE_CHILD: [c for c in group if c.get("age") == appendix.AGE_CHILD],
                     appendix.AGE_ADULT: [c for c in group if c.get("age") == appendix.AGE_ADULT]}
            for mine, other in ((appendix.AGE_CHILD, appendix.AGE_ADULT),
                                (appendix.AGE_ADULT, appendix.AGE_CHILD)):
                if (sides[mine] and sides[other]
                        and any(c["code_version"] in picked
                                for c in sides[mine])
                        and not any(c["code_version"] in picked
                                    for c in sides[other])):
                    twin = sides[other][0]  # best-scored (retrieval order)
                    picked.add(twin["code_version"])
                    picks = picks + [twin["code_version"]]
                    added.append(twin["code_version"])
        return picks, (added or None)

    def _title_guard(self, disease, cards, picks):
        """Keep the one guideline whose title contains the disease verbatim.

        The think-suppressed labeler sometimes returns []/a subset even when
        a candidate's title is the disease itself. A unique verbatim title
        match is definitionally relevant, so it is appended when the selector
        dropped it. Ambiguous titles (two or more matches, e.g. adult vs
        pediatric forms) are left to the labeler.
        """
        key = _title_key(disease)
        if not key or not cards:
            return picks, None
        hits = [c for c in cards if key in _title_key(c.get("name", ""))]
        if len(hits) != 1:
            return picks, None
        cv = hits[0]["code_version"]
        if cv in picks:
            return picks, None
        return [*picks, cv], cv

    def _auto_pick(self, cards):
        """The clearly dominating candidate, or None (labeler 2 then runs).

        A single strong candidate makes the selection call redundant
        (owner decision). Top-1 must reach AUTO_PICK_MIN and beat the
        runner-up by AUTO_PICK_GAP (no runner-up -> dominating by definition).
        """
        if not config.AUTO_PICK or not cards:
            return None
        top = cards[0]
        if top["score"] < config.AUTO_PICK_MIN:
            return None
        if len(cards) == 1 or top["score"] - cards[1]["score"] >= config.AUTO_PICK_GAP:
            return top
        return None

    def iter_appendix(self, question, raw_answer, session_id=None, diseases=None,
                      extract_fn=None, search_fn=None, select_fn=None,
                      manual=False):
        """Generator over the appendix machinery (architecture.md §3[2]-[5]).

        Yields progress events {"stage": extract|search|auto_pick|select,
        "disease": ..., "code_version": ...}; the LAST event is
        {"stage": "done", "result": AppendixResult}. Stage fns are injectable
        for offline tests; `diseases` stubs labeler 1. `manual=True` runs
        labeler 1 in direct mode over `question` (the «pdf » payload) and
        rewords the no-disease note. A manual turn is input-only:
        `raw_answer` is forced empty so no earlier conversation leaks into
        the selection call.
        """
        if manual:
            raw_answer = ""
        if (diseases is None and extract_fn is None and self.extract_fn is None
                and self.labeler and self.labeler.get("base_url")):
            config.require(self.labeler, "LABELER")
        notes, by_disease, cand_by_disease = [], [], []

        # [2] labeler 1 — extraction
        if diseases is None:
            yield {"stage": "extract"}
            if extract_fn is not None:
                extract = extract_fn
            elif self.extract_fn is not None:
                extract = self.extract_fn
            elif manual:
                def extract(q, a):
                    return self.extract_manual(q)
            else:
                extract = self._real_extract
            try:
                diseases = extract(question, raw_answer)
            except llm.LLMError as e:
                if self.audit:
                    self.audit.log("stage_stop", stop_stage="labeler_extract",
                                   session_id=session_id, error=str(e))
                yield {"stage": "done", "result": AppendixResult(
                    "extract_error", notes=[appendix.NOTE_EXTRACT_ERROR])}
                return
        seen, cleaned = set(), []
        for d in diseases or []:
            d = d.strip()
            if d and d not in seen:
                seen.add(d)
                cleaned.append(d)
        diseases = cleaned
        if self.audit:
            kw = {"manual": True} if manual else {}
            self.audit.log("diseases", session_id=session_id,
                           diseases=diseases, **kw)

        if not diseases:
            yield {"stage": "done", "result": AppendixResult(
                "no_disease",
                notes=[appendix.NOTE_NO_DISEASE_MANUAL if manual
                       else appendix.NOTE_NO_DISEASE])}
            return

        processed, dropped = diseases[:config.DISEASE_CAP], diseases[config.DISEASE_CAP:]
        if dropped and self.audit:
            self.audit.log("disease_cap", session_id=session_id,
                           dropped=dropped, cap=config.DISEASE_CAP)

        search = search_fn or self.search_fn or (lambda variants: self._real_search(variants))
        # pair-verdict cache: only turns with a session id participate —
        # regression, canary and plain CLI runs pass none, so they always
        # exercise the live selector and never write verdicts
        cache = (self.select_cache
                 if self.select_cache is not None and session_id is not None
                 else None)
        bucket = self._audience_bucket(question, raw_answer)
        looped_ids = []  # this turn's groups whose select reasoning looped
        if select_fn is not None or self.select_fn is not None:
            select = select_fn or self.select_fn
        else:
            def select(q, a, d, c):
                return self._real_select(q, a, d, c, looped_out=looped_ids)

        for disease in processed:
            # [3] tool — guideline search
            variants = (self.abbr_map.variants(disease)
                        if self.abbr_map is not None else [disease])
            yield {"stage": "search", "disease": disease}
            t_search = time.monotonic()
            try:
                cards = search(variants)
            except llm.LLMError as e:
                if self.audit:
                    self.audit.log("stage_stop", stop_stage="search", disease=disease,
                                   session_id=session_id, error=str(e))
                yield {"stage": "done", "result": AppendixResult(
                    "search_error", diseases=processed, dropped=dropped,
                    by_disease=by_disease, notes=notes + [appendix.NOTE_SEARCH_ERROR])}
                return
            if self.audit:
                self.audit.log("search", disease=disease, session_id=session_id,
                               variants=variants,
                               cards=[c["code_version"] for c in cards],
                               dur_s=round(time.monotonic() - t_search, 2))
            if not cards:
                continue

            # audience enrichment: the retrieval card carries no age, docs_meta
            # does («Взрослые» / «Дети» / «Взрослые, дети») — from here the
            # select prompt marks the audience, dedup keys on it and the
            # appendix marks pediatric picks. Enriched copies: the search
            # result dicts are not ours to mutate (injected fakes share them)
            if self.docs:
                cards = [
                    dict(c, age=self.docs[c["code_version"]]["age"])
                    if self.docs.get(c["code_version"], {}).get("age")
                    else c
                    for c in cards]

            # true-duplicate collapse: keep ONE candidate per (title,
            # audience) — same-NAME pairs never merge (see _dedup_key). The
            # register currently holds zero same-(title, audience) docs;
            # the collapse stays armed for future refreshes
            dropped_dups, seen_keys = [], set()
            distinct = []
            for c in cards:
                k = _dedup_key(c["name"], c.get("age"))
                if k in seen_keys:
                    dropped_dups.append(c["code_version"])
                    continue
                seen_keys.add(k)
                distinct.append(c)
            if dropped_dups and self.audit:
                self.audit.log("search_dedup", disease=disease,
                               session_id=session_id, dropped=dropped_dups)
            cards = distinct

            # resolved candidates feed the flat filtered-out list: the UI
            # shows the verified picks and hides everything the selection
            # dropped behind one collapsible
            cand = (appendix.resolve_picks(
                        [c["code_version"] for c in cards], self.docs,
                        self.clinrec_dir)
                    if self.docs else
                    [{"code_version": c["code_version"],
                      "name": c["name"]} for c in cards])

            # pair-verdict lookup: a known RIGHT pair attaches without
            # judging; a known WRONG pair never attaches and renders grayed
            # among the filtered-out candidates; only unknown pairs still
            # need a judgment this turn
            known = {}
            if cache is not None:
                for c in cards:
                    v = cache.get(disease, bucket, c["code_version"])
                    if v:
                        known[c["code_version"]] = v
                if self.audit:
                    self.audit.log("select_cache", disease=disease,
                                   session_id=session_id,
                                   hit=len(known) == len(cards),
                                   known=len(known), total=len(cards))
            attachable = [c for c in cards
                          if known.get(c["code_version"],
                                       {}).get("verdict") != "wrong"]
            judged_cards = [c for c in cards
                            if c["code_version"] not in known]
            cached_right = [c["code_version"] for c in attachable
                            if known.get(c["code_version"],
                                         {}).get("verdict") == "right"]

            # [4] labeler 2 — selection, or auto-pick on a dominant candidate
            cached_hit = cache is not None and not judged_cards
            ran_select = False
            auto = False
            if cached_hit:
                # full coverage: every candidate pair carries a verdict, the
                # selection is fully determined — no labeler call, no score
                # check (the measured win: 81% of live select runs were
                # exact (session, disease) repeats, 87% of select seconds)
                yield {"stage": "select_cache", "disease": disease}
                picks = list(cached_right)
            else:
                auto_card = self._auto_pick(judged_cards)
                if auto_card is not None:
                    yield {"stage": "auto_pick", "disease": disease,
                           "code_version": auto_card["code_version"]}
                    picks = cached_right + [auto_card["code_version"]]
                    auto = True
                else:
                    # search is cheap, the labeler call is not: hand the
                    # candidate cards to the UI immediately; it filters them
                    # client-side when the final appendix payload arrives.
                    # Retrieval scores are display-free: only auto-pick
                    # consumes them. Decided pairs ship in their DECIDED
                    # state — a WRONG verdict grays out at once, a cached
                    # right pair is marked — so the doctor's 👎 is visible for
                    # the whole select cycle. Event copies only: `cand`
                    # feeds the stored payload and stays unannotated
                    yield {"stage": "select", "disease": disease,
                           "cards": [dict(c, verdict=known[c["code_version"]]["verdict"])
                                     if c["code_version"] in known else c
                                     for c in cand]}
                    try:
                        picks = cached_right + select(question, raw_answer,
                                                      disease, judged_cards)
                    except llm.LLMError as e:
                        if self.audit:
                            self.audit.log("stage_stop", stop_stage="labeler_select",
                                           disease=disease, session_id=session_id,
                                           error=str(e))
                        yield {"stage": "done", "result": AppendixResult(
                            "select_error", diseases=processed, dropped=dropped,
                            by_disease=by_disease,
                            notes=notes + [appendix.NOTE_SELECT_ERROR])}
                        return
                    ran_select = True
            # deterministic, context-aware guards run on every path —
            # judged, cached AND auto-pick: unclear audience attaches BOTH
            # versions of a pair even when auto-pick fired, and a
            # WRONG-verdict twin is not attachable, so a human-disliked
            # guideline is never rescued back in
            picks, guarded = self._title_guard(disease, attachable, picks)
            if guarded and self.audit:
                self.audit.log("select_title_guard", disease=disease,
                               session_id=session_id, code_version=guarded,
                               picks=picks)
            picks, completed = self._audience_complete(
                question, raw_answer, attachable, picks)
            if completed and self.audit:
                self.audit.log("select_audience_complete",
                               disease=disease, session_id=session_id,
                               added=completed, picks=picks)
            if self.audit:
                self.audit.log("picks", disease=disease, session_id=session_id,
                               picks=picks, auto=auto)
            if cache is not None and not cached_hit:
                # freeze this turn's judgment as machine verdicts: the
                # picked union post-guards is right, the rest wrong; a
                # looped group contributes nothing (those pairs stay unknown
                # and are re-judged next turn). Auto-pick settles ONLY what
                # it picked — candidates the labeler never judged stay
                # unknown, freezing them wrong would defeat the «из кэша»
                # re-judge promise. SelectCache never overwrites a human
                # revision
                looped = set(looped_ids)
                looped_ids.clear()
                picked = set(picks)
                if auto:
                    cache.put_machine(disease, bucket, {
                        c["code_version"]: "right"
                        for c in cards if c["code_version"] in picked
                        and c["code_version"] not in looped})
                else:
                    cache.put_machine(disease, bucket, {
                        c["code_version"]:
                            "right" if c["code_version"] in picked else "wrong"
                        for c in cards if c["code_version"] not in looped})

            resolved = (appendix.resolve_picks(picks, self.docs, self.clinrec_dir)
                        if self.docs else [])
            if resolved:
                # `audience` keys the row's revision buttons; `cached` marks
                # a no-call turn in the appendix («из кэша»); `cache_key` is
                # the server's verdict-key form (select_cache.norm_disease)
                # so the client does not re-implement it
                by_disease.append({"disease": disease, "audience": bucket,
                                   "cache_key": norm_disease(disease),
                                   "picks": resolved, "auto_pick": auto,
                                   "cached": cached_hit})
            cand_by_disease.append((disease, cand))

        appendix_text = appendix.render_appendix(by_disease)
        filtered_out = appendix.filtered_out(by_disease, cand_by_disease)
        for f in filtered_out:
            f["audience"] = bucket
        result = AppendixResult("ok", diseases=processed, dropped=dropped,
                                by_disease=by_disease, notes=notes,
                                appendix_text=appendix_text,
                                filtered_out=filtered_out)
        if self.audit:
            self.audit.log("appendix_done", session_id=session_id,
                           status=result.status,
                           appendix_text=appendix_text, notes=notes)
        yield {"stage": "done", "result": result}

    def run_appendix(self, question, raw_answer, session_id=None, diseases=None,
                     extract_fn=None, search_fn=None, select_fn=None,
                     manual=False):
        """Blocking wrapper over iter_appendix -> AppendixResult."""
        result = None
        for ev in self.iter_appendix(question, raw_answer, session_id=session_id,
                                     diseases=diseases, extract_fn=extract_fn,
                                     search_fn=search_fn, select_fn=select_fn,
                                     manual=manual):
            if ev.get("stage") == "done":
                result = ev["result"]
        return result


def load_pipeline(audit=None, with_index=True):
    """Fully wired Pipeline from config data assets (docs_meta, abbr, index)."""
    from .abbr import Abbr, load_abbr
    from .gindex import GuidelineIndex

    docs = config.load_docs_meta()
    abbr_map = (Abbr(load_abbr(config.ABBR_PATH))
                if config.ABBR_PATH.exists() else None)
    index = None
    if with_index:
        vec = config.INDEX_DIR / "vectors.npy"
        if vec.exists():
            index = GuidelineIndex.load(config.INDEX_DIR)
    select_cache = None
    if config.SELECT_CACHE:
        from .gindex import docs_hash
        from .select_cache import SelectCache
        select_cache = SelectCache(config.SELECT_CACHE_PATH,
                                   docs_hash(docs))
        if select_cache.was_reset() and audit:
            # register refreshed: every stored verdict references the old
            # id space — the cache starts empty and rebuilds through use
            audit.log("select_cache_reset", path=str(config.SELECT_CACHE_PATH))
    return Pipeline(docs=docs, index=index, abbr_map=abbr_map, audit=audit,
                    select_cache=select_cache)
