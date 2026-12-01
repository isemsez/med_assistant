"""Audit-log aggregates for /api/stats and the /admin page.

Reads logs/audit.jsonl line by line (tolerant to bad lines), keeps records
inside a trailing window, and returns counters, latency and the last errors;
beside them, the errors of the shipped example conversations from their own
log, read whole. Pure Python over the existing audit trail — no new
dependencies (the monitoring is built in: the stack is laptop-only).
"""

import datetime
import json
from collections import Counter
from pathlib import Path

from .audit import TS_FMT

# Parse cache: /api/stats re-read and re-parsed the ENTIRE audit trail (all
# rotation generations) on every request — /admin auto-refreshes every 30 s,
# stealing parse CPU from llama.cpp generation. Parsed records are memoized
# per file keyed by (size, mtime_ns): an unchanged generation parses once
# and is reused (rotated files never change again), the active file
# re-parses only when it actually grew. The days-window filter and every
# aggregate still recompute per request, so the window semantics are exact;
# memory is bounded by the same rotation cap.
_PARSE_CACHE = {}  # path -> {"key": (size, mtime_ns), "records": [dict]}

# the records /admin lists as errors and counts in «Надёжность». The loop
# rows are errors too (owner decision: «why зацикливание размышлений is not
# in Последние ошибки»): the watchdog's cut is a failure the doctor sees,
# whether the retry then saved the answer or the picks were dropped.
ERROR_STAGES = {"stage_stop", "labeler_extract_invalid", "labeler_select_invalid",
                "labeler_schema_fallback", "appendix_crash",
                "answerer_loop_abort", "labeler_select_loop"}
LOOP_STAGES = {"answerer": "answerer_loop_abort", "select": "labeler_select_loop"}
LATENCY_BY_STAGE = {  # record stage -> latency field source
    "answerer": "raw_answer",
    "extract": "labeler_extract",
    "search": "search",
    "select": "labeler_select",
}


def _now_naive(dt):
    """Aware datetime -> naive Moscow-local wall clock (the ts format is
    naive local); naive passes through."""
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def _parse_ts(rec):
    """ts -> naive Moscow-local datetime: the current format first
    (audit.TS_FMT), legacy ISO-UTC lines (still in rotation windows)
    convert to the same wall clock."""
    try:
        return datetime.datetime.strptime(rec["ts"], TS_FMT)
    except (KeyError, ValueError, TypeError):
        pass
    try:
        return _now_naive(datetime.datetime.fromisoformat(rec["ts"]))
    except (KeyError, ValueError, TypeError):
        return None


def _mean(xs):
    return round(sum(xs) / len(xs), 2) if xs else None


def _audit_files(p):
    """Active file plus rotated generations, oldest first (newest last)."""
    files = []
    rotated = []
    for f in p.parent.glob(p.name + ".*"):
        suffix = f.name[len(p.name) + 1:]
        if suffix.isdigit():
            rotated.append((int(suffix), f))
    rotated.sort(reverse=True)  # .N (oldest) .. .1
    files.extend(f for _, f in rotated)
    files.append(p)
    return files


def _read_parsed(f):
    """{"key", "records", "raw"} for one audit file, memoized by
    (size, mtime_ns): `records` are the parsed dicts, `raw` the non-blank
    line count — the difference is the file's bad-JSON line count, kept for
    the `skipped` honesty counter without re-parsing."""
    st = f.stat()
    key = (st.st_size, st.st_mtime_ns)
    cached = _PARSE_CACHE.get(str(f))
    if cached is not None and cached["key"] == key:
        return cached
    records = []
    raw = 0
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw += 1
        try:
            records.append(json.loads(line))
        except ValueError:
            pass
    entry = {"key": key, "records": records, "raw": raw}
    _PARSE_CACHE[str(f)] = entry
    return entry


def read_records(path, days=None, now=None):
    """Records inside the trailing window across ALL generations.

    Returns (records, skipped): records are newest-last; skipped counts lines
    that were valid enough to open but unusable (bad JSON, unparseable ts
    inside the file). days=None keeps all. Parsing is memoized per file
    (_PARSE_CACHE); each call re-runs only the window filter and aggregates.
    """
    p = Path(path)
    if not p.is_file():
        return [], 0
    if days is not None:
        now = _now_naive(now or datetime.datetime.now())
        cutoff = now - datetime.timedelta(days=days)
    out, skipped = [], 0
    for f in _audit_files(p):
        if not f.is_file():
            continue
        entry = _read_parsed(f)
        skipped += entry["raw"] - len(entry["records"])
        for rec in entry["records"]:
            if days is not None:
                ts = _parse_ts(rec)
                if ts is None or ts < cutoff:
                    if ts is None:
                        skipped += 1
                    continue
            out.append(rec)
    return out, skipped


def _error_item(r):
    """One row of the admin page's error lists. A loop row says why in
    `reason`; every other error row in `error`."""
    return {
        "ts": r.get("ts"), "stage": r.get("stage"),
        "stop_stage": r.get("stop_stage"),
        "disease": r.get("disease"),
        "error": (r.get("error") or r.get("reason") or "")[:200]}


def example_errors(path):
    """The errors of the shipped example conversations, newest first. Their
    logs travel with the chat list (docs/example_chats/*.audit.jsonl, built
    into data/example_audit.jsonl) and are read whole: the conversations are
    old by design, and the live window of /admin is always past them."""
    records, _ = read_records(path)
    return [_error_item(r) for r in reversed(records)
            if r.get("stage") in ERROR_STAGES]


def collect(path, days=7, now=None, example_path=None):
    """Aggregates of the live audit trail inside the window; with
    example_path, also the example conversations' errors (not windowed, not
    counted in any other figure: they are not the doctor's own usage)."""
    records, skipped = read_records(path, days=days, now=now)
    stages = Counter(r.get("stage") for r in records)

    status = Counter(r.get("status") for r in records
                     if r.get("stage") == "appendix_done")
    stops = Counter((r.get("stop_stage") or "?")
                    for r in records if r.get("stage") == "stage_stop")
    picks_recs = [r for r in records if r.get("stage") == "picks"]
    auto = sum(1 for r in picks_recs if r.get("auto"))

    latency = {}
    for stage, rec_stage in LATENCY_BY_STAGE.items():
        durs = [r["dur_s"] for r in records
                if r.get("stage") == rec_stage and isinstance(r.get("dur_s"), (int, float))]
        latency[stage] = ({"n": len(durs), "mean": _mean(durs),
                           "max": max(durs) if durs else None})

    last_errors = []
    for r in reversed(records):
        if r.get("stage") in ERROR_STAGES:
            last_errors.append(_error_item(r))
        if len(last_errors) >= 5:
            break

    return {
        "window_days": days,
        "skipped_records": skipped,
        "turns": stages.get("question", 0),
        "pdf_turns": stages.get("pdf_query", 0),
        "answers": stages.get("raw_answer", 0),
        "user_stops": stages.get("user_stop", 0),
        "appendix_status": dict(status),
        "stage_stop": dict(stops),
        "invalid": {"extract": stages.get("labeler_extract_invalid", 0),
                    "select": stages.get("labeler_select_invalid", 0)},
        "schema_fallback": stages.get("labeler_schema_fallback", 0),
        "appendix_crash": stages.get("appendix_crash", 0),
        "loops": {name: stages.get(stage, 0) for name, stage in LOOP_STAGES.items()},
        "picks": {"calls": len(picks_recs), "auto": auto},
        "latency_s": latency,
        "last_errors": last_errors,
        "example_errors": example_errors(example_path) if example_path else [],
    }
