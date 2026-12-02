"""The example conversations a fresh chat list opens on: readable files in
docs/example_chats/, turned into a sessions database.

The files are the single source for both roles. The setup button writes
data/sessions.sqlite from them where no chat list exists yet (a developer's
first start then opens on the same six chats the doctor sees), and the zip
build writes the chat list that ships to the doctor. A conversation may
carry its logs: <name>.audit.jsonl next to it holds the audit records of
its turns, and both roles gather those into data/example_audit.jsonl, which
/admin reads for the errors of the example conversations.

    build   docs/example_chats/*.json -> one fresh sessions DB
    export  chosen conversations of a chat list -> docs/example_chats/
    audit   docs/example_chats/*.audit.jsonl -> one example log

The conversations are copied UNEDITED (owner decision: ship with faults - a
small model has its faults): titles, timestamps, card pins, pdf zones, answer
texts and reasoning exactly as stored. Only the row ids are renumbered. The
logs are copied the same way. Both commands refuse a conversation that would
ship a dead reference: a guideline missing from the register, a card file
that no longer exists.

Standard library only; runs on the embedded runtime (python\\python.exe -I).
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from medassistant import config, stats  # noqa: E402
from medassistant.audit import SEPARATED_STAGES  # noqa: E402
from medassistant.store import SCHEMA  # noqa: E402

DEFAULT_DIR = REPO_ROOT / "docs" / "example_chats"
# one file per conversation: the session row, then its messages in order
SESSION_KEYS = ("title", "created_at", "updated_at", "card_file")
MESSAGE_KEYS = ("role", "content", "created_at", "kind", "drug_map",
                "reasoning", "appendix")
# a conversation's logs: the same file name plus this, one audit record per
# line as the audit trail writes them
AUDIT_SUFFIX = ".audit.jsonl"
# a turn of the audit trail: opens with the question (or a pdf query) and
# ends with the finished appendix, a stopped stage or the user's stop
TURN_STARTS = frozenset({"question", "pdf_query"})
TURN_ENDS = frozenset({"appendix_done", "stage_stop", "user_stop"})
# written by the server outside any turn: never a conversation's own
OUTSIDE_TURN = frozenset({"backup_failed", "select_cache_reset"})


def _codes(docs_path):
    rows = json.loads(Path(docs_path).read_text(encoding="utf-8"))
    return {row["code_version"] for row in rows}


def pdf_rows(appendix):
    """Every guideline row a stored appendix names: picks and filtered."""
    if not appendix:
        return []
    return ([p for g in appendix["by_disease"] for p in g["picks"]]
            + appendix["filtered_out"])


def check(data, where, codes, cards_dir):
    """Well-formed, opens with a user question, names nothing dead."""
    if set(data) != set(SESSION_KEYS) | {"messages"}:
        raise SystemExit(f"{where}: keys must be {SESSION_KEYS + ('messages',)}")
    msgs = data["messages"]
    if not msgs or msgs[0]["role"] != "user":
        raise SystemExit(f"{where}: must open with a user question")
    for m in msgs:
        if set(m) != set(MESSAGE_KEYS):
            raise SystemExit(f"{where}: message keys must be {MESSAGE_KEYS}")
    if data["card_file"] and not (Path(cards_dir) / data["card_file"]).is_file():
        raise SystemExit(f"{where}: card file missing: {data['card_file']}")
    for m in msgs:
        for r in pdf_rows(m["appendix"]):
            if r["code_version"] not in codes:
                raise SystemExit(f"{where}: guideline {r['code_version']} is "
                                 f"not in the register")


def _json(value):
    return json.dumps(value, ensure_ascii=False) if value is not None else None


def _write_records(path, records):
    """One record per line the way the audit trail writes them: a blank
    line before a question, so the turns read apart by eye."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            if rec.get("stage") in SEPARATED_STAGES:
                f.write("\n")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def session_records(records, sid):
    """The audit records of one conversation's turns, in trail order.

    A record carries the session id only sometimes (the answer, the diseases
    and the picks do; the labeler's raw outputs and the loop rows do not), so
    a record without one belongs to the turn that is running then - the
    newest open turn, for want of a mark on the record; while two turns
    overlap it goes to the newer one. A turn that never ended (a crash) is
    simply left under the newer ones."""
    own, stack = [], []
    for rec in records:
        stage, rec_sid = rec.get("stage"), rec.get("session_id")
        if stage in TURN_STARTS and rec_sid is not None:
            if rec_sid in stack:
                stack.remove(rec_sid)
            stack.append(rec_sid)
            if rec_sid == sid:
                own.append(rec)
        elif rec_sid is None:
            if stack and stack[-1] == sid and stage not in OUTSIDE_TURN:
                own.append(rec)
        elif rec_sid == sid:
            own.append(rec)
            if stage in TURN_ENDS and sid in stack:
                stack.remove(sid)
        elif stage in TURN_ENDS and rec_sid in stack:
            stack.remove(rec_sid)
    return own


def audit(examples_dir, out):
    """Every shipped example log, in file order, as the one log /admin reads.
    No sidecar means no file: a stale one is removed."""
    records = []
    for f in sorted(Path(examples_dir).glob("*" + AUDIT_SUFFIX)):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    out = Path(out)
    if records:
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_records(out, records)
    else:
        out.unlink(missing_ok=True)
    return out, len(records)


def build(examples_dir, out, docs_path, cards_dir, audit_out=None):
    """Write a fresh sessions DB holding exactly the example conversations;
    with audit_out, also the one example log made of their sidecars (written
    first: a bad sidecar stops the build before the chat list exists)."""
    files = sorted(Path(examples_dir).glob("*.json"))
    if not files:
        raise SystemExit(f"no *.json conversations in {examples_dir}")
    if audit_out is not None:
        audit(examples_dir, audit_out)
    codes = _codes(docs_path)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # via a sibling temp file: a build that dies midway must not leave a
    # half-written DB behind under the final name
    tmp = out.with_name(out.name + ".tmp")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    try:
        conn.execute("PRAGMA journal_mode=DELETE")  # one self-contained file
        conn.executescript(SCHEMA)
        mid = 0
        for sid, f in enumerate(files, 1):
            data = json.loads(f.read_text(encoding="utf-8"))
            check(data, f.name, codes, cards_dir)
            conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at, card_file) "
                "VALUES (?,?,?,?,?)",
                (sid, data["title"], data["created_at"], data["updated_at"],
                 data["card_file"]))
            for m in data["messages"]:
                mid += 1
                conn.execute(
                    "INSERT INTO messages (id, session_id, role, content, "
                    "appendix_json, reasoning, kind, drug_map, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (mid, sid, m["role"], m["content"], _json(m["appendix"]),
                     m["reasoning"], m["kind"], _json(m["drug_map"]),
                     m["created_at"]))
        conn.commit()
        conn.execute("VACUUM")
    except BaseException:  # a refused build leaves no half-written file
        conn.close()
        tmp.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(tmp, out)
    return out, len(files), mid


def _slug(title, maxlen=48):
    """File-name form of a title: lower-case words joined by underscores."""
    out = ""
    for word in re.findall(r"\w+", title.lower().replace("ё", "е")):
        if out and len(out) + 1 + len(word) > maxlen:
            break
        out = f"{out}_{word}" if out else word
    return out[:maxlen] or "chat"


def export(src, ids, out_dir, docs_path, cards_dir, audit_path=None):
    """Copy the chosen conversations of a chat list into docs/example_chats/
    (read-only on the source); the folder is rewritten as a whole, so a
    conversation dropped from --ids does not linger. With audit_path, every
    conversation that the audit trail (all its rotations) still knows leaves
    with its logs beside it."""
    conn = sqlite3.connect(
        f"file:{Path(src).resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    codes = _codes(docs_path)
    data = []
    try:
        for n, sid in enumerate(ids, 1):
            sess = conn.execute("SELECT * FROM sessions WHERE id=?",
                                (sid,)).fetchone()
            if sess is None:
                raise SystemExit(f"session {sid}: not found in {src}")
            rows = conn.execute("SELECT * FROM messages WHERE session_id=? "
                                "ORDER BY id", (sid,)).fetchall()
            conv = {k: sess[k] for k in SESSION_KEYS}
            conv["messages"] = [{
                "role": m["role"], "content": m["content"],
                "created_at": m["created_at"], "kind": m["kind"],
                "drug_map": json.loads(m["drug_map"]) if m["drug_map"] else None,
                "reasoning": m["reasoning"],
                "appendix": (json.loads(m["appendix_json"])
                             if m["appendix_json"] else None),
            } for m in rows]
            where = f"session {sid}"
            check(conv, where, codes, cards_dir)
            title = (sess["title"] or rows[0]["content"]).strip()
            data.append((out_dir / f"{n:02d}-{_slug(title)}.json", conv))
    finally:
        conn.close()
    logs = []
    if audit_path is not None and Path(audit_path).is_file():
        trail, _ = stats.read_records(audit_path)
        logs = [(path.with_name(path.name[:-len(".json")] + AUDIT_SUFFIX),
                 found)
                for (path, _), sid in zip(data, ids)
                for found in [session_records(trail, sid)] if found]
    for old in list(out_dir.glob("*.json")) + list(out_dir.glob("*.jsonl")):
        old.unlink()
    for path, conv in data:
        path.write_text(json.dumps(conv, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        # the file must give back exactly the rows it was written from
        if json.loads(path.read_text(encoding="utf-8")) != conv:
            raise SystemExit(f"{path.name}: does not read back verbatim")
    for path, found in logs:
        _write_records(path, found)
    return data


def _shown(path):
    """The path as a console line shows it: under the temp folder (the zip
    build's work folder) it reads %TEMP%\\..., short enough for one line."""
    try:
        under = Path(path).resolve().relative_to(
            Path(tempfile.gettempdir()).resolve())
    except ValueError:
        return str(path)
    return str(Path("%TEMP%") / under)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="docs/example_chats/*.json -> a fresh sessions DB")
    b.add_argument("--examples", default=str(DEFAULT_DIR))
    b.add_argument("--out", required=True, help="sessions DB to write")
    b.add_argument("--audit-out",
                   help="also write the one example log to this file")
    e = sub.add_parser("export", help="chosen chats of a chat list -> docs/example_chats/")
    e.add_argument("--src", default=str(config.SESSIONS_DB),
                   help="chat list to copy from (read-only)")
    e.add_argument("--ids", required=True,
                   help="comma-separated session ids, oldest first")
    e.add_argument("--out", default=str(DEFAULT_DIR))
    e.add_argument("--audit", default=str(config.AUDIT_LOG_PATH),
                   help="audit trail to copy each conversation's logs from")
    a = sub.add_parser("audit", help="docs/example_chats/*.audit.jsonl -> one example log")
    a.add_argument("--examples", default=str(DEFAULT_DIR))
    a.add_argument("--out", required=True, help="example log to write")
    for p in (b, e):
        p.add_argument("--docs", default=str(config.DOCS_META_PATH))
        p.add_argument("--cards", default=str(config.CARD_DIR))
    args = ap.parse_args(argv)

    if args.cmd == "build":
        out, n_sessions, n_messages = build(args.examples, args.out, args.docs,
                                            args.cards, args.audit_out)
        print(f"wrote {_shown(out)} ({n_sessions} conversations, {n_messages} messages)")
        return
    if args.cmd == "audit":
        out, n = audit(args.examples, args.out)
        print(f"wrote {_shown(out)} ({n} log records)" if n
              else f"no example logs: nothing written for {_shown(out)}")
        return
    ids = [int(x) for x in args.ids.split(",") if x.strip()]
    for path, conv in export(args.src, ids, args.out, args.docs, args.cards,
                             args.audit):
        npdf = sum(len(pdf_rows(m["appendix"])) for m in conv["messages"])
        print(f"{path.name}: {len(conv['messages'])} messages, "
              f"{npdf} guideline rows")
        sidecar = path.with_name(path.name[:-len(".json")] + AUDIT_SUFFIX)
        if sidecar.is_file():
            n = sum(1 for line in sidecar.read_text(encoding="utf-8").splitlines()
                    if line.strip())
            print(f"{sidecar.name}: {n} log records")


if __name__ == "__main__":
    main()
