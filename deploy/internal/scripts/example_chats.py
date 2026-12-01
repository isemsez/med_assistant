"""The example conversations a fresh chat list opens on: readable files in
docs/example_chats/, turned into a sessions database.

The files are the single source for both roles. The setup button writes
data/sessions.sqlite from them where no chat list exists yet (a developer's
first start then opens on the same five chats the doctor sees), and the zip
build writes the chat list that ships to the doctor.

    build   docs/example_chats/*.json -> one fresh sessions DB
    export  chosen conversations of a chat list -> docs/example_chats/

The conversations are copied UNEDITED (owner decision: ship with faults - a
small model has its faults): titles, timestamps, card pins, pdf zones, answer
texts and reasoning exactly as stored. Only the row ids are renumbered.
Both commands refuse a conversation that would ship a dead reference: a
guideline missing from the register, a card file that no longer exists.

Standard library only; runs on the embedded runtime (python\\python.exe -I).
"""

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from medassistant import config  # noqa: E402
from medassistant.store import SCHEMA  # noqa: E402

DEFAULT_DIR = REPO_ROOT / "docs" / "example_chats"
# one file per conversation: the session row, then its messages in order
SESSION_KEYS = ("title", "created_at", "updated_at", "card_file")
MESSAGE_KEYS = ("role", "content", "created_at", "kind", "drug_map",
                "reasoning", "appendix")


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


def build(examples_dir, out, docs_path, cards_dir):
    """Write a fresh sessions DB holding exactly the example conversations."""
    files = sorted(Path(examples_dir).glob("*.json"))
    if not files:
        raise SystemExit(f"no *.json conversations in {examples_dir}")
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


def export(src, ids, out_dir, docs_path, cards_dir):
    """Copy the chosen conversations of a chat list into docs/example_chats/
    (read-only on the source); the folder is rewritten as a whole, so a
    conversation dropped from --ids does not linger."""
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
    for old in out_dir.glob("*.json"):
        old.unlink()
    for path, conv in data:
        path.write_text(json.dumps(conv, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        # the file must give back exactly the rows it was written from
        if json.loads(path.read_text(encoding="utf-8")) != conv:
            raise SystemExit(f"{path.name}: does not read back verbatim")
    return data


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="docs/example_chats/*.json -> a fresh sessions DB")
    b.add_argument("--examples", default=str(DEFAULT_DIR))
    b.add_argument("--out", required=True, help="sessions DB to write")
    e = sub.add_parser("export", help="chosen chats of a chat list -> docs/example_chats/")
    e.add_argument("--src", default=str(config.SESSIONS_DB),
                   help="chat list to copy from (read-only)")
    e.add_argument("--ids", required=True,
                   help="comma-separated session ids, oldest first")
    e.add_argument("--out", default=str(DEFAULT_DIR))
    for p in (b, e):
        p.add_argument("--docs", default=str(config.DOCS_META_PATH))
        p.add_argument("--cards", default=str(config.CARD_DIR))
    args = ap.parse_args(argv)

    if args.cmd == "build":
        out, n_sessions, n_messages = build(args.examples, args.out, args.docs,
                                            args.cards)
        print(f"wrote {out} ({n_sessions} conversations, {n_messages} messages)")
        return
    ids = [int(x) for x in args.ids.split(",") if x.strip()]
    for path, conv in export(args.src, ids, args.out, args.docs, args.cards):
        npdf = sum(len(pdf_rows(m["appendix"])) for m in conv["messages"])
        print(f"{path.name}: {len(conv['messages'])} messages, "
              f"{npdf} guideline rows")


if __name__ == "__main__":
    main()
