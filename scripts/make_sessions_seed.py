"""Build data/sessions_seed.sqlite — the example conversations of a fresh install.

A fresh install has no sessions DB, so the chat list would open empty; the
web app copies this seed over data/sessions.sqlite at startup (store.
seed_if_missing). The dev sessions DB is read READ-ONLY and the
conversations listed in SEED are copied UNEDITED (owner decision: ship with
faults — a small model has its faults): titles, timestamps, card pins, pdf
zones, answer texts and reasoning exactly as stored. Only the row ids are
renumbered (sessions 1..N, messages 1..M). The pair-verdict cache is not
shipped, so a fresh install shows the stored zones as they are.

The build fails loudly on a conversation that would ship a dead link: a pdf
missing from the register or the corpus, a card file that no longer exists.

    python scripts/make_sessions_seed.py
"""

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from medassistant import config  # noqa: E402
from medassistant.store import SCHEMA  # noqa: E402

# The shipped conversations: dev session ids, oldest first.
SEED = [19, 60, 73, 89, 97, 110]


def check_links(rows, docs, where):
    """Every pdf the conversation names must resolve to a file on disk."""
    for m in rows:
        if not m["appendix_json"]:
            continue
        payload = json.loads(m["appendix_json"])
        entries = ([p for g in payload["by_disease"] for p in g["picks"]]
                   + payload["filtered_out"])
        for e in entries:
            file = (docs.get(e["code_version"]) or {}).get("file")
            if not file or not (config.CLINREC_DIR / file).is_file():
                raise SystemExit(
                    f"{where}, message {m['id']}: pdf missing for "
                    f"{e['code_version']} — fix the register/corpus or drop "
                    f"the session from SEED")


def build(src, out):
    docs = config.load_docs_meta()
    src_conn = sqlite3.connect(
        f"file:{Path(src).resolve().as_posix()}?mode=ro", uri=True)
    src_conn.row_factory = sqlite3.Row

    out = Path(out)
    tmp_out = out.with_name(out.name + ".tmp")
    conn = sqlite3.connect(tmp_out)
    # one self-contained file: the app copies it as-is, sidecar-free
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.executescript(SCHEMA)
    mid = 0
    for new_id, dev_id in enumerate(SEED, 1):
        where = f"session {dev_id}"
        sess = src_conn.execute("SELECT * FROM sessions WHERE id=?",
                                (dev_id,)).fetchone()
        if sess is None:
            raise SystemExit(f"{where}: not found in {src}")
        rows = src_conn.execute(
            "SELECT * FROM messages WHERE session_id=? ORDER BY id",
            (dev_id,)).fetchall()
        if not rows or rows[0]["role"] != "user":
            raise SystemExit(f"{where}: must open with a user question")
        check_links(rows, docs, where)
        if sess["card_file"] and not (config.CARD_DIR / sess["card_file"]).is_file():
            raise SystemExit(f"{where}: card file missing: {sess['card_file']}")

        conn.execute(
            "INSERT INTO sessions (id, title, created_at, updated_at, card_file) "
            "VALUES (?,?,?,?,?)",
            (new_id, sess["title"], sess["created_at"], sess["updated_at"],
             sess["card_file"]))
        for m in rows:
            mid += 1
            conn.execute(
                "INSERT INTO messages (id, session_id, role, content, "
                "appendix_json, reasoning, kind, drug_map, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (mid, new_id, m["role"], m["content"], m["appendix_json"],
                 m["reasoning"], m["kind"], m["drug_map"], m["created_at"]))
    conn.commit()
    conn.execute("VACUUM")
    conn.close()
    src_conn.close()
    os.replace(tmp_out, out)
    return out


def report(seed):
    """What ships — one line per conversation, its pdfs per answer."""
    conn = sqlite3.connect(
        f"file:{Path(seed).resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    for s in conn.execute("SELECT * FROM sessions ORDER BY id"):
        print(f"#{s['id']} «{s['title'].replace(chr(10), ' / ')}»  {s['updated_at']}"
              f"  card={s['card_file'] or '-'}")
        for m in conn.execute(
                "SELECT * FROM messages WHERE session_id=? ORDER BY id",
                (s["id"],)):
            if m["role"] == "user":
                print(f"   Врач: {m['content'].replace(chr(10), ' / ')}")
                continue
            a = json.loads(m["appendix_json"]) if m["appendix_json"] else {}
            picks = [f"{p['name']} ({p['code_version']}"
                     f"{', дети' if p.get('age') == 'Дети' else ''})"
                     for g in a.get("by_disease", []) for p in g["picks"]]
            print(f"   → {a.get('status')}; pdf: {'; '.join(picks) or '-'};"
                  f" отфильтровано: {len(a.get('filtered_out', []))}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=str(config.SESSIONS_DB),
                    help="dev sessions DB (read-only; default: SESSIONS_DB)")
    ap.add_argument("--out", default=str(config.SESSIONS_SEED_DB),
                    help="seed file to write (default: SESSIONS_SEED_DB)")
    args = ap.parse_args()
    seed = build(args.src, args.out)
    print(f"wrote {seed} ({seed.stat().st_size} bytes)")
    report(seed)


if __name__ == "__main__":
    main()
