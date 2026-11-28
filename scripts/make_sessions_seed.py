"""Build data/sessions_seed.sqlite — the example conversations of a fresh install.

A fresh install has no sessions DB, so the chat list would open empty; the
web app copies this seed over data/sessions.sqlite at startup (store.
seed_if_missing). The dev sessions DB is read READ-ONLY and the curated
conversations are rebuilt on store.SCHEMA. Answer texts and the model's
reasoning are copied verbatim; everything else is made presentable and
machine-independent:

  ids          sessions and messages renumbered from 1 (listed order)
  title        from the first surviving question (store.title_from_question)
               — a rewound first question leaves the stored title stale
  timestamps   legacy ISO-UTC rows converted to audit.TS_FMT (Moscow wall
               clock), so the chat list shows one format
  appendix     picks and filtered candidates re-resolved from the CURRENT
               register (name, link, audience) in the payload shape the
               live pipeline stores; `path` is app-root relative (the
               stored one is the dev machine's absolute path) and
               `appendix_text` is rendered anew

Per-session corrections are listed in SEED. The pair-verdict select cache is
not shipped, so the UI shows the stored zones as they are: a guideline the
owner disliked with 👎 only LOOKS filtered on the dev machine — it has to
be moved in the payload to stay filtered on a fresh install.

    python scripts/make_sessions_seed.py
"""

import argparse
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from medassistant import appendix, config  # noqa: E402
from medassistant.audit import TS_FMT  # noqa: E402
from medassistant.select_cache import norm_disease  # noqa: E402
from medassistant.store import SCHEMA, title_from_question  # noqa: E402

# the stored ISO rows are UTC; the app writes Moscow wall clock
MOSCOW = timezone(timedelta(hours=3))

# The shipped conversations: dev session id -> fixes, in shipping order
# (oldest first). Fixes:
#   card_file     the card the conversation was really about
#   strip_prefix  a prompt-engineering prefix typed before the question
#   unpick        guideline ids that move from the attached picks to the
#                 filtered-out candidates
SEED = [
    (19, {}),
    (60, {"card_file": "Смирнова_ЕВ.амбулаторная_карта.md"}),
    (73, {"strip_prefix": "(Не размышляй, ответь коротко!)\n"}),
    (110, {"unpick": ["169_2", "295_4"]}),  # «Мигрень» stamped onto грипп
]


def to_ts(stored):
    """Stored timestamp -> audit.TS_FMT."""
    try:
        datetime.strptime(stored, TS_FMT)
    except ValueError:
        return (datetime.fromisoformat(stored).astimezone(MOSCOW)
                .strftime(TS_FMT))
    return stored


def make_resolver(docs, clinrec_dir):
    """resolve(ids, where) -> appendix rows as the live pipeline stores them.
    appendix.resolve_picks drops unknown ids and missing PDFs silently —
    here that would be a dead link in an example, so it fails loudly."""
    try:
        rel_dir = Path(clinrec_dir).resolve().relative_to(config.PROJECT_ROOT)
    except ValueError:
        raise SystemExit(f"CLINREC_DIR {clinrec_dir} is outside the project root")

    def resolve(ids, where):
        rows = appendix.resolve_picks(ids, docs, clinrec_dir)
        missing = sorted(set(ids) - {r["code_version"] for r in rows})
        if missing:
            raise SystemExit(f"{where}: not in the register or PDF missing: "
                             f"{', '.join(missing)}")
        for r in rows:
            r["path"] = (rel_dir / docs[r["code_version"]]["file"]).as_posix()
        return rows

    return resolve


def rebuild_payload(payload, unpick, resolve, where):
    """Stored appendix payload -> the shape the live pipeline stores today."""
    if payload["status"] != "ok":
        return payload  # notes-only payloads carry nothing machine-specific
    groups = []
    for g in payload["by_disease"]:
        picked = [p["code_version"] for p in g["picks"]
                  if p["code_version"] not in unpick]
        groups.append({
            "disease": g["disease"], "audience": "none",
            "cache_key": norm_disease(g["disease"]),
            "picks": resolve(picked, where),
            "auto_pick": bool(g.get("auto_pick")), "cached": False})
    # candidates per disease in their stored order: the attached picks, the
    # filtered ones, then the ids moved out of the picks
    cand_by_disease = []
    for g in payload["by_disease"]:
        ids = [p["code_version"] for p in g["picks"]]
        ids += [f["code_version"] for f in payload["filtered_out"]
                if f["disease"] == g["disease"]]
        cand_by_disease.append((g["disease"], resolve(ids, where)))
    filtered = appendix.filtered_out(groups, cand_by_disease)
    for f in filtered:
        f["audience"] = "none"
    return {**payload, "by_disease": groups, "filtered_out": filtered,
            "appendix_text": appendix.render_appendix(groups)}


def assert_portable(conn):
    """No dev-machine path may ship: every text column is scanned."""
    home = str(Path.home()).replace("\\", "/").lower()
    columns = (("sessions", ("title", "created_at", "updated_at")),
               ("messages", ("content", "appendix_json", "reasoning",
                             "drug_map", "created_at")))
    for table, cols in columns:
        for col in cols:
            for (text,) in conn.execute(
                    f"SELECT {col} FROM {table} WHERE {col} IS NOT NULL"):
                low = text.replace("\\", "/").lower()
                if re.search(r"(?<![a-z])[a-z]:/", low) or home in low:
                    raise SystemExit(f"{table}.{col} carries a machine path: "
                                     f"{text[:120]}")


def strip_prefix(text, prefix):
    return text[len(prefix):] if prefix and text.startswith(prefix) else text


def build(src, out):
    docs = config.load_docs_meta()
    resolve = make_resolver(docs, config.CLINREC_DIR)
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
    for new_id, (dev_id, fixes) in enumerate(SEED, 1):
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
        prefix = fixes.get("strip_prefix")
        first_q = strip_prefix(rows[0]["content"], prefix)
        if prefix and first_q == rows[0]["content"]:
            raise SystemExit(f"{where}: strip_prefix is not on the first question")
        card_file = fixes.get("card_file") or sess["card_file"]
        if card_file and not (config.CARD_DIR / card_file).is_file():
            raise SystemExit(f"{where}: card file missing: {card_file}")
        unpick = set(fixes.get("unpick", ()))
        moved = set()

        conn.execute(
            "INSERT INTO sessions (id, title, created_at, updated_at, card_file) "
            "VALUES (?,?,?,?,?)",
            (new_id, title_from_question(first_q), to_ts(sess["created_at"]),
             to_ts(sess["updated_at"]), card_file))
        for m in rows:
            mid += 1
            content = (strip_prefix(m["content"], prefix)
                       if m["role"] == "user" else m["content"])
            if not content.strip():
                raise SystemExit(f"{where}: message {m['id']} is empty")
            appendix_json = None
            if m["appendix_json"]:
                payload = json.loads(m["appendix_json"])
                appendix_json = json.dumps(
                    rebuild_payload(payload, unpick, resolve,
                                    f"{where}, message {m['id']}"),
                    ensure_ascii=False)
                moved |= ({p["code_version"] for g in payload["by_disease"]
                           for p in g["picks"]} & unpick)
            conn.execute(
                "INSERT INTO messages (id, session_id, role, content, "
                "appendix_json, reasoning, kind, drug_map, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (mid, new_id, m["role"], content, appendix_json,
                 m["reasoning"], m["kind"], m["drug_map"],
                 to_ts(m["created_at"])))
        if unpick - moved:
            raise SystemExit(f"{where}: unpick ids are not among the picks: "
                             f"{', '.join(sorted(unpick - moved))}")

    conn.commit()
    assert_portable(conn)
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
        print(f"#{s['id']} «{s['title']}»  {s['updated_at']}"
              f"  card={s['card_file'] or '-'}")
        for m in conn.execute(
                "SELECT * FROM messages WHERE session_id=? ORDER BY id",
                (s["id"],)):
            if m["role"] == "user":
                print(f"   Врач: {m['content'].replace(chr(10), ' / ')}")
                continue
            a = json.loads(m["appendix_json"]) if m["appendix_json"] else {}
            picks = [f"{p['name']} ({p['code_version']})"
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
