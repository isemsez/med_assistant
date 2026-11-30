"""Renderer: picked guideline ids -> appendix block; failure notes (architecture.md §3[5], §5).

Pure Python. ids -> docs_meta -> guideline links: the local PDF when it is on
disk (CLINREC_DIR, served by the chat server at /data/pdf, stored under the
register's file name or under the short <code_version>.pdf of the deploy
archive), else the Ministry's address from the register. The appendix is
appended under the untouched raw answer as a verification block for the
physician.
"""

import re
from pathlib import Path
from urllib.parse import quote

from .select_cache import norm_disease

PDF_URL_PREFIX = "/data/pdf/"

# The deploy archive stores a guideline PDF under its short name
# <code_version>.pdf: Windows Explorer refuses a whole archive in which one
# entry name reaches 260 bytes, and the Ministry's names of some guidelines
# do. A checkout keeps the Ministry's names, so both are looked up.
_SHORT_NAME_OK = re.compile(r"[A-Za-z0-9_]+\Z")

# Register audience enum (docs_meta `age`) — ONE definition: the
# select-prompt markers, the pair-completion guard and the «, дети»
# appendix label must recognize the same values. A register refresh
# renaming a value degrades the three sites differently — the pediatric
# label going missing while the doc still attaches is the silent-wrong-doc
# hazard the marker was built against.
AGE_ADULT = "Взрослые"
AGE_CHILD = "Дети"
AGE_BOTH = "Взрослые, дети"

NOTE_EXTRACT_ERROR = "Сбой распознавания заболевания — клинические рекомендации не подобраны."
NOTE_NO_DISEASE = "Заболеваний в ответе не найдено."
NOTE_NO_DISEASE_MANUAL = "Заболеваний в запросе не найдено."
NOTE_SEARCH_ERROR = "Сбой подбора рекомендаций."
NOTE_SELECT_ERROR = "Сбой подбора рекомендаций."

APPENDIX_HEADER = "Клинические рекомендации Минздрава России (для проверки):"


def filtered_out(by_disease, cand_by_disease):
    """Flat list of candidates not verified for any disease, deduped by id.

    by_disease: [{disease, picks}] — the verified picks; cand_by_disease:
    [(disease, [{code_version, name, url[, path]}])] — per-disease resolved
    candidates. A candidate picked for ANY disease counts as verified. Each
    filtered entry keeps the disease whose search produced it.
    """
    picked = {p["code_version"] for g in by_disease for p in g["picks"]}
    seen, out = set(), []
    for disease, cands in cand_by_disease:
        cache_key = norm_disease(disease)
        for c in cands:
            cv = c["code_version"]
            if cv in picked or cv in seen:
                continue
            seen.add(cv)
            out.append({**c, "disease": disease, "cache_key": cache_key})
    return out


def file_title(file, code_version):
    """'115_3_Сахарный диабет.pdf' + '115_3' -> 'Сахарный диабет'."""
    stem = Path(file).stem
    prefix = f"{code_version}_"
    return stem[len(prefix):] if stem.startswith(prefix) else stem


def short_pdf_name(code_version):
    """'<code_version>.pdf' — the name the deploy archive stores a guideline
    PDF under. None for an id that would not make a plain file name."""
    cv = code_version if isinstance(code_version, str) else ""
    return f"{cv}.pdf" if _SHORT_NAME_OK.match(cv) else None


def pdf_link(code_version, meta, clinrec_dir=None):
    """{code_version, name, url[, path]} of one guideline for the machine it
    is asked on.

    clinrec_dir given: the PDF is looked up on disk, under the register's
    file name first and then under the short name (short_pdf_name) — found:
    the local link the chat server serves (/data/pdf) plus the absolute path
    (CLI/audit text); missing: the Ministry's address from the register and
    no path. clinrec_dir None: no disk access, the local link shape only.
    Rows without `file` fall back to the register name/url.
    """
    file = (meta.get("file") or "").strip()
    name = file_title(file, code_version) or (meta.get("name") or "").strip()
    pick = {"code_version": code_version, "name": name,
            "url": meta.get("url") or ""}
    if not file:
        return pick
    if clinrec_dir is None:
        pick["url"] = PDF_URL_PREFIX + quote(file)
        return pick
    for candidate in (file, short_pdf_name(code_version)):
        if candidate and (Path(clinrec_dir) / candidate).is_file():
            pick["url"] = PDF_URL_PREFIX + quote(candidate)
            pick["path"] = str(Path(clinrec_dir) / candidate)
            return pick
    pick["url"] = (meta.get("url") or "").strip()  # the Ministry's copy
    return pick


def resolve_picks(picks, docs_meta, clinrec_dir=None):
    """[{code_version}] -> [{code_version, name, url[, path]}] in pick order.

    Name and link come from the register entry (docs_meta), the link follows
    the machine (pdf_link). Unknown ids are dropped — never rendered from
    model data alone — and so is a row with nothing to link to.
    """
    out = []
    for p in picks:
        cv = p.get("code_version") if isinstance(p, dict) else p
        meta = docs_meta.get(cv)
        if not meta:
            continue
        pick = pdf_link(cv, meta, clinrec_dir)
        if not pick["url"]:
            continue
        # the register audience rides on the pick: same-NAME adult/pediatric
        # pairs exist and the title alone never says which — the renderer
        # marks pediatric picks so the doctor can see it
        age = (meta.get("age") or "").strip()
        if age:
            pick["age"] = age
        out.append(pick)
    return out


def payload_rows(payload):
    """Every guideline row of a stored appendix payload: picks and filtered."""
    return ([p for g in payload.get("by_disease", []) for p in g.get("picks", [])]
            + payload.get("filtered_out", []))


def relink(payload, docs_meta, clinrec_dir=None):
    """A stored appendix payload with its guideline rows linked for THIS
    machine: the example chats and older turns were stored on another
    machine or before the PDF corpus arrived, with the links of that
    moment. Only url and path follow pdf_link; names stay as stored. The
    payload object is modified in place and returned.
    """
    for row in payload_rows(payload):
        meta = docs_meta.get(row.get("code_version"))
        if not meta:
            continue
        link = pdf_link(row["code_version"], meta, clinrec_dir)
        row["url"] = link["url"]
        if "path" in link:
            row["path"] = link["path"]
        else:
            row.pop("path", None)
    return payload


def render_appendix(by_disease):
    """by_disease: [{disease, picks: [{code_version, name, url[, path]}]}] -> str | None.

    One block: header, then per disease its guideline links. The absolute local
    path is preferred over the /data/pdf URL (CLI/audit text); old payloads
    without path fall back to url. Returns None when no disease has picks
    (caller shows per-disease notes instead).
    """
    groups = [g for g in by_disease if g.get("picks")]
    if not groups:
        return None
    lines = [APPENDIX_HEADER]
    multi = len(groups) > 1
    for g in groups:
        if multi:
            lines.append(f"«{g['disease']}»:")
        for p in g["picks"]:
            # «, дети» only for pediatric-only docs («Дети» audience):
            # attaching one to an adult question is the silent-wrong-doc
            # hazard; adult and mixed docs go unmarked to keep lines short
            kids = ", дети" if p.get("age") == AGE_CHILD else ""
            lines.append(f"— «{p['name']}» ({p['code_version']}{kids}): "
                         f"{p.get('path') or p['url']}")
    return "\n".join(lines)
