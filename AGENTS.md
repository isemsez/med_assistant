# med_assistant

Medical reference assistant for Russian physicians: an answer-first pipeline
with a post-hoc guideline appendix, delivered as a chat web app. The
authoritative design is [`docs/architecture.md`](docs/architecture.md), the
product overview is `README.md`; this file is the runbook. Rules marked
"owner decision" are settled: do not re-litigate them or re-propose anything
marked REJECTED. Dates, incidents and live measurements are in this file's
git history and in architecture.md.

## Pipeline

ANSWERER (plain medical model, blind to the guideline register) → LABELER
call 1 (diseases as JSON) → TOOL `search_guidelines` (embedding index, top-5
cards, no URLs) → LABELER call 2 (pick ids or none) → RENDERER (register PDF
links under the untouched answer).

### Extraction (labeler call 1)

Answer-anchored (owner decision): the bare question is analyzed only as a
FALLBACK, when the answer names no disease. Never widen back to both passes:
it doubled the extract calls, and near-form duplicates («инфаркт миокарда»
from the answer + «инфаркт» from the question) attached the wrong pdf. A
drifted answer is not covered — the doctor re-asks. A «Да.» to «А при
инсульте?» still anchors the asked-about guideline through the fallback.
Empty after `EXTRACT_DENYLIST` counts as empty.

### Selection (labeler call 2)

- The labeler reasons INSIDE the grammar JSON: a per-candidate "reasoning"
  string precedes "picks" (grammar mode forces the first token to be "{").
  The string is capped at `SELECT_REASONING_MAXLEN` (1400; exactly at the
  cap shows in audit as `reasoning_truncated`; the pinned llama.cpp refuses
  GBNF repeats over 1000, so `llm.schema_to_grammar` (`_GBNF_MAX_REPEAT`)
  emits the cap as two adjacent repeats), and `LABELER_SELECT_MAX_TOKENS`
  (1024) must fit a whole group — a lower cap left the JSON unclosed.
- ONE CALL PER TITLE GROUP (owner decision): the 4B judges 1–2 items
  reliably, a 5-candidate mixed list not at all. Same-NAME adult/pediatric
  versions share ONE call (owner constraint: the choice is comparative).
  Picks are unioned, each call's filtered to its own group.
- `_select_user` prints the matched-term parenthetical only for a single
  candidate; a term shared by several gets echoed.
- `frequency_penalty` on the select call: REJECTED. Retrieval scores are
  NOT sent to the labeler: REJECTED — rank is already the candidate order,
  and the top score can be the wrong-audience doc. Scores are display-free;
  auto-pick alone consumes them.
- Title guard: a unique candidate whose title contains the extracted disease
  verbatim is kept even if the selector dropped it — the net over dropped or
  empty picks.

### Audience (adult vs pediatric)

- Same-NAME guidelines are ADULT/PEDIATRIC versions (24 pairs; the titles
  carry no age cue). Cards are age-enriched from docs_meta `age`, which
  makes rule 4 of the select prompt applicable: «(дети)» / «(взрослые)» /
  «(взрослые и дети)» markers. The appendix marks pediatric picks «, дети»;
  the true-duplicate collapse keys on (title, audience).
- An UNCLEAR audience attaches BOTH versions — the doctor chooses (owner
  decision): `_audience_complete` adds the missing twin (best-scored,
  `select_audience_complete` audit row) unless question + answer carry an
  audience marker («ребён/детск/взросл…»).
- Over-attachment is tolerated when RARE (owner decision; no pick cap on
  the loop-canary golden, `expect_picks_max` exists for rows that need it).
  A symptom query like «головная боль» MUST attach its guideline pdf.
- Known gap: per-group calls killed the loops, but the 4B still
  RUBBER-STAMPS — every candidate «подходит», pediatric versions included,
  unrelated docs picked.

### Loop guards

- Answerer thinking: see Notes.
- The select call STREAMS and is judged while it generates (owner decision:
  fail fast — a degenerate group used to run to the token cap, 114 s).
  `_select_watch` reads the reasoning string as it arrives; the first sign
  closes the connection, which stops llama-server's generation:
  - an item naming a candidate id outside the group — the model invents
    candidates (with rising ids a drift no repeat check sees; on the dev
    journal no sound answer ever did it);
  - the loop check of `_select_reasoning_loop`: `loopguard.LoopGuard` for a
    verbatim tail-spin plus a number-blind item-block check (≥3 back-to-back
    copies of the same item block; 2 would drop an honest double-pick). It
    also runs post-hoc on a complete answer;
  - the grammar cap as the safety net: a reasoning that passes
    `SELECT_REASONING_MAXLEN` without closing is cut, for at the cap a
    looping model makes llama-server drop the grammar.
  An answer the token cap cut short before the object closed counts as a
  loop too. A looped group judged nothing: its picks are dropped
  (`labeler_select_loop` audit row, `group=[ids]`; a stopped stream adds
  `aborted=true`, the partial `raw`, `dur_s`), never frozen, never retried
  — and it costs only itself: the other groups' picks still attach.

### Pair-verdict cache (owner decision)

`data/select_cache.yaml`; `SELECT_CACHE=0` disables.

- A settled selection freezes (normalized disease, audience bucket
  none/child/adult) → guideline id = right/wrong. A labeler-judged turn
  freezes its picks right and the rest wrong; an auto-pick turn freezes
  ONLY what it picked — the unjudged stay unknown.
- All pairs covered → labeler 2 and auto-pick are skipped (stage «Ранее
  отобрано…»); partial coverage → cached-right pairs attach unjudged and
  only the unknowns are selected live.
- A cached-WRONG pair never attaches: excluded before auto-pick and the
  guards, rendered grayed among the filtered-out candidates.
- Human revision outranks the machine: 👎 negates the current verdict
  (toggle attached/grayed), 👍 (never-revised pairs only) confirms it; any
  click makes the pair human-revised (only 👎 remains) and machine writes
  never overwrite it (`POST /api/verdicts`, audit `select_verdict`; the UI
  renders rows per CURRENT verdicts — stored payloads are never rewritten).
- «· из кэша» forgets ONE pair (owner decision): it is unknown again, the
  next question re-judges exactly it while the other pairs keep their
  verdicts, and the row shows «· переоценю заново» until a fresh verdict
  freezes.
- Only turns with a session id read/write the cache — regression, canary
  and plain CLI runs bypass it, so goldens exercise the live selector.
- Stamped `docs_meta_sha1`: a register refresh resets it (audit
  `select_cache_reset`). Local only — never in the deploy zip.

## Web app UX (architecture.md §6)

- The reasoning streams into a collapsible «Размышления модели» block that
  auto-collapses when the answer starts; the stage line updates live and the
  composer unblocks as soon as the answer text is done.
- While the answerer generates, send is a Stop control («Стоп», Esc too;
  owner decision): `POST /api/sessions/{id}/stop` drops the llama-server
  connection, deletes the half-finished turn and returns the question to
  the composer. Answerer phase only — the appendix always runs to
  completion. An elapsed-time line lingers 5 s over «Отправить» before
  fading out.
- Candidate pdf cards (name+link only) stream right after search and are
  filtered to the verified picks client-side. Decided pairs stream in their
  DECIDED state: cached-wrong grays out at once, cached-right is marked
  «уже отобрано» — only the unmarked rows are being filtered.
- Auto-pick (`AUTO_PICK_MIN`/`AUTO_PICK_GAP`, default 0.80/0.05) skips
  labeler call 2 for a clearly dominating candidate (marked «автоподбор»).
- The chat auto-follows every stage update; the follow decision is the
  view's position BEFORE the update (owner rule — checking after a tall
  block like the candidates list broke the follow there). Manual scroll up
  pauses it.
- Example conversations (owner decision: one readable source for both
  roles): `docs/example_chats/` holds the six chats as one JSON file each,
  UNEDITED from real turns (ship with faults — a small model has its faults;
  no fixes to titles, timestamps, card pins or pdf zones, only the row ids
  are renumbered). `deploy/internal/scripts/example_chats.py build` writes a
  chat list from them: the setup button writes `data/sessions.sqlite` where
  none exists (a developer's first start opens on the same chats the doctor
  sees), the zip build writes the list the archive carries. `export` copies
  chosen chats of a chat list into the folder — re-run it to change the
  examples. Both refuse a guideline missing from the register or a card that
  no longer exists. The pair-verdict cache is not shipped, so a fresh
  install shows the stored zones as they are. The app itself never seeds
  anything: an existing chat list is never touched and a deleted example is
  not re-added.
- Example logs (owner decision: «add its logs — errors to be shown in
  /admin»): a conversation may ship with `<name>.audit.jsonl` beside it —
  the audit records of its turns, verbatim, a rewound attempt included
  (`export` writes it from the audit trail; a record without a session id
  goes to the newest open turn). `example_chats.py audit` gathers them into
  `data/example_audit.jsonl` (the setup button, on every run; the zip build
  through `build --audit-out`), which `/api/stats` reads whole:
  `example_errors`, listed by /admin under «Ошибки в примерах бесед» apart
  from the live errors — never in the 7-day window, counted in no usage
  figure. "Error" is one set for both lists (`stats.ERROR_STAGES`), and it
  includes the loop rows (owner decision: «why зацикливание размышлений is
  not in Последние ошибки»): `answerer_loop_abort` and `labeler_select_loop`
  are listed like any failure and counted in «Зацикливания»; the page names
  every error kind in Russian, the record's own name in brackets.
- Guideline pdf links follow the machine (owner decision): a PDF on disk
  links to the local copy (`/data/pdf/`, served from `CLINREC_DIR`), a
  missing one to the Ministry's address from the register (`url`); a pick
  is never dropped for a missing file. Only the zip build downloads the
  corpus — a developer's checkout has none. Stored turns (the example
  chats, older rows) are relinked when read (`appendix.relink`); the stored
  payload itself is never rewritten.
- In the archive a guideline PDF travels under its short name
  `<code_version>.pdf`, and the app looks a PDF up under the Ministry's file
  name first, then under the short one (`appendix.short_pdf_name`). Owner
  decision: Windows Explorer refuses a whole archive in which one entry name
  reaches 260 bytes, and 21 Ministry names do; the build fails on such a
  name. A checkout keeps the Ministry's names.

## Manual pdf queries (architecture.md §8)

A message whose first whitespace token is `pdf`/`пдф` (case-insensitive)
skips the answerer: the stripped payload goes to labeler 1 in direct mode,
then the standard search → auto-pick/select → renderer. A pdf turn is
input-only (owner decision): the payload is the sole context. It renders as
ONE chat row (user bubble «Врач (подбор pdf)» + sources block) and is stored
with `messages.kind='pdf'`, which never enters the answerer history. Bare
«pdf» without a disease is a 400.

## Patient card context (architecture.md §9, demo)

- `data/patient_cards/` holds hand-made demo charts — the attachable
  `{ФИО}.амбулаторная_карта.md` itself (5 fake patients); `GET /api/cards`
  lists them.
- «Карта пациента» is one toggle (owner decision): OFF — click opens the
  picker; ON — shows the patient name, click detaches, every non-pdf
  question carries the card.
- The visible state is per chat session (a switch or reload resets it to
  OFF); the session invisibly remembers the filename (`sessions.card_file`,
  pinned via `POST /api/sessions/{id}/card`, re-pinned on send) so the
  picker preselects it at the bottom — the menu opens upward.
- Message content never stores card text; audit logs filename + chars only.
- Validation (`cards.py`, shared with the CLI): traversal-safe filename,
  `.амбулаторная_карта.md` suffix, size ≤ `CARD_MAX_CHARS` (default 8000) →
  400 before the question is sent; re-read on every request. Pdf turns
  ignore the card.

## Layout

```
medassistant/              runtime package: config, llm, loopguard, prompts, abbr, gindex, pipeline, appendix, audit, store, health, stats, canary, regression, cards, cli, server/, launcher.py
engine/llamacpp\           pinned llama.cpp Vulkan build (llama-server.exe + dlls; deploy/internal/llamacpp-pin.txt)
engine/models\             medgemma1.5-4b-q4km-text-only.gguf (answerer + labeler, same GGUF, different Jinja template), bge-m3-f16.gguf (embeddings), answerer.jinja, labeler.jinja; the GGUFs are never in git, the setup button fetches both
deploy/                    only the two clickables at the top: 1_setup.bat (prepares the project), 2_build_deploy_zip.bat (the doctor's archive); everything technical sits one level down in deploy/internal/: the .ps1 scripts, the pin files (cpython, llamacpp, bge, chat model, video), requirements.txt (freeze-pinned), scripts\ (example_chats.py, make_chat_model.py, inn_to_en.py), hide_coding_dirs.bat, not_ready.txt, README.txt that ships in the zip
python\                    embedded CPython the whole project runs on (built by the setup button; never in git)
docs/example_chats/        the six example conversations, one JSON file each: the source of every fresh chat list (a chat may carry <name>.audit.jsonl, its logs)
data/docs_meta.json        register metadata, 757 guidelines
data/drugs.sqlite          ГРЛС register: trade name -> МНН grounding for the answerer; a finished export kept in git, no rebuild script (owner decision). inn_en/inn_lat/inn_pair (written by deploy/internal/scripts/inn_to_en.py) hold the English/Latin INNs and the pre-rendered bilingual МНН; the runtime reads inn_pair, never a side file
data/drug_aliases.yaml     owner-curated colloquial МНН aliases, tier 3 (fires only when the dict found nothing); owner truth, never auto-extended
data/inn_gloss.yaml        owner-curated English glosses for МНН holes; folded into inn_pair at build time — re-run deploy/internal/scripts/inn_to_en.py after editing
data/inn_list_en-lat.txt   owner-prepared "english<TAB>latin" WHO INN pairing; the conversion source for inn_to_en.py, not loaded at runtime
data/abbr2term.yaml        4,506 RU medical abbreviations from the RuCCoD project (the file's header states the origin); in git and in the archive (owner decision)
data/index/                built embedding index (vectors.npy + meta.json with a docs_meta freshness stamp)
data/clinrec_minzdrav/     the 757 local guideline PDFs — optional: only the zip build downloads them, a checkout without them links to the Ministry's site
data/patient_cards/        5 hand-made demo charts, attachable *.амбулаторная_карта.md — per-question answerer context, nothing is stored
data/sessions.sqlite       persistent chat sessions; on a fresh checkout the setup button writes the example chats into it
data/example_audit.jsonl   the example chats' logs for /admin — built from docs/example_chats by the setup button and the zip build, never in git
data/select_cache.yaml     pair-verdict select cache — local runtime state, never in the deploy zip
data/backups/              startup backups of sessions.sqlite (newest 5 kept)
logs/                      audit.jsonl (one record per stage per turn), per-boot llama-<role>-<stamp>.*.log and web-<stamp>.*.log (5 boots kept)
tests/                     offline unit tests + goldens.jsonl (live regression)
docs/architecture.md       the authoritative design
```

## Setup (owner decisions: one button per role, nothing typed)

Everything runs on `python\python.exe` by path and in the built-in Windows
PowerShell 5.1 — no venv, no pwsh, no `python` on PATH, no settings file
(environment variables override the defaults in `config.py`). Both buttons
keep their window open and are safe to run again: what is already there is
left alone. The first failure stops the run with a message.

```powershell
deploy\1_setup.bat             # prepares the project for development and for
                               # running the app: python\, engine\ (llama.cpp
                               # and both models), the example chats, the
                               # search index. About 5 GB on a clean machine.
start-stop.bat                 # runs the app (toggle)
deploy\2_build_deploy_zip.bat  # the doctor's archive, ~5.5 GB: additionally
                               # downloads the 757 guideline PDFs and the video
```

- The setup button prepares or throws; `start-stop.bat` only starts and
  stops — a missing part is named in one line, never downloaded.
- The chat model is built from Ollama's pinned download by
  `deploy/internal/scripts/make_chat_model.py`; the result's sha256 is
  checked against `chat-model-pin.txt`, so a developer gets byte for byte
  the model every regression row was made with.
- The zip build needs the setup done and a SHORT checkout path: guideline
  PDF names are long and the built-in PowerShell handles 259-character
  paths (the script says so before downloading anything).
- The runtime build finishes an unfinished `python\` in place, leaves a
  complete one as is (`-Force` rebuilds), and takes packages from pypi.org
  or, where it does not answer, from the first public mirror in the
  script's list (`-IndexUrl` replaces it).
- Target machine: extract `medassistant.zip` into a folder (e.g.
  `C:\med_assistant`; the archive's top folder is `med_assistant\`), then
  double-click `start-stop.bat`. No Docker, no internet, no prerequisites.
  Nothing is designed for updating an installed copy.
- Also in the archive (owner decision): the Visual C++ runtime next to the
  engine — `engine\llamacpp\vcruntime140.dll`, `vcruntime140_1.dll`,
  `msvcp140.dll`, copied from the build machine's System32, hashes and
  versions in `dist-manifest.json` — because 50 engine files import it,
  Windows does not ship it, and the doctor's machine is offline. A 32-bit
  copy (a 32-bit PowerShell sees SysWOW64) fails the build, and a test
  reads the engine's import tables: a pin that needs one more library
  Windows lacks goes red. `LICENSE` (MIT: the licence travels with every
  copy of the code) rides at the root, hidden.
- The technical folders (`python`, `engine`, `medassistant`, `data`,
  `launcher`) and `dist-manifest.json` and `LICENSE` are Hidden in the
  archive itself: every entry carries its DOS attributes in the low byte,
  where Explorer
  and 7-Zip read them (the upper 16 bits are ignored by both), so an
  unpack with either hides them at once. `launcher\hide_coding_dirs.bat`
  (run by `start-stop.bat`) repeats it for tools that drop attributes. The
  top folder `med_assistant\` has an entry of its own, visible: without one
  a viewer makes it up from its first child, a hidden folder (Total
  Commander shows it hidden).

Typed commands, for development (the first is what `start-stop.bat` runs):

```powershell
.\python\python.exe -m medassistant.launcher            # toggle: start / stop
.\python\python.exe -m unittest discover -s tests       # offline suite
.\python\python.exe -m medassistant.launcher --build-index   # brings the index up to date
.\python\python.exe -m medassistant search --name "ХСН"  # tool debug: abbr expansion + top-5
```

Rebuild the index after dropping in a refreshed `data/docs_meta.json` (the
setup button, or `--build-index`, does it): its `docs_meta_sha1` is stamped
in `data/index/meta.json`, and the zip build fails on a mismatch.

## Models

`llama.cpp` (`llama-server`, Vulkan build pinned in `deploy/internal/llamacpp-pin.txt`)
is the only supported backend (owner decision). Three processes, started by
`start-stop.bat` or `.\python\python.exe -m medassistant.launcher`; web app on 8866.

- answerer :8002 — medgemma1.5-4b-q4km-text-only GGUF, `num_ctx 12288`
  (patient card + history + the `ANSWERER_MAX_TOKENS` budget), thinking ON,
  `--temp 0`, alias `medgemma-answerer`, template `answerer.jinja`
- labeler :8003 — same GGUF, think-suppressing `labeler.jinja` (empty
  `think` block after the last turn), alias `medgemma-labeler`, `-c 8192`
- embeddings :8004 — bge-m3-f16 GGUF, `--embeddings --pooling cls`, alias
  `bge-m3`, `-c 8192 -np 4`
- 8002-8004 rather than 8081-8083 (owner decision): 8080-8089 is the usual
  alternate-HTTP block, and a Docker-published container took 8081 on a
  development machine. `launcher.SERVERS` and `config.ENDPOINT_DEFAULTS`
  carry the same ports (pinned by a test).

- Answerer and labeler are two processes (owner decision: keep both)
  because a chat template binds per process — llama.cpp has no per-request
  template on /chat/completions, and the roles need different byte-exact
  prompt tails (think-open vs pre-closed). Not a GPU/CPU split: the
  launcher picks ONE backend. It also lets one turn's background appendix
  overlap the next turn's stream, and on CPU both mmap the same GGUF (the
  second instance costs ≈ KV cache only).
- Ollama is **dropped**. `llm.py` is pure OpenAI-compatible, so the
  `*_BASE_URL` environment variables can still point at Ollama, but that
  path is unsupported and undocumented. No `num_gpu` pins, no `OLLAMA_*` env vars,
  no `setx`: the launcher picks GPU (dGPU-only, system-default layer
  offload) vs CPU (`-ngl 0`) from display-adapter registry names, with
  `--force-cpu`/`--force-gpu` overrides. A GPU start this run chose by
  itself and that fails (a server exits, never opens its port or never
  loads) is retried once on the CPU (owner decision: the doctor's fallback
  is automatic, nothing typed); `--force-gpu` keeps the failure final.
- The chat model is MedGemma 1.5 4B Q4_K_M. `fetch_chat_model.ps1` downloads
  Ollama's `medgemma1.5` 4b blob pinned by digest (`chat-model-pin.txt`,
  never by tag) and `deploy/internal/scripts/make_chat_model.py` makes the
  shipped file in one pass: it drops the vision tower (the pinned llama.cpp
  refuses a file whose tensors are not all the language model's), adds
  `gemma3.attention.layer_norm_rms_epsilon` and renames word-list entries
  100/101 back to `<think>`/`</think>` (the library replaced them with the
  stock "unused" names; the templates and every regression row were made
  with `<think>`/`</think>`).
- The stack is sized for 4B on an ordinary laptop (owner decision; the 27B
  tier was pivoted away from). A 27B tier is a `CANDIDATE_*` swap in the
  environment.

## Run

```powershell
.\python\python.exe -m medassistant.launcher                 # toggle: start all / stop all
.\python\python.exe -m medassistant.launcher --skip-canary   # CLI full start: no offer
.\python\python.exe -m medassistant.launcher --skip-web      # llama-servers only
.\python\python.exe -m medassistant.launcher --foreground    # web app in this console
                                                # (Ctrl+C stops only the web)
.\python\python.exe -m medassistant.launcher --canary        # force the startup canary
.\python\python.exe -m medassistant.launcher --force-cpu     # -ngl 0 regardless of GPU
.\python\python.exe -m medassistant.launcher --force-gpu     # system-default layers
start-stop.bat                                  # target machine
```

Launch modes (owner decision): a BARE invocation is a hand-clicked run —
after the backends start, a 4 s countdown offers the canary (any key runs
it, timeout skips); a smooth run closes the console after a short linger
(10 s after a start, 2 s after a stop), while any failure keeps the window
open until a key is pressed (no auto-close on error). ANY argument is a
deliberate CLI run: no offer, no linger. No PowerShell in the shipped path.
Console lines are Russian (owner decision): the console is read by the
doctor. Not ready (owner decision): the launcher names the first missing
part in ONE line that says where the setup lives — `deploy\1_setup.bat` in
a checkout, extracting the archive again in an extracted one — and exits.
A managed port held by another program is not the assistant: with the
assistant down the start is refused in ONE line naming the program (exit 1,
the window stays open); a port whose owner cannot be read still counts as
up, so a stop-click never misses a running stack. `--skip-web` ignores the
web port.
`--build-index` is the setup button's last step: it brings the embedding
index up to date and exits, using an embedding server that is already up
and stopping only one it started itself.

The canary runs before the web app (~40 s; it also warms the models); on
failure the stack still comes up and the launcher exits 1. Once the web port
binds, the app URL opens in the default browser. The launcher runs
everything windowless with per-boot logs (5 boots kept). Web app alone, when
the backends are already up (port 8866 avoids common Docker binds):

```powershell
.\python\python.exe -m uvicorn medassistant.server:app --host 127.0.0.1 --port 8866
```

CLI (same pipeline, no GUI):

```powershell
.\python\python.exe -m medassistant ask --question "Какие критерии диагностики ХСН?" --save
.\python\python.exe -m medassistant ask --question "pdf ХСН"            # manual pdf query (no answerer)
.\python\python.exe -m medassistant ask --question "Что с одышкой?" --card Иванова_МП.амбулаторная_карта.md
.\python\python.exe -m medassistant ask --answer-file answers.jsonl
```

Answer-file rows: `{"question", "raw_answer"}` (live labeler + search) or with
`"diseases"` (skips labeler 1) or `"picks"` (renderer-only, fully offline).
`--card` takes a filename or path.

## Observability (owner decision: laptop-only, built in)

- `GET /api/health` — answerer/labeler/embed endpoints, index freshness vs
  `docs_meta.json`, the count of local guideline PDFs (never an error:
  without them every pdf link goes to the Ministry's site); cached 30 s
  (`HEALTH_CACHE_S`).
- `http://127.0.0.1:8866/admin` — health, usage/error counters and stage
  latency from `logs/audit.jsonl` (`GET /api/stats?days=N`), plus the
  errors of the example chats from `data/example_audit.jsonl`; auto-refresh
  30 s, no auth — localhost only.
- `.\python\python.exe -m medassistant canary` (`--no-e2e` for the fast checks) — health
  checks plus one E2E question through the real pipeline; exit 1 on failure.
  E2E pick check: labeler 1 follows the ANSWER and the temp-0 answerer
  sometimes answers about the question's other disease, so the E2E accepts
  a pick whose guideline title matches the extracted disease (the expected
  guideline check runs first, strictly).
- `.\python\python.exe -m medassistant regression` — `tests/goldens.jsonl` against live
  endpoints: deterministic search-tier rows (disease → expected top-1) and
  full-tier rows (question → whole pipeline, tolerant name matching,
  throwaway audit; minutes per question on CPU). `--tier search` runs only
  the fast rows. Manual pre-ship step.
  - A full-tier row is RED on any `labeler_select_loop` in the turn (owner
    decision): dropped picks with a title-guard rescue still mean the
    selector degenerated. A row may carry a "skip" reason — printed as
    [SKIP], excluded from the count and the exit code.
  - Sentinels: «Как оформить больничный лист?» (`no_disease`) for the extract
    hallucination; «А просто при головной боли?» expects the ADULT «ГБН» and
    fails on a wrong-audience pick.
  - Flakes: "empty answer twice" (thinking ate the whole token budget) —
    rerun, raise `ANSWERER_MAX_TOKENS` if it repeats; transient
    `select_error`/`extract_error` on a healthy stack — rerun first,
    investigate on repeat.
- Housekeeping: `audit.jsonl` size-rotates (`AUDIT_ROTATE_MB`/`AUDIT_KEEP`,
  default 10 MB × 3); `sessions.sqlite` is WAL-checkpointed and copied to
  `data/backups/` at every server startup (`SESSIONS_BACKUP_KEEP`, default
  5) — physician conversations are sensitive, backups stay local.

## Tests

```powershell
.\python\python.exe -m unittest discover -s tests    # offline, no endpoints needed
```

Pre-ship checklist: the offline suite, then `.\python\python.exe -m medassistant canary`,
then `.\python\python.exe -m medassistant regression` (both live, minutes on CPU).

## Notes

- Retries are transport-level only (429/5xx/timeouts/connection errors).
  Invalid labeler output is never retried — the answer ships with an honest
  note.
- Answerer thinking-loop watchdog (owner decision): a degenerate PRE-CONTENT
  loop — the same unit repeated back-to-back — aborts the stream (closing
  the connection cancels llama-server generation) and is retried once with
  `frequency_penalty` (`LOOP_RETRY_FREQ_PENALTY`) plus per-request `dry_*`
  sampler params via `chat_stream` (`LOOP_RETRY_DRY_*`,
  `pipeline._retry_dry`, 0 = off); `LOOP_*` is the only loop knob family in
  the environment.
  Scattered recurring phrases are NOT loops: an anywhere-in-window detector
  falsely aborted a healthy card-example enumeration.
  - DRY penalizes a token for extending an already-seen sequence as a logit
    adjustment, so it works at temp 0 (determinism is doctrine);
    frequency_penalty alone still looped.
  - Breakers are overridden with never-emitted U+241E (llama.cpp's defaults
    reset matching inside loop units containing those characters), and the
    window stays shallow (`dry_penalty_last_n` 64) so the penalty never
    reaches the patient card / prompt. The attempt-0 payload is
    byte-identical (test-pinned). The labeler select path gets neither.
- The UI gets `reasoning_reset`, drops the looped thinking and shows
  «Зациклились размышления — …»; a fatal second loop's garbage is dropped
  with a note too. A second loop or an empty retry fails with «Сбой
  генерации ответа». Audit rows `answerer_loop_abort` and `stage_stop
  stop_stage=answerer` carry `tail`, the last `LOOP_TAIL_CHARS` (default
  2000) chars of the looped thinking; `answerer_loop_abort` also carries
  `retry_dry`.
- Known flake: the first labeler call after ~10 min idle sometimes fails
  extraction with «Сбой распознавания заболевания» (fine on rerun) — not
  root-caused.
- Default browser on this machine is Yandex Browser; `start <url>` launches
  it.
