"""Toggle launcher for the whole assistant stack: three llama-server
processes (answerer :8002, labeler :8003, embeddings :8004) and the web app
(uvicorn, :8866, background by default). Pure-Python port of the former
start_chat.ps1 — no PowerShell in the shipped entry path — and runs on the
embedded python with nothing but the standard library.

CONSOLE LINES are Russian (owner decision): the console is read by the
doctor, and the same file ships to the developer.

NOT READY (owner decision): start-stop.bat only starts and stops, it never
downloads or prepares anything. When a part of the app is missing the
launcher names it in ONE line that says where the setup lives — a checkout
has the setup button (deploy\1_setup.bat), an extracted archive can only be
extracted again — and exits.

TOGGLE: if the assistant is up on ANY managed port (its own process
listens there), re-running STOPS every managed component; if it is down,
it starts them all. A managed port held by ANOTHER program is not the
assistant: with the assistant down the start is refused in ONE line that
names the program.

  python -m medassistant.launcher                 # start all / stop all
  python -m medassistant.launcher --skip-canary   # CLI full start: no offer
  python -m medassistant.launcher --skip-web      # llama-servers only
  python -m medassistant.launcher --foreground    # web app in this console;
                                                  # Ctrl+C stops only the web
  python -m medassistant.launcher --canary        # force the startup canary
  python -m medassistant.launcher --force-cpu     # -ngl 0 regardless of GPU
  python -m medassistant.launcher --force-gpu     # system default layers
  python -m medassistant.launcher --build-index   # setup step: bring the
                                                  # embedding index up to date

Launch modes (owner decision): BARE (no arguments) = hand-clicked: a 4 s
canary offer appears after the backends start (any key runs it, timeout
skips); a smooth run closes the console after a short linger (10 s after a
start, 2 s after a stop); ANY error keeps the window open until a keypress.
ANY argument = deliberate CLI run: no offer, no linger.

GPU policy: system default, dGPU-only. Display adapter names come from the
registry
(HKLM\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-...}\\*\\DriverDesc
— Win32_VideoController.AdapterRAM is uint32 and wraps above 4 GB). A
discrete card (NVIDIA/GeForce/RTX/Quadro/Radeon RX/Radeon Pro/Arc A#/B#)
runs with llama.cpp's default layer offload; anything else — including
Intel "Arc Graphics"/Iris iGPUs and Radeon 7xxM — runs with -ngl 0.
--force-cpu/--force-gpu override; the chosen backend is logged per boot.
A GPU start that fails (a server that exits while starting, never opens its
port or never loads) is retried once on the CPU (owner decision: the doctor's
fallback is automatic, nothing typed); with --force-gpu it is final.

Background components run windowless (CREATE_NO_WINDOW) with per-boot logs
(logs/llama-<role>-<stamp>.{out,err}.log, logs/web-<stamp>.{out,err}.log),
5 latest boots kept per component. llama-server has no child runners, so
stopping is a plain taskkill of the port owner; orphaned llama-server.exe
processes (not listening on a managed port) are swept on every start and
stop. Anything else on a managed port is reported and left alone.
"""

import argparse
import re
import socket
import subprocess
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
ENGINE = ROOT / "engine" / "llamacpp" / "llama-server.exe"
MODELS = ROOT / "engine" / "models"
GGUF = MODELS / "medgemma1.5-4b-q4km-text-only.gguf"
BGE_GGUF = MODELS / "bge-m3-f16.gguf"
ANSWERER_TEMPLATE = MODELS / "answerer.jinja"
LABELER_TEMPLATE = MODELS / "labeler.jinja"

WEB_PORT = 8866
# (role, port) for the llama-server trio; the web app is managed separately
SERVERS = (
    ("answerer", 8002),
    ("labeler", 8003),
    ("embed", 8004),
)
MANAGED_PORTS = {port for _, port in SERVERS} | {WEB_PORT}
BOOT_KEEP = 5

# discrete-only patterns: bare "Arc" matches Intel Core Ultra *integrated*
# "Arc Graphics" — require the A#/B# product letter; allow "(TM)"/other
# separators between "Arc" and the letter+digit ("Intel(R) Arc(TM) A770
# Graphics" is discrete; "Arc Graphics" is iGPU).
_GPU_RE = re.compile(
    r"nvidia|geforce|\brtx\b|quadro|radeon\s+rx|radeon\s+pro|arc.*?[ab]\d",
    re.IGNORECASE)

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# pid -> Popen of every process this run started: tells a start that died
# from one that is still loading
_CHILDREN = {}


def _say(msg):
    print(msg, flush=True)


def _warn(msg):
    print(f"Внимание: {msg}", file=sys.stderr, flush=True)


# --- console helpers (BARE-run UX) ------------------------------------------

def _key_pressed():
    try:
        import msvcrt
        if msvcrt.kbhit():
            msvcrt.getwch()
            return True
    except (ImportError, OSError):
        pass
    return False


def _wait_for_key(prompt="ОШИБКА — нажмите любую клавишу, чтобы закрыть окно…"):
    print()
    _say(prompt)
    try:
        import msvcrt
        while not msvcrt.kbhit():
            time.sleep(0.2)
        msvcrt.getwch()
    except (ImportError, OSError):
        time.sleep(60)  # non-interactive console: bounded linger


def _countdown(seconds, label="закрытие"):
    deadline = time.monotonic() + seconds
    while True:
        left = int(round(deadline - time.monotonic()))
        if left <= 0:
            break
        print(f"\r  {label} через {left} с…   ", end="", flush=True)
        time.sleep(0.2)
    print("\r" + " " * 40 + "\r", end="", flush=True)


def make_quit(bare):
    """Exit-time behavior: BARE (hand-clicked) runs only; CLI runs exit
    immediately. Smooth runs linger (10 s after a start, 2 s after a stop);
    error runs never auto-close (owner decision)."""

    def quit(code=0, pause=10.0):
        if bare:
            if code != 0:
                _wait_for_key()
            elif pause > 0:
                _countdown(pause)
        sys.exit(code)

    return quit


def request_canary(seconds=4):
    """BARE-run only: brief opt-in window — any key runs the canary, timeout
    (or a non-interactive console) skips it."""
    print()
    _say("Проверка при запуске: нажмите любую клавишу, чтобы выполнить её.")
    print()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if _key_pressed():
            # erase the countdown line; the canary banner takes its place
            print("\r" + " " * 40 + "\r", end="", flush=True)
            return True
        left = int(round(deadline - time.monotonic()))
        print(f"\r  будет пропущена через {left} с…   ", end="", flush=True)
        time.sleep(0.2)
    print("\r  проверка пропущена                         ")
    print()
    return False


# --- ports, processes --------------------------------------------------------

def port_open(port, timeout=0.4):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_port(port, timeout, poll=0.5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if port_open(port):
            return True
        time.sleep(poll)
    return False


def model_ready(port):
    """True on one GET /health 2xx. TCP connect is NOT readiness: llama-server
    binds its port BEFORE the model finishes loading and answers 503
    {"error":"Loading model"} on every endpoint in that window — a TCP-only
    wait lets the startup canary's embed probe hit that 503 on every cold
    boot and fail a healthy stack."""
    import urllib.request
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return 200 <= r.status < 300
    except OSError:  # URLError/HTTPError(503 loading)/conn refused
        return False


def wait_port_closed(port, timeout=8.0, poll=0.25):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not port_open(port):
            return True
        time.sleep(poll)
    return False


def _listeners():
    """{pid: {port}} for TCP LISTENING sockets, and {port: {pid}}."""
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "tcp"],
                             capture_output=True, text=True,
                             timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as e:
        _warn(f"netstat не удался ({e}); проверка владельцев портов ограничена")
        return {}, {}
    by_pid, by_port = {}, {}
    for line in out.splitlines():
        parts = line.split()
        # TCP  <local> <remote> LISTENING <pid> — state word is fixed even on
        # localized Windows; anything else is not a listener row
        if len(parts) >= 5 and parts[0] == "TCP" and parts[3] == "LISTENING":
            try:
                port = int(parts[1].rsplit(":", 1)[1])
                pid = int(parts[4])
            except (ValueError, IndexError):
                continue
            by_pid.setdefault(pid, set()).add(port)
            by_port.setdefault(port, set()).add(pid)
    return by_pid, by_port


def _image_name(pid):
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=30).stdout.strip()
        if out and not out.startswith("INFO:"):
            return out.split('","')[0].strip('"')
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _expected_images(port):
    """Image names that make a managed port the assistant's own: a python
    process on the web port, a llama-server on a model port."""
    if port == WEB_PORT:
        return ("python.exe", "pythonw.exe")
    return ("llama-server.exe",)


def _label(port):
    role = next((role for role, p in SERVERS if p == port), None)
    return f"llama-server {role}" if role else "web app"


def split_by_owner(open_ports):
    """The open managed ports, split by who listens on them: (up, foreign).
    A port held by an expected image is the assistant's; one held by another
    program is foreign, {port: [(pid, image)]}; one whose owner cannot be
    read counts as up, so a stop-click never misses a running stack."""
    _, by_port = _listeners()
    up, foreign = [], {}
    for port in open_ports:
        expected = _expected_images(port)
        holders = [(pid, _image_name(pid)) for pid in sorted(by_port.get(port, ()))]
        ours = any(n is not None and n.lower() in expected for _, n in holders)
        known = bool(holders) and all(n is not None for _, n in holders)
        if ours or not known:
            up.append(port)
        else:
            foreign[port] = holders
    return up, foreign


def _kill(pid, tree=True):
    cmd = ["taskkill", "/F", "/T", "/PID", str(pid)] if tree \
        else ["taskkill", "/F", "/PID", str(pid)]
    subprocess.run(cmd, capture_output=True, timeout=30)


def sweep_orphans():
    """Kill llama-server.exe processes listening on NO managed port —
    garbage from earlier stops or crashes. llama-server has no child
    runners, so a plain kill is enough (no tree walk)."""
    _, by_port = _listeners()
    healthy = {pid for port in MANAGED_PORTS for pid in by_port.get(port, ())}
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq llama-server.exe",
             "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        pid = int(parts[1])
        if pid not in healthy:
            _kill(pid)
            _say(f"  завершён осиротевший процесс llama-server, pid {pid}")


def stop_by_port(port, label, expect_images):
    """Stop the listener on a managed port. Only expected image names are
    killed; anything else is reported and left alone. Returns the pids it
    killed — the only ones whose port can still be closing."""
    _, by_port = _listeners()
    pids = by_port.get(port, set())
    if not pids:
        _say(f"  {label} :{port} уже остановлен")
        return []
    killed = []
    for pid in pids:
        name = _image_name(pid)
        if name and name.lower() in expect_images:
            _kill(pid)
            killed.append(pid)
            _say(f"  остановлен {name}, pid {pid} ({label}, :{port})")
        else:
            _warn(f"  порт :{port} занят процессом {name or 'неизвестным'} "
                  f"(pid {pid}), не {'/'.join(expect_images)} — его не трогаем")
    return killed


# --- GPU decision ------------------------------------------------------------

def adapter_names():
    """Display adapter DriverDesc values from the registry class key (the
    AdapterRAM WMI property is uint32 and wraps above 4 GB — unusable)."""
    names = []
    try:
        import winreg
    except ImportError:
        return names
    base = (r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base)
    except OSError:
        return names
    with key:
        i = 0
        while True:
            try:
                sub = winreg.EnumKey(key, i)
            except OSError:
                break
            i += 1
            try:
                with winreg.OpenKey(key, sub) as sk:
                    val, _ = winreg.QueryValueEx(sk, "DriverDesc")
                    if val:
                        names.append(str(val))
            except OSError:
                continue
    return names


def is_discrete_gpu(name):
    """dGPU-only heuristic (owner decision). iGPUs (Intel 'Arc Graphics',
    Iris, Radeon 7xxM, bare Radeon) deliberately do NOT match: they share
    system RAM and Vulkan allocation pools — an ErrorOutOfDeviceMemory
    source."""
    return bool(_GPU_RE.search(name))


def decide_backend(force_cpu=False, force_gpu=False):
    """'gpu' (system default offload) | 'cpu' (-ngl 0)."""
    if force_cpu and force_gpu:
        raise SystemExit("--force-cpu and --force-gpu are mutually exclusive")
    if force_cpu:
        return "cpu"
    if force_gpu:
        return "gpu"
    names = adapter_names()
    discrete = [n for n in names if is_discrete_gpu(n)]
    backend = "gpu" if discrete else "cpu"
    if names:
        _say(f"Видеоадаптеры: {', '.join(names)}")
        _say(f"Режим: {backend}"
             + (f" (дискретная карта: {', '.join(discrete)})" if discrete else
                " (дискретной карты нет: встроенная или отсутствует)"))
    else:
        _say("Режим: cpu (видеоадаптеры не найдены)")
    print()
    return backend


# --- per-boot logs -----------------------------------------------------------

def boot_log(prefix, stamp, stream):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return LOG_DIR / f"{prefix}-{stamp}.{stream}.log"


def prune_boot_logs(prefix, keep=BOOT_KEEP):
    stamps = sorted({p.name[len(prefix) + 1:-8]
                     for p in LOG_DIR.glob(f"{prefix}-*.log")
                     if p.name.startswith(f"{prefix}-")
                     and p.name.endswith((".out.log", ".err.log"))})
    for old in stamps[:-keep] if len(stamps) > keep else ():
        for p in LOG_DIR.glob(f"{prefix}-{old}.*.log"):
            try:
                p.unlink()
            except OSError:
                pass


# --- stack lifecycle ---------------------------------------------------------

def server_cmd(role, port, backend):
    """llama-server invocation for one role (ports/ctx per architecture.md)."""
    ngl = ["-ngl", "0"] if backend == "cpu" else []
    # --repeat-penalty 1.1 matches the default sampler: at temp 0 the
    # penalties run before greedy and keep a grammar-constrained labeler out
    # of degenerate id repetition and the answerer closer to production
    # behavior
    sam = ["--repeat-penalty", "1.1"]
    if role == "answerer":
        # num_ctx 12288: patient card (~2750 tok) + history + the
        # thinking/answer budget do not fit the 4096 default
        return [str(ENGINE), "-m", str(GGUF), "--host", "127.0.0.1",
                "--port", str(port), "--alias", "medgemma-answerer",
                "-c", "12288", "--chat-template-file", str(ANSWERER_TEMPLATE),
                "--reasoning-format", "deepseek", "--temp", "0", *sam, *ngl]
    if role == "labeler":
        # same GGUF, think-suppressing template; 8192 ctx headroom over the
        # 4096 default (llama-server 400s on overflow instead of
        # silently truncating the prompt head)
        return [str(ENGINE), "-m", str(GGUF), "--host", "127.0.0.1",
                "--port", str(port), "--alias", "medgemma-labeler",
                "-c", "8192", "--chat-template-file", str(LABELER_TEMPLATE),
                "--reasoning-format", "deepseek", "--temp", "0", *sam, *ngl]
    # embeddings: bge-m3 F16, CLS pooling; 4 parallel sequences x 2048 ctx
    # for index-build batching
    return [str(ENGINE), "-m", str(BGE_GGUF), "--host", "127.0.0.1",
            "--port", str(port), "--alias", "bge-m3",
            "--embeddings", "--pooling", "cls", "-c", "8192", "-np", "4",
            *ngl]


def start_detached(cmd, out_path, err_path, cwd):
    """Windowless, detached from this script's lifetime: the child keeps
    running after the launcher exits; logs go to per-boot files."""
    with open(out_path, "ab", buffering=0) as out, \
            open(err_path, "ab", buffering=0) as err:
        p = subprocess.Popen(cmd, cwd=str(cwd), stdout=out, stderr=err,
                             stdin=subprocess.DEVNULL,
                             creationflags=_CREATE_NO_WINDOW)
    _CHILDREN[p.pid] = p
    return p.pid


def exited(pid):
    """True once a process this run started has ended, None when the
    process is not one this run started."""
    p = _CHILDREN.get(pid)
    return None if p is None else p.poll() is not None


def start_servers(backend, stamp, quit, allow_fallback=False):
    """Start the trio. On a GPU this run chose by itself, a start that
    fails is retried once on the CPU (allow_fallback): the doctor has no
    typed fallback, so a video card that does not work costs speed, not the
    app. Any other failure, and a second one, is final."""
    while True:
        failed = _start_trio(backend, stamp)
        if failed is None:
            return
        if backend == "gpu" and allow_fallback:
            _say("Видеокарта не подошла — перезапускаю на процессоре (медленнее).")
            print()
            backend, allow_fallback = "cpu", False
            continue
        quit(1)


def _start_trio(backend, stamp):
    """Spawn the whole trio back-to-back, then wait for all three
    concurrently: llama-server binds its port before the model load, so the
    three loads overlap and startup costs max(), not sum() (on CPU the
    answerer/labeler share one mmap'd GGUF; on dGPU the weight uploads share
    PCIe). Readiness stays per-server /health 2xx — the canary and web app
    start only once every model is loaded. Returns None once every server
    is ready; a failed start kills what it started, waits for its ports to
    close and returns the reason."""
    # port -> [role, phase, deadline]: "port" (180 s to bind) then "ready"
    # (180 s to /health 2xx) — the same two windows as before, per server
    spawned = {}   # port -> pid, only processes THIS run started
    pending = {}
    for role, port in SERVERS:
        if port_open(port):
            _say(f"llama-server {role} :{port} уже запущен")
            continue
        cmd = server_cmd(role, port, backend)
        pid = start_detached(cmd, boot_log(f"llama-{role}", stamp, "out"),
                             boot_log(f"llama-{role}", stamp, "err"), ROOT)
        _say(f"llama-server {role:<9} :{port} запускается (pid {pid})")
        spawned[port] = pid
        pending[port] = [role, "port", time.monotonic() + 180]

    def fail(why):
        _warn(why)
        for pid in spawned.values():  # a failed start leaves no half-stack
            _kill(pid)
        for port in spawned:
            if not wait_port_closed(port, timeout=15.0):
                _warn(f"порт {port} не освободился после остановки")
        return why

    while pending:
        now = time.monotonic()
        for port, (role, phase, deadline) in list(pending.items()):
            pid = spawned[port]
            if exited(pid):
                return fail(f"llama-server {role} :{port} завершился при "
                            f"запуске (код {_CHILDREN[pid].returncode})")
            if phase == "port":
                if port_open(port):
                    pending[port] = [role, "ready", now + 180]
                elif now > deadline:
                    return fail(f"порт {port} ({role}) не открылся за 180 с")
            elif model_ready(port):
                del pending[port]
                prune_boot_logs(f"llama-{role}")
                _say(f"llama-server {role:<9} :{port} готов")
            elif now > deadline:
                return fail(f"порт {port} ({role}): модель не загрузилась за 180 с")
        if pending:
            time.sleep(0.5)


def start_web(stamp, quit, foreground=False):
    cmd = [sys.executable, "-m", "uvicorn", "medassistant.server:app",
           "--host", "127.0.0.1", "--port", str(WEB_PORT)]
    if foreground:
        _say("веб-приложение в этом окне (Ctrl+C останавливает только его)")
        url = f"http://127.0.0.1:{WEB_PORT}"

        def open_when_up():
            if wait_port(WEB_PORT, timeout=60):
                webbrowser.open(url)

        import threading
        threading.Thread(target=open_when_up, daemon=True).start()
        raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))
    pid = start_detached(cmd, boot_log("web", stamp, "out"),
                         boot_log("web", stamp, "err"), ROOT)
    if not wait_port(WEB_PORT, timeout=60):
        _warn(f"веб-порт {WEB_PORT} не открылся за 60 с")
        _kill(pid)
        quit(1)
    prune_boot_logs("web")
    webbrowser.open(f"http://127.0.0.1:{WEB_PORT}")
    _say(f"веб-приложение запущено: http://127.0.0.1:{WEB_PORT} "
         f"(открыто в браузере; журнал: logs\\web-{stamp}.*.log)")


def stop_all(skip_web, quit):
    _say("Останавливаю ассистент:")
    print()
    targets = [(_label(port), port) for _, port in SERVERS]
    if not skip_web:
        targets.append((_label(WEB_PORT), WEB_PORT))
    # ports the assistant was stopped on; a foreign holder is not waited on
    closing = []
    for label, port in targets:
        if stop_by_port(port, label, _expected_images(port)):
            closing.append(port)
    sweep_orphans()
    for port in closing:
        if not wait_port_closed(port):
            _warn(f"  порт :{port} всё ещё открыт после остановки")
    print()
    quit(0, 2.0)


# --- preflight ---------------------------------------------------------------

def _shown(path):
    """A path as seen from the app folder; the whole path when it lies outside."""
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def preflight(quit, need_index=True):
    """Every part the app needs must be in place; the first one missing is
    named in ONE line that also says where the setup lives (owner decision:
    start-stop.bat only starts and stops). The index step of the setup
    button runs without the last part: it is what builds it."""
    parts = [ENGINE, GGUF, BGE_GGUF, ANSWERER_TEMPLATE, LABELER_TEMPLATE]
    if need_index:
        parts.append(ROOT / "data" / "index" / "meta.json")
    for path in parts:
        if not path.is_file():
            setup = ROOT / "deploy" / "1_setup.bat"
            how = ("Запустите deploy\\1_setup.bat в папке проекта."
                   if setup.is_file()
                   else "Распакуйте medassistant.zip заново.")
            _say(f"Программа не готова: не найден файл {_shown(path)}. {how}")
            quit(1)
    try:
        probe = ROOT / ".launcher-write-test"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
    except OSError as e:
        _warn(f"папка приложения недоступна для записи ({e}); распакуйте "
              f"приложение в папку, доступную пользователю, вне Program Files")
        quit(1)
    s = str(ROOT).lower()
    if "program files" in s or s.startswith("c:\\windows"):
        _warn("приложение лежит в Program Files или в папке Windows — данные "
              "могут не сохраняться; лучше короткий путь вроде C:\\medassistant")


def build_index(quit, backend, stamp):
    """Setup step: bring the embedding index up to date. An embedding server
    that is already up is used and left running; one started here is stopped
    afterwards, so a running stack is never touched."""
    from . import config, gindex, health
    state = health.check_index()
    if state.get("ok"):
        _say(f"индекс актуален: {state['docs_meta']} руководств, "
             f"{state['vectors']} векторов")
        return
    role, port = "embed", dict(SERVERS)["embed"]
    pid = None
    if port_open(port):
        if not model_ready(port):
            _warn(f"порт :{port} занят, но модель не отвечает — индекс не построен")
            quit(1)
        _say(f"llama-server {role} :{port} уже запущен — используется он")
    else:
        pid = start_detached(server_cmd(role, port, backend),
                             boot_log(f"llama-{role}", stamp, "out"),
                             boot_log(f"llama-{role}", stamp, "err"), ROOT)
        _say(f"llama-server {role:<9} :{port} запускается (pid {pid})")
        deadline = time.monotonic() + 180
        while not model_ready(port):
            if time.monotonic() > deadline:
                _kill(pid)
                _warn(f"порт :{port}: модель не загрузилась за 180 с — индекс "
                      f"не построен")
                quit(1)
            time.sleep(0.5)
        _say(f"llama-server {role:<9} :{port} готов")
    try:
        n_docs, n_rows = gindex.build_index(config.load_docs_meta(),
                                            config.EMBED, config.INDEX_DIR)
        _say(f"индекс построен: {n_docs} руководств, {n_rows} векторов")
    finally:
        if pid is not None:
            _kill(pid)


# --- main --------------------------------------------------------------------

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    bare = not argv
    p = argparse.ArgumentParser(
        prog="medassistant.launcher",
        description="Toggle launcher for the llama.cpp backend + web app")
    p.add_argument("--foreground", action="store_true",
                   help="run the web app in this console")
    p.add_argument("--skip-web", action="store_true",
                   help="start/stop the llama-servers only")
    p.add_argument("--canary", action="store_true",
                   help="force the startup canary")
    p.add_argument("--skip-canary", action="store_true",
                   help="never offer the canary (CLI full-start)")
    p.add_argument("--force-cpu", action="store_true",
                   help="-ngl 0 regardless of detected GPUs")
    p.add_argument("--force-gpu", action="store_true",
                   help="system-default layer offload regardless")
    p.add_argument("--build-index", action="store_true",
                   help="setup step: bring the embedding index up to date and exit")
    args = p.parse_args(argv)

    # Cyrillic console lines must not depend on the machine's code page
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    quit = make_quit(bare)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    preflight(quit, need_index=not args.build_index)

    if args.build_index:
        build_index(quit, decide_backend(args.force_cpu, args.force_gpu), stamp)
        quit(0)

    # toggle: the assistant up on ANY managed port -> stop everything managed
    open_ports = [port for port in MANAGED_PORTS if port_open(port)]
    up, foreign = split_by_owner(open_ports) if open_ports else ([], {})
    if up:
        if args.foreground:
            _warn("--foreground действует только при запуске; выполняется остановка.")
        stop_all(args.skip_web, quit)

    # a port this run would start on, held by another program: it cannot be
    # started there, and the doctor is told which program holds it
    wanted = [port for _, port in SERVERS]
    if not args.skip_web:
        wanted.append(WEB_PORT)
    busy = [(port, foreign[port]) for port in wanted if port in foreign]
    if busy:
        for port, holders in busy:
            who = ", ".join(f"{name} (pid {pid})" for pid, name in holders)
            _warn(f"Программа не запущена: порт :{port} ({_label(port)}) занят "
                  f"процессом {who} — это не ассистент. Закройте эту программу "
                  f"и запустите снова.")
        quit(1)

    _say("Запускаю ассистент:")
    print()
    backend = decide_backend(args.force_cpu, args.force_gpu)
    sweep_orphans()
    # --force-gpu is a deliberate choice: its failure stays final
    start_servers(backend, stamp, quit, allow_fallback=not args.force_gpu)

    # startup canary (owner decision): BARE runs get the 4 s offer; --canary
    # forces it; any argument (CLI) skips it. It runs before the web app and
    # warms the models; on failure the stack still comes up and the launcher
    # exits 1 at the very end.
    run_canary = args.canary or (bare and not args.skip_canary
                                 and request_canary(4))
    canary_failed = False
    if run_canary:
        _say("Проверка при запуске (проверки состояния + один сквозной вопрос, ~40 с)…")
        print()
        code = subprocess.call([sys.executable, "-m", "medassistant", "canary"],
                               cwd=str(ROOT))
        if code != 0:
            canary_failed = True
            _warn("ПРОВЕРКА НЕ ПРОЙДЕНА — приложение всё равно будет запущено; "
                  "смотрите вывод выше, страницу /admin и logs\\llama-*.log")

    if args.skip_web:
        _say("веб-приложение не запускается (--skip-web)")
        quit(1 if canary_failed else 0, 10.0)
    start_web(stamp, quit, foreground=args.foreground)
    quit(1 if canary_failed else 0, 10.0)


if __name__ == "__main__":
    main()
