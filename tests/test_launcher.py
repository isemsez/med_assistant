import ast
import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from medassistant import launcher


class TestGpuPatternClassification(unittest.TestCase):
    """dGPU-only heuristic (owner decision): bare 'Arc' matches Intel Core
    Ultra *integrated* 'Arc Graphics' — require the A#/B# product letter.
    iGPUs (Intel 'Arc Graphics', Iris, Radeon 7xxM, bare Radeon) deliberately
    do NOT match."""

    def test_discrete_nvidia_matches(self):
        self.assertTrue(launcher.is_discrete_gpu("NVIDIA GeForce RTX 4060"))
        self.assertTrue(launcher.is_discrete_gpu("GeForce GTX 1080 Ti"))
        self.assertTrue(launcher.is_discrete_gpu("NVIDIA RTX A4000"))
        self.assertTrue(launcher.is_discrete_gpu("Quadro P4000"))

    def test_discrete_amd_matches(self):
        self.assertTrue(launcher.is_discrete_gpu("Radeon RX 6800 XT"))
        self.assertTrue(launcher.is_discrete_gpu("Radeon Pro W6600"))

    def test_discrete_arc_product_letter_matches(self):
        # Arc A# / Arc B# = discrete (Intel Arc discrete cards)
        self.assertTrue(launcher.is_discrete_gpu("Intel(R) Arc(TM) A770 Graphics"))
        self.assertTrue(launcher.is_discrete_gpu("Intel Arc B580"))

    def test_integrated_arc_graphics_does_not_match(self):
        # bare "Arc Graphics" is Intel Core Ultra iGPU -> CPU
        self.assertFalse(launcher.is_discrete_gpu("Intel(R) Arc(TM) Graphics"))
        self.assertFalse(launcher.is_discrete_gpu("Arc Graphics"))

    def test_iris_does_not_match(self):
        self.assertFalse(launcher.is_discrete_gpu("Intel(R) Iris(R) Xe Graphics"))
        self.assertFalse(launcher.is_discrete_gpu("Iris Plus Graphics 640"))

    def test_radeon_7xxm_bare_does_not_match(self):
        self.assertFalse(launcher.is_discrete_gpu("AMD Radeon 780M"))
        self.assertFalse(launcher.is_discrete_gpu("Radeon 660M"))
        self.assertFalse(launcher.is_discrete_gpu("Radeon Graphics"))

    def test_case_insensitive(self):
        self.assertTrue(launcher.is_discrete_gpu("nvidia geforce rtx 3060"))
        self.assertFalse(launcher.is_discrete_gpu("iris xe graphics"))


class TestDecideBackend(unittest.TestCase):
    def _decide(self):
        # decide_backend prints Russian console lines: they must not reach a
        # stdout that cannot encode Cyrillic (GitHub Actions keeps cp1252)
        with contextlib.redirect_stdout(io.StringIO()):
            return launcher.decide_backend()

    def test_force_cpu_wins(self):
        with mock.patch.object(launcher, "adapter_names", return_value=["NVIDIA GeForce RTX 4060"]):
            self.assertEqual(launcher.decide_backend(force_cpu=True), "cpu")

    def test_force_gpu_wins(self):
        with mock.patch.object(launcher, "adapter_names", return_value=[]):
            self.assertEqual(launcher.decide_backend(force_gpu=True), "gpu")

    def test_force_cpu_and_gpu_exits(self):
        with self.assertRaises(SystemExit):
            launcher.decide_backend(force_cpu=True, force_gpu=True)

    def test_dgp_picks_gpu(self):
        with mock.patch.object(launcher, "adapter_names",
                               return_value=["NVIDIA GeForce RTX 4060"]):
            self.assertEqual(self._decide(), "gpu")

    def test_igpu_only_picks_cpu(self):
        with mock.patch.object(launcher, "adapter_names",
                               return_value=["Intel(R) Arc(TM) Graphics"]):
            self.assertEqual(self._decide(), "cpu")

    def test_no_adapter_picks_cpu(self):
        with mock.patch.object(launcher, "adapter_names", return_value=[]):
            self.assertEqual(self._decide(), "cpu")


class TestAdapterNames(unittest.TestCase):
    def test_registry_read_path(self):
        fake_sub = "0000"
        fake_desc = "NVIDIA GeForce RTX 4060"
        with mock.patch("winreg.OpenKey") as mock_open, \
             mock.patch("winreg.EnumKey", side_effect=[fake_sub, OSError]), \
             mock.patch("winreg.QueryValueEx", return_value=(fake_desc, None)):
            names = launcher.adapter_names()
            self.assertIn(fake_desc, names)

    def test_no_winreg_returns_empty(self):
        with mock.patch.dict("sys.modules", {"winreg": None}):
            # adapter_names does `import winreg` inside; reload to simulate
            import importlib
            import medassistant.launcher as mod
            importlib.reload(mod)
            self.assertEqual(mod.adapter_names(), [])


def _capture():
    """(stdout buffer, exits list) for a preflight/build_index run."""
    buf, exits = io.StringIO(), []
    return buf, exits


class TestNotReady(unittest.TestCase):
    """Owner decision: start-stop.bat only starts and stops. A missing part
    is named in ONE line that also says where the setup lives - a checkout
    has the setup button, an extracted archive can only be extracted again."""

    def _preflight(self):
        # the real quit exits the process: the stand-in raises the same way
        buf, exits = io.StringIO(), []

        def quit(code=0):
            exits.append(code)
            raise SystemExit(code)

        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                launcher.preflight(quit)
        return buf.getvalue(), exits

    def test_one_line_names_the_part_and_the_setup_button(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine" / "llamacpp").mkdir(parents=True)
            (root / "engine" / "llamacpp" / "llama-server.exe").write_bytes(b"")
            (root / "deploy").mkdir()
            (root / "deploy" / "1_setup.bat").write_text("@echo off")
            with mock.patch.object(launcher, "ROOT", root), \
                    mock.patch.object(launcher, "ENGINE",
                                      root / "engine" / "llamacpp" / "llama-server.exe"), \
                    mock.patch.object(launcher, "GGUF",
                                      root / "engine" / "models" / "x.gguf"):
                out, exits = self._preflight()
        self.assertEqual(exits, [1])
        self.assertEqual(len(out.strip().splitlines()), 1, out)
        self.assertIn("Программа не готова", out)
        self.assertIn("engine\\models\\x.gguf", out)
        self.assertIn("deploy\\1_setup.bat", out)

    def test_a_part_outside_the_app_folder_is_named_by_its_whole_path(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(launcher, "ROOT", Path(tmp)), \
                mock.patch.object(launcher, "ENGINE", Path(tmp) / ".." / "elsewhere.exe"):
            self.assertFalse(launcher.ENGINE.is_file())
            out, exits = self._preflight()
        self.assertEqual(exits, [1])
        self.assertIn("elsewhere.exe", out)

    def test_extracted_archive_is_told_to_extract_again(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(launcher, "ROOT", Path(tmp)), \
                mock.patch.object(launcher, "ENGINE",
                                  Path(tmp) / "engine" / "llamacpp" / "llama-server.exe"):
            out, exits = self._preflight()
        self.assertEqual(exits, [1])
        self.assertEqual(len(out.strip().splitlines()), 1, out)
        self.assertIn("Распакуйте medassistant.zip заново", out)
        self.assertNotIn("1_setup.bat", out)

    def test_console_lines_are_russian(self):
        # the console is read by the doctor (owner decision): a plain
        # string the launcher prints by itself carries Cyrillic
        tree = ast.parse(Path(launcher.__file__).read_text(encoding="utf-8"))
        plain = [arg.value for node in ast.walk(tree)
                 if isinstance(node, ast.Call)
                 and getattr(node.func, "id", None) in ("_say", "_warn")
                 for arg in node.args
                 if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
        self.assertTrue(plain, "the scan must find the console lines")
        self.assertEqual([s for s in plain
                          if not re.search("[А-Яа-яЁё]", s)], [])

    def test_the_index_step_does_not_need_the_index(self):
        # the setup button builds the index on a machine that has none yet
        def quit(code=0):
            self.fail(f"must not exit with {code}")

        def exiting(code=0):
            raise SystemExit(code)

        with tempfile.TemporaryDirectory() as tmp:
            present = [Path(tmp) / name for name in
                       ("llama-server.exe", "chat.gguf", "bge.gguf", "a.jinja",
                        "l.jinja")]
            for f in present:
                f.write_bytes(b"x")
            with mock.patch.object(launcher, "ROOT", Path(tmp)), \
                    mock.patch.object(launcher, "ENGINE", present[0]), \
                    mock.patch.object(launcher, "GGUF", present[1]), \
                    mock.patch.object(launcher, "BGE_GGUF", present[2]), \
                    mock.patch.object(launcher, "ANSWERER_TEMPLATE", present[3]), \
                    mock.patch.object(launcher, "LABELER_TEMPLATE", present[4]):
                launcher.preflight(quit, need_index=False)
                with self.assertRaises(SystemExit), \
                        contextlib.redirect_stdout(io.StringIO()):
                    launcher.preflight(exiting)


class TestBuildIndex(unittest.TestCase):
    """The setup step never touches a running stack: an embedding server that
    is already up is used and left running; one it started itself is stopped
    afterwards."""

    def _quit_fail(self, code=0):
        self.fail("must not exit")

    def test_up_to_date_starts_nothing(self):
        from medassistant import health
        buf, _ = _capture()
        with mock.patch.object(health, "check_index",
                               return_value={"ok": True, "docs_meta": 3,
                                             "vectors": 9}), \
                mock.patch.object(launcher, "start_detached") as start, \
                contextlib.redirect_stdout(buf):
            launcher.build_index(self._quit_fail, "cpu", "stamp")
        start.assert_not_called()
        self.assertIn("индекс актуален", buf.getvalue())

    def test_uses_a_running_embedder_and_leaves_it(self):
        from medassistant import gindex, health
        with mock.patch.object(health, "check_index", return_value={"ok": False}), \
                mock.patch.object(launcher, "port_open", return_value=True), \
                mock.patch.object(launcher, "model_ready", return_value=True), \
                mock.patch.object(launcher, "start_detached") as start, \
                mock.patch.object(launcher, "_kill") as kill, \
                mock.patch.object(gindex, "build_index", return_value=(3, 9)) as build, \
                contextlib.redirect_stdout(io.StringIO()):
            launcher.build_index(self._quit_fail, "cpu", "stamp")
        start.assert_not_called()
        kill.assert_not_called()
        build.assert_called_once()

    def test_starts_and_stops_its_own_embedder(self):
        from medassistant import gindex, health
        with mock.patch.object(health, "check_index", return_value={"ok": False}), \
                mock.patch.object(launcher, "port_open", return_value=False), \
                mock.patch.object(launcher, "model_ready", return_value=True), \
                mock.patch.object(launcher, "start_detached", return_value=4242) as start, \
                mock.patch.object(launcher, "_kill") as kill, \
                mock.patch.object(gindex, "build_index", return_value=(3, 9)), \
                contextlib.redirect_stdout(io.StringIO()):
            launcher.build_index(self._quit_fail, "cpu", "stamp")
        start.assert_called_once()
        kill.assert_called_once_with(4242)

    def test_a_model_that_never_loads_gives_up(self):
        from medassistant import gindex, health
        exits = []

        def quit(code=0):
            exits.append(code)
            raise SystemExit(code)

        with mock.patch.object(health, "check_index", return_value={"ok": False}), \
                mock.patch.object(launcher, "port_open", return_value=False), \
                mock.patch.object(launcher, "model_ready", return_value=False), \
                mock.patch.object(launcher, "start_detached", return_value=4242), \
                mock.patch.object(launcher, "_kill") as kill, \
                mock.patch.object(launcher.time, "monotonic", side_effect=[0, 181]), \
                mock.patch.object(gindex, "build_index") as build, \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                launcher.build_index(quit, "cpu", "stamp")
        self.assertEqual(exits, [1])
        kill.assert_called_once_with(4242)
        build.assert_not_called()
        self.assertIn("не загрузилась", err.getvalue())


class _Dead:
    """A process that ended right after it started."""
    returncode = 1

    def poll(self):
        return 1


class _Clock:
    """time.monotonic: the given moments in order, then the last one."""

    def __init__(self, *moments):
        self.moments, self.now = list(moments), 0.0

    def monotonic(self):
        if self.moments:
            self.now = self.moments.pop(0)
        return self.now


class TestAutomaticCpuFallback(unittest.TestCase):
    """A GPU start that fails is retried once on the CPU (owner decision:
    the doctor's fallback is automatic); --force-gpu keeps it final. The
    servers are fakes: a port that is open, a model that answers on demand
    and a process that dies when told to."""

    def setUp(self):
        self.started, self.killed, self.exits = [], [], []
        self.dead = set()     # pids that end right after starting
        self.not_ready = 0    # /health answers "not ready" this many times
        self.up = False       # the trio's ports: closed until it is spawned
        self.out, self.err = io.StringIO(), io.StringIO()

        def start(cmd, out, err, cwd):
            pid = 7000 + len(self.started)
            self.started.append(cmd)
            if pid in self.dead:
                launcher._CHILDREN[pid] = _Dead()
            if len(self.started) % len(launcher.SERVERS) == 0:
                self.up = True
            return pid

        def ready(port):
            if self.not_ready:
                self.not_ready -= 1
                return False
            return True

        def kill(pid):
            self.killed.append(pid)
            self.up = False

        def quit(code=0, pause=0.0):
            self.exits.append(code)
            raise SystemExit(code)

        self._quit = quit
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for patched in (
            mock.patch.object(launcher, "port_open", side_effect=lambda port: self.up),
            mock.patch.object(launcher, "model_ready", side_effect=ready),
            mock.patch.object(launcher, "start_detached", side_effect=start),
            mock.patch.object(launcher, "_kill", side_effect=kill),
            mock.patch.object(launcher, "wait_port_closed", return_value=True),
            mock.patch.object(launcher, "boot_log", side_effect=lambda *a: "log"),
            mock.patch.object(launcher, "prune_boot_logs"),
            mock.patch.object(launcher.time, "sleep"),
            mock.patch.dict(launcher._CHILDREN, {}, clear=True),
            contextlib.redirect_stdout(self.out),
            contextlib.redirect_stderr(self.err),
        ):
            stack.enter_context(patched)

    def _run(self, backend="gpu", allow_fallback=True):
        """(exits) of one start_servers call: [] when the trio came up."""
        try:
            launcher.start_servers(backend, "stamp", self._quit,
                                   allow_fallback=allow_fallback)
        except SystemExit:
            pass
        return self.exits

    def test_a_server_that_dies_on_the_gpu_restarts_the_trio_on_the_cpu(self):
        self.dead = {7000}
        self._run()
        self.assertEqual(self.exits, [])
        self.assertEqual(len(self.started), 6)
        for cmd in self.started[:3]:
            self.assertNotIn("-ngl", cmd)
        for cmd in self.started[3:]:
            self.assertEqual(cmd[-2:], ["-ngl", "0"])
        # nothing of the failed attempt is left running
        self.assertEqual(self.killed, [7000, 7001, 7002])
        self.assertIn("завершился при запуске (код 1)", self.err.getvalue())
        self.assertIn("Видеокарта не подошла", self.out.getvalue())

    def test_a_gpu_whose_model_never_loads_also_falls_back(self):
        clock = _Clock(0, 0, 0, 0, 181)
        self.not_ready = 1
        with mock.patch.object(launcher.time, "monotonic",
                               side_effect=clock.monotonic):
            self._run()
        self.assertEqual(self.exits, [])
        self.assertEqual(len(self.started), 6)
        self.assertIn("модель не загрузилась за 180 с", self.err.getvalue())
        self.assertIn("Видеокарта не подошла", self.out.getvalue())

    def test_force_gpu_keeps_the_failure_final(self):
        self.dead = {7000}
        self._run(allow_fallback=False)
        self.assertEqual(self.exits, [1])
        self.assertEqual(len(self.started), 3)
        self.assertNotIn("Видеокарта не подошла", self.out.getvalue())

    def test_a_cpu_start_is_never_retried(self):
        self.dead = {7000}
        self._run(backend="cpu")
        self.assertEqual(self.exits, [1])
        self.assertEqual(len(self.started), 3)

    def test_a_second_failure_is_final(self):
        self.dead = {7000, 7003}
        self._run()
        self.assertEqual(self.exits, [1])
        self.assertEqual(len(self.started), 6)
        self.assertEqual(self.killed, [7000, 7001, 7002, 7003, 7004, 7005])

    def test_a_failed_start_waits_for_its_ports(self):
        self.dead = {7000}
        with mock.patch.object(launcher, "wait_port_closed", return_value=False):
            self._run()
        self.assertIn("не освободился после остановки", self.err.getvalue())

    def test_main_leaves_the_fallback_on_unless_the_gpu_is_forced(self):
        for extra, expected in (([], True), (["--force-gpu"], False)):
            # main() reconfigures both streams: the stand-ins must be real ones
            streams = [io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
                       for _ in range(2)]
            with self.subTest(args=extra), \
                    mock.patch.object(launcher, "preflight"), \
                    mock.patch.object(launcher, "port_open", return_value=False), \
                    mock.patch.object(launcher, "decide_backend", return_value="gpu"), \
                    mock.patch.object(launcher, "sweep_orphans"), \
                    mock.patch.object(launcher, "start_servers") as start, \
                    contextlib.redirect_stdout(streams[0]), \
                    contextlib.redirect_stderr(streams[1]):
                with self.assertRaises(SystemExit) as stopped:
                    launcher.main(["--skip-web", "--skip-canary", *extra])
            self.assertEqual(stopped.exception.code, 0)
            self.assertIs(start.call_args.kwargs["allow_fallback"], expected)


def _owned(holders):
    """(_listeners, _image_name) stand-ins for a machine where holders()
    gives {port: [(pid, image name or None)]}."""
    def listeners():
        return {}, {port: {pid for pid, _ in found}
                    for port, found in holders().items()}

    def image_name(pid):
        return next((name for found in holders().values() for p, name in found
                     if p == pid), None)

    return listeners, image_name


class TestForeignPortHolder(unittest.TestCase):
    """A managed port held by ANOTHER program is not the assistant. With the
    assistant down a start is refused in one line that names the program:
    exit 1, nothing started, the window stays open on a hand-clicked run. An
    open port whose owner cannot be read keeps its meaning — the assistant
    is up — so a stop-click never misses a running stack."""

    ANSWERER, LABELER, EMBED = (port for _, port in launcher.SERVERS)

    def setUp(self):
        self.open_ports = set()   # ports that accept a connection
        self.holders = {}         # port -> [(pid, image name or None)]
        listeners, image_name = _owned(lambda: self.holders)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for patched in (
            mock.patch.object(launcher, "preflight"),
            mock.patch.object(launcher, "decide_backend", return_value="cpu"),
            mock.patch.object(launcher, "sweep_orphans"),
            mock.patch.object(launcher, "_image_name", side_effect=image_name),
            mock.patch.object(launcher, "request_canary", return_value=False),
            mock.patch.object(launcher, "port_open",
                              side_effect=lambda port, timeout=0.4: port in self.open_ports),
        ):
            stack.enter_context(patched)
        self.netstat = stack.enter_context(
            mock.patch.object(launcher, "_listeners", side_effect=listeners))
        self.start = stack.enter_context(mock.patch.object(launcher, "start_servers"))
        self.web = stack.enter_context(mock.patch.object(launcher, "start_web"))
        self.stop = stack.enter_context(mock.patch.object(
            launcher, "stop_all", side_effect=lambda skip_web, quit: quit(0, 2.0)))
        self.wait_key = stack.enter_context(mock.patch.object(launcher, "_wait_for_key"))

    def _main(self, argv):
        """(exit code, stdout, stderr) of one launcher run."""
        # main() reconfigures both streams: the stand-ins must be real ones
        raw_out, raw_err = io.BytesIO(), io.BytesIO()
        out = io.TextIOWrapper(raw_out, encoding="utf-8")
        err = io.TextIOWrapper(raw_err, encoding="utf-8")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as stopped:
                launcher.main(argv)
        out.flush()
        err.flush()
        return (stopped.exception.code, raw_out.getvalue().decode("utf-8"),
                raw_err.getvalue().decode("utf-8"))

    def test_a_model_port_held_by_another_program_refuses_the_start(self):
        self.open_ports = {self.ANSWERER}
        self.holders = {self.ANSWERER: [(4321, "com.docker.backend.exe")]}
        code, out, err = self._main(["--skip-canary"])
        self.assertEqual(code, 1)
        self.start.assert_not_called()
        self.web.assert_not_called()
        self.stop.assert_not_called()
        self.assertNotIn("Запускаю", out)
        lines = err.strip().splitlines()
        self.assertEqual(len(lines), 1, err)
        for part in (f":{self.ANSWERER}", "llama-server answerer",
                     "com.docker.backend.exe (pid 4321)", "это не ассистент",
                     "Закройте эту программу и запустите снова"):
            self.assertIn(part, lines[0])

    def test_a_hand_clicked_run_keeps_the_window_open(self):
        self.open_ports = {self.EMBED}
        self.holders = {self.EMBED: [(7, "node.exe")]}
        code, _, _ = self._main([])
        self.assertEqual(code, 1)
        self.wait_key.assert_called_once_with()
        self.start.assert_not_called()

    def test_every_busy_port_is_named_in_start_order(self):
        web = launcher.WEB_PORT
        self.open_ports = {self.ANSWERER, self.LABELER, self.EMBED, web}
        self.holders = {port: [(100 + i, "stranger.exe")] for i, port in
                        enumerate((self.ANSWERER, self.LABELER, self.EMBED, web))}
        code, _, err = self._main(["--skip-canary"])
        self.assertEqual(code, 1)
        lines = err.strip().splitlines()
        self.assertEqual(len(lines), 4, err)
        self.assertEqual([re.search(r":(\d+) \(([^)]+)\)", line).groups() for line in lines],
                         [(str(port), label) for port, label in
                          ((self.ANSWERER, "llama-server answerer"),
                           (self.LABELER, "llama-server labeler"),
                           (self.EMBED, "llama-server embed"), (web, "web app"))])

    def test_the_assistant_itself_still_toggles_to_stop(self):
        web = launcher.WEB_PORT
        self.open_ports = {self.LABELER, web, self.ANSWERER}
        self.holders = {self.LABELER: [(11, "llama-server.exe")],
                        web: [(12, "python.exe")],
                        self.ANSWERER: [(13, "com.docker.backend.exe")]}
        code, _, err = self._main(["--skip-canary"])
        self.assertEqual(code, 0)
        self.stop.assert_called_once()
        self.assertIs(self.stop.call_args.args[0], False)
        self.start.assert_not_called()
        self.assertEqual(err, "")

    def test_an_open_port_of_unknown_owner_still_means_the_assistant_is_up(self):
        # netstat shows no listener for it, or tasklist cannot name the owner
        for holders in ({}, {self.EMBED: [(21, None)]}):
            with self.subTest(holders=holders):
                self.stop.reset_mock()
                self.open_ports, self.holders = {self.EMBED}, holders
                code, _, err = self._main(["--skip-canary"])
                self.assertEqual(code, 0)
                self.stop.assert_called_once()
                self.start.assert_not_called()
                self.assertEqual(err, "")

    def test_skip_web_ignores_a_foreign_web_port(self):
        self.open_ports = {launcher.WEB_PORT}
        self.holders = {launcher.WEB_PORT: [(9, "node.exe")]}
        code, _, err = self._main(["--skip-web", "--skip-canary"])
        self.assertEqual(code, 0)
        self.start.assert_called_once()
        self.web.assert_not_called()
        self.assertEqual(err, "")

    def test_a_full_start_is_refused_by_a_foreign_web_port(self):
        self.open_ports = {launcher.WEB_PORT}
        self.holders = {launcher.WEB_PORT: [(9, "node.exe")]}
        code, _, err = self._main(["--skip-canary"])
        self.assertEqual(code, 1)
        self.start.assert_not_called()
        self.assertIn(f":{launcher.WEB_PORT} (web app) занят процессом node.exe (pid 9)", err)

    def test_nothing_up_starts_without_asking_who_owns_what(self):
        code, out, err = self._main(["--skip-canary"])
        self.assertEqual(code, 0)
        self.netstat.assert_not_called()
        self.start.assert_called_once()
        self.web.assert_called_once()
        self.assertEqual(err, "")


class TestStopLeavesForeignPortsAlone(unittest.TestCase):
    """A stop-click kills the assistant's own processes only. A managed port
    held by another program is reported, left alone and not waited on: it
    will not close, and the wait only slowed the stop and raised a false
    «still open» warning."""

    def test_waits_only_for_the_ports_it_stopped_something_on(self):
        answerer, labeler, embed = (port for _, port in launcher.SERVERS)
        holders = {answerer: [(31, "com.docker.backend.exe")],
                   labeler: [(32, "llama-server.exe")]}
        listeners, image_name = _owned(lambda: holders)

        def quit(code=0, pause=0.0):
            raise SystemExit(code)

        with mock.patch.object(launcher, "_listeners", side_effect=listeners), \
                mock.patch.object(launcher, "_image_name", side_effect=image_name), \
                mock.patch.object(launcher, "_kill") as kill, \
                mock.patch.object(launcher, "sweep_orphans"), \
                mock.patch.object(launcher, "wait_port_closed", return_value=True) as waited, \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                launcher.stop_all(False, quit)
        kill.assert_called_once_with(32)
        waited.assert_called_once_with(labeler)
        self.assertIn("занят процессом com.docker.backend.exe (pid 31)", err.getvalue())


class TestPortsAgreeWithConfig(unittest.TestCase):
    """The launcher starts a role on launcher.SERVERS, the app calls it at
    config.ENDPOINT_DEFAULTS: a port moved in one place only and every
    call of the app misses its model."""

    def test_every_role_is_called_where_it_is_started(self):
        from urllib.parse import urlparse
        from medassistant import config
        started = dict(launcher.SERVERS)
        for prefix, role in (("CANDIDATE", "answerer"), ("LABELER", "labeler"),
                             ("EMBED", "embed")):
            with self.subTest(role=role):
                base_url, _ = config.ENDPOINT_DEFAULTS[prefix]
                self.assertEqual(urlparse(base_url).port, started[role])


if __name__ == "__main__":
    unittest.main()
