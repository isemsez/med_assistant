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
            self.assertEqual(launcher.decide_backend(), "gpu")

    def test_igpu_only_picks_cpu(self):
        with mock.patch.object(launcher, "adapter_names",
                               return_value=["Intel(R) Arc(TM) Graphics"]):
            self.assertEqual(launcher.decide_backend(), "cpu")

    def test_no_adapter_picks_cpu(self):
        with mock.patch.object(launcher, "adapter_names", return_value=[]):
            self.assertEqual(launcher.decide_backend(), "cpu")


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


if __name__ == "__main__":
    unittest.main()
