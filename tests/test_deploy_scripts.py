import unittest
from pathlib import Path

# scripts parsed by the shells a clean Windows ships with. Windows PowerShell
# 5.1 reads a BOM-less file in the system ANSI codepage, where a typographic
# dash decodes to a quote character: the string closes early and the whole
# script stops parsing (cp1251 and cp1252 alike; only pwsh 7 assumes UTF-8).
# cmd reads the .bat files in the console code page, same argument.
REPO = Path(__file__).resolve().parents[1]
DEPLOY = REPO / "deploy"
CLICKABLES = sorted(DEPLOY.glob("*.bat"))              # what a person double-clicks
SCRIPTS = (CLICKABLES
           + sorted((DEPLOY / "internal").glob("*.ps1"))
           + sorted((DEPLOY / "internal").glob("*.bat"))
           + [REPO / "start-stop.bat"])


class TestDeployScriptsAreAscii(unittest.TestCase):
    def test_scripts_found(self):
        # the globs must not silently match nothing
        names = {p.name for p in SCRIPTS}
        self.assertLessEqual(
            {"1_bootstrap_runtime.ps1", "2_build_deploy_zip.ps1",
             "fetch_llamacpp.ps1", "fetch_bge.ps1", "start-stop.bat",
             "1_bootstrap_runtime.bat", "2_build_deploy_zip.bat",
             "fetch_llamacpp.bat", "fetch_bge.bat"},
            names)

    def test_pure_ascii(self):
        offenders = {}
        for path in SCRIPTS:
            lines = [n for n, line in enumerate(path.read_bytes().splitlines(), 1)
                     if any(b > 0x7F for b in line)]
            if lines:
                offenders[path.name] = lines
        self.assertEqual(offenders, {})

    def test_bat_files_are_crlf(self):
        # cmd executes phantom fragments out of an LF-only batch file. Every
        # checkout and archive produces CRLF through `*.bat text eol=crlf` in
        # .gitattributes; this pins that the file on disk really has it.
        for path in SCRIPTS:
            if path.suffix == ".bat":
                bare_lf = path.read_bytes().replace(b"\r\n", b"").count(b"\n")
                self.assertEqual(bare_lf, 0, path.name)


class TestDeployClickables(unittest.TestCase):
    """deploy\\ shows a person only what to click; the scripts, pins and the
    files that ship in the zip sit one level down in deploy\\internal\\."""

    def test_top_level_holds_only_the_clickables(self):
        self.assertEqual(
            sorted(p.name for p in DEPLOY.iterdir()),
            ["1_bootstrap_runtime.bat", "2_build_deploy_zip.bat",
             "fetch_bge.bat", "fetch_llamacpp.bat", "internal"])

    def test_each_clickable_calls_its_script(self):
        for bat in CLICKABLES:
            text = bat.read_bytes().decode("ascii")
            self.assertIn("internal\\" + bat.with_suffix(".ps1").name, text)
            # the console of a double-clicked file closes with the process
            self.assertIn("pause", text)

    def test_engine_model_runtime_need_no_pwsh(self):
        # a clean Windows has the built-in PowerShell only: these three must
        # not ask for pwsh, and allow scripts for their own process
        for name in ("1_bootstrap_runtime.bat", "fetch_llamacpp.bat", "fetch_bge.bat"):
            text = (DEPLOY / name).read_bytes().decode("ascii")
            self.assertIn("WindowsPowerShell", text, name)
            self.assertIn("-ExecutionPolicy Bypass", text, name)
            self.assertNotIn("pwsh", text, name)

    def test_zip_button_names_what_it_needs(self):
        # the zip build is the one step on pwsh 7; without it the wrapper must
        # say so instead of failing inside the build
        text = (DEPLOY / "2_build_deploy_zip.bat").read_bytes().decode("ascii")
        self.assertIn("pwsh.exe", text)
        self.assertIn("PowerShell 7 is not installed", text)


if __name__ == "__main__":
    unittest.main()
