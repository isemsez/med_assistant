import unittest
from pathlib import Path

# scripts parsed by the shells a clean Windows ships with. Windows PowerShell
# 5.1 reads a BOM-less file in the system ANSI codepage, where a typographic
# dash decodes to a quote character: the string closes early and the whole
# script stops parsing (cp1251 and cp1252 alike; only pwsh 7 assumes UTF-8).
# cmd reads the .bat files in the console code page, same argument.
REPO = Path(__file__).resolve().parents[1]
SCRIPTS = (sorted((REPO / "deploy").glob("*.ps1"))
           + sorted((REPO / "deploy").glob("*.bat"))
           + [REPO / "start-stop.bat"])


class TestDeployScriptsAreAscii(unittest.TestCase):
    def test_scripts_found(self):
        # the glob must not silently match nothing
        names = {p.name for p in SCRIPTS}
        self.assertLessEqual(
            {"1_bootstrap_runtime.ps1", "2_build_deploy_zip.ps1",
             "fetch_llamacpp.ps1", "fetch_bge.ps1", "start-stop.bat"},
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


class TestBootstrapOneClick(unittest.TestCase):
    """1_bootstrap_runtime.bat is the entry a person double-clicks on a
    machine that was never set up for scripting."""

    def test_wrapper_runs_the_script_and_keeps_the_window(self):
        text = (REPO / "deploy" / "1_bootstrap_runtime.bat").read_bytes()
        text = text.decode("ascii")
        # a stock Windows runs no scripts: allowed for this process only
        self.assertIn("-ExecutionPolicy Bypass", text)
        self.assertIn("1_bootstrap_runtime.ps1", text)
        # the console of a double-clicked file closes with the process
        self.assertIn("pause", text)


if __name__ == "__main__":
    unittest.main()
