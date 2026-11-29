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


if __name__ == "__main__":
    unittest.main()
