import re
import struct
import unittest
from pathlib import Path

# scripts parsed by the shells a clean Windows ships with. Windows PowerShell
# 5.1 reads a BOM-less file in the system ANSI codepage, where a typographic
# dash decodes to a quote character: the string closes early and the whole
# script stops parsing (cp1251 and cp1252 alike; only pwsh 7 assumes UTF-8).
# cmd reads the .bat files in the console code page, same argument.
REPO = Path(__file__).resolve().parents[1]
DEPLOY = REPO / "deploy"
INTERNAL = DEPLOY / "internal"
CLICKABLES = sorted(DEPLOY.glob("*.bat"))              # what a person double-clicks
SCRIPTS = (CLICKABLES
           + sorted(INTERNAL.glob("*.ps1"))
           + sorted(INTERNAL.glob("*.bat"))
           + [REPO / "start-stop.bat"])


def text_of(path):
    return path.read_bytes().decode("ascii")


def code_lines(path):
    """A .bat file without its rem comments."""
    return [line for line in text_of(path).splitlines()
            if not line.strip().lower().startswith("rem")]


class TestDeployScriptsAreAscii(unittest.TestCase):
    def test_scripts_found(self):
        # the globs must not silently match nothing
        names = {p.name for p in SCRIPTS}
        self.assertLessEqual(
            {"1_setup.ps1", "2_build_deploy_zip.ps1", "build_runtime.ps1",
             "fetch_llamacpp.ps1", "fetch_bge.ps1", "fetch_chat_model.ps1",
             "hide_coding_dirs.bat", "start-stop.bat",
             "1_setup.bat", "2_build_deploy_zip.bat"},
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
        self.assertEqual(sorted(p.name for p in DEPLOY.iterdir()),
                         ["1_setup.bat", "2_build_deploy_zip.bat", "internal"])

    def test_each_clickable_runs_in_the_built_in_powershell(self):
        # a clean Windows has the built-in PowerShell only, and it allows no
        # script by default: every button calls its script through
        # powershell.exe with execution allowed for that one process, and
        # keeps the window open so the result can be read
        for bat in CLICKABLES:
            text = text_of(bat)
            self.assertIn("internal\\" + bat.with_suffix(".ps1").name, text,
                          bat.name)
            self.assertIn("WindowsPowerShell\\v1.0\\powershell.exe", text, bat.name)
            self.assertIn("-ExecutionPolicy Bypass", text, bat.name)
            self.assertNotIn("pwsh", text, bat.name)
            self.assertIn("pause", text, bat.name)

    def test_setup_prepares_and_the_zip_only_packs(self):
        # all downloading and preparing lives in the setup script; the zip
        # build checks that the setup has run and packs
        setup = text_of(INTERNAL / "1_setup.ps1")
        for step in ("build_runtime.ps1", "fetch_llamacpp.ps1", "fetch_bge.ps1",
                     "fetch_chat_model.ps1", "example_chats.py", "--build-index"):
            self.assertIn(step, setup)
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        self.assertNotRegex(build, r"fetch_\w+\.ps1|build_runtime\.ps1")
        self.assertIn("example_chats.py", build)


class TestStartStopIsAPureToggle(unittest.TestCase):
    """Owner decision: start-stop.bat only starts and stops. It never
    downloads or prepares anything, and the shipped entry path has no
    PowerShell in it."""

    def test_only_the_launcher_and_the_hide_helper_run(self):
        calls = [line for line in code_lines(REPO / "start-stop.bat")
                 if line.strip().startswith(("call", '"'))]
        self.assertEqual(len(calls), 2, calls)
        self.assertIn("launcher\\hide_coding_dirs.bat", calls[0])
        self.assertIn("-m medassistant.launcher", calls[1])

    def test_guard_names_the_setup_button(self):
        self.assertIn("deploy\\1_setup.bat", text_of(REPO / "start-stop.bat"))
        # the doctor's copy of the same file has no setup button: its one
        # line comes from a Russian text file (the .bat itself stays ASCII)
        self.assertIn("launcher\\not_ready.txt", text_of(REPO / "start-stop.bat"))
        self.assertTrue((INTERNAL / "not_ready.txt").is_file())

    def test_no_powershell_in_the_shipped_path(self):
        for line in code_lines(REPO / "start-stop.bat"):
            self.assertNotIn("powershell", line.lower())

    def test_doctors_line_is_one_russian_line(self):
        line = (INTERNAL / "not_ready.txt").read_text(encoding="utf-8")
        self.assertEqual(len(line.strip().splitlines()), 1)
        self.assertRegex(line, "[А-Яа-яЁё]")


class TestModelNamesAgree(unittest.TestCase):
    """The model file names live in three places: the launcher that loads
    them, the pin the setup button checks them against, and the zip build
    that packs them."""

    def test_chat_model_pin(self):
        from medassistant import launcher
        # a checkout may have Windows line endings (GitHub Actions has): a
        # value must not end with the carriage return
        pin = dict(re.findall(r"(?m)^(\w+)=([^\r\n]+)",
                              text_of(INTERNAL / "chat-model-pin.txt")))
        self.assertEqual(launcher.GGUF.name, pin["result_name"])
        self.assertEqual(launcher.GGUF.parent.relative_to(launcher.ROOT).as_posix(),
                         "engine/models")
        # pinned by the blob digest, never by a tag
        self.assertTrue(pin["url"].endswith("sha256:" + pin["sha256"]))
        self.assertIn("medgemma1.5", pin["url"])

    def test_zip_build_packs_what_the_launcher_loads(self):
        from medassistant import launcher
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        for path in (launcher.GGUF, launcher.BGE_GGUF, launcher.ANSWERER_TEMPLATE,
                     launcher.LABELER_TEMPLATE):
            self.assertIn(path.name, build)

    def test_zip_never_packs_a_settings_file_or_a_seed(self):
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        self.assertNotIn(".env", build)
        self.assertNotIn("sessions_seed", build)

    def test_pdfs_are_saved_through_a_literal_path(self):
        # seven guideline names contain [ ]: Invoke-WebRequest reads -OutFile
        # as a wildcard pattern and could not save them on a clean machine
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        self.assertIn("$Client.DownloadFile($row.url, $dst)", build)


class TestZipHidesTechnicalFoldersAtUnpack(unittest.TestCase):
    """The archive carries the Hidden attribute, so an unpack with Explorer
    ("Extract All", a drag out of the archive) or with 7-Zip hides the
    technical folders at once. Both read it from the LOW byte of the entry
    and ignore the upper 16 bits: written there, nothing comes out hidden
    while the build still reports the flags as embedded."""

    def test_attributes_sit_in_the_low_byte(self):
        # the values Explorer and 7-Zip write themselves
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        self.assertRegex(build, r"\$DosFile\s*=\s*\[int\]0x20\b")        # Archive
        self.assertRegex(build, r"\$DosHiddenFile\s*=\s*\[int\]0x22\b")  # Archive | Hidden
        self.assertRegex(build, r"\$DosHiddenDir\s*=\s*\[int\]0x12\b")   # Directory | Hidden
        self.assertNotRegex(build, r"-shl\s+16|0x[0-9A-Fa-f]{2}0000\b")  # the ignored upper bits

    def test_build_reads_the_attribute_back(self):
        # the archive gets its final name only when every technical entry
        # carries the attribute and the three visible files do not
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        self.assertIn("the Hidden attribute is wrong on", build)
        self.assertIn("$entry.ExternalAttributes = if ($item.Hidden) { $DosHiddenFile } else { $DosFile }", build)

    def test_the_top_folder_has_an_entry_of_its_own(self):
        # without one a viewer makes the top folder up from its first child,
        # and that is a hidden folder: Total Commander then shows
        # med_assistant as hidden
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        self.assertRegex(build, r"\$DosDir\s*=\s*\[int\]0x10\b")   # Directory
        self.assertIn('$e = $Archive.CreateEntry("$Top/", [System.IO.Compression.CompressionLevel]::NoCompression)', build)
        self.assertIn("if ($CanFlag) { $e.ExternalAttributes = $DosDir }", build)
        # first in the archive, before the hidden folder entries
        self.assertLess(build.index('CreateEntry("$Top/",'),
                        build.index('CreateEntry("$Top/$dir/"'))


class TestZipOpensInExplorer(unittest.TestCase):
    """Windows Explorer refuses a whole archive over one entry name of 260
    bytes, and the Ministry's names of 21 guidelines reach it. The archive
    stores a guideline PDF under its short name <code_version>.pdf; the app
    looks a PDF up under both names (tests/test_appendix.py)."""

    def test_guideline_pdfs_travel_under_their_short_name(self):
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        self.assertIn('$ShortPdf[$row.file] = "$($row.code_version).pdf"', build)
        self.assertIn("-Name $ByShortName", build)
        # the mapping must be applied to the corpus folder and nothing else
        self.assertIn("if ($w -eq 'clinrec_minzdrav') {", build)

    def test_build_fails_on_a_name_explorer_refuses(self):
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        self.assertIn("$NameBytes.GetByteCount($_.FullName) -ge 260", build)
        # two guidelines sharing an id would ship one PDF under both names
        self.assertIn("guidelines sharing a code_version", build)


class TestZipShipsWhatTheEngineNeeds(unittest.TestCase):
    """llama.cpp's binaries import the Visual C++ runtime, which Windows does
    not ship; the doctor's machine is offline, so app-local copies travel
    next to llama-server.exe. The licence of the code (MIT) must travel with
    every copy of it."""

    VC_RUNTIME = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")

    def test_the_vc_runtime_travels_next_to_the_engine(self):
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        for dll in self.VC_RUNTIME:
            self.assertIn(dll, build)
        self.assertIn('Add-Entry $VcRuntimeFiles[$d] "engine/llamacpp/$d" $true', build)
        # a 32-bit PowerShell sees the 32-bit system folder: refuse, do not ship
        self.assertIn("if (-not (Test-PeX64 $src))", build)
        # what an unpacked archive runs is traceable: hashes and versions
        self.assertIn("vc_runtime", build)

    def test_the_archive_carries_the_licence(self):
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        self.assertTrue((REPO / "LICENSE").is_file())
        self.assertIn("MIT License", (REPO / "LICENSE").read_text(encoding="utf-8"))
        self.assertIn("Add-Entry (Join-Path $RepoRoot 'LICENSE') 'LICENSE' $true", build)
        # hidden like every file the doctor does not click, also for an
        # unpacking tool that drops the attribute
        self.assertIn("dist-manifest.json LICENSE",
                      text_of(INTERNAL / "hide_coding_dirs.bat"))

    def test_every_import_of_the_engine_that_windows_lacks_is_shipped(self):
        # reads the real PE import tables: when a new llama.cpp pin starts
        # importing another library Windows does not provide, the build's
        # list of three is no longer enough and this goes red
        engine = REPO / "engine" / "llamacpp"
        if not engine.is_dir():
            self.skipTest("engine\\llamacpp is not installed here (the setup button fetches it)")
        binaries = sorted(p for p in engine.iterdir() if p.suffix.lower() in (".dll", ".exe"))
        self.assertTrue(binaries)
        windows = {"kernel32.dll", "advapi32.dll", "crypt32.dll", "psapi.dll",
                   "shell32.dll", "ws2_32.dll", "user32.dll", "ntdll.dll",
                   "ole32.dll", "oleaut32.dll", "gdi32.dll", "setupapi.dll",
                   "cfgmgr32.dll", "bcrypt.dll", "version.dll", "shlwapi.dll"}
        beside = {p.name.lower() for p in engine.iterdir()}
        needed = set()
        for path in binaries:
            for dll in pe_imports(path):
                dll = dll.lower()
                if (dll not in beside and dll not in windows
                        and not dll.startswith(("api-ms-win-", "ext-ms-"))):
                    needed.add(dll)
        # vulkan-1.dll comes with the graphics driver and is imported by the
        # optional Vulkan backend only
        needed.discard("vulkan-1.dll")
        self.assertEqual(needed, set(self.VC_RUNTIME))
        build = text_of(INTERNAL / "2_build_deploy_zip.ps1")
        for dll in needed:
            self.assertIn(dll, build)


def pe_imports(path):
    """Names of the DLLs a PE file imports (its import directory)."""
    b = path.read_bytes()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    assert b[pe:pe + 4] == b"PE\0\0", path.name
    nsec = struct.unpack_from("<H", b, pe + 6)[0]
    optsz = struct.unpack_from("<H", b, pe + 20)[0]
    opt = pe + 4 + 20
    magic = struct.unpack_from("<H", b, opt)[0]
    import_rva = struct.unpack_from("<I", b, opt + (96 if magic == 0x10B else 112) + 8)[0]
    sections = []
    for k in range(nsec):
        vsize, va, rsize, ra = struct.unpack_from("<IIII", b, opt + optsz + 40 * k + 8)
        sections.append((va, max(vsize, rsize), ra))
    if not import_rva:
        return []

    def offset(rva):
        for va, size, ra in sections:
            if va <= rva < va + size:
                return rva - va + ra
        raise ValueError(f"{path.name}: import table outside every section")

    names, at = [], offset(import_rva)
    while True:
        name_rva = struct.unpack_from("<I", b, at + 12)[0]
        if not name_rva:
            return names
        start = offset(name_rva)
        names.append(b[start:b.index(b"\0", start)].decode("ascii"))
        at += 20


if __name__ == "__main__":
    unittest.main()
