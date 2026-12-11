import io
import json
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import security_checks as checks


class SecurityCheckReportingTests(unittest.TestCase):
    def dependency_result(self, rows, code):
        return subprocess.CompletedProcess([], code, json.dumps({"dependencies": rows}).encode(), b"")

    def test_dependency_findings_report_identifiers_and_fixed_versions(self):
        notice = {"id": "SYNTHETIC-1", "fix_versions": ["1.1"], "description": "unneeded detail"}
        result = self.dependency_result([{"name": "synthetic-package", "version": "1.0",
                                          "vulns": [notice, notice]}], 1)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(checks.report_dependencies("ci", result), checks.FINDINGS)
        self.assertEqual(output.getvalue().count("synthetic-package==1.0 SYNTHETIC-1"), 1)
        self.assertIn("fixed: 1.1", output.getvalue())
        self.assertNotIn("unneeded detail", output.getvalue())

    def test_dependency_failure_and_skipped_package_cannot_pass(self):
        incomplete = self.dependency_result([{"name": "synthetic-package", "skip_reason": "private detail"}], 0)
        failed = subprocess.CompletedProcess([], 1, b"", b"private scanner trace")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as output:
            self.assertEqual(checks.report_dependencies("runtime", incomplete), checks.SCAN_ERROR)
            self.assertEqual(checks.report_dependencies("runtime", failed), checks.SCAN_ERROR)
        self.assertIn("SCANNER ERROR", output.getvalue())
        self.assertNotIn("private", output.getvalue())

    def test_scanner_scope_audits_the_installed_inventory(self):
        result = self.dependency_result([{"name": "synthetic-package", "version": "1.0", "vulns": []}], 0)
        with (
            TemporaryDirectory() as directory,
            patch.object(checks.sysconfig, "get_path", return_value=directory),
            patch.object(checks, "_run", return_value=result) as run,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(checks.scan_dependencies(["scanner"], None), 0)
            command = run.call_args.args[0]
            self.assertEqual(command[-2:], ["--path", str(Path(directory).resolve())])
            self.assertIn("scanner: 1 audited", output.getvalue())

    def test_secret_findings_report_locations_without_values(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "result.json"
            report.write_text(json.dumps([{
                "RuleID": "synthetic-rule", "File": str(root / "example.txt"), "StartLine": 3,
                "Secret": "synthetic-sensitive-value", "Match": "synthetic-sensitive-context",
            }]), encoding="utf-8")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(checks.report_secrets("test", checks.GITLEAKS_FINDINGS, report, root), checks.FINDINGS)
        self.assertIn('"example.txt":3', output.getvalue())
        self.assertIn("value redacted", output.getvalue())
        self.assertNotIn("synthetic-sensitive", output.getvalue())

    def test_missing_secret_report_is_an_execution_failure(self):
        with TemporaryDirectory() as directory, redirect_stderr(io.StringIO()) as output:
            root = Path(directory)
            self.assertEqual(checks.report_secrets("test", 0, root / "absent.json", root), checks.SCAN_ERROR)
        self.assertIn("SCANNER ERROR", output.getvalue())

    def test_publication_snapshot_copies_only_git_selected_paths_and_decodes_utf16(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            target = root / "target"
            source.mkdir()
            (source / "archive.txt").write_bytes("synthetic evidence".encode("utf-16"))
            (source / ".env").write_text("synthetic private value", encoding="utf-8")
            paths = subprocess.CompletedProcess([], 0, b"archive.txt\0", b"")
            with patch.object(checks, "ROOT", source), patch.object(checks, "_run", return_value=paths) as run:
                self.assertEqual(checks._copy_publication_tree(target), 1)
            run.assert_called_once_with(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
            self.assertEqual((target / "archive.txt").read_text(encoding="utf-8"), "synthetic evidence")
            self.assertFalse((target / ".env").exists())
