import hashlib
import importlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import fs_tools
import matching_agent
from resume_parser import parse_resume
from resume_rag import discover_resume_files


class FilesystemAuthorizationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "corpus"
        self.root.mkdir()
        self.outside = self.base / "corpus-private"
        self.outside.mkdir()
        self.approved = self.root / "candidate.txt"
        self.approved.write_text("Sample Candidate\n\nTechnical Skills\nPython\n", encoding="utf-8")
        self.private = self.outside / "outside.txt"
        self.private.write_text("synthetic outside marker", encoding="utf-8")
        self.files = fs_tools.ReadOnlyFilesystem(self.root)

    def assert_error(self, result, code="access_denied"):
        self.assertFalse(result["success"])
        self.assertEqual(result["error_code"], code)
        self.assertNotIn(str(self.base), json.dumps(result))
        self.assertNotIn("synthetic outside marker", json.dumps(result))

    def load_mocked_demo(self):
        sdk = ModuleType("openai")
        for name in ("APIConnectionError", "AuthenticationError", "OpenAIError", "RateLimitError"):
            setattr(sdk, name, type(name, (Exception,), {}))
        sdk.OpenAI = Mock(side_effect=AssertionError("Real client construction is forbidden in this test"))
        with patch.dict(sys.modules, {"openai": sdk, "dotenv": None}):
            return importlib.import_module("llm_file_assistant")

    def test_authorized_read_accepts_root_relative_and_absolute_paths(self):
        relative = self.files.read_file("candidate.txt")
        self.assertEqual(relative, self.files.read_file(self.approved))
        self.assertIn("Python", relative["content"])
        self.assertEqual(relative["metadata"]["path"], "candidate.txt")

    def test_authorized_listing_uses_relative_metadata(self):
        files = self.files.list_files(".", extension="TXT")
        self.assertEqual([f["path"] for f in files], ["candidate.txt"])
        self.assertNotIn(str(self.base), json.dumps(files))

    def test_authorized_search_returns_context(self):
        result = self.files.search_in_file("candidate.txt", "python")
        self.assertTrue(result["success"])
        self.assertEqual(result["match_count"], 1)
        self.assertIn("Python", result["matches"][0]["context"])

    def test_absolute_paths_outside_root_are_denied_for_all_operations(self):
        self.assert_error(self.files.read_file(self.base / "missing.txt"))
        self.assert_error(self.files.search_in_file(self.private, "marker"))
        self.assert_error(self.files.list_files(self.base)[0])

    def test_relative_traversal_is_denied(self):
        self.assert_error(self.files.read_file("../corpus-private/outside.txt"))
        self.assert_error(self.files.list_files("..")[0])

    def test_shared_directory_prefix_does_not_authorize_a_sibling(self):
        self.assert_error(self.files.read_file(self.private))
        self.assert_error(self.files.list_files(self.outside)[0])

    def test_symlink_entries_and_descendants_are_denied(self):
        try:
            (self.root / "link.txt").symlink_to(self.private)
            (self.root / "linked").symlink_to(self.outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            if sys.platform.startswith("linux"):
                raise
            self.skipTest("Symbolic link creation is unavailable on this runner.")
        self.assert_error(self.files.read_file("link.txt"))
        self.assert_error(self.files.read_file("linked/outside.txt"))
        self.assert_error(self.files.list_files("linked")[0])
        self.assertEqual([f["name"] for f in self.files.list_files()], ["candidate.txt"])

    def test_hard_link_to_another_file_is_denied(self):
        try:
            os.link(self.private, self.root / "alias.txt")
        except (OSError, NotImplementedError):
            self.skipTest("Hard link creation is unavailable on this runner.")
        self.assert_error(self.files.read_file("alias.txt"))
        self.assertEqual([f["name"] for f in self.files.list_files()], ["candidate.txt"])

    @unittest.skipUnless(os.name == "nt", "Windows junction coverage")
    def test_windows_junction_escapes_are_denied(self):
        junction = self.root / "junction"
        cmd = Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe"
        # Constant command and fixture basenames, with no caller-controlled shell input.
        result = subprocess.run(  # noqa: S603
            [str(cmd), "/d", "/c", r"mklink /J corpus\junction corpus-private"],
            cwd=self.base, capture_output=True, check=False,
        )
        if result.returncode:
            self.skipTest("Windows junction creation is unavailable on this runner.")
        self.addCleanup(junction.rmdir)
        self.assertTrue((junction / "outside.txt").is_file())
        self.assert_error(self.files.list_files(junction)[0])
        self.assert_error(self.files.read_file("junction/outside.txt"))
        self.assert_error(fs_tools.ReadOnlyFilesystem(junction).list_files()[0])

    def test_policy_denies_use_of_a_missing_root(self):
        self.assert_error(fs_tools.ReadOnlyFilesystem(self.root / "missing").list_files()[0])

    def test_read_only_policy_denies_new_output_before_creating_parents(self):
        requested = self.root / "output" / "new.txt"
        self.assert_error(self.files.dispatch("write_file", {"filepath": str(requested), "content": "new"}))
        self.assertFalse(requested.parent.exists())

    def test_read_only_policy_denies_overwrites(self):
        before = self.approved.read_bytes()
        self.assert_error(self.files.dispatch("write_file", {"filepath": "candidate.txt", "content": "new"}))
        self.assertEqual(self.approved.read_bytes(), before)

    def test_safe_errors_distinguish_missing_invalid_and_unsupported(self):
        unsupported = self.root / "document.bin"
        unsupported.write_bytes(b"fixture")
        self.assert_error(self.files.read_file("missing.txt"), "not_found")
        self.assert_error(self.files.read_file(17), "invalid_argument")
        self.assert_error(self.files.read_file(unsupported), "unsupported_file_type")
        self.assert_error(self.files.dispatch(str(self.private), {}), "unknown_tool")

    def test_windows_alternate_data_stream_path_is_denied(self):
        if os.name != "nt":
            self.skipTest("Windows alternate data stream syntax")
        self.assert_error(self.files.read_file("candidate.txt:extra"))

    def test_matching_dispatcher_applies_policy_and_cannot_enable_writes(self):
        with patch.object(fs_tools, "ASSISTANT_FILES", self.files):
            self.assert_error(matching_agent.call_filesystem_tool("read_file", filepath=str(self.private)))
            self.assert_error(matching_agent.call_filesystem_tool("write_file", filepath="candidate.txt"))
            self.assert_error(
                matching_agent.call_filesystem_tool("read_file", filepath="candidate.txt", allow_write=True),
                "invalid_argument",
            )

    def test_mocked_openai_tool_call_cannot_read_outside_or_write(self):
        demo = self.load_mocked_demo()
        model_calls = [
            SimpleNamespace(id=str(n), function=SimpleNamespace(name=name, arguments=json.dumps(args)))
            for n, (name, args) in enumerate((
                ("read_file", {"filepath": str(self.private)}),
                ("write_file", {"filepath": "candidate.txt", "content": "new"}),
                ("read_file", [str(self.private)]),
            ))
        ]
        client = Mock()
        sent = []

        def respond(**kwargs):
            sent.append(list(kwargs["messages"]))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                tool_calls=model_calls if len(sent) == 1 else [], content=None,
            ))])

        client.chat.completions.create.side_effect = respond
        before = self.approved.read_bytes()
        with (
            patch.object(demo, "DEMO_FILES", self.files),
            patch.object(demo, "DEMO_DOCUMENTS", {"candidate.txt": ""}),
            patch.dict(os.environ, {"OPENAI_FILE_DEMO_ENABLED": "1", "OPENAI_API_KEY": "test-only"}),
        ):
            demo.ask(client, "List synthetic evidence.", document="candidate.txt")
        tool_results = [json.loads(m["content"]) for m in sent[1] if isinstance(m, dict) and m["role"] == "tool"]
        self.assertEqual(len(tool_results), 3)
        for response, code in zip(tool_results, ("access_denied", "access_denied", "invalid_arguments"), strict=True):
            self.assert_error(response, code)
        self.assertEqual({tool["function"]["name"] for tool in demo.TOOL_SCHEMAS}, set(fs_tools.READ_TOOLS))
        self.assertEqual(self.approved.read_bytes(), before)

    def test_demo_only_lists_and_reads_approved_fixture_bytes(self):
        digest = hashlib.sha256(self.approved.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        demo = self.load_mocked_demo()
        approved = fs_tools.ReadOnlyFilesystem(self.root, approved_documents={"candidate.txt": digest})
        (self.root / "unreviewed.txt").write_text("synthetic unreviewed fixture", encoding="utf-8")
        with (
            patch.object(demo, "DEMO_FILES", approved),
            patch.object(demo, "DEMO_DOCUMENTS", {"candidate.txt": digest}),
        ):
            self.assertEqual(demo._dispatch("list_files", {}, document="candidate.txt")["documents"], ["candidate.txt"])
            self.assertTrue(demo._dispatch("read_file", {"filepath": "candidate.txt"}, document="candidate.txt")["success"])
            self.assert_error(demo._dispatch("read_file", {"filepath": "unreviewed.txt"}, document="candidate.txt"))
            self.approved.write_text("synthetic replacement", encoding="utf-8")
            self.assert_error(demo._dispatch("read_file", {"filepath": "candidate.txt"}, document="candidate.txt"))
            self.assert_error(demo._dispatch("list_files", {}, document="candidate.txt"))

    def test_trusted_ingestion_accepts_a_configured_synthetic_corpus(self):
        (self.root / "skip_summary.txt").write_text("synthetic summary", encoding="utf-8")
        discovered = discover_resume_files(str(self.root))
        self.assertTrue(discovered["success"])
        self.assertEqual([item["path"] for item in discovered["files"]], [str(self.approved)])
        result = self.files.read_file(discovered["files"][0]["path"])
        self.assertTrue(result["success"])
        parsed = parse_resume(result["content"])
        self.assertEqual(parsed["name"], "Sample Candidate")
        self.assertEqual(parsed["skills"], ["Python"])
