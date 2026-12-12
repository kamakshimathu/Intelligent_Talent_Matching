import importlib
import io
import os
import sys
import unittest
from contextlib import nullcontext, redirect_stderr
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZIP_DEFLATED, ZipFile

import fs_tools
import job_matcher
from matching_agent import MatchingAgent
from resource_limits import DEFAULT_LIMITS, ResourceLimits
from resume_parser import parse_resume
from resume_rag import discover_resume_files


class FilesystemResourceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def filesystem(self, **overrides):
        return fs_tools.ReadOnlyFilesystem(self.root, limits=replace(DEFAULT_LIMITS, **overrides))

    def write(self, name, contents):
        path = self.root / name
        path.write_bytes(contents)
        return path

    def archive(self, entries):
        path = self.root / "resume.docx"
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            for name, text in entries.items():
                archive.writestr(name, text)
        return path.name

    def assert_code(self, result, expected):
        self.assertFalse(result["success"])
        self.assertEqual(result["error_code"], expected)
        self.assertNotIn(str(self.root), result["error"])

    def test_size_boundary_accepts_valid_text_at_and_below_limit(self):
        self.write("short.txt", b"abc")
        self.write("exact.txt", b"abcd")
        files = self.filesystem(max_document_bytes=4)
        self.assertEqual(files.read_file("short.txt")["content"], "abc")
        self.assertEqual(files.read_file("exact.txt")["content"], "abcd")

    def test_oversized_document_is_rejected_before_parsing(self):
        self.write("oversized.txt", b"abcde")
        with patch.object(fs_tools, "_parse_document") as parse:
            self.assert_code(self.filesystem(max_document_bytes=4).read_file("oversized.txt"),
                             "resource_limit_exceeded")
        parse.assert_not_called()

    def test_bounded_read_catches_growth_after_open_file_size_check(self):
        path = self.write("growing.txt", b"abcd")
        fstat = os.fstat

        def grow_after_stat(fd):
            info = fstat(fd)
            with path.open("ab") as stream:
                stream.write(b"e")
            return info

        with patch.object(fs_tools.os, "fstat", side_effect=grow_after_stat):
            self.assert_code(self.filesystem(max_document_bytes=4).read_file(path), "resource_limit_exceeded")

    def test_empty_and_whitespace_documents_are_rejected(self):
        for data in (b"", b" \t\r\n"):
            path = self.write("empty.txt", data)
            self.assert_code(self.filesystem().read_file(path), "empty_document")

    def test_invalid_utf8_is_rejected_without_echoing_input(self):
        path = self.write("invalid.txt", b"synthetic marker\xff")
        result = self.filesystem().read_file(path)
        self.assert_code(result, "malformed_document")
        self.assertNotIn("synthetic marker", result["error"])

    def test_text_extraction_limit_counts_characters(self):
        exact = self.write("exact.txt", "éé".encode())
        excess = self.write("long.txt", "ééé".encode())
        files = self.filesystem(max_extracted_text_chars=2)
        self.assertEqual(files.read_file(exact)["content"], "éé")
        self.assert_code(files.read_file(excess), "resource_limit_exceeded")

    def test_bad_pdf_header_never_invokes_the_optional_parser(self):
        path = self.write("invalid.pdf", b"not a PDF")
        with patch.object(fs_tools, "PdfReader") as reader:
            self.assert_code(self.filesystem().read_file(path), "malformed_document")
        reader.assert_not_called()

    def test_pdf_parser_error_is_sanitized(self):
        path = self.write("corrupt.pdf", b"%PDF-1.4\nbroken body")
        with patch.object(fs_tools, "PdfReader", side_effect=ValueError("synthetic private parser detail")):
            result = self.filesystem().read_file(path)
        self.assert_code(result, "malformed_document")
        self.assertNotIn("synthetic private parser detail", result["error"])

    def test_pdf_page_limit_is_checked_before_extraction(self):
        path = self.write("pages.pdf", b"%PDF-1.4\nfixture")
        page = Mock()
        pdf = SimpleNamespace(is_encrypted=False, pages=[page, page])
        with patch.object(fs_tools, "PdfReader", return_value=pdf):
            self.assert_code(self.filesystem(max_pdf_pages=1).read_file(path), "resource_limit_exceeded")
        page.extract_text.assert_not_called()

    def test_encrypted_pdf_is_rejected_without_extracting_pages(self):
        path = self.write("encrypted.pdf", b"%PDF-1.4\nfixture")
        pdf = SimpleNamespace(is_encrypted=True)
        with patch.object(fs_tools, "PdfReader", return_value=pdf):
            self.assert_code(self.filesystem().read_file(path), "unsupported_document")

    def test_pdf_cumulative_text_limit_stops_later_page_extraction(self):
        path = self.write("pages.pdf", b"%PDF-1.4\nfixture")
        pages = [Mock(), Mock(), Mock()]
        for page in pages:
            page.extract_text.return_value = "abc"
        with patch.object(fs_tools, "PdfReader", return_value=SimpleNamespace(is_encrypted=False, pages=pages)):
            self.assert_code(self.filesystem(max_extracted_text_chars=6).read_file(path),
                             "resource_limit_exceeded")
        pages[2].extract_text.assert_not_called()

    def test_invalid_docx_archive_or_package_never_invokes_docx_parser(self):
        invalid = self.write("bad.docx", b"not a ZIP")
        wrong_package = self.archive({"other.txt": "synthetic fixture"})
        with patch.object(fs_tools, "docx") as parser:
            self.assert_code(self.filesystem().read_file(invalid), "malformed_document")
            self.assert_code(self.filesystem().read_file(wrong_package), "malformed_document")
        parser.Document.assert_not_called()

    def test_docx_expanded_size_limit_precedes_document_parsing(self):
        path = self.archive({"[Content_Types].xml": "x", "_rels/.rels": "x", "word/document.xml": "x" * 100})
        with patch.object(fs_tools, "docx") as parser:
            self.assert_code(self.filesystem(max_docx_expanded_bytes=100).read_file(path),
                             "resource_limit_exceeded")
        parser.Document.assert_not_called()

    def test_docx_entry_limit_precedes_document_parsing(self):
        path = self.archive({"[Content_Types].xml": "", "_rels/.rels": "", "word/document.xml": ""})
        with patch.object(fs_tools, "docx") as parser:
            self.assert_code(self.filesystem(max_docx_entries=2).read_file(path), "resource_limit_exceeded")
        parser.Document.assert_not_called()

    def test_docx_extracted_text_is_bounded_after_archive_preflight(self):
        path = self.archive({"[Content_Types].xml": "x", "_rels/.rels": "x", "word/document.xml": "x"})
        doc = SimpleNamespace(paragraphs=[SimpleNamespace(text="abc"), SimpleNamespace(text="def")])
        with patch.object(fs_tools, "docx", SimpleNamespace(Document=Mock(return_value=doc))):
            self.assertEqual(self.filesystem(max_extracted_text_chars=7).read_file(path)["content"], "abc\ndef")
            self.assert_code(self.filesystem(max_extracted_text_chars=6).read_file(path),
                             "resource_limit_exceeded")

    def test_search_rejects_empty_invalid_and_excessive_keywords_before_open(self):
        files = self.filesystem(max_search_query_chars=3)
        with patch.object(files, "_read_document") as read:
            for keyword in ("", " \t", 17, "\0"):
                self.assert_code(files.search_in_file("fixture.txt", keyword), "invalid_argument")
            self.assert_code(files.search_in_file("fixture.txt", "long"), "resource_limit_exceeded")
        read.assert_not_called()

    def test_search_counts_all_literal_hits_and_only_builds_first_snippets(self):
        path = self.write("evidence.txt", b"[x]\nother\n[x] [x]\n[X]")
        files = self.filesystem(max_search_results=2, max_search_context_chars=3)
        result = files.search_in_file(path, "[X]", context_chars=10_000)
        self.assertEqual(result["match_count"], 4)
        self.assertTrue(result["truncated"])
        self.assertEqual([item["line"] for item in result["matches"]], [1, 3])
        self.assertTrue(all(len(item["context"]) <= 11 for item in result["matches"]))

    def test_listing_consumes_only_one_entry_beyond_limit_and_returns_no_partial_list(self):
        def scan():
            for name in ("third.txt", "first.txt", "second.txt"):
                yield SimpleNamespace(name=name)
            self.fail("The iterator was consumed beyond the listing sentinel.")

        with patch.object(fs_tools.os, "scandir", return_value=nullcontext(scan())):
            result = self.filesystem(max_directory_entries=2).list_files(extension="txt")
        self.assertEqual(len(result), 1)
        self.assert_code(result[0], "resource_limit_exceeded")
        self.assertTrue(result[0]["truncated"])
        self.assertEqual(result[0]["entry_limit"], 2)

    def test_listing_at_limit_is_sorted_and_root_relative(self):
        self.write("z.txt", b"valid")
        self.write("a.txt", b"valid")
        entries = self.filesystem(max_directory_entries=2).list_files(".")
        self.assertEqual([entry["path"] for entry in entries], ["a.txt", "z.txt"])

    def test_bad_filesystem_arguments_and_permission_errors_are_sanitized(self):
        files = self.filesystem(max_path_chars=16)
        self.write("resume.txt", b"valid")
        self.assert_code(files.read_file(" \t"), "invalid_argument")
        self.assert_code(files.read_file("x" * 17), "resource_limit_exceeded")
        self.assert_code(files.list_files(extension="../txt")[0], "invalid_argument")
        with patch.object(fs_tools, "_open_readonly", side_effect=PermissionError("synthetic private path")):
            read_result = files.read_file("resume.txt")
        with patch.object(fs_tools.os, "scandir", side_effect=PermissionError("synthetic private path")):
            list_result = files.list_files()[0]
        for result in (read_result, list_result):
            self.assert_code(result, "io_error")
            self.assertNotIn("synthetic private path", result["error"])

    def test_listing_limit_does_not_create_a_partial_ingestion_inventory(self):
        self.write("resume.txt", b"valid")
        self.write("another.txt", b"valid")
        # The normal inventory still has the existing list-based contract.
        self.assertEqual(len(discover_resume_files(str(self.root))["files"]), 2)
        with patch.object(fs_tools, "ReadOnlyFilesystem", return_value=self.filesystem(max_directory_entries=1)):
            result = discover_resume_files(str(self.root))
        self.assertFalse(result["success"])
        self.assertEqual(result["files"], [])


class InteractiveResourceTests(unittest.TestCase):
    @staticmethod
    def demo():
        # Avoid leaving an optional SDK import in the lightweight test process.
        with patch.dict(sys.modules):
            return importlib.import_module("llm_file_assistant")

    def test_invalid_configuration_rejects_boolean_noninteger_and_nonpositive_values(self):
        for invalid in (True, 0, -1, 1.5, "10"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ResourceLimits(max_pdf_pages=invalid)

    def test_agent_rejects_bad_input_without_mutating_previous_state(self):
        agent = MatchingAgent(limits=replace(DEFAULT_LIMITS, max_interactive_query_chars=10))
        previous = agent.initial_state()
        for value in (" " * 11, " \t", "", [], "text\0"):
            result = agent.invoke(value, previous)
            self.assertTrue(result["error"])
            self.assertEqual(result["messages"], [])
        self.assertEqual(previous, agent.initial_state())

    def test_matcher_rejects_invalid_queries_and_counts_before_opening_index(self):
        limits = replace(DEFAULT_LIMITS, max_interactive_query_chars=10, max_retrieval_chunks=5)
        cases = [
            ({"job_description": 42}, "invalid_input"),
            ({"job_description": " \t"}, "empty_job_description"),
            ({"job_description": "x" * 11}, "resource_limit_exceeded"),
            ({"job_description": "Python", "top_k_candidates": True}, "invalid_input"),
            ({"job_description": "Python", "retrieval_k": 6}, "resource_limit_exceeded"),
        ]
        with patch.object(job_matcher, "_load_vector_store") as load_store:
            for arguments, expected in cases:
                self.assertEqual(job_matcher.match_job_description(**arguments, limits=limits)["error"]["code"],
                                 expected)
        load_store.assert_not_called()

    def test_model_demo_input_limit_prevents_provider_calls(self):
        demo = self.demo()
        client = Mock()
        document = next(iter(demo.DEMO_DOCUMENTS))
        with (
            patch.dict(os.environ, {"OPENAI_FILE_DEMO_ENABLED": "1", "OPENAI_API_KEY": "synthetic-test-value"}),
            patch.object(demo, "openai", SimpleNamespace()),
        ):
            result = demo.ask(
                client, "x" * 11, document=document, resources=replace(DEFAULT_LIMITS, max_interactive_query_chars=10),
            )
        self.assertEqual(result["error_code"], "resource_limit_exceeded")
        client.chat.completions.create.assert_not_called()

    def test_model_search_limit_prevents_document_read(self):
        demo = self.demo()
        document = next(iter(demo.DEMO_DOCUMENTS))
        with patch.object(demo, "DEMO_FILES") as files:
            result = demo._dispatch(
                "search_in_file", {"filepath": document, "keyword": "long"},
                document=document, resources=replace(DEFAULT_LIMITS, max_search_query_chars=3),
            )
        self.assertEqual(result["error_code"], "resource_limit_exceeded")
        files.dispatch.assert_not_called()

    def test_provider_budget_configuration_requires_integers(self):
        demo = self.demo()
        for values in ({"max_tool_calls": True}, {"max_iterations": 1.5}, {"max_result_bytes": 127}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                demo.RequestLimits(**values)

    def test_numeric_comparisons_are_bounded_by_shortlist_length(self):
        huge_number = "9" * 5000
        agent = MatchingAgent()
        state = agent.initial_state()
        state["candidate_shortlist"] = [
            {"candidate_name": "Synthetic One", "rank": 1}, {"candidate_name": "Synthetic Two", "rank": 2}
        ]
        for reference in ("top " + huge_number, "candidate " + huge_number + " and candidate 1"):
            with self.subTest(reference_type=reference.split()[0]):
                result = agent.invoke("Compare " + reference, state)
                self.assertFalse(result["comparison"]["success"])
                self.assertIn("outside the current shortlist", result["report"])
                self.assertNotIn(huge_number, result["report"])

    def test_parser_rejects_invalid_direct_input_and_text_over_the_budget(self):
        for invalid in (" \t", None, 17):
            with self.assertRaises(ValueError):
                parse_resume(invalid)
        with self.assertRaises(ValueError):
            parse_resume("x" * 5, limits=replace(DEFAULT_LIMITS, max_extracted_text_chars=4))

    def test_cli_error_does_not_echo_rejected_numeric_value(self):
        with (
            patch.object(sys, "argv", ["job_matcher.py", "Python", "--top-k", "/home/synthetic/private.txt"]),
            redirect_stderr(io.StringIO()) as captured,
            self.assertRaises(SystemExit) as failure,
        ):
            job_matcher.main()
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("Invalid command-line arguments", captured.getvalue())
        self.assertNotIn("/home/synthetic/private.txt", captured.getvalue())
