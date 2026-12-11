"""Read-only filesystem tools for an explicitly configured document root."""

from __future__ import annotations

import hashlib
import io
import os
import stat
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from privacy import bounded_excerpt, redact_text
from resource_limits import DEFAULT_LIMITS, ResourceLimits, search_error

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import docx
except ImportError:
    docx = None


_TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".text", ".rtf", ".log", ".csv"}
READ_TOOLS = ("read_file", "list_files", "search_in_file")
RESUMES_ROOT = Path(__file__).resolve().parent / "resumes"

_ERRORS = {
    "access_denied": "Filesystem access denied by the read-only document policy.",
    "unknown_tool": "Unknown filesystem tool.",
    "invalid_argument": "Invalid filesystem tool arguments.",
    "not_found": "Document or directory not found.",
    "unsupported_file_type": "Unsupported document type.",
    "dependency_unavailable": "The parser for this document type is unavailable.",
    "io_error": "The document operation could not be completed.",
    "resource_limit_exceeded": "The filesystem operation exceeds a configured resource limit.",
    "empty_document": "The document contains no usable text.",
    "malformed_document": "The document is malformed or has an invalid text encoding.",
    "unsupported_document": "Encrypted documents and unsupported archive compression cannot be read.",
}


class _FilesystemError(Exception):
    """An expected failure with a public error code and no private details."""


def _failure(code: str) -> dict:
    return {"success": False, "error_code": code, "error": _ERRORS[code]}


def _is_indirection(info: os.stat_result) -> bool:
    # Windows junctions and other reparse points need checking independently
    # of S_ISLNK. On POSIX, only regular files can subsequently be opened.
    attributes = getattr(info, "st_file_attributes", 0)
    return stat.S_ISLNK(info.st_mode) or bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _metadata(relative: str, path: Path, info: os.stat_result) -> dict:
    return {
        "name": path.name,
        "path": relative,
        "extension": path.suffix.lower(),
        "size_bytes": info.st_size,
        "modified": datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat(),
    }


def _preview_metadata(metadata: dict) -> dict:
    return {key: redact_text(metadata[key]) for key in ("name", "path", "extension")}


def _open_readonly(path: str, flags: int) -> int:
    # On platforms that support these flags, avoid following a replacement
    # symlink or blocking on a FIFO swapped in before the identity check.
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    return os.open(path, flags)


def _join_extracted_text(parts, max_chars: int) -> str:
    accepted = []
    total = 0
    for part in parts:
        total += len(part) + bool(accepted)
        if total > max_chars:
            raise _FilesystemError("resource_limit_exceeded")
        accepted.append(part)
    return "\n".join(accepted).strip()


def _validate_docx_archive(handle, limits: ResourceLimits) -> None:
    with ZipFile(handle) as archive:
        entries = archive.infolist()
        if len(entries) > limits.max_docx_entries or (
            sum(entry.file_size for entry in entries) > limits.max_docx_expanded_bytes
        ):
            raise _FilesystemError("resource_limit_exceeded")
        if any(entry.flag_bits & 1 or entry.compress_type not in {ZIP_STORED, ZIP_DEFLATED}
               for entry in entries):
            raise _FilesystemError("unsupported_document")
        names = {entry.filename for entry in entries}
        if len(names) != len(entries) or not {"[Content_Types].xml", "_rels/.rels"}.issubset(names):
            raise _FilesystemError("malformed_document")
    handle.seek(0)


def _parse_document(raw: bytes, extension: str, limits: ResourceLimits) -> str:
    try:
        content = _extract_document_text(raw, extension, limits)
    except _FilesystemError:
        raise
    except Exception:
        # Optional parsers use different exceptions for malformed inputs.
        raise _FilesystemError("malformed_document") from None
    if not content.strip():
        raise _FilesystemError("empty_document")
    return content


def _extract_document_text(raw: bytes, extension: str, limits: ResourceLimits) -> str:
    if extension == ".pdf":
        if b"%PDF-" not in raw[:1024]:
            raise _FilesystemError("malformed_document")
        if PdfReader is None:
            raise _FilesystemError("dependency_unavailable")
        with io.BytesIO(raw) as handle:
            reader = PdfReader(handle)
            if reader.is_encrypted:
                raise _FilesystemError("unsupported_document")
            pages = reader.pages
            if len(pages) > limits.max_pdf_pages:
                raise _FilesystemError("resource_limit_exceeded")
            return _join_extracted_text((page.extract_text() or "" for page in pages),
                                        limits.max_extracted_text_chars)
    if extension == ".docx":
        with io.BytesIO(raw) as handle:
            _validate_docx_archive(handle, limits)
            if docx is None:
                raise _FilesystemError("dependency_unavailable")
            return _join_extracted_text((paragraph.text for paragraph in docx.Document(handle).paragraphs),
                                        limits.max_extracted_text_chars)
    content = raw.decode("utf-8")
    if len(content) > limits.max_extracted_text_chars:
        raise _FilesystemError("resource_limit_exceeded")
    return content


class ReadOnlyFilesystem:
    """Authorize operations below one root supplied by trusted application code."""

    def __init__(self, root: str | Path, *, approved_documents: dict[str, str] | None = None,
                 public_preview: bool = False, limits: ResourceLimits = DEFAULT_LIMITS):
        self.root = Path(os.path.abspath(root))
        self._approved_documents = None if approved_documents is None else dict(approved_documents)
        self._public_preview = public_preview
        self._limits = limits

    def _inspect(self, requested: str | Path, *, directory: bool = False) -> tuple[Path, os.stat_result]:
        if not isinstance(requested, (str, Path)):
            raise _FilesystemError("invalid_argument")
        value = str(requested)
        if len(value) > self._limits.max_path_chars:
            raise _FilesystemError("resource_limit_exceeded")
        if not value.strip() or "\0" in value:
            raise _FilesystemError("invalid_argument")
        path = Path(requested)
        if path.anchor and not path.is_absolute():
            raise _FilesystemError("invalid_argument")
        if os.name == "nt" and (
            path.drive.startswith(("\\\\?\\", "\\\\.\\"))
            or any(":" in part or Path(part).is_reserved() or part.rstrip(" .") != part
                   for part in path.parts if part not in (path.anchor, ".."))
        ):
            raise _FilesystemError("access_denied")
        if ".." in path.parts:
            raise _FilesystemError("access_denied")

        target = path if path.is_absolute() else self.root / path
        try:
            relative = target.relative_to(self.root)
        except ValueError:
            raise _FilesystemError("access_denied") from None
        if self._approved_documents is not None:
            allowed = relative == Path(".") if directory else relative.as_posix() in self._approved_documents
            if not allowed:
                raise _FilesystemError("access_denied")

        try:
            root_info = self.root.lstat()
            if (_is_indirection(root_info) or not stat.S_ISDIR(root_info.st_mode)
                    or self.root.resolve(strict=True) != self.root):
                raise _FilesystemError("access_denied")
        except (OSError, RuntimeError):
            raise _FilesystemError("access_denied") from None

        current = self.root
        info = root_info
        try:
            for component in relative.parts:
                current = current / component
                info = current.lstat()
                if _is_indirection(info) or info.st_dev != root_info.st_dev:
                    raise _FilesystemError("access_denied")
            if target.resolve(strict=True) != target:
                raise _FilesystemError("access_denied")
        except FileNotFoundError:
            raise _FilesystemError("not_found") from None
        except NotADirectoryError:
            raise _FilesystemError("invalid_argument") from None
        except (OSError, RuntimeError):
            raise _FilesystemError("access_denied") from None
        return target, info

    def read_file(self, filepath: str | Path) -> dict:
        result = self._read_document(filepath)
        if self._public_preview and result["success"]:
            result["content"] = bounded_excerpt(result["content"], 500)
            result["filepath"] = redact_text(result["filepath"])
            result["metadata"] = _preview_metadata(result["metadata"])
        return result

    def _read_document(self, filepath: str | Path) -> dict:
        try:
            path, info = self._inspect(filepath)
            if not stat.S_ISREG(info.st_mode):
                raise _FilesystemError("invalid_argument")
            relative = path.relative_to(self.root).as_posix()
            if info.st_nlink != 1:
                raise _FilesystemError("access_denied")
            extension = path.suffix.lower()
            if extension not in _TEXT_EXTENSIONS and extension not in {"", ".pdf", ".docx"}:
                raise _FilesystemError("unsupported_file_type")
            with open(path, "rb", opener=_open_readonly) as handle:
                opened = os.fstat(handle.fileno())
                if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                        or not os.path.samestat(info, opened)):
                    raise _FilesystemError("access_denied")
                size_limit = self._limits.max_document_bytes
                if opened.st_size > size_limit:
                    raise _FilesystemError("resource_limit_exceeded")
                raw = handle.read(size_limit + 1)
                if len(raw) > size_limit:
                    raise _FilesystemError("resource_limit_exceeded")
                if self._approved_documents is not None:
                    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
                    if digest != self._approved_documents[relative]:
                        raise _FilesystemError("access_denied")
            content = _parse_document(raw, extension, self._limits)
            metadata = _metadata(relative, path, opened)
        except _FilesystemError as exc:
            return _failure(exc.args[0])
        except FileNotFoundError:
            return _failure("not_found")
        except (OSError, OverflowError, ValueError):
            return _failure("io_error")
        metadata.update(char_count=len(content), word_count=len(content.split()))
        return {"success": True, "filepath": relative, "content": content, "metadata": metadata, "error": None}

    def list_files(self, directory: str | Path = ".", extension: str | None = None) -> list:
        if extension is not None and (
            not isinstance(extension, str) or len(extension) > 32 or not extension.removeprefix(".").isalnum()
        ):
            return [_failure("invalid_argument")]
        suffix = "." + extension.lower().removeprefix(".") if extension else None
        entry_limit = self._limits.max_directory_entries
        try:
            path, info = self._inspect(directory, directory=True)
            if not stat.S_ISDIR(info.st_mode):
                raise _FilesystemError("invalid_argument")
            if self._approved_documents is None:
                # Path.iterdir() on Python 3.11 materializes the entire directory.
                with os.scandir(path) as scan:
                    names = [entry.name for entry in islice(scan, entry_limit + 1)]
            else:
                names = list(islice(self._approved_documents, entry_limit + 1))
        except _FilesystemError as exc:
            return [_failure(exc.args[0])]
        except OSError:
            return [_failure("io_error")]
        if len(names) > entry_limit:
            return [{**_failure("resource_limit_exceeded"), "truncated": True, "entry_limit": entry_limit}]

        files = []
        for name in sorted(names):
            entry = path.relative_to(self.root) / name
            if suffix and entry.suffix.lower() != suffix:
                continue
            if self._approved_documents is not None:
                approved = self.read_file(entry)
                if approved["success"]:
                    files.append(approved["metadata"])
                continue
            try:
                checked, info = self._inspect(entry)
            except _FilesystemError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                try:
                    metadata = _metadata(checked.relative_to(self.root).as_posix(), checked, info)
                except (OSError, OverflowError, ValueError):
                    return [_failure("io_error")]
                files.append(_preview_metadata(metadata) if self._public_preview else metadata)
        return files

    def search_in_file(self, filepath: str | Path, keyword: str, context_chars: int = 60) -> dict:
        if type(context_chars) is not int or context_chars < 0:
            return _failure("invalid_argument")
        if error := search_error(keyword, self._limits):
            return _failure(error)
        result = self._read_document(filepath)
        if not result["success"]:
            return result

        content = redact_text(result["content"]) if self._public_preview else result["content"]
        context_cap = min(60, self._limits.max_search_context_chars) if self._public_preview else self._limits.max_search_context_chars
        result_cap = min(3, self._limits.max_search_results) if self._public_preview else self._limits.max_search_results
        matches, total = find_matches(content, keyword, min(context_chars, context_cap), max_results=result_cap)
        return {"success": True, "filepath": redact_text(result["filepath"]) if self._public_preview else result["filepath"],
                "keyword": redact_text(keyword) if self._public_preview else keyword,
                "match_count": total, "matches": matches, "truncated": total > len(matches),
                "error": None}

    def dispatch(self, tool_name: str, arguments: object):
        if tool_name == "write_file":
            return _failure("access_denied")
        if tool_name not in READ_TOOLS:
            return _failure("unknown_tool")
        if not isinstance(arguments, dict):
            return _failure("invalid_argument")
        try:
            return getattr(self, tool_name)(**arguments)
        except TypeError:
            return _failure("invalid_argument")


def find_matches(content: str, keyword: str, context_chars: int, *, max_results: int) -> tuple[list[dict], int]:
    """Count literal hits and build only the first allowed number of snippets."""
    haystack, needle = content.lower(), keyword.lower()
    matches = []
    start = 0
    previous_index = 0
    line = 1
    for _ in range(max_results):
        index = haystack.find(needle, start)
        if index == -1:
            break
        line += content.count("\n", previous_index, index)
        window_start = max(0, index - context_chars)
        window_end = min(len(content), index + len(keyword) + context_chars)
        snippet = content[window_start:window_end].replace("\n", " ").strip()
        if window_start > 0:
            snippet = "…" + snippet
        if window_end < len(content):
            snippet += "…"
        matches.append({"line": line, "position": index, "context": snippet})
        previous_index = index
        start = index + len(needle)
    return matches, haystack.count(needle)


ASSISTANT_FILES = ReadOnlyFilesystem(RESUMES_ROOT, public_preview=True)
read_file = ASSISTANT_FILES.read_file
list_files = ASSISTANT_FILES.list_files
search_in_file = ASSISTANT_FILES.search_in_file


if __name__ == "__main__":
    import json

    print(json.dumps(list_files(), indent=2))
