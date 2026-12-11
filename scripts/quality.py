"""Run dependency-light quality checks from any working directory."""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import sqlite3
import sys
import unittest
from contextlib import closing
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "docs" / "evidence" / "baseline"


def check_syntax():
    sources = sorted(ROOT.glob("*.py"))
    for directory in ("scripts", "tests"):
        sources.extend(sorted((ROOT / directory).rglob("*.py")))
    for source in sources:
        compile(source.read_bytes(), source.relative_to(ROOT).as_posix(), "exec")
    print(f"Compiled {len(sources)} Python files without writing bytecode.")
    return 0


def check_evidence():
    evidence_path = BASELINE / "manifest.json"
    try:
        manifest = json.loads(evidence_path.read_text(encoding="utf-8"))
        evidence = manifest["evidence"]
        if evidence["hash_algorithm"] != "SHA-256":
            raise ValueError("manifest must declare SHA-256")
        for key, filename in (
            ("evaluation_output", "evaluation.txt"),
            ("dependency_snapshot", "dependencies.txt"),
        ):
            record = evidence[key]
            evidence_path = BASELINE / filename
            relative_path = evidence_path.relative_to(ROOT).as_posix()
            if record["preserved_path"] != relative_path:
                raise ValueError(f"unexpected manifest path for {filename}")
            expected = record["sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(f"invalid manifest SHA-256 for {filename}")
            if hashlib.sha256(evidence_path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {relative_path}")
            print(f"Verified SHA-256 for {relative_path}.")
    except OSError as error:
        relative_path = evidence_path.relative_to(ROOT).as_posix()
        reason = "missing" if isinstance(error, FileNotFoundError) else "unreadable"
        print(f"Baseline evidence check failed: {reason} {relative_path}", file=sys.stderr)
        return 1
    except (ValueError, KeyError, TypeError) as error:
        print(f"Baseline evidence check failed: {error}", file=sys.stderr)
        return 1
    return 0


def _windows_file_version(path):
    from ctypes import wintypes

    api = ctypes.WinDLL("version.dll", winmode=0x800)
    api.GetFileVersionInfoSizeW.argtypes = (wintypes.LPCWSTR, ctypes.c_void_p)
    api.GetFileVersionInfoW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
    )
    api.VerQueryValueW.argtypes = (
        ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.UINT),
    )
    size = api.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        return None
    buffer = ctypes.create_string_buffer(size)
    value, length = ctypes.c_void_p(), wintypes.UINT()
    if (not api.GetFileVersionInfoW(str(path), 0, size, buffer)
            or not api.VerQueryValueW(buffer, "\\", ctypes.byref(value), ctypes.byref(length))
            or length.value < 16):
        return None
    info = ctypes.cast(value, ctypes.POINTER(wintypes.DWORD))
    if info[0] != 0xFEEF04BD:
        return None
    high, low = info[2], info[3]
    return ".".join(str(part) for part in (high >> 16, high & 0xffff, low >> 16, low & 0xffff))


def _bundled_library_version(path):
    if "openblas" in path.name.lower():
        try:
            library = ctypes.CDLL(str(path))
            for prefix in ("openblas", "scipy_openblas"):
                for suffix in ("", "64_"):
                    symbol = getattr(library, f"{prefix}_get_config{suffix}", None)
                    if symbol is not None:
                        symbol.restype = ctypes.c_char_p
                        match = re.search(rb"OpenBLAS ([\d.]+)", symbol() or b"")
                        if match:
                            return match.group(1).decode("ascii")
        except OSError:
            pass
    if sys.platform == "win32" and path.suffix.lower() == ".dll":
        return _windows_file_version(path)
    return None


def report_native_inventory():
    """Report runtime versions and bundled wheel libraries without local paths."""
    import faiss
    import numpy

    with closing(sqlite3.connect(":memory:")) as database:
        source_id, = database.execute("SELECT sqlite_source_id()").fetchone()
        feature_options = sorted(
            option for option, in database.execute("PRAGMA compile_options")
            if option.startswith(("ENABLE_FTS", "ENABLE_RTREE", "ENABLE_SESSION", "ENABLE_LOAD_EXTENSION"))
        )

    report = {
        "python": platform.python_version(), "os": platform.system(),
        "architecture": platform.machine(), "sqlite": sqlite3.sqlite_version,
        "sqlite_source_id": source_id, "sqlite_feature_options": feature_options,
        "faiss": faiss.__version__,
        "faiss_compile_options": faiss.get_compile_options(), "numpy": numpy.__version__,
        "bundled_libraries": {},
    }
    for package in ("faiss-cpu", "numpy"):
        installed = distribution(package)
        libraries = {}
        for entry in sorted(installed.files or ()):
            if any(part.endswith(".libs") for part in entry.parts):
                path = Path(installed.locate_file(entry)).resolve(strict=True)
                with path.open("rb") as binary:
                    checksum = hashlib.file_digest(binary, "sha256").hexdigest()
                libraries[path.name] = {"version": _bundled_library_version(path), "sha256": checksum}
        report["bundled_libraries"][package] = libraries
    print(json.dumps(report, indent=2))
    return 0


def run_tests(mode):
    sys.path.insert(0, str(ROOT))
    offline_environment = {
        "PYTHON_DOTENV_DISABLED": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "LANGCHAIN_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGSMITH_TRACING": "false",
        "LANGSMITH_TRACING_V2": "false",
    }
    blocked_imports = {"langgraph": None} if mode == "fallback" else {}
    with patch.dict(os.environ, offline_environment), patch.dict(sys.modules, blocked_imports):
        for key in ("OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "LANGSMITH_API_KEY"):
            os.environ.pop(key, None)

        import matching_agent

        expect_graph = mode == "graph"
        active_graph = matching_agent.MatchingAgent().graph is not None
        if active_graph != expect_graph:
            print(f"Requested test execution mode is unavailable: {mode}", file=sys.stderr)
            return 1

        print(f"Running application unit tests in {mode} mode.", flush=True)
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        if not suite.countTestCases():
            print("No unit tests were discovered.", file=sys.stderr)
            return 1
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="check", required=True)
    commands.add_parser("syntax")
    commands.add_parser("evidence")
    commands.add_parser("native")
    test_command = commands.add_parser("test")
    test_command.add_argument("mode", choices=("graph", "fallback"))
    args = parser.parse_args()
    if args.check == "syntax":
        return check_syntax()
    if args.check == "evidence":
        return check_evidence()
    if args.check == "native":
        return report_native_inventory()
    return run_tests(args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
