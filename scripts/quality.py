"""Run dependency-light quality checks from any working directory."""

import argparse
import hashlib
import json
import os
import re
import sys
import unittest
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
    test_command = commands.add_parser("test")
    test_command.add_argument("mode", choices=("graph", "fallback"))
    args = parser.parse_args()
    if args.check == "syntax":
        return check_syntax()
    if args.check == "evidence":
        return check_evidence()
    return run_tests(args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
