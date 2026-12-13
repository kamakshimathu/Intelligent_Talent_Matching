"""Build an exact FAISS resume index from files discovered with fs_tools.

This module implements resume ingestion and indexing. It does not perform job
matching, scoring, BM25, RRF, UI work, or evaluation.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
from pathlib import Path
from typing import Any

import fs_tools
from privacy import source_reference
from resume_parser import parse_resume
from vector_store import DEFAULT_INDEX, activate_generation, build_generation, load_embeddings, validate_index_root


DEFAULT_RESUMES_DIR = str(fs_tools.RESUMES_ROOT)
DEFAULT_PERSIST_DIR = str(DEFAULT_INDEX)
SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".text",
    ".rtf",
    ".log",
    ".csv",
    ".pdf",
    ".docx",
}
GENERATED_ARTIFACT_PATTERNS = ("*_summary.txt",)


def discover_resume_files(resumes_dir: str = DEFAULT_RESUMES_DIR) -> dict:
    """Discover resumes within the corpus an operator configured for ingestion."""
    corpus = fs_tools.ReadOnlyFilesystem(resumes_dir)
    files = corpus.list_files()
    if files and len(files) == 1 and files[0].get("success") is False:
        return {"success": False, "files": [], "error": files[0].get("error")}

    resume_files = [
        {**file_info, "path": str(corpus.root / file_info["path"])}
        for file_info in files
        if file_info.get("extension", "").lower() in SUPPORTED_EXTENSIONS
        and not _is_generated_artifact(file_info.get("name", ""))
    ]
    return {"success": True, "files": resume_files, "error": None}


def _is_generated_artifact(filename: str) -> bool:
    """Exclude known generated files without classifying every text document."""
    return any(
        fnmatch.fnmatch(filename.lower(), pattern)
        for pattern in GENERATED_ARTIFACT_PATTERNS
    )


def create_resume_chunks(
    parsed_resume: dict,
    resume_path: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[dict]:
    """Create section-aware chunks with source metadata."""
    RecursiveCharacterTextSplitter = _get_text_splitter_class()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    candidate_name = parsed_resume.get("name") or "Unknown Candidate"
    experience_years = parsed_resume.get("experience_years")
    skills = parsed_resume.get("skills") or []
    sections = parsed_resume.get("sections") or {}

    chunks = []
    for section_name, section_text in sections.items():
        section_text = (section_text or "").strip()
        if not section_text:
            continue

        section_chunks = [section_text]
        if len(section_text) > chunk_size:
            section_chunks = splitter.split_text(section_text)

        for index, chunk_text in enumerate(section_chunks):
            metadata = {
                "candidate_name": candidate_name,
                "resume_path": resume_path,
                "section": section_name,
                "experience_years": (
                    experience_years if experience_years is not None else 0
                ),
                "chunk_index": index,
                "skills": ", ".join(skills),
            }
            chunks.append({"text": chunk_text, "metadata": metadata})

    return chunks


def build_resume_index(
    resumes_dir: str = DEFAULT_RESUMES_DIR,
    persist_dir: str = DEFAULT_PERSIST_DIR,
    rebuild: bool = True,
    *,
    model_revision: str | None = None,
) -> dict:
    """Read, parse, chunk, embed, and publish a complete local generation."""
    summary: dict[str, Any] = {
        "success": False,
        "resumes_discovered": 0,
        "processed": 0,
        "failed": 0,
        "failures": [],
        "chunks_created": 0,
        "persist_dir": source_reference(persist_dir),
        "message": "",
    }
    try:
        validate_index_root(persist_dir)
    except (OSError, ValueError):
        summary["message"] = "The index output location is unavailable or protected."
        return summary

    discovery = discover_resume_files(resumes_dir)
    if not discovery["success"]:
        summary["message"] = discovery["error"] or "Failed to discover resumes."
        return summary

    resume_files = discovery["files"]
    summary["resumes_discovered"] = len(resume_files)

    corpus = fs_tools.ReadOnlyFilesystem(resumes_dir)
    all_chunks: list[dict] = []
    for file_info in resume_files:
        resume_path = file_info.get("path")
        if not resume_path:
            _record_failure(
                summary, "<unknown>", "Missing file path from list_files metadata."
            )
            continue

        read_result = corpus.read_file(resume_path)
        if not read_result.get("success"):
            _record_failure(
                summary,
                resume_path,
                read_result.get("error") or "Failed to read resume.",
            )
            continue

        try:
            parsed_resume = parse_resume(read_result.get("content", ""))
            source = Path(resume_path).relative_to(corpus.root).as_posix()
            chunks = create_resume_chunks(parsed_resume, source)
        except Exception:  # pragma: no cover - defensive boundary
            _record_failure(
                summary, resume_path, "Resume parsing or chunking failed."
            )
            continue

        if not chunks:
            _record_failure(
                summary, resume_path, "No indexable text chunks were created."
            )
            continue

        all_chunks.extend(chunks)
        summary["processed"] += 1

    summary["chunks_created"] = len(all_chunks)
    if not all_chunks:
        summary["message"] = "No chunks were created. The active index was preserved."
        return summary
    if summary["failed"]:
        summary["message"] = "Some resumes could not be ingested. The active index was preserved."
        return summary

    try:
        embeddings, revision = load_embeddings(model_revision)
        vectors = embeddings.embed_documents([chunk["text"] for chunk in all_chunks])
        summary["manifest"] = build_generation(
            persist_dir, all_chunks, vectors, revision, rebuild=rebuild,
        )
    except FileNotFoundError:
        summary["message"] = "The local embedding model or a required index artifact is unavailable."
        return summary
    except Exception:  # pragma: no cover - dependency/runtime boundary
        summary["message"] = "Resume index build failed."
        return summary

    summary["failed"] = len(summary["failures"])
    summary["success"] = True
    summary["message"] = "Resume index built successfully."
    return summary


def _record_failure(summary: dict, resume_path: str, message: str) -> None:
    summary["failures"].append(
        {"success": False, "resume_path": source_reference(resume_path), "message": message}
    )
    summary["failed"] = len(summary["failures"])


def _get_text_splitter_class():
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter


def print_summary(summary: dict) -> None:
    """Print a concise CLI summary for index builds."""
    print("Resume ingestion summary")
    print(f"- Resume files discovered: {summary['resumes_discovered']}")
    print(f"- Successfully processed: {summary['processed']}")
    print(f"- Failures: {summary['failed']}")
    for failure in summary.get("failures", []):
        print(f"  - {failure['message']}")
    print(f"- Total chunks created: {summary['chunks_created']}")
    print(f"- FAISS generation root: {summary['persist_dir']}")
    if "manifest" in summary:
        print(f"- Generation: {summary['manifest']['generation_id']}")
    print(f"- Status: {summary['message']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_PERSIST_DIR, help="Local FAISS generation root.")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--activate", metavar="GENERATION", help="Select a previously built generation.")
    operation.add_argument("--model-revision", metavar="SHA", help="Build using an exact cached encoder revision.")
    args = parser.parse_args()
    if args.model_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", args.model_revision):
        parser.error("Model revision must be a full lowercase commit hash.")
    if args.activate:
        try:
            manifest = activate_generation(args.output, args.activate)
        except Exception:
            print("The requested generation could not be activated.")
            raise SystemExit(1) from None
        print(f"Active generation: {manifest['generation_id']}")
        return
    summary = build_resume_index(persist_dir=args.output, model_revision=args.model_revision)
    print_summary(summary)
    raise SystemExit(0 if summary["success"] else 1)


if __name__ == "__main__":
    main()
