"""Exact FAISS retrieval over locally generated vectors and SQLite evidence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from threading import Lock
from uuid import uuid4

HISTORICAL_INDEX = Path(__file__).resolve().with_name("chroma_db")
DEFAULT_INDEX = Path(__file__).resolve().with_name("faiss_index")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSIONS = 384
SCHEMA_VERSION = 1
NORMALIZATION = "model_default_no_additional_normalization"
CURRENT = "CURRENT"
METADATA = "metadata.sqlite3"
VECTORS = "vectors.f32"
MANIFEST = "manifest.json"
_GENERATION = re.compile(r"[0-9a-f]{32}")
_REVISION = re.compile(r"[0-9a-f]{40}")
_SCHEMA = """
    CREATE TABLE generation (id TEXT PRIMARY KEY) STRICT, WITHOUT ROWID;
    CREATE TABLE documents (
        id TEXT PRIMARY KEY, source TEXT NOT NULL UNIQUE
    ) STRICT, WITHOUT ROWID;
    CREATE TABLE chunks (
        vector_id INTEGER PRIMARY KEY CHECK (vector_id >= 0),
        id TEXT NOT NULL UNIQUE,
        document_id TEXT NOT NULL REFERENCES documents(id),
        section TEXT NOT NULL,
        ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
        text TEXT NOT NULL,
        candidate_name TEXT NOT NULL,
        experience_years INTEGER NOT NULL,
        skills TEXT NOT NULL,
        UNIQUE (document_id, section, ordinal)
    ) STRICT;
"""
_READ_CHUNKS = """
    SELECT vector_id, chunks.id, document_id, source, section, ordinal, text,
           candidate_name, experience_years, skills
    FROM chunks JOIN documents ON documents.id = chunks.document_id
    ORDER BY vector_id
"""


class IndexUnavailableError(ValueError):
    """The local index root has no active generation."""


def validate_index_root(path: str | Path) -> Path:
    root = Path(path).resolve()
    historical = HISTORICAL_INDEX.resolve()
    home = HISTORICAL_INDEX.parent
    if (root.is_relative_to(historical) or historical.is_relative_to(root)
            or root.is_relative_to(home / ".git")):
        raise ValueError("Invalid generation root")
    return root


def _local_path(parent: Path, name: str) -> Path:
    path = parent / name
    if path.resolve() != path:
        raise ValueError("Linked generation path")
    return path


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source(value: str) -> str:
    path = PurePosixPath(value)
    if (path.is_absolute() or not path.parts or ".." in path.parts
            or "\\" in value or PureWindowsPath(value).drive
            or any(":" in part for part in path.parts)):
        raise ValueError("Expected a corpus-relative source reference")
    return path.as_posix()


def _identities(source: str, section: str, ordinal: int) -> tuple[str, str, int]:
    document_id = _hash(source)
    chunk_id = _hash(json.dumps([document_id, section, ordinal], ensure_ascii=False))
    return document_id, chunk_id, int(chunk_id[:16], 16) & ((1 << 63) - 1)


def _matrix(vectors, count: int):
    import numpy as np

    with np.errstate(over="ignore", invalid="ignore"):
        array = np.ascontiguousarray(vectors, dtype=np.float32)
    if count == 0 and array.shape == (0,):
        array = array.reshape((0, DIMENSIONS))
    if array.shape != (count, DIMENSIONS) or not np.isfinite(array).all():
        raise ValueError("Expected finite 384-dimensional vectors")
    return array


class VectorStore:
    def __init__(self, manifest: dict, rows: list[dict], vectors):
        import faiss

        self.manifest = manifest
        self._rows = rows
        self._index = faiss.IndexFlatL2(DIMENSIONS)
        self._index.add(_matrix(vectors, len(rows)))
        if self._index.ntotal != manifest["vector_count"]:
            raise ValueError("Vector count differs from metadata")

    def search(self, query, limit: int) -> list[dict]:
        """Return nearest chunks ordered by squared L2 and stable vector ID."""
        if type(limit) is not int or limit < 1:
            raise ValueError("Retrieval limit must be a positive integer")
        needle = _matrix([query], 1)
        if not self._rows:
            return []
        # Request all distances so ties at the cutoff have a deterministic order.
        distances, labels = self._index.search(needle, len(self._rows))
        ordered = []
        for distance, label in zip(distances[0], labels[0], strict=True):
            distance = float(distance)
            if not 0 <= label < len(self._rows) or not 0 <= distance < float("inf"):
                raise ValueError("FAISS returned an invalid distance or label")
            row = self._rows[label]
            ordered.append({**row, "distance": distance, "relevance": 1 / (1 + distance)})
        ordered.sort(key=lambda row: (row["distance"], row["metadata"]["vector_id"]))
        return ordered[:limit]


def _write_metadata(path: Path, generation: str, chunks: list[dict]) -> list[int]:
    documents = {}
    rows = []
    for position, chunk in enumerate(chunks):
        metadata = chunk["metadata"]
        source = _source(metadata["resume_path"])
        section, ordinal = metadata["section"], metadata["chunk_index"]
        document_id, chunk_id, vector_id = _identities(source, section, ordinal)
        documents[document_id] = source
        rows.append((
            vector_id, chunk_id, document_id, section, ordinal, chunk["text"],
            metadata["candidate_name"], metadata["experience_years"], metadata["skills"],
            position,
        ))
    rows.sort(key=lambda row: row[0])
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA user_version = 1")
        connection.executescript(_SCHEMA)
        connection.execute("INSERT INTO generation VALUES (?)", (generation,))
        connection.executemany("INSERT INTO documents VALUES (?, ?)", documents.items())
        connection.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [row[:-1] for row in rows],
        )
    return [row[-1] for row in rows]


def _read_metadata(path: Path, manifest: dict) -> list[dict]:
    uri = path.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("PRAGMA trusted_schema = OFF")
        version, = connection.execute("PRAGMA user_version").fetchone()
        if version != SCHEMA_VERSION:
            raise ValueError("Unsupported SQLite schema version")
        if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed")
        if connection.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("SQLite foreign-key check failed")
        if connection.execute("SELECT id FROM generation").fetchall() != [(manifest["generation_id"],)]:
            raise ValueError("Generation differs from SQLite metadata")
        rows = connection.execute(_READ_CHUNKS).fetchall()
        document_count, = connection.execute("SELECT COUNT(*) FROM documents").fetchone()
    if len(rows) != manifest["chunk_count"] or document_count != manifest["document_count"]:
        raise ValueError("SQLite counts differ from the manifest")
    if len({row[2] for row in rows}) != document_count:
        raise ValueError("SQLite contains a document without a chunk")

    chunks = []
    for vector_id, chunk_id, document_id, source, section, ordinal, text, name, years, skills in rows:
        if _identities(_source(source), section, ordinal) != (document_id, chunk_id, vector_id):
            raise ValueError("SQLite identifiers do not match the source evidence")
        chunks.append({"text": text, "metadata": {
            "vector_id": vector_id, "chunk_id": chunk_id, "document_id": document_id,
            "resume_path": source, "section": section, "chunk_index": ordinal,
            "candidate_name": name, "experience_years": years, "skills": skills,
        }})
    return chunks


def _validate(folder: Path, generation: str) -> VectorStore:
    import faiss
    import numpy as np

    manifest = json.loads(_local_path(folder, MANIFEST).read_bytes())
    expected = {
        "schema_version": SCHEMA_VERSION, "backend": "faiss-cpu/IndexFlatL2",
        "backend_version": faiss.__version__, "embedding_model": MODEL,
        "dimensions": DIMENSIONS, "distance_metric": "squared_l2",
        "normalization": NORMALIZATION, "generation_id": generation,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Incompatible index manifest")
    revision = manifest.get("model_revision")
    if revision is not None and (not isinstance(revision, str) or not _REVISION.fullmatch(revision)):
        raise ValueError("Invalid model revision")
    counts = [manifest.get(key) for key in ("document_count", "chunk_count", "vector_count")]
    if any(type(count) is not int or count < 0 for count in counts) or counts[1] != counts[2]:
        raise ValueError("Invalid index counts")
    if set(manifest["sha256"]) != {METADATA, VECTORS}:
        raise ValueError("Missing artifact checksums")
    metadata, vectors = (_local_path(folder, name) for name in (METADATA, VECTORS))
    if vectors.stat().st_size != counts[2] * DIMENSIONS * 4:
        raise ValueError("Vector file size differs from the manifest")
    for artifact in (metadata, vectors):
        if _digest(artifact) != manifest["sha256"][artifact.name]:
            raise ValueError("Index artifact checksum mismatch")
    rows = _read_metadata(metadata, manifest)
    array = np.frombuffer(vectors.read_bytes(), dtype="<f4").reshape(-1, DIMENSIONS)
    return VectorStore(manifest, rows, array)


def _generation_path(root: Path, generation: str) -> Path:
    if not _GENERATION.fullmatch(generation):
        raise ValueError("Invalid generation identifier")
    return _local_path(root, generation)


def open_vector_store(path: str | Path = DEFAULT_INDEX) -> VectorStore:
    root = validate_index_root(path)
    try:
        generation = _local_path(root, CURRENT).read_text(encoding="ascii").strip()
    except FileNotFoundError as exc:
        raise IndexUnavailableError("No active resume index") from exc
    return _validate(_generation_path(root, generation), generation)


def activate_generation(path: str | Path, generation: str) -> dict:
    """Validate then atomically select a generation, including on rollback."""
    root = validate_index_root(path)
    store = _validate(_generation_path(root, generation), generation)
    pointer = _local_path(root, CURRENT)
    with tempfile.NamedTemporaryFile(dir=root, prefix=".current-", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as stream:
            stream.write((generation + "\n").encode("ascii"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, pointer)
    finally:
        temp.unlink(missing_ok=True)
    return store.manifest


def build_generation(
    path: str | Path, chunks: list[dict], vectors, model_revision: str | None,
    *, rebuild: bool = True,
) -> dict:
    import faiss

    root = validate_index_root(path)
    root.mkdir(parents=True, exist_ok=True)
    pointer = _local_path(root, CURRENT)
    if not rebuild and pointer.exists():
        raise FileExistsError("An active generation already exists")
    array = _matrix(vectors, len(chunks))
    generation = uuid4().hex
    with tempfile.TemporaryDirectory(dir=root, prefix=".staging-") as staging:
        folder = Path(staging)
        order = _write_metadata(folder / METADATA, generation, chunks)
        (folder / VECTORS).write_bytes(array[order].astype("<f4", copy=False).tobytes())
        manifest = {
            "schema_version": SCHEMA_VERSION, "backend": "faiss-cpu/IndexFlatL2",
            "backend_version": faiss.__version__, "embedding_model": MODEL,
            "model_revision": model_revision, "dimensions": DIMENSIONS,
            "distance_metric": "squared_l2", "normalization": NORMALIZATION,
            "document_count": len({_source(chunk["metadata"]["resume_path"]) for chunk in chunks}),
            "chunk_count": len(chunks), "vector_count": len(array), "generation_id": generation,
            "sha256": {name: _digest(folder / name) for name in (METADATA, VECTORS)},
        }
        (folder / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        _validate(folder, generation)
        folder.rename(_generation_path(root, generation))
    return activate_generation(root, generation)


@dataclass(frozen=True)
class _EmbeddingConfig:
    model: str
    revision: str | None
    device: str = "cpu"
    normalize_embeddings: bool = False


def _construct_embeddings(config: _EmbeddingConfig):
    from huggingface_hub import snapshot_download
    from langchain_huggingface import HuggingFaceEmbeddings

    snapshot = Path(snapshot_download(
        config.model,
        revision=config.revision,
        local_files_only=True,
        allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
    ))
    resolved_revision = snapshot.name
    if not _REVISION.fullmatch(resolved_revision):
        raise ValueError("Unknown embedding model revision")
    embedding = HuggingFaceEmbeddings(
        model_name=str(snapshot), model_kwargs={"device": config.device, "local_files_only": True},
        encode_kwargs={"normalize_embeddings": config.normalize_embeddings},
    )
    return embedding, resolved_revision


def load_embeddings(revision: str | None = None):
    """Construct an independent local encoder, including for corpus ingestion."""
    return _construct_embeddings(_EmbeddingConfig(MODEL, revision))


class _QueryEncoder:
    def __init__(self, encoder, cache):
        self._encoder = encoder
        self._cache = cache

    def embed_query(self, text: str):
        return self._cache.embed(self, text)


class _QueryEncoderCache:
    """Own one pinned query encoder per process and serialize its runtime use."""

    def __init__(self):
        self._lock = Lock()
        self._entry = None

    def get(self, config: _EmbeddingConfig, construct):
        with self._lock:
            if self._entry is not None and self._entry[0] == config:
                return self._entry[1]
            encoder, revision = construct(config)
            if config.revision is not None and revision != config.revision:
                raise ValueError("Query encoder revision differs from the active generation")
            resource = (_QueryEncoder(encoder, self), revision)
            # Unpinned legacy manifests continue resolving the local default on each search.
            if config.revision is not None:
                self._entry = (config, resource)
            return resource

    def embed(self, resource: _QueryEncoder, text: str):
        with self._lock:
            try:
                return resource._encoder.embed_query(text)
            except Exception:
                if self._entry is not None and self._entry[1][0] is resource:
                    self._entry = None
                raise


_QUERY_ENCODERS = _QueryEncoderCache()


def load_query_embeddings(revision: str | None = None):
    """Acquire a local query encoder for the active generation's exact model revision."""
    return _QUERY_ENCODERS.get(_EmbeddingConfig(MODEL, revision), _construct_embeddings)
