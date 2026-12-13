import hashlib
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

import job_matcher
import resume_rag
import vector_store


def _chunk(source="a.txt", section="experience", name="Synthetic Ada"):
    return {"text": "Python service evidence", "metadata": {
        "resume_path": source, "section": section, "candidate_name": name,
        "experience_years": 5, "skills": "Python", "chunk_index": 0,
    }}


def _vector(first=0):
    array = np.zeros(vector_store.DIMENSIONS, dtype=np.float32)
    array[0] = first
    return array


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve() / "index"

    def build(self, chunks=None, vectors=None, **options):
        if chunks is None:
            chunks = [_chunk()]
        if vectors is None:
            vectors = [_vector() for _ in chunks]
        return vector_store.build_generation(self.root, chunks, vectors, None, **options)

    def open(self):
        return vector_store.open_vector_store(self.root)

    def test_ingestion_forwards_exact_cached_revision_and_records_it_in_generation(self):
        corpus = self.root.parent / "corpus"
        corpus.mkdir()
        (corpus / "a.txt").write_text("Synthetic Ada\n\nExperience\nBuilt Python services.", encoding="utf-8")
        revision = "a" * 40
        embedder = Mock()
        embedder.embed_documents.return_value = [_vector()]
        with (patch.object(resume_rag, "load_embeddings", return_value=(embedder, revision)) as load,
              patch.object(resume_rag, "create_resume_chunks", return_value=[_chunk()])):
            result = resume_rag.build_resume_index(corpus, self.root, model_revision=revision)
        self.assertTrue(result["success"], result["message"])
        load.assert_called_once_with(revision)
        self.assertEqual(self.open().manifest["model_revision"], revision)

    def test_ingestion_cli_passes_full_hash_and_rejects_symbolic_revision(self):
        revision = "b" * 40
        with (patch("sys.argv", ["resume_rag.py", "--model-revision", revision]),
              patch.object(resume_rag, "build_resume_index", return_value={"success": True}) as build,
              patch.object(resume_rag, "print_summary"),
              self.assertRaises(SystemExit) as result):
            resume_rag.main()
        self.assertEqual(result.exception.code, 0)
        build.assert_called_once_with(persist_dir=resume_rag.DEFAULT_PERSIST_DIR, model_revision=revision)
        with (patch("sys.argv", ["resume_rag.py", "--model-revision", "main"]),
              patch("sys.stderr"), patch.object(resume_rag, "build_resume_index") as build,
              self.assertRaises(SystemExit) as result):
            resume_rag.main()
        self.assertEqual(result.exception.code, 2)
        build.assert_not_called()

    def test_persist_and_reopen_source_section_and_metadata(self):
        manifest = self.build([_chunk("teams/a.txt", "projects")], [_vector(2)])
        self.assertEqual(manifest["document_count"], 1)
        self.assertEqual(manifest["chunk_count"], 1)
        self.assertEqual(manifest["vector_count"], 1)
        hit, = self.open().search(_vector(), 50)
        self.assertEqual(hit["text"], "Python service evidence")
        self.assertEqual(hit["metadata"]["resume_path"], "teams/a.txt")
        self.assertEqual(hit["metadata"]["section"], "projects")
        self.assertEqual(hit["metadata"]["candidate_name"], "Synthetic Ada")
        self.assertEqual(hit["metadata"]["experience_years"], 5)
        self.assertEqual(hit["metadata"]["skills"], "Python")
        self.assertEqual(hit["distance"], 4.0)
        self.assertEqual(hit["relevance"], 0.2)

    def test_ids_ties_and_results_stable_across_reordered_builds(self):
        chunks = [_chunk("b.txt"), _chunk("a.txt")]
        self.build(chunks)
        first = self.open().search(_vector(), 2)
        self.build(chunks[::-1])
        self.assertEqual(self.open().search(_vector(), 2), first)
        self.assertEqual(self.open().search(_vector(), 1), first[:1])
        ids = [row["metadata"]["vector_id"] for row in first]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertTrue(all(type(identifier) is int for identifier in ids))

    def test_order_is_by_distance_before_id(self):
        self.build([_chunk("far.txt"), _chunk("close.txt")], [_vector(3), _vector(1)])
        hits = self.open().search(_vector(), 2)
        self.assertEqual([hit["distance"] for hit in hits], [1.0, 9.0])
        self.assertEqual([hit["metadata"]["resume_path"] for hit in hits], ["close.txt", "far.txt"])

    def test_invalid_dimensions_and_nonfinite_vectors_are_rejected(self):
        self.build()
        for bad in ([0], _vector(float("nan")), _vector(float("inf"))):
            with self.subTest(vector_length=len(bad)):
                with self.assertRaises(ValueError):
                    self.build(vectors=[bad])
                with self.assertRaises(ValueError):
                    self.open().search(bad, 1)

    def test_empty_index_and_limit_validation(self):
        self.build([])
        self.assertEqual(self.open().search(_vector(), 1000), [])
        for limit in (0, -1, True, 1.2):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.open().search(_vector(), limit)

    def test_duplicate_chunk_and_failed_build_leave_active_generation(self):
        first = self.build()
        with self.assertRaises(sqlite3.IntegrityError):
            self.build([_chunk(), _chunk()])
        self.assertEqual(self.open().manifest, first)
        self.assertEqual({path.name for path in self.root.iterdir()}, {first["generation_id"], "CURRENT"})
        with self.assertRaises(FileExistsError):
            self.build(rebuild=False)

    def test_activation_failure_and_rollback_preserve_visible_generations(self):
        first = self.build()
        with patch.object(vector_store.os, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                self.build([_chunk("second.txt")])
        self.assertEqual(self.open().manifest, first)
        second = self.build([_chunk("third.txt")])
        self.assertNotEqual(first["generation_id"], second["generation_id"])
        vector_store.activate_generation(self.root, first["generation_id"])
        self.assertEqual(self.open().manifest, first)

    def test_missing_or_corrupt_artifacts_are_rejected(self):
        with self.assertRaises(vector_store.IndexUnavailableError):
            self.open()
        for name in (vector_store.METADATA, vector_store.VECTORS):
            with self.subTest(artifact=name):
                generation = self.build()["generation_id"]
                (self.root / generation / name).unlink()
                with self.assertRaises(FileNotFoundError):
                    self.open()
        folder = self.root / self.build()["generation_id"]
        vectors = folder / vector_store.VECTORS
        vectors.write_bytes(b"bad!" + vectors.read_bytes()[4:])
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.open()

    def test_manifest_mismatch_is_rejected(self):
        manifest = self.build()
        path = self.root / manifest["generation_id"] / vector_store.MANIFEST
        manifest["distance_metric"] = "cosine"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.open()

    def test_sqlite_consistency_rejected_even_with_updated_checksum(self):
        manifest = self.build()
        folder = self.root / manifest["generation_id"]
        database = folder / vector_store.METADATA
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute("UPDATE chunks SET vector_id = vector_id + 1")
        manifest["sha256"][vector_store.METADATA] = hashlib.sha256(database.read_bytes()).hexdigest()
        (folder / vector_store.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "identifiers"):
            self.open()

    def test_historical_destination_guard(self):
        historical = self.root.parent / "archive"
        historical.mkdir()
        marker = historical / "sentinel"
        marker.write_text("historical", encoding="utf-8")
        with patch.object(vector_store, "HISTORICAL_INDEX", historical):
            for path in (historical, historical / "new", historical.parent):
                with self.subTest(path=path.name), self.assertRaises(ValueError):
                    vector_store.build_generation(path, [_chunk()], [_vector()], None)
            with self.assertRaises(ValueError):
                vector_store.open_vector_store(historical)
        self.assertEqual(list(historical.iterdir()), [marker])

    def test_matcher_agrees_with_equivalent_controlled_chunks(self):
        self.build([_chunk("a.txt"), _chunk("b.txt", name="Synthetic Bea")], [_vector(1), _vector(2)])
        query = "Python service with 3 years of experience"
        controlled_chunks = [
            {**_chunk("a.txt"), "relevance": 0.5},
            {**_chunk("b.txt", name="Synthetic Bea"), "relevance": 0.2},
        ]
        for chunk in controlled_chunks:
            metadata = chunk["metadata"]
            document_id = hashlib.sha256(metadata["resume_path"].encode()).hexdigest()
            chunk_id = hashlib.sha256(json.dumps([document_id, "experience", 0]).encode()).hexdigest()
            metadata.update(document_id=document_id, chunk_id=chunk_id)
        with patch.object(job_matcher, "_retrieve_chunks", return_value=controlled_chunks):
            expected = job_matcher.match_job_description(query, persist_dir=self.root)
        embedder = Mock()
        embedder.embed_query.return_value = _vector()
        with patch.object(job_matcher, "load_embeddings", return_value=(embedder, None)):
            actual = job_matcher.match_job_description(query, persist_dir=self.root)
        self.assertEqual(actual, expected)
        self.assertTrue(actual["success"])
        self.assertEqual([row["candidate_name"] for row in actual["top_matches"]], [
            "Synthetic Ada", "Synthetic Bea",
        ])
