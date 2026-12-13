import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock, patch

import job_matcher
import vector_store as backend
from matching_agent import MatchingAgent

REVISION = "a" * 40
SECOND = "b" * 40
CONFIG = backend._EmbeddingConfig(backend.MODEL, REVISION)


def synthetic_chunk(name):
    return {"text": "Built Python services.", "metadata": {
        "resume_path": f"{name}.txt", "section": "experience", "chunk_index": 0,
        "candidate_name": name, "experience_years": 0, "skills": "Python",
    }}


def vector():
    return [0.25] * backend.DIMENSIONS


def fake_encoder(config):
    return Mock(embed_query=Mock(side_effect=lambda text: vector())), config.revision or REVISION


class QueryEncoderCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = backend._QueryEncoderCache()
        self.construct = Mock(side_effect=fake_encoder)

    def test_reuses_compatible_encoder_and_embeds_every_query(self):
        encoder, _ = self.cache.get(CONFIG, self.construct)
        again, _ = self.cache.get(CONFIG, self.construct)
        self.assertIs(encoder, again)
        encoder.embed_query("Python")
        again.embed_query("Python")
        self.construct.assert_called_once_with(CONFIG)
        self.assertEqual(encoder._encoder.embed_query.call_count, 2)

    def test_configuration_fields_separate_resources_and_replacement_evicts_old_entry(self):
        for patch_values in ({"model": "synthetic-other"}, {"revision": SECOND}, {"device": "other"},
                             {"normalize_embeddings": True}):
            with self.subTest(config=patch_values):
                cache = backend._QueryEncoderCache()
                original, _ = cache.get(CONFIG, self.construct)
                other, _ = cache.get(replace(CONFIG, **patch_values), self.construct)
                again, _ = cache.get(CONFIG, self.construct)
                self.assertIsNot(original, other)
                self.assertIsNot(original, again)
                self.assertIs(again, cache.get(CONFIG, self.construct)[0])
        self.assertEqual(self.construct.call_count, 12)

    def test_unpinned_manifest_resolves_each_time_without_replacing_pinned_entry(self):
        original, _ = self.cache.get(CONFIG, self.construct)
        unpinned = replace(CONFIG, revision=None)
        one, _ = self.cache.get(unpinned, self.construct)
        two, _ = self.cache.get(unpinned, self.construct)
        self.assertIsNot(one, two)
        self.assertIs(original, self.cache.get(CONFIG, self.construct)[0])
        self.assertEqual(self.construct.call_count, 3)

    def test_uncached_loader_can_resolve_a_local_ref_and_query_cache_checks_exact_revision(self):
        snapshot_download = Mock(return_value=REVISION)
        embeddings = Mock()
        modules = {"huggingface_hub": SimpleNamespace(snapshot_download=snapshot_download),
                   "langchain_huggingface": SimpleNamespace(HuggingFaceEmbeddings=embeddings)}
        with patch.dict(sys.modules, modules):
            self.assertEqual(backend.load_embeddings("local-ref"), (embeddings.return_value, REVISION))
        snapshot_download.assert_called_once_with(
            backend.MODEL,
            revision="local-ref",
            local_files_only=True,
            allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
        )
        loader = Mock(side_effect=[(embeddings.return_value, SECOND), fake_encoder(CONFIG)])
        with self.assertRaisesRegex(ValueError, "revision differs"):
            self.cache.get(CONFIG, loader)
        self.assertEqual(self.cache.get(CONFIG, loader)[1], REVISION)
        self.assertEqual(loader.call_count, 2)

    def test_concurrent_first_use_publishes_one_initialized_encoder(self):
        barrier = Barrier(6, timeout=5)
        started, release = Event(), Event()

        def construct(config):
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("The test did not release initialization")
            return fake_encoder(config)

        factory = Mock(side_effect=construct)

        def get():
            barrier.wait()
            return self.cache.get(CONFIG, factory)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(get) for _ in range(6)]
            self.assertTrue(started.wait(timeout=5))
            release.set()
            instances = [task.result(timeout=5)[0] for task in futures]
        factory.assert_called_once_with(CONFIG)
        self.assertTrue(all(instance is instances[0] for instance in instances))

    def test_failed_initialization_can_retry_without_returning_an_incompatible_resource(self):
        original, _ = self.cache.get(CONFIG, self.construct)
        next_config = replace(CONFIG, revision=SECOND)
        failing = Mock(side_effect=[RuntimeError("synthetic load failure"), fake_encoder(next_config)])
        with self.assertRaisesRegex(RuntimeError, "synthetic load failure"):
            self.cache.get(next_config, failing)
        self.assertIs(original, self.cache.get(CONFIG, self.construct)[0])
        replacement, revision = self.cache.get(next_config, failing)
        self.assertEqual(revision, SECOND)
        self.assertIsNot(replacement, original)
        self.assertIs(replacement, self.cache.get(next_config, failing)[0])
        self.assertEqual(failing.call_count, 2)

    def test_inference_is_serialized_across_old_and_current_handles(self):
        guard = Lock()
        active, maximum = 0, 0

        def infer(text):
            nonlocal active, maximum
            with guard:
                active += 1
                maximum = max(maximum, active)
            sleep(0.01)
            with guard:
                active -= 1
            return text

        def construct(config):
            return Mock(embed_query=Mock(side_effect=infer)), config.revision

        one, _ = self.cache.get(CONFIG, construct)
        two, _ = self.cache.get(replace(CONFIG, revision=SECOND), construct)
        barrier = Barrier(6, timeout=5)

        def embed(i):
            barrier.wait()
            return (one if i % 2 else two).embed_query(str(i))

        with ThreadPoolExecutor(max_workers=6) as pool:
            self.assertEqual(list(pool.map(embed, range(6))), list(map(str, range(6))))
        self.assertEqual(maximum, 1)

    def test_inference_failure_invalidates_only_its_entry_and_next_request_rebuilds(self):
        bad = Mock(embed_query=Mock(side_effect=RuntimeError("synthetic inference failure")))
        good, _ = fake_encoder(CONFIG)
        factory = Mock(side_effect=[(bad, REVISION), (good, REVISION)])
        first, _ = self.cache.get(CONFIG, factory)
        with self.assertRaises(RuntimeError):
            first.embed_query("Python")
        rebuilt, _ = self.cache.get(CONFIG, factory)
        self.assertIsNot(first, rebuilt)
        self.assertEqual(rebuilt.embed_query("Python"), vector())
        self.assertEqual(factory.call_count, 2)


class RetrievalResourceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        cache_patch = patch.object(backend, "_QUERY_ENCODERS", backend._QueryEncoderCache())
        self.addCleanup(cache_patch.stop)
        cache_patch.start()
        load_patch = patch.object(backend, "_construct_embeddings", side_effect=fake_encoder)
        self.addCleanup(load_patch.stop)
        self.construct = load_patch.start()
        self.first = backend.build_generation(self.root, [synthetic_chunk("Synthetic First")], [vector()], REVISION)

    def search(self):
        return job_matcher.match_job_description("Python required.", persist_dir=str(self.root))

    def test_activation_and_rollback_use_current_generation_and_matching_encoder_revision(self):
        original = self.search()
        self.assertEqual(original, self.search())
        backend.build_generation(self.root, [synthetic_chunk("Synthetic Second")], [vector()], SECOND)
        self.assertEqual(self.search()["top_matches"][0]["candidate_name"], "Synthetic Second")
        backend.activate_generation(self.root, self.first["generation_id"])
        self.assertEqual(self.search(), original)
        self.assertEqual([call.args[0].revision for call in self.construct.call_args_list],
                         [REVISION, SECOND, REVISION])

    def test_reopening_detects_same_generation_replacement_before_using_reused_encoder(self):
        original = self.search()
        old_snapshot = backend.open_vector_store(self.root)
        directory = self.root / self.first["generation_id"]
        vectors = directory / backend.VECTORS
        saved = vectors.read_bytes()
        replacement = directory / "replacement.tmp"
        replacement.write_bytes(bytes(len(saved)))
        replacement.replace(vectors)
        self.assertTrue(old_snapshot.search(vector(), 1))
        failure = self.search()
        self.assertEqual(failure["error"]["code"], "retrieval_failure")
        self.assertFalse(failure["top_matches"])
        vectors.write_bytes(saved)
        self.assertEqual(self.search(), original)
        self.construct.assert_called_once_with(CONFIG)

    def test_agents_share_encoder_without_sharing_conversation_state(self):
        first, second = MatchingAgent(), MatchingAgent()
        untouched = second.initial_state()
        with patch.object(job_matcher, "_load_vector_store", side_effect=lambda _: backend.open_vector_store(self.root)):
            a = first.invoke("Python required.")
            b = second.invoke("AWS required.", untouched)
        self.assertEqual(untouched["messages"], [])
        self.assertNotEqual(a["requirements"], b["requirements"])
        self.assertNotEqual(a["candidate_ranking"]["groups"], b["candidate_ranking"]["groups"])
        self.construct.assert_called_once_with(CONFIG)
