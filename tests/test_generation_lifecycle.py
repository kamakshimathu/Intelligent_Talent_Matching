import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest.mock import patch

import vector_store
from scripts.evaluate_m5c import fixture_chunk


class GenerationLifecycleTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.vector = [0.25] * vector_store.DIMENSIONS

    def build(self, source):
        return vector_store.build_generation(self.root, [fixture_chunk(source, 0, "Built Python services.")],
                                             [self.vector], "a" * 40)["generation_id"]

    def sources(self, store):
        return [row["metadata"]["resume_path"] for row in store.search(self.vector, 10)]

    def test_reader_can_finish_during_activation_new_readers_see_removal_and_rollback(self):
        before = self.build("retained-only.txt")
        ready, proceed = Event(), Event()

        def reader():
            opened = vector_store.open_vector_store(self.root)
            ready.set()
            if not proceed.wait(timeout=10):
                raise TimeoutError("Activation test did not release reader")
            return opened.manifest["generation_id"], self.sources(opened)

        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(reader)
            self.assertTrue(ready.wait(timeout=10))
            after = self.build("current.txt")
            self.assertEqual(self.sources(vector_store.open_vector_store(self.root)), ["current.txt"])
            proceed.set()
            self.assertEqual(task.result(timeout=10), (before, ["retained-only.txt"]))
        self.assertNotEqual(before, after)
        vector_store.activate_generation(self.root, before)
        self.assertEqual(self.sources(vector_store.open_vector_store(self.root)), ["retained-only.txt"])

    def test_concurrent_activations_validate_before_publication(self):
        first = self.build("first.txt")
        second = self.build("second.txt")
        validate = vector_store._validate
        validated = Barrier(2, timeout=10)

        def concurrent_validate(*args):
            store = validate(*args)
            validated.wait()
            return store

        def activate(generation):
            try:
                return vector_store.activate_generation(self.root, generation)["generation_id"]
            except PermissionError:
                # Windows can deny one atomic replacement while another writer owns a handle.
                return None

        with (patch.object(vector_store, "_validate", concurrent_validate),
              ThreadPoolExecutor(max_workers=2) as pool):
            published = list(pool.map(activate, (first, second)))
        selected = vector_store.open_vector_store(self.root)
        winner = selected.manifest["generation_id"]
        self.assertIn(winner, {item for item in published if item})
        self.assertEqual(self.sources(selected), ["first.txt" if winner == first else "second.txt"])

    def test_interrupted_build_and_corrupt_rollback_leave_current_intact(self):
        corrupt = self.build("old.txt")
        active = self.build("active.txt")
        with patch.object(vector_store, "_write_metadata", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.build("interrupted.txt")
        self.assertFalse(list(self.root.glob(".staging-*")))
        vectors = self.root / corrupt / vector_store.VECTORS
        vectors.write_bytes(bytes(vectors.stat().st_size))
        with self.assertRaisesRegex(ValueError, "checksum"):
            vector_store.activate_generation(self.root, corrupt)
        self.assertEqual(vector_store.open_vector_store(self.root).manifest["generation_id"], active)
