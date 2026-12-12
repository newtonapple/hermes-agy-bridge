"""SessionStore: durable, private, corruption-tolerant session mapping."""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from agy_bridge_plugin.runtime.session_store import SessionRecord, SessionStore


@contextmanager
def _hermes_home(root: Path):
    previous = os.environ.get("HERMES_HOME")
    os.environ["HERMES_HOME"] = str(root)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = previous


class SessionStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.store = SessionStore(self.root)

    def test_round_trip_save_and_load(self) -> None:
        record = SessionRecord(
            native_session_id="sess-1",
            model="gemini-4-neon",
            thinking="high",
            mode="default",
            compaction_fingerprint="fp-1",
            created_at=100.0,
            last_turn_at=250.5,
        )
        self.assertIsNone(self.store.load("default", "conv-1"))
        self.store.save("default", "conv-1", record)
        self.assertEqual(self.store.load("default", "conv-1"), record)
        # Other profiles and keys stay isolated.
        self.assertIsNone(self.store.load("other", "conv-1"))
        self.assertIsNone(self.store.load("default", "conv-2"))
        # A valid document never triggers quarantine.
        self.assertEqual(self._quarantined(), [])

    def test_update_preserves_created_at_when_caller_passes_zero(self) -> None:
        self.store.save("p", "k", SessionRecord("sess-1", created_at=100.0, last_turn_at=100.0))
        self.store.save(
            "p",
            "k",
            SessionRecord("sess-1", model="gemini-3.8-flash", created_at=0.0, last_turn_at=300.0),
        )
        loaded = self.store.load("p", "k")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.created_at, 100.0)
        self.assertEqual(loaded.model, "gemini-3.8-flash")
        self.assertEqual(loaded.last_turn_at, 300.0)

    def test_first_save_stamps_created_at_when_zero(self) -> None:
        self.store.save("p", "k", SessionRecord("sess-1"))
        loaded = self.store.load("p", "k")
        self.assertIsNotNone(loaded)
        self.assertGreater(loaded.created_at, 0.0)

    def test_delete_removes_the_entry(self) -> None:
        self.store.save("p", "k", SessionRecord("sess-1", created_at=1.0))
        self.store.delete("p", "k")
        self.assertIsNone(self.store.load("p", "k"))
        self.store.delete("p", "never-saved")  # no-op, must not raise

    def test_corrupt_json_is_quarantined_and_load_never_raises(self) -> None:
        (self.root / "sessions.json").write_text("{ this is not json", encoding="utf-8")
        self.assertIsNone(self.store.load("p", "k"))
        quarantined = self._quarantined()
        self.assertEqual(len(quarantined), 1)
        self.assertTrue(quarantined[0].startswith("sessions.json.corrupt-"))
        self.assertFalse((self.root / "sessions.json").exists())
        # The store behaves as empty afterwards and accepts fresh writes.
        self.store.save("p", "k", SessionRecord("sess-1", created_at=5.0))
        self.assertEqual(self.store.load("p", "k").native_session_id, "sess-1")

    def test_wrong_shape_json_is_quarantined(self) -> None:
        (self.root / "sessions.json").write_text('["not", "a document"]', encoding="utf-8")
        self.assertIsNone(self.store.load("p", "k"))
        self.assertEqual(len(self._quarantined()), 1)

    def test_file_is_mode_0600_and_atomic_write_leaves_no_temp_files(self) -> None:
        self.store.save("p", "k", SessionRecord("sess-1", created_at=1.0))
        path = self.root / "sessions.json"
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        self.store.save("p", "k", SessionRecord("sess-1", last_turn_at=2.0))
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        self.assertEqual([entry.name for entry in self.root.iterdir()], ["sessions.json"])

    def test_raw_conversation_key_is_never_stored(self) -> None:
        secret_key = "conv-key-DO-NOT-LEAK-9f3a7c"
        self.store.save("prof", secret_key, SessionRecord("sess-1", created_at=1.0))
        text = (self.root / "sessions.json").read_text(encoding="utf-8")
        self.assertNotIn(secret_key, text)
        expected = hashlib.sha256(("prof" + "\0" + secret_key).encode("utf-8")).hexdigest()
        self.assertIn(expected, text)
        self.assertEqual(self.store.load("prof", secret_key).native_session_id, "sess-1")

    def test_concurrent_saves_do_not_interleave(self) -> None:
        def worker(index: int) -> None:
            SessionStore(self.root).save(
                "p", f"key-{index}", SessionRecord(f"sess-{index}", created_at=float(index))
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(24)))
        fresh = SessionStore(self.root)
        for index in range(24):
            record = fresh.load("p", f"key-{index}")
            self.assertIsNotNone(record, f"key-{index} was lost")
            self.assertEqual(record.native_session_id, f"sess-{index}")

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root can read any directory")
    def test_load_survives_an_unreadable_root_without_raising(self) -> None:
        # Python 3.11 re-raises PermissionError from Path.exists() on an
        # unreadable parent; quarantine must swallow it so load never raises.
        (self.root / "sessions.json").write_text("{}", encoding="utf-8")
        os.chmod(self.root, 0o000)
        self.addCleanup(os.chmod, self.root, 0o700)
        self.assertIsNone(self.store.load("p", "k"))

    def test_default_root_is_the_plugin_cache_dir(self) -> None:
        with _hermes_home(self.root):
            store = SessionStore()
            store.save("p", "k", SessionRecord("sess-1", created_at=1.0))
        self.assertTrue((self.root / "cache" / "agy-bridge" / "sessions.json").is_file())

    def _quarantined(self) -> list[str]:
        return sorted(entry.name for entry in self.root.iterdir() if ".corrupt-" in entry.name)


if __name__ == "__main__":
    unittest.main()