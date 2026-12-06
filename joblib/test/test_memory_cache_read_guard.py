"""Tests for the ``cache_read_guard`` parameter of :class:`joblib.Memory`.

The guard lets a ``Memory`` reuse cache entries written by other processes
while only deserializing entries whose raw ``output.pkl`` and
``metadata.json`` bytes are explicitly approved (e.g. via a digest
allowlist prepared from a trusted cache).
"""

import hashlib
import json
import logging
import os
import threading
from pathlib import Path

import pytest

import joblib
from joblib import MemorizedResult, Memory
from joblib._store_backends import _check_hex


###############################################################################
# Module-level functions (stable function identifiers across instances)
###############################################################################
def guard_add(x):
    return x + 1


def guard_double(x):
    return x * 2


def guard_counted(x, counter):
    """Function whose calls are observable through ``counter``."""
    counter[x] = counter.get(x, 0) + 1
    return counter[x]


_RACE_VALUE = 1


def race_value_func(x):
    """Return a module-global value so a concurrent writer can change it."""
    return _RACE_VALUE


###############################################################################
# Helpers implementing the "digest allowlist from a trusted cache" recipe
###############################################################################
def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def iter_trusted_cache_digests(store_backend):
    """Yield ``((func_id, args_id), output_sha256, metadata_sha256)``.

    This scans a cache produced by a trusted process and reconstructs the
    ``(func_id, args_id)`` key that the read guard receives, handling both
    the current split tree (``<args_id[:3]>/<args_id[3:]>``) and the legacy
    flat 32-hex argument directory.
    """
    location = Path(store_backend.location)
    for item in store_backend.get_items():
        item_dir = Path(item.path)
        rel_parts = item_dir.relative_to(location).parts

        if _check_hex(rel_parts[-1], 32):
            # Legacy tree: the full 32-hex args_id is the item directory.
            args_id = rel_parts[-1]
            func_parts = rel_parts[:-1]
        else:
            # Current tree: .../<args_id[:3]>/<args_id[3:]>
            args_id = rel_parts[-2] + rel_parts[-1]
            func_parts = rel_parts[:-2]

        func_id = os.path.join(*func_parts)
        output_digest = sha256_hex((item_dir / "output.pkl").read_bytes())
        metadata_digest = sha256_hex((item_dir / "metadata.json").read_bytes())
        yield (func_id, args_id), output_digest, metadata_digest


class DigestAllowlistGuard:
    """A guard approving only digest triples present in an allowlist."""

    def __init__(self, records):
        self.allowed = set(records)
        self.calls = []
        self.reject_all = False

    def __call__(self, call_id, output_sha256, metadata_sha256):
        self.calls.append((call_id, output_sha256, metadata_sha256))
        if self.reject_all:
            return False
        return (call_id, output_sha256, metadata_sha256) in self.allowed


class RecordingGuard:
    """Record guard calls and return a configurable verdict."""

    def __init__(self, verdict=True, raises=None):
        self.verdict = verdict
        self.raises = raises
        self.calls = []

    def __call__(self, call_id, output_sha256, metadata_sha256):
        self.calls.append((call_id, output_sha256, metadata_sha256))
        if self.raises is not None:
            raise self.raises
        return self.verdict


def _entry_paths(memory, call_id):
    split_id = memory.store_backend._split_id(call_id)
    item_dir = os.path.join(memory.store_backend.location, *split_id)
    return (
        os.path.join(item_dir, "output.pkl"),
        os.path.join(item_dir, "metadata.json"),
        item_dir,
    )


###############################################################################
# Construction validation
###############################################################################
class TestCacheReadGuardConstruction:
    def test_default_is_none_and_works(self, tmp_path):
        memory = Memory(location=tmp_path, verbose=0)
        assert memory.cache_read_guard is None
        assert memory.cache(guard_add)(1) == 2

    @pytest.mark.parametrize("bad_guard", [123, "not-callable", True, object()])
    def test_guard_must_be_callable(self, tmp_path, bad_guard):
        with pytest.raises(ValueError, match="cache_read_guard must be a callable"):
            Memory(location=tmp_path, verbose=0, cache_read_guard=bad_guard)

    def test_guard_requires_cache_directory(self, tmp_path):
        guard = RecordingGuard()
        with pytest.raises(ValueError, match="cache directory"):
            Memory(location=None, verbose=0, cache_read_guard=guard)
        with pytest.raises(ValueError, match="cache directory"):
            Memory(verbose=0, cache_read_guard=guard)

    @pytest.mark.parametrize("backend", ["custom", "s3", "memmap"])
    def test_guard_requires_local_backend(self, tmp_path, backend):
        with pytest.raises(ValueError, match="backend='local'"):
            Memory(
                location=tmp_path,
                backend=backend,
                verbose=0,
                cache_read_guard=RecordingGuard(),
            )

    @pytest.mark.parametrize("mmap_mode", ["r", "r+", "w+", "c"])
    def test_guard_requires_mmap_none(self, tmp_path, mmap_mode):
        with pytest.raises(ValueError, match="mmap_mode=None"):
            Memory(
                location=tmp_path,
                mmap_mode=mmap_mode,
                verbose=0,
                cache_read_guard=RecordingGuard(),
            )

    @pytest.mark.parametrize("location_type", ["path", "str"])
    def test_valid_configuration_path_and_str(self, tmp_path, location_type):
        location = tmp_path if location_type == "path" else str(tmp_path)
        guard = RecordingGuard()
        memory = Memory(
            location=location,
            backend="local",
            mmap_mode=None,
            verbose=0,
            cache_read_guard=guard,
        )
        assert memory.cache_read_guard is guard
        func = memory.cache(guard_add)
        assert func.cache_read_guard is guard
        assert func(1) == 2


###############################################################################
# Guard protocol and digest computation
###############################################################################
class TestCacheReadGuardProtocol:
    def test_guard_receives_call_id_and_raw_sha256(self, tmp_path):
        cache_dir = tmp_path / "cache"
        trusted = Memory(location=cache_dir, verbose=0)
        trusted_func = trusted.cache(guard_double)
        assert trusted_func(21) == 42

        args_id = trusted_func._get_args_id(21)
        call_id = (trusted_func.func_id, args_id)
        output_path, metadata_path, _ = _entry_paths(trusted, call_id)

        expected_output_digest = sha256_hex(Path(output_path).read_bytes())
        expected_metadata_digest = sha256_hex(Path(metadata_path).read_bytes())
        assert len(expected_output_digest) == 64
        assert expected_output_digest == expected_output_digest.lower()
        assert expected_metadata_digest == expected_metadata_digest.lower()

        guard = RecordingGuard(verdict=True)
        guarded = Memory(location=cache_dir, verbose=0, cache_read_guard=guard)
        guarded_func = guarded.cache(guard_double)

        assert guarded_func.check_call_in_cache(21) is True
        assert len(guard.calls) == 1
        sent_call_id, output_digest, metadata_digest = guard.calls[0]
        assert sent_call_id == call_id
        assert sent_call_id[0] == guarded_func.func_id
        assert sent_call_id[1] == args_id
        assert output_digest == expected_output_digest
        assert metadata_digest == expected_metadata_digest

    @pytest.mark.parametrize(
        "verdict,approved",
        [
            (True, True),
            (False, False),
            (1, False),
            (0, False),
            ("true", False),
            (None, False),
            ([True], False),
        ],
    )
    def test_only_exact_true_approves(self, tmp_path, verdict, approved):
        cache_dir = tmp_path / "cache"
        trusted = Memory(location=cache_dir, verbose=0)
        trusted_func = trusted.cache(guard_counted, ignore=["counter"])
        counter0 = {}
        assert trusted_func(1, counter0) == 1
        assert counter0 == {1: 1}

        guard = RecordingGuard(verdict=verdict)
        guarded = Memory(location=cache_dir, verbose=0, cache_read_guard=guard)
        func = guarded.cache(guard_counted, ignore=["counter"])

        assert func.check_call_in_cache(1, {}) is approved

        counter = {}
        result = func(1, counter)
        assert result == 1
        if approved:
            # Cache hit: the wrapped function was not executed.
            assert counter == {}
        else:
            # Rejection is a miss: the function is recomputed.
            assert counter == {1: 1}
        assert len(guard.calls) >= 1

    def test_guard_exception_is_rejection(self, tmp_path):
        cache_dir = tmp_path / "cache"
        trusted = Memory(location=cache_dir, verbose=0)
        trusted.cache(guard_add)(4)

        guard = RecordingGuard(raises=RuntimeError("guard service down"))
        guarded = Memory(location=cache_dir, verbose=0, cache_read_guard=guard)
        func = guarded.cache(guard_add)

        # No exception escapes and the call is treated as a miss.
        assert func.check_call_in_cache(4) is False
        assert func(4) == 5
        assert len(guard.calls) == 2

    @pytest.mark.parametrize(
        "what",
        [
            "missing_output",
            "missing_metadata",
            "bad_metadata_json",
            "metadata_array",
            "metadata_string",
            "metadata_null",
            "garbage_output_allowlisted",
        ],
    )
    def test_unreadable_or_malformed_entries_are_rejected(self, tmp_path, caplog, what):
        cache_dir = tmp_path / "cache"
        trusted = Memory(location=cache_dir, verbose=0)
        func0 = trusted.cache(guard_add)
        assert func0(10) == 11
        call_id = (func0.func_id, func0._get_args_id(10))
        output_path, metadata_path, _ = _entry_paths(trusted, call_id)

        if what == "missing_output":
            os.remove(output_path)
        elif what == "missing_metadata":
            os.remove(metadata_path)
        elif what == "bad_metadata_json":
            Path(metadata_path).write_bytes(b"{not valid json")
        elif what == "metadata_array":
            Path(metadata_path).write_bytes(json.dumps([1, 2, 3]).encode())
        elif what == "metadata_string":
            Path(metadata_path).write_bytes(json.dumps("a string").encode())
        elif what == "metadata_null":
            Path(metadata_path).write_bytes(b"null")
        elif what == "garbage_output_allowlisted":
            # Guard approves everything, but the output bytes are garbage.
            Path(output_path).write_bytes(b"garbage-not-a-pickle")

        guard = RecordingGuard(verdict=True)
        guarded = Memory(location=cache_dir, verbose=0, cache_read_guard=guard)
        func = guarded.cache(guard_add)

        if what == "garbage_output_allowlisted":
            # The approved bytes fail to deserialize: the regular call falls
            # back to recomputation and logs the loading failure instead of
            # raising.
            caplog.set_level(logging.WARNING, logger="joblib")
            assert func(10) == 11
            assert any(
                "Exception while loading results" in record.message
                for record in caplog.records
            )
            return

        assert func.check_call_in_cache(10) is False
        # The entry is not deleted by a guard rejection.
        assert os.path.exists(output_path) if what != "missing_output" else True
        assert os.path.exists(metadata_path) if what != "missing_metadata" else True

    def test_rejection_does_not_delete_entry(self, tmp_path):
        cache_dir = tmp_path / "cache"
        trusted = Memory(location=cache_dir, verbose=0)
        func0 = trusted.cache(guard_double)
        func0(7)

        guard = DigestAllowlistGuard([])  # empty allowlist rejects everything
        guarded = Memory(location=cache_dir, verbose=0, cache_read_guard=guard)
        func = guarded.cache(guard_double)

        call_id = (func.func_id, func._get_args_id(7))
        output_path, metadata_path, _ = _entry_paths(guarded, call_id)
        output_before = Path(output_path).read_bytes()
        metadata_before = Path(metadata_path).read_bytes()

        assert func.check_call_in_cache(7) is False
        assert Path(output_path).read_bytes() == output_before
        assert Path(metadata_path).read_bytes() == metadata_before
        assert len(guarded.store_backend.get_items()) == 1


###############################################################################
# Integration with cache_validation_callback
###############################################################################
class TestGuardAndValidationCallback:
    def test_callback_called_only_after_guard_approval(self, tmp_path):
        cache_dir = tmp_path / "cache"
        trusted = Memory(location=cache_dir, verbose=0)
        trusted_func = trusted.cache(guard_add)
        trusted_func(3)
        call_id = (trusted_func.func_id, trusted_func._get_args_id(3))
        _, metadata_path, _ = _entry_paths(trusted, call_id)
        expected_metadata = json.loads(Path(metadata_path).read_bytes())

        seen_metadata = []

        def validation_callback(metadata):
            seen_metadata.append(metadata)
            return True

        guard = RecordingGuard(verdict=True)
        guarded = Memory(location=cache_dir, verbose=0, cache_read_guard=guard)
        func = guarded.cache(guard_add, cache_validation_callback=validation_callback)

        assert func.check_call_in_cache(3) is True
        assert len(seen_metadata) == 1
        assert seen_metadata[0] == expected_metadata
        assert seen_metadata[0]["input_args"] == {"x": "3"}

    def test_callback_not_called_when_guard_rejects(self, tmp_path):
        cache_dir = tmp_path / "cache"
        Memory(location=cache_dir, verbose=0).cache(guard_add)(3)

        def fail_if_called(metadata):
            raise AssertionError("validation callback must not run on guard reject")

        guard = RecordingGuard(verdict=False)
        guarded = Memory(location=cache_dir, verbose=0, cache_read_guard=guard)
        func = guarded.cache(guard_add, cache_validation_callback=fail_if_called)
        assert func.check_call_in_cache(3) is False
        assert func(3) == 4

    def test_validation_callback_rejection_still_clears_entry(self, tmp_path):
        cache_dir = tmp_path / "cache"
        Memory(location=cache_dir, verbose=0).cache(guard_add)(3)

        def reject_metadata(metadata):
            return False

        guard = RecordingGuard(verdict=True)
        guarded = Memory(location=cache_dir, verbose=0, cache_read_guard=guard)
        func = guarded.cache(guard_add, cache_validation_callback=reject_metadata)

        assert func.check_call_in_cache(3) is False
        # Historical behavior: a failing validation callback clears the item.
        assert not guarded.store_backend.contains_item(
            (func.func_id, func._get_args_id(3))
        )


###############################################################################
# check_call_in_cache and call_and_shelve laziness
###############################################################################
class TestGuardLazyEntryPoints:
    def test_check_call_in_cache_returns_bool_and_does_not_load(
        self, tmp_path, monkeypatch
    ):
        cache_dir = tmp_path / "cache"
        Memory(location=cache_dir, verbose=0).cache(guard_add)(1)

        load_calls = []
        real_load = joblib.numpy_pickle.load

        def spy_load(*args, **kwargs):
            load_calls.append(args)
            return real_load(*args, **kwargs)

        monkeypatch.setattr(joblib.numpy_pickle, "load", spy_load)

        guard = RecordingGuard(verdict=True)
        func = Memory(location=cache_dir, verbose=0, cache_read_guard=guard).cache(
            guard_add
        )

        result = func.check_call_in_cache(1)
        assert isinstance(result, bool)
        assert result is True
        assert load_calls == []

        # A rejecting guard is also a bool and never deserializes.
        guard.verdict = False
        assert isinstance(func.check_call_in_cache(1), bool)
        assert func.check_call_in_cache(1) is False
        assert load_calls == []

    def test_call_and_shelve_does_not_deserialize_but_get_approves(
        self, tmp_path, monkeypatch
    ):
        cache_dir = tmp_path / "cache"
        Memory(location=cache_dir, verbose=0).cache(guard_add)(5)

        load_calls = []
        real_load = joblib.numpy_pickle.load

        def spy_load(*args, **kwargs):
            load_calls.append(args)
            return real_load(*args, **kwargs)

        monkeypatch.setattr(joblib.numpy_pickle, "load", spy_load)

        guard = RecordingGuard(verdict=True)
        func = Memory(location=cache_dir, verbose=0, cache_read_guard=guard).cache(
            guard_add
        )

        handle = func.call_and_shelve(5)
        assert isinstance(handle, MemorizedResult)
        assert load_calls == []  # call_and_shelve must not deserialize
        guard_calls_during_shelve = len(guard.calls)
        assert guard_calls_during_shelve == 1

        assert handle.get() == 6
        assert len(load_calls) == 1  # .get() deserializes the approved bytes

        # Every subsequent .get() re-reads and re-approves the current files.
        assert handle.get() == 6
        assert len(load_calls) == 2
        assert len(guard.calls) == guard_calls_during_shelve + 2

    def test_handle_get_reapproval_switch_and_tamper(self, tmp_path):
        cache_dir = tmp_path / "cache"
        trusted = Memory(location=cache_dir, verbose=0)
        trusted_func = trusted.cache(guard_double)
        trusted_func(2)

        records = list(iter_trusted_cache_digests(trusted.store_backend))
        guard = DigestAllowlistGuard(records)
        func = Memory(location=cache_dir, verbose=0, cache_read_guard=guard).cache(
            guard_double
        )

        handle = func.call_and_shelve(2)
        assert handle.get() == 4
        assert handle.get() == 4
        assert len(guard.calls) == 3  # one for call_and_shelve + two gets

        # The allowlist stops approving: the next get() must raise KeyError.
        guard.reject_all = True
        with pytest.raises(KeyError):
            handle.get()
        assert len(guard.calls) == 4

        # Tampering with the output file changes its digest: KeyError.
        guard.reject_all = False
        call_id = (func.func_id, func._get_args_id(2))
        output_path, _, _ = _entry_paths(func, call_id)
        Path(output_path).write_bytes(Path(output_path).read_bytes() + b"x")
        with pytest.raises(KeyError):
            handle.get()

    def test_handle_get_raises_keyerror_when_entry_missing(self, tmp_path):
        cache_dir = tmp_path / "cache"
        func = Memory(
            location=cache_dir, verbose=0, cache_read_guard=RecordingGuard(verdict=True)
        ).cache(guard_add)
        handle = func.call_and_shelve(1)  # miss: computes and shelves
        assert handle.get() == 2

        handle.clear()
        with pytest.raises(KeyError):
            handle.get()


###############################################################################
# End-to-end digest allowlist workflow
###############################################################################
class TestDigestAllowlistWorkflow:
    def test_prepare_allowlist_from_trusted_cache(self, tmp_path):
        trusted_dir = tmp_path / "trusted_cache"
        trusted = Memory(location=trusted_dir, verbose=0)

        @trusted.cache
        def trusted_compute(x):
            return x * 3 + 1

        for value in (0, 1, 2):
            assert trusted_compute(value) == value * 3 + 1

        # Prepare the digest allowlist from the trusted cache.
        records = list(iter_trusted_cache_digests(trusted.store_backend))
        assert len(records) == 3
        allowlist = DigestAllowlistGuard(records)

        # A guarded Memory reusing the same directory only accepts the
        # trusted pairs.
        guarded = Memory(location=trusted_dir, verbose=0, cache_read_guard=allowlist)
        guarded_func = guarded.cache(trusted_compute)

        for value in (0, 1, 2):
            assert guarded_func.check_call_in_cache(value) is True
            assert guarded_func(value) == value * 3 + 1
            handle = guarded_func.call_and_shelve(value)
            assert handle.get() == value * 3 + 1

        # Every accepted read used a digest triple from the allowlist.
        assert allowlist.calls
        for call_id, out_h, meta_h in allowlist.calls:
            assert (call_id, out_h, meta_h) in allowlist.allowed

    def test_allowlist_rejects_untrusted_writer_content(self, tmp_path):
        shared_dir = tmp_path / "shared_cache"
        trusted = Memory(location=shared_dir, verbose=0)
        trusted_func = trusted.cache(guard_add)
        trusted_func(1)

        records = list(iter_trusted_cache_digests(trusted.store_backend))
        guard = DigestAllowlistGuard(records)
        guarded = Memory(location=shared_dir, verbose=0, cache_read_guard=guard)
        guarded_func = guarded.cache(guard_add)
        assert guarded_func(1) == 2

        # Another (untrusted) instance overwrites the entry with different
        # bytes via a forced .call().
        untrusted = Memory(location=shared_dir, verbose=0)
        untrusted_func = untrusted.cache(guard_double)
        untrusted_func.call(1)  # writes output for args hash of (1,)

        # guard_add's args hash for (1,) differs from guard_double's, so
        # overwrite guard_add's exact entry directly instead:
        call_id = (guarded_func.func_id, guarded_func._get_args_id(1))
        output_path, metadata_path, _ = _entry_paths(guarded, call_id)
        Path(output_path).write_bytes(b"untrusted payload")
        Path(metadata_path).write_bytes(
            json.dumps({"duration": 0.0, "input_args": {"x": "1"}, "time": 0.0}).encode(
                "utf-8"
            )
        )

        assert guarded_func.check_call_in_cache(1) is False
        with pytest.raises(KeyError):
            guarded_func.call_and_shelve(1).get()


###############################################################################
# Compression and direct MemorizedFunc usage
###############################################################################
class TestGuardWithFormatsAndDirectAPI:
    def test_guard_with_compressed_cache(self, tmp_path):
        cache_dir = tmp_path / "compressed"
        guard = RecordingGuard(verdict=True)
        memory = Memory(
            location=cache_dir, compress=3, verbose=0, cache_read_guard=guard
        )
        func = memory.cache(guard_double)
        assert func(10) == 20
        assert func(10) == 20
        assert len(guard.calls) == 1
        call_id = (func.func_id, func._get_args_id(10))
        output_path, _, _ = _entry_paths(memory, call_id)
        # The digest covers the raw (compressed) file bytes.
        assert guard.calls[0][1] == sha256_hex(Path(output_path).read_bytes())

    def test_guard_with_numpy_array(self, tmp_path):
        np = pytest.importorskip("numpy")
        cache_dir = tmp_path / "numpy"
        guard = RecordingGuard(verdict=True)
        memory = Memory(location=cache_dir, verbose=0, cache_read_guard=guard)

        @memory.cache
        def make_array():
            return np.arange(6).reshape(2, 3)

        expected = make_array()
        result = make_array()
        assert np.array_equal(result, expected)
        handle = make_array.call_and_shelve()
        assert np.array_equal(handle.get(), expected)

    def test_direct_memorized_func_with_guard(self, tmp_path):
        from joblib.memory import MemorizedFunc

        cache_dir = tmp_path / "direct"
        seed = MemorizedFunc(guard_add, str(cache_dir), verbose=0)
        assert seed(2) == 3

        guard = RecordingGuard(verdict=True)
        func = MemorizedFunc(
            guard_add, str(cache_dir), verbose=0, cache_read_guard=guard
        )
        assert func.check_call_in_cache(2) is True
        assert func(2) == 3
        assert isinstance(func.call_and_shelve(2), MemorizedResult)


###############################################################################
# Race / TOCTOU: guard waiting must not block a concurrent writer and the
# approved round's bytes must be used.
###############################################################################
class TestGuardConcurrency:
    def test_concurrent_call_writes_while_guard_waits(self, tmp_path):
        cache_dir = tmp_path / "race"

        # Populate a trusted entry with value 1.
        global _RACE_VALUE
        _RACE_VALUE = 1
        try:
            trusted = Memory(location=cache_dir, verbose=0)
            trusted_func = trusted.cache(race_value_func)
            assert trusted_func(1) == 1

            call_id = (trusted_func.func_id, trusted_func._get_args_id(1))
            old_output_path, _, _ = _entry_paths(trusted, call_id)
            old_output_digest = sha256_hex(Path(old_output_path).read_bytes())

            guard_entered = threading.Event()
            release_guard = threading.Event()
            writer_done = threading.Event()
            writer_error = []
            guard_hashes = []

            def blocking_guard(call_id_, output_sha256, metadata_sha256):
                guard_hashes.append((output_sha256, metadata_sha256))
                guard_entered.set()
                if not release_guard.wait(timeout=15):
                    raise RuntimeError("timed out waiting to release guard")
                return True

            def concurrent_writer():
                try:
                    if not guard_entered.wait(timeout=15):
                        raise RuntimeError("guard did not enter")
                    # The guard has already snapshotted the old pair; now
                    # another instance rewrites the same entry.
                    global _RACE_VALUE
                    _RACE_VALUE = 2
                    other = Memory(location=cache_dir, verbose=0)
                    other_func = other.cache(race_value_func)
                    output, _ = other_func.call(1)
                    assert output == 2
                except BaseException as exc:  # pragma: no cover - failure path
                    writer_error.append(exc)
                finally:
                    writer_done.set()

            writer_thread = threading.Thread(target=concurrent_writer)
            writer_thread.start()

            guarded = Memory(
                location=cache_dir, verbose=0, cache_read_guard=blocking_guard
            )
            guarded_func = guarded.cache(race_value_func)
            result_holder = {}

            def guarded_call():
                result_holder["value"] = guarded_func(1)

            call_thread = threading.Thread(target=guarded_call)
            call_thread.start()

            assert guard_entered.wait(timeout=15)
            assert writer_done.wait(timeout=15)
            assert not writer_error, writer_error

            # Release the guard after the concurrent write completed.
            release_guard.set()
            call_thread.join(timeout=15)
            writer_thread.join(timeout=15)
            assert not call_thread.is_alive()
            assert not writer_thread.is_alive()

            # The guard was asked about the OLD pair read before the write.
            assert guard_hashes[0][0] == old_output_digest
            # The call deserialized exactly the approved old bytes.
            assert result_holder["value"] == 1

            # A later round reads the new pair and approves it anew.
            assert guarded_func(1) == 2
        finally:
            _RACE_VALUE = 1
