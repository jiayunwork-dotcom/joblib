"""
==========================================================
Restricting cache reads with a SHA-256 digest allowlist
==========================================================

When a :class:`joblib.Memory` cache directory is shared with other
processes, cached ``output.pkl`` files may have been written by code you
do not trust. Because joblib deserializes cached values with ``pickle``,
loading an untrusted entry can execute arbitrary code.

The ``cache_read_guard`` parameter lets you approve every cache read based
on the raw bytes of the entry files. A typical workflow is:

1. Produce a *trusted* cache (for instance in CI or on a trusted machine).
2. Prepare an allowlist of ``(func_id, args_id, output_sha256,
   metadata_sha256)`` records by hashing the trusted ``output.pkl`` and
   ``metadata.json`` files.
3. Point a guarded :class:`~joblib.Memory` at the shared cache directory.
   Only entries whose two digests are on the allowlist are deserialized;
   everything else is treated as a cache miss and recomputed locally.

This example builds a small trusted cache, derives the allowlist from its
files, and shows rejection of a tampered entry.
"""

###############################################################################
# Prepare the digest allowlist from a trusted cache
###############################################################################
import hashlib
import json
import tempfile
from pathlib import Path

from joblib import Memory
from joblib._store_backends import FileSystemStoreBackend, _check_hex


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_digest_allowlist(cache_dir):
    """Build ``{(func_id, args_id): (output_sha256, metadata_sha256)}``.

    ``cache_dir`` is the directory passed as ``location`` to
    :class:`~joblib.Memory` (a ``pathlib.Path`` is used here, so joblib does
    not append an extra ``joblib`` component). The reconstruction of
    ``args_id`` mirrors :meth:`FileSystemStoreBackend._split_id`: the current
    tree stores the 32-hex argument hash as ``<first 3>/<remaining 29>``,
    while the legacy tree stores it as a single 32-hex directory.
    """
    backend = FileSystemStoreBackend()
    backend.configure(str(cache_dir), verbose=0)

    allowlist = {}
    for item in backend.get_items():
        item_dir = Path(item.path)
        rel_parts = item_dir.relative_to(cache_dir).parts

        if _check_hex(rel_parts[-1], 32):
            args_id = rel_parts[-1]
            func_id = "/".join(rel_parts[:-1])
        else:
            args_id = rel_parts[-2] + rel_parts[-1]
            func_id = "/".join(rel_parts[:-2])

        output_digest = sha256_file(item_dir / "output.pkl")
        metadata_digest = sha256_file(item_dir / "metadata.json")
        allowlist[(func_id, args_id)] = (output_digest, metadata_digest)

    return allowlist


class DigestAllowlistGuard:
    """Approve a read only when both digests match the trusted allowlist."""

    def __init__(self, allowlist):
        self.allowlist = allowlist
        self.checked = []

    def __call__(self, call_id, output_sha256, metadata_sha256):
        # ``call_id`` is exactly ``(func_id, args_id)``.
        self.checked.append((call_id, output_sha256, metadata_sha256))
        return self.allowlist.get(call_id) == (output_sha256, metadata_sha256)


###############################################################################
# 1. Build a trusted cache with an unguarded Memory
###############################################################################
work_dir = Path(tempfile.mkdtemp(prefix="joblib-guard-example-"))
trusted_cache_dir = work_dir / "shared_cache"

trusted_memory = Memory(location=trusted_cache_dir, verbose=0)


def expensive_compute(x):
    return x * x + 1


trusted_func = trusted_memory.cache(expensive_compute)
for value in (1, 2, 3):
    assert trusted_func(value) == value * value + 1

allowlist = prepare_digest_allowlist(trusted_cache_dir)
print(f"Prepared {len(allowlist)} trusted digest records")

###############################################################################
# 2. Use the allowlist guard against the same (potentially shared) directory
###############################################################################
guard = DigestAllowlistGuard(allowlist)
guarded_memory = Memory(
    location=trusted_cache_dir,
    backend="local",  # required by cache_read_guard
    mmap_mode=None,  # required by cache_read_guard
    verbose=0,
    cache_read_guard=guard,
)
guarded_func = guarded_memory.cache(expensive_compute)

for value in (1, 2, 3):
    # The trusted entries are approved and deserialized from disk.
    assert guarded_func.check_call_in_cache(value) is True
    assert guarded_func(value) == value * value + 1
    handle = guarded_func.call_and_shelve(value)
    assert handle.get() == value * value + 1

print(f"Approved {len(guard.checked)} guarded read rounds")

###############################################################################
# 3. Tamper with an entry written by another process: it is rejected
###############################################################################
args_id = guarded_func._get_args_id(1)
call_id = (guarded_func.func_id, args_id)
item_dir = Path(
    guarded_memory.store_backend.location,
    *guarded_memory.store_backend._split_id(call_id),
)

# Simulate an untrusted process replacing the cached output.
(item_dir / "output.pkl").write_bytes(b"not a trusted pickle payload")
(item_dir / "metadata.json").write_text(
    json.dumps({"duration": 0.0, "input_args": {"x": "1"}, "time": 0.0})
)

# check_call_in_cache reports a miss without deserializing anything.
assert guarded_func.check_call_in_cache(1) is False
print("Tampered entry rejected by check_call_in_cache")

# A regular call treats the rejection as a miss and recomputes locally.
assert guarded_func(1) == 2
print("Rejected call was recomputed locally:", guarded_func(1))

# A shelved handle re-approves the files on every .get(); the freshly
# recomputed pair is not part of the prepared allowlist, so get() raises.
handle = guarded_func.call_and_shelve(1)
try:
    handle.get()
except KeyError:
    print("Shelved handle.get() raised KeyError for the unapproved pair")
else:  # pragma: no cover
    raise AssertionError("Expected KeyError for the unapproved entry")

print("Example finished successfully; cache directory:", trusted_cache_dir)
