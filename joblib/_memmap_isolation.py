"""Per-task private copies of memmap-backed arrays for ``Parallel``.

When ``Parallel(isolate_memmap=True)`` is used, every ``numpy.memmap``
(and every ``numpy.ndarray`` view backed by one) found in the positional
and keyword arguments of a ``delayed`` task is snapshotted into a private
file at the moment the task is pulled out of the user's iterable in the
parent process. Workers open the private copy instead of the original
mapping, so the in-place edits of one job stay invisible to the parent
process, the source file and every other job.
"""
# Copyright: 2026, joblib developers
# License: BSD 3 clause

import os
import stat
import weakref
from pickle import HIGHEST_PROTOCOL, dumps, loads
from uuid import uuid4

try:
    import numpy as np
except ImportError:
    np = None

from ._memmapping_reducer import (
    FOLDER_PERMISSIONS,
    _get_backing_memmap,
)
from .backports import make_memmap
from .externals.loky.backend import resource_tracker

# In workers, references every private mapping opened for an isolated
# task. It is used to tell isolated arrays apart from regular
# memmap-backed arrays in the backward reducer, and is weak on purpose:
# its entries (and their filenames) disappear once the mappings created
# for a completed job are garbage collected, so long-lived workers do
# not accumulate state as they process more jobs. numpy arrays are not
# hashable, hence the id-based weak map.
_ISOLATED_MEMMAP_REFS = {}

# In workers, caches the single mapping opened per private file so that
# every placeholder reconstructing a view of the same isolated mapping
# builds on top of the very same memmap object (and thus the same
# mmap buffer). The values are plain weak references: holding the
# memmaps strongly here would prevent them from ever being collected and
# would leak one private mapping per completed job in long-lived workers.
# Entries are removed once the mapping is garbage collected.
_OPEN_ISOLATED_MEMMAPS = {}


def _is_isolated_memmap(memmap):
    """Return True if ``memmap`` backs a private isolated task file."""
    entry = _ISOLATED_MEMMAP_REFS.get(id(memmap))
    return entry is not None and entry() is memmap


class _IsolatedMemmapBase:
    """Pickleable token materializing a private mapping as an in-memory array.

    All the views of a given isolated mapping found in the same result
    reduce to the same token: the pickler memoizes it, so the parent
    process reconstructs a single base array and every view shares its
    memory. The reconstructed object is a regular in-memory array and
    therefore does not depend on the private memmap file anymore.
    """

    def __init__(self, base_memmap):
        # Keep the whole private file span, including any leading padding
        # preserved from the source mapping, so that views with negative
        # strides can address bytes before their first logical element.
        self.base_array = np.asarray(base_memmap)

    def __reduce__(self):
        # Serialize the base with the plain ndarray reducer instead of the
        # memmapping one, so the reconstructed array lives in regular memory
        # and is detached from the backing file. The pickler memoizes the
        # token itself, hence the payload is only written once per result.
        return (
            loads,
            (dumps(np.asarray(self.base_array), protocol=HIGHEST_PROTOCOL),),
        )


def _rebuild_isolated_view(token, dtype, shape, offset, strides, writeable):
    """Rebuild an in-memory view on an isolated mapping's base array."""
    view = np.ndarray(
        shape=shape,
        dtype=dtype,
        buffer=token,
        offset=offset,
        strides=strides,
    )
    view.flags.writeable = writeable
    return view


def _rebuild_isolated_memmap(filename, n_bytes):
    """Open, in a worker, the private file backing an isolated mapping.

    The mapping is opened once per private file and cached: all the views
    of a same isolated mapping then share a single mmap buffer, which is
    what lets them observe each other's writes inside a job. Only weak
    references are retained, so the mappings are released as soon as a job
    is done instead of accumulating in long-lived workers.
    """
    ref = _OPEN_ISOLATED_MEMMAPS.get(filename)
    if ref is not None:
        memmap = ref()
        if memmap is not None:
            return memmap
        del _OPEN_ISOLATED_MEMMAPS[filename]

    memmap = make_memmap(
        filename,
        dtype=np.uint8,
        shape=(n_bytes,),
        mode="r+",
        offset=0,
        order="C",
    )

    memmap_id = id(memmap)

    def _on_memmap_destroyed(_):
        # Do not close over ``memmap`` itself: a strong reference in the
        # finalizer cell would keep every private mapping alive forever.
        _ISOLATED_MEMMAP_REFS.pop(memmap_id, None)
        _OPEN_ISOLATED_MEMMAPS.pop(filename, None)

    memmap_ref = weakref.ref(memmap, _on_memmap_destroyed)
    _ISOLATED_MEMMAP_REFS[memmap_id] = memmap_ref
    _OPEN_ISOLATED_MEMMAPS[filename] = memmap_ref
    return memmap


def _rebuild_isolated_placeholder(
    filename, n_bytes, dtype, shape, strides, offset, writeable
):
    """Open the private mapping and rebuild the protected array view."""
    memmap = _rebuild_isolated_memmap(filename, n_bytes)
    view = np.ndarray(
        shape=shape,
        dtype=dtype,
        buffer=memmap,
        offset=offset,
        strides=strides,
    )
    view.flags.writeable = writeable
    return view


class _IsolatedMemmapPlaceholder:
    """Pickleable stand-in for a memmap-backed array in a task's arguments.

    Instances are created in the parent process, one per protected array,
    and hold the location of the private snapshot as well as everything
    needed to reconstruct the original view (dtype, shape, strides and
    writable flag) in the worker.
    """

    def __init__(self, filename, n_bytes, dtype, shape, strides, offset, writeable):
        self.filename = filename
        self.n_bytes = n_bytes
        self.dtype = dtype
        self.shape = shape
        self.strides = strides
        self.offset = offset
        self.writeable = writeable

    def __reduce__(self):
        return (
            _rebuild_isolated_placeholder,
            (
                self.filename,
                self.n_bytes,
                self.dtype,
                self.shape,
                self.strides,
                self.offset,
                self.writeable,
            ),
        )


class IsolatedArrayBackwardReducer:
    """Backward reducer aware of the private isolated memmap files.

    A single instance is shared by all the workers of an executor. While a
    result is being pickled, every view of a same isolated mapping reduces
    to the same :class:`_IsolatedMemmapBase` token: the pickler memoizes
    it, so the parent reconstructs one shared in-memory array and the
    returned views keep their shared-memory relationships.

    The tokens are cached on an id-based weak map keyed by the live
    backing memmap (numpy arrays are not hashable). The memmap is the
    job's argument and stays referenced for the whole result pickle, while
    the entry disappears on its own once the job is done, so long-lived
    workers never retain the data of past jobs.
    """

    def __init__(self):
        # id(backing memmap) -> (weakref, token)
        self._base_tokens = {}

    def __getstate__(self):
        # The token cache is process local and must not be shipped to the
        # workers: each process maintains its own.
        return {}

    def __setstate__(self, state):
        self.__init__()

    def _get_token(self, backing):
        backing_id = id(backing)
        entry = self._base_tokens.get(backing_id)
        if entry is not None:
            ref, token = entry
            if ref() is backing:
                return token
            # The previous backing object was collected and its id reused:
            # drop the stale entry before creating a new one.
            del self._base_tokens[backing_id]

        # One base copy per private mapping and per result pickle: the
        # pickler memoizes the token, so views reconstructed from it share
        # their memory inside the returned object.
        token = _IsolatedMemmapBase(backing)

        def _on_backing_destroyed(_):
            # Avoid closing over ``backing`` so the finalizer cell cannot
            # keep it (and the private mapping) alive.
            self._base_tokens.pop(backing_id, None)

        self._base_tokens[backing_id] = (
            weakref.ref(backing, _on_backing_destroyed),
            token,
        )
        return token

    def __call__(self, a):
        from ._memmapping_reducer import (
            JOBLIB_MMAPS,
            _reduce_memmap_backed,
        )

        m = _get_backing_memmap(a)
        is_isolated = isinstance(m, np.memmap) and _is_isolated_memmap(m)
        if not is_isolated:
            # Standard behavior for any non-isolated memmap-backed array.
            if (
                isinstance(m, np.memmap)
                and m.mode != "c"
                and m.filename not in JOBLIB_MMAPS
            ):
                return _reduce_memmap_backed(a, m)
            return (loads, (dumps(np.asarray(a), protocol=HIGHEST_PROTOCOL),))

        return self._reduce_isolated(a, m)

    def _reduce_isolated(self, a, backing):
        token = self._get_token(backing)

        # File-absolute offsets, mirroring the geometry used when building
        # the private snapshot so that negative-stride views stay
        # addressable.
        backing_data_ptr = backing.__array_interface__["data"][0]
        array_data_ptr = a.__array_interface__["data"][0]
        offset = backing.offset + (array_data_ptr - backing_data_ptr)

        return (
            _rebuild_isolated_view,
            (
                token,
                a.dtype,
                a.shape,
                offset,
                a.strides,
                a.flags.writeable,
            ),
        )


class MemmapIsolator:
    """Build per-task private snapshots of memmap-backed arrays.

    A single instance is attached to a ``Parallel`` call. Every task gets
    its own set of private snapshot files: within one task, several views
    of a same backing mapping share a single snapshot (so they observe
    each other's writes), while two different tasks never share one, even
    if they carry views of the same mapping. Two mappings opened
    independently on the same file are likewise snapshotted separately.
    """

    def __init__(self, temp_folder_resolver):
        self._temp_folder_resolver = temp_folder_resolver
        # Keep the backing memmaps alive for as long as the isolator lives,
        # otherwise an id() entry could be silently reused.
        self._backing_refs = []

    def _ensure_temp_folder(self):
        temp_folder = self._temp_folder_resolver()
        try:
            os.makedirs(temp_folder)
            os.chmod(temp_folder, FOLDER_PERMISSIONS)
        except OSError as e:
            import errno

            if e.errno != errno.EEXIST:
                raise
        return temp_folder

    def _snapshot_backing(self, backing):
        """Copy the whole mapped file span into a new private file.

        A fresh file is created on every call, i.e. once per (task,
        backing mapping): the in-place edits of one task can therefore
        never leak into another task. The private file reproduces the
        source file from its first mapped byte, keeping the same file
        offset as the source mapping, which is required to reconstruct
        views with negative strides.
        """
        self._backing_refs.append(backing)
        file_n_bytes = backing.offset + backing.nbytes

        temp_folder = self._ensure_temp_folder()
        filename = os.path.join(temp_folder, "isolated-{}.mmap".format(uuid4().hex))

        # Read the bytes through the mapping itself: this captures the
        # values currently visible to the parent process, including the
        # private page copies of a copy-on-write mapping. The backing
        # memmap is contiguous (in either C or Fortran order) so its
        # logical bytes cover the mapped extent exactly.
        data = np.asarray(backing).tobytes(order="A")
        with open(filename, "wb") as f:
            if backing.offset:
                # Preserve the source file offset so that file-absolute
                # view offsets stay valid in the private file.
                f.write(b"\x00" * backing.offset)
            f.write(data)
        os.chmod(filename, stat.S_IRUSR | stat.S_IWUSR)
        resource_tracker.register(filename, "file")

        return filename, file_n_bytes

    def isolate_task(self, task):
        """Replace the protected arrays of a ``(func, args, kwargs)`` task.

        Views of a same backing mapping appearing several times in the
        task arguments must share one snapshot, so the per-task snapshot
        cache is scoped to this call only.
        """
        func, args, kwargs = task
        snapshot_files = {}
        backing_refs = []

        def snapshot(value):
            if np is None or not isinstance(value, np.ndarray):
                return value
            backing = _get_backing_memmap(value)
            if backing is None:
                return value

            key = id(backing)
            entry = snapshot_files.get(key)
            if entry is None:
                # First occurrence of this backing mapping in the current
                # task: take a fresh private snapshot.
                backing_refs.append(backing)
                entry = self._snapshot_backing(backing)
                snapshot_files[key] = entry
            filename, file_n_bytes = entry

            backing_data_ptr = backing.__array_interface__["data"][0]
            array_data_ptr = value.__array_interface__["data"][0]
            offset = backing.offset + (array_data_ptr - backing_data_ptr)
            return _IsolatedMemmapPlaceholder(
                filename=filename,
                n_bytes=file_n_bytes,
                dtype=value.dtype,
                shape=value.shape,
                strides=value.strides,
                offset=offset,
                writeable=value.flags.writeable,
            )

        def isolate(value):
            if isinstance(value, np.ndarray):
                return snapshot(value)
            if isinstance(value, tuple):
                return tuple(isolate(item) for item in value)
            if isinstance(value, list):
                return [isolate(item) for item in value]
            if isinstance(value, dict):
                return {key: isolate(item) for key, item in value.items()}
            return value

        args = tuple(isolate(arg) for arg in args)
        kwargs = {key: isolate(value) for key, value in kwargs.items()}
        # The backing mappings must stay alive until every snapshot file
        # of this task has been written.
        self._backing_refs.extend(backing_refs)
        return func, args, kwargs
