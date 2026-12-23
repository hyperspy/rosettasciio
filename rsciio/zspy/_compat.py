# -*- coding: utf-8 -*-
# Copyright 2007-2026 The HyperSpy developers
#
# This file is part of RosettaSciIO.
#
# RosettaSciIO is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# RosettaSciIO is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with RosettaSciIO. If not, see <https://www.gnu.org/licenses/#GPL>.

"""Everything in the zspy backend that differs between zarr 2 and zarr 3.

The rest of the backend talks to zarr through this module so the version
branching lives in one place. Files are always written as zarr *format* 2,
whichever zarr is installed, so they stay readable by both.
"""

import json
from collections.abc import MutableMapping

import numcodecs
import numpy as np
import zarr
from packaging.version import Version

ZARR_V3 = Version(zarr.__version__).major >= 3

if ZARR_V3:  # pragma: no cover - depends on the installed zarr
    from zarr.abc.store import Store as _ZarrStore

    # zarr 3 stores derive from ``zarr.abc.store.Store``, not MutableMapping.
    STORE_TYPES = (MutableMapping, _ZarrStore)
else:  # pragma: no cover
    STORE_TYPES = (MutableMapping,)

# Stores that buffer writes and need an explicit close/flush. ``DBMStore`` and
# ``LMDBStore`` were dropped in zarr 3, not renamed.
BUFFERED_STORES = tuple(
    store
    for store in (
        getattr(zarr.storage, "ZipStore", None),
        getattr(zarr, "DBMStore", None),
        getattr(zarr, "LMDBStore", None),
    )
    if store is not None
)

# N5 support was removed in zarr 3.
N5_STORE_TYPES = tuple(
    store
    for store in (getattr(zarr, "N5Store", None), getattr(zarr, "N5FSStore", None))
    if store is not None
)

# Object codecs that zspy wrote for ragged arrays under zarr 2 and that zarr 3
# has no data type for. Files using them are decoded by ``LegacyObjectArray``.
# Anything else with an object dtype is left to zarr, which refuses what it
# cannot read. Pickle is never in this set: it is rejected before this point.
LEGACY_OBJECT_CODECS = frozenset({"vlen-array", "msgpack2", "json2"})


def normalize_storage_path(path):
    """Normalise a group path the way the installed zarr does."""
    if not ZARR_V3:
        return zarr.util.normalize_storage_path(path)
    from zarr.storage._utils import normalize_path

    return normalize_path(path)


# ---------------------------------------------------------------------------
# Raw (bytes-level) access to a store, used by the codec preflight and the
# legacy ragged decoder. Neither may let zarr parse metadata first.
# ---------------------------------------------------------------------------


class _RawStoreV3:
    """Synchronous ``keys()``/``__getitem__`` view of a zarr 3 store."""

    def __init__(self, store):
        self._store = store

    async def _ensure_open(self):
        # Before zarr 3.2, ``ZipStore.list()`` assumes the store was opened
        # by an earlier ``get``/``set``; it isn't when we list first.
        if not getattr(self._store, "_is_open", True):
            await self._store._open()

    def keys(self):
        from zarr.core.sync import sync

        async def _list():
            await self._ensure_open()
            return [key async for key in self._store.list()]

        return sync(_list())

    def __getitem__(self, key):
        from zarr.core.buffer import default_buffer_prototype
        from zarr.core.sync import sync

        async def _get():
            await self._ensure_open()
            return await self._store.get(key, prototype=default_buffer_prototype())

        buf = sync(_get())
        if buf is None:
            raise KeyError(key)
        return buf.to_bytes()

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def get_many(self, keys):
        """The bytes of ``keys``, ``None`` for a missing key, in one round trip."""
        import asyncio

        from zarr.core.buffer import default_buffer_prototype
        from zarr.core.sync import sync

        prototype = default_buffer_prototype()

        async def _get_all():
            await self._ensure_open()
            return await asyncio.gather(
                *(self._store.get(key, prototype=prototype) for key in keys)
            )

        return [None if buf is None else buf.to_bytes() for buf in sync(_get_all())]


class _RawStoreV2:
    def __init__(self, store):
        self._store = store

    def keys(self):
        return self._store.keys()

    def __getitem__(self, key):
        return self._store[key]

    def get(self, key, default=None):
        try:
            return self._store[key]
        except KeyError:
            return default

    def get_many(self, keys):
        """The bytes of ``keys``, ``None`` for a missing key."""
        return [self.get(key) for key in keys]


def raw_store(store):
    """Return a bytes-level mapping view of ``store`` for either zarr."""
    return _RawStoreV3(store) if ZARR_V3 else _RawStoreV2(store)


def open_read_store(filename, mode, storage_options=None):
    """Turn a path, URL or store into a zarr 3 store opened for ``mode``.

    zarr 2 is handled by ``normalize_store_arg`` in the caller.
    """
    if isinstance(filename, MutableMapping):
        # A plain mapping is what zarr 3 itself turns into a ``MemoryStore``;
        # do it here so the raw byte access used by the preflight works.
        from zarr.storage import MemoryStore

        return MemoryStore(store_dict=filename, read_only=mode == "r")
    if isinstance(filename, STORE_TYPES):
        return filename
    read_only = mode == "r"
    filename = str(filename)
    if "://" in filename:
        from zarr.storage import FsspecStore

        return FsspecStore.from_url(
            filename, storage_options=storage_options, read_only=read_only
        )
    if storage_options:
        raise ValueError("`storage_options` is only supported for URLs.")
    return zarr.storage.LocalStore(filename, read_only=read_only)


def is_format_3_store(store):
    """True when ``store`` is a zarr 2 store object for zarr format 3."""
    return getattr(store, "_store_version", 2) != 2


def decode_array_metadata(metadata):
    """Decode a ``.zarray`` document with the installed zarr.

    Raises on anything zarr itself would refuse. Object arrays that use one of
    the ``LEGACY_OBJECT_CODECS`` are validated here instead, because zarr 3
    refuses them but ``LegacyObjectArray`` can read them.
    """
    if not ZARR_V3:
        zarr.meta.decode_array_metadata(json.dumps(metadata))
        return
    if legacy_object_codec(metadata) is not None:
        if metadata["compressor"] is not None:
            numcodecs.get_codec(dict(metadata["compressor"]))
        for codec in metadata["filters"] or ():
            numcodecs.get_codec(dict(codec))
        return
    from zarr.core.metadata.v2 import ArrayV2Metadata

    ArrayV2Metadata.from_dict(dict(metadata))


def legacy_object_codec(metadata):
    """Return the id of a legacy object codec used by ``metadata``, if any.

    Only meaningful under zarr 3; zarr 2 reads these arrays natively.
    """
    # Object arrays are spelled "|O"; anything else (including structured
    # dtypes, which are JSON lists) is not an object array.
    if not ZARR_V3 or metadata.get("dtype") != "|O":
        return None
    for codec in metadata.get("filters") or ():
        codec_id = codec.get("id") if isinstance(codec, dict) else None
        if codec_id in LEGACY_OBJECT_CODECS:
            return codec_id
    return None


# ---------------------------------------------------------------------------
# Reading ragged arrays written by zarr 2 under zarr 3
# ---------------------------------------------------------------------------


class LegacyObjectArray:
    """Read-only, array-like access to a zarr 2 object-codec array.

    zarr 3 has no data type for the ``vlen-array``/``msgpack2``/``json2``
    object codecs that zspy used for ragged arrays (markers, diffraction
    vectors), and refuses to open them at all. The chunk encoding is simple
    and fully specified by the array's ``.zarray``, so this decodes the
    chunks with numcodecs directly. It provides what the hierarchical reader
    and :func:`dask.array.from_array` use: ``shape``, ``dtype``, ``ndim``,
    ``chunks``, ``attrs`` and basic slicing.
    """

    def __init__(self, raw, path, metadata, attrs):
        self._raw = raw
        self._path = path
        self._meta = metadata
        self.shape = tuple(metadata["shape"])
        self.chunks = tuple(metadata["chunks"])
        self.dtype = np.dtype(object)
        self.ndim = len(self.shape)
        self.size = int(np.prod(self.shape)) if self.shape else 1
        self.attrs = attrs
        self._sep = metadata.get("dimension_separator", ".") or "."
        self._order = metadata["order"]
        self._compressor = (
            numcodecs.get_codec(dict(metadata["compressor"]))
            if metadata["compressor"] is not None
            else None
        )
        self._filters = [
            numcodecs.get_codec(dict(codec)) for codec in metadata["filters"] or ()
        ]

    def __len__(self):
        return self.shape[0]

    def _chunk(self, index):
        chunk_shape = self.chunks
        key = self._sep.join(str(i) for i in index) if index else "0"
        key = f"{self._path}/{key}" if self._path else key
        raw = self._raw.get(key)
        out = np.empty(chunk_shape, dtype=object)
        if raw is None:
            out.fill(self._meta.get("fill_value"))
            return out
        buf = self._compressor.decode(raw) if self._compressor else raw
        for codec in reversed(self._filters):
            buf = codec.decode(buf)
        # Object codecs return a 1-D object array, one item per element of
        # the (always full-size) chunk. Assign element-wise: building it with
        # ``np.asarray`` would fuse equal-length cells into a 2-D array.
        if len(buf) != out.size:
            raise ValueError(
                f"Malformed ZSPY array data for {self._path!r}: chunk "
                f"{key!r} holds {len(buf)} items, expected {out.size}."
            )
        flat = np.empty(out.size, dtype=object)
        for i, item in enumerate(buf):
            flat[i] = item
        return flat.reshape(chunk_shape, order=self._order)

    def __getitem__(self, selection):
        if not isinstance(selection, tuple):
            selection = (selection,)
        if any(s is Ellipsis for s in selection):
            i = selection.index(Ellipsis)
            fill = (slice(None),) * (self.ndim - len(selection) + 1)
            selection = selection[:i] + fill + selection[i + 1 :]
        selection = selection + (slice(None),) * (self.ndim - len(selection))
        ranges, squeeze = [], []
        for s, n in zip(selection, self.shape):
            if isinstance(s, slice):
                start, stop, step = s.indices(n)
                if step != 1:
                    raise IndexError("Only contiguous slices are supported.")
                ranges.append((start, stop))
                squeeze.append(False)
            else:
                i = int(s) + (n if int(s) < 0 else 0)
                if not 0 <= i < n:
                    raise IndexError(f"index {s} is out of bounds for size {n}")
                ranges.append((i, i + 1))
                squeeze.append(True)
        out = np.empty(tuple(b - a for a, b in ranges), dtype=object)
        if out.size:
            chunk_ranges = [
                range(a // c, (b - 1) // c + 1)
                for (a, b), c in zip(ranges, self.chunks)
            ]
            for index in np.ndindex(*(len(r) for r in chunk_ranges)):
                index = tuple(r[i] for r, i in zip(chunk_ranges, index))
                chunk = self._chunk(index)
                src, dst = [], []
                for (a, b), c, i in zip(ranges, self.chunks, index):
                    lo, hi = max(a, i * c), min(b, (i + 1) * c)
                    src.append(slice(lo - i * c, hi - i * c))
                    dst.append(slice(lo - a, hi - a))
                out[tuple(dst)] = chunk[tuple(src)]
        if any(squeeze):
            out = out[tuple(0 if sq else slice(None) for sq in squeeze)]
            if out.ndim == 0:
                return out[()]
        return out

    def __array__(self, dtype=None, copy=None):
        data = self[...]
        return data if dtype is None else data.astype(dtype)


class LegacyAwareGroup:
    """Group wrapper that serves legacy object arrays under zarr 3.

    zarr 3 cannot list, test membership of, or index a group that contains a
    legacy object array, so membership comes from the raw metadata keys
    instead, and those arrays are served by :class:`LegacyObjectArray`.
    Every other member is fetched from zarr as usual.
    """

    def __init__(self, group, raw, path, legacy):
        self._group = group
        self._raw = raw
        self._path = path
        self._legacy = legacy  # {array path: .zarray dict}
        self.attrs = group.attrs

    def _child(self, key):
        return f"{self._path}/{key}" if self._path else key

    def keys(self):
        prefix = f"{self._path}/" if self._path else ""
        names = set()
        for key in self._raw.keys():
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix) :].split("/")
            if len(rest) == 2 and rest[1] in (".zarray", ".zgroup"):
                names.add(rest[0])
        return sorted(names)

    def __iter__(self):
        return iter(self.keys())

    def __contains__(self, key):
        # Accept nested paths ("Analysis/models") like ``zarr.Group`` does.
        head, _, rest = str(key).strip("/").partition("/")
        if head not in self.keys():
            return False
        if not rest:
            return True
        node = self[head]
        return isinstance(node, LegacyAwareGroup) and rest in node

    def __getitem__(self, key):
        path = self._child(key)
        if path in self._legacy:
            raw_attrs = self._raw.get(f"{path}/.zattrs")
            attrs = json.loads(bytes(raw_attrs).decode("utf-8")) if raw_attrs else {}
            return LegacyObjectArray(self._raw, path, self._legacy[path], attrs)
        node = self._group[key]
        if isinstance(node, zarr.Group):
            return LegacyAwareGroup(node, self._raw, path, self._legacy)
        return node

    def __getattr__(self, name):
        return getattr(self._group, name)
