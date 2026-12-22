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

"""Read zspy data into device arrays, decoding the chunks on the GPU.

The chunks are read from the store as encoded bytes, bypassing zarr's own
decoding, which only produces host arrays and decodes one chunk at a time. A
codec that has a ``decode_device(buffers, device)`` method decodes all the
chunks of a block with one call and returns them on the device: a ``uint8``
array of shape ``(len(buffers), chunk_bytes)`` that supports DLPack. The rANS
codec of the ``decodecs`` package (``org.decodecs.rans``) is one. Any other
codec is decoded on the host and the result copied to the device, so
``device="cuda"`` reads every zspy file.

Zip archives (single-file ``.zspy``) are memory-mapped and their stored
entries sliced, so a chunk isn't copied before it is decoded.

The chunks are always described by the zarr format 2 ``.zarray`` metadata,
which rsciio writes under zarr 2 and zarr 3 alike, so this works the same
with either zarr installed.
"""

import itertools
import json
import math
import mmap
import os
import struct
import uuid
import zipfile

import numcodecs
import numpy as np
from numcodecs.compat import ensure_contiguous_ndarray

from rsciio.zspy._compat import raw_store

DEVICES = (None, "cpu", "cuda")


def check_device(device):
    """Validate ``device`` and return it, ``None`` for the host."""
    if device not in DEVICES:
        raise ValueError(
            f"device must be None, 'cpu' or 'cuda', not {device!r}. Apple GPUs "
            "('mps') are planned."
        )
    return None if device == "cpu" else device


def import_cupy():
    """Import CuPy, with a clear error when it isn't installed."""
    try:
        import cupy
    except ImportError as error:
        raise ImportError(
            "Reading zspy data with `device='cuda'` needs CuPy: see "
            "https://docs.cupy.dev/en/stable/install.html"
        ) from error
    return cupy


class MappedZip:
    """Bytes-level view of a zip archive: stored entries are slices of one
    memory map of the file, so reading a chunk copies nothing. Compressed
    entries are read normally."""

    def __init__(self, path):
        self._zip = zipfile.ZipFile(path)
        self._infos = {info.filename: info for info in self._zip.infolist()}
        self._file = open(path, "rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._starts = {}

    def get(self, key, default=None):
        info = self._infos.get(key)
        if info is None:
            return default
        if info.compress_type != zipfile.ZIP_STORED:
            return self._zip.read(info)
        start = self._starts.get(key)
        if start is None:
            header = self._map[info.header_offset : info.header_offset + 30]
            if header[:4] != b"PK\x03\x04":
                raise ValueError(f"Bad zip local header for {key!r}.")
            name_n, extra_n = struct.unpack_from("<HH", header, 26)
            start = self._starts[key] = info.header_offset + 30 + name_n + extra_n
        return memoryview(self._map)[start : start + info.file_size]

    def __getitem__(self, key):
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def get_many(self, keys):
        return [self.get(key) for key in keys]


def _zip_path(store):
    """The file of a read-only zarr zip store, or ``None`` for other stores."""
    zip_store = getattr(__import__("zarr").storage, "ZipStore", None)
    if zip_store is None or not isinstance(store, zip_store):
        return None
    path = getattr(store, "path", None)
    mode = getattr(store, "mode", "r")
    if path is None or mode != "r" or not os.path.isfile(os.fspath(path)):
        return None
    return os.fspath(path)


def _fill_value(value, dtype):
    # zarr 2 stores NaN and infinities as strings, and no fill value as null.
    if value is None:
        return 0
    if isinstance(value, str):
        return float(value)
    return np.asarray(value).astype(dtype).item()


class GpuChunkArray:
    """An array-like view of a zarr format 2 array that indexes into device arrays.

    Indexing with slices of step 1 reads every chunk the selection touches,
    decodes them together and returns an array of the module ``xp``
    (CuPy by default). Integer indices are allowed and drop their axis.

    Parameters
    ----------
    raw : mapping
        Bytes-level view of the store, from
        :func:`rsciio.zspy._compat.raw_store`.
    path : str
        The array's path in the store.
    xp : module, optional
        The array module of the result. Defaults to CuPy.
    """

    def __init__(self, raw, path, xp=None, device="cuda"):
        self._raw = raw
        self._device = device
        self._prefix = f"{path.strip('/')}/" if path.strip("/") else ""
        metadata = json.loads(bytes(raw[f"{self._prefix}.zarray"]))
        if metadata.get("zarr_format", 2) != 2:
            raise ValueError("GPU reading needs zarr format 2 array metadata.")
        self.dtype = np.dtype(metadata["dtype"])
        if self.dtype.kind not in "biufc" or self.dtype.subdtype is not None:
            raise TypeError(f"GPU reading doesn't support dtype {self.dtype}.")
        self.shape = tuple(int(s) for s in metadata["shape"])
        self.chunks = tuple(int(c) for c in metadata["chunks"])
        self.ndim = len(self.shape)
        self._order = metadata.get("order", "C")
        self._separator = metadata.get("dimension_separator") or "."
        compressor = metadata.get("compressor")
        self._codec = numcodecs.get_codec(compressor) if compressor else None
        self._filters = [numcodecs.get_codec(f) for f in metadata.get("filters") or []]
        # The device array is always in native byte order.
        self._out_dtype = self.dtype.newbyteorder("=")
        self._fill = _fill_value(metadata.get("fill_value"), self._out_dtype)
        self._chunk_bytes = math.prod(self.chunks) * self.dtype.itemsize
        self._xp = xp if xp is not None else import_cupy()

    @classmethod
    def from_zarr(cls, array, xp=None, device="cuda"):
        """The view of a :class:`zarr.Array` (zarr 2 or zarr 3)."""
        store = getattr(array, "chunk_store", None) or array.store
        zip_path = _zip_path(store)
        raw = MappedZip(zip_path) if zip_path else raw_store(store)
        return cls(raw, array.path, xp=xp, device=device)

    @property
    def meta(self):
        """An empty array of the result's type, for dask."""
        return self._xp.empty((0,) * self.ndim, dtype=self._out_dtype)

    def _key(self, index):
        return self._prefix + self._separator.join(str(i) for i in index)

    def __getitem__(self, selection):
        if not isinstance(selection, tuple):
            selection = (selection,)
        if any(s is Ellipsis for s in selection):
            at = next(i for i, s in enumerate(selection) if s is Ellipsis)
            fill = (slice(None),) * (self.ndim - len(selection) + 1)
            selection = selection[:at] + fill + selection[at + 1 :]
        selection = selection + (slice(None),) * (self.ndim - len(selection))
        if len(selection) != self.ndim:
            raise IndexError(f"too many indices for a {self.ndim}-d array")
        starts, stops, dropped = [], [], []
        for axis, (index, size) in enumerate(zip(selection, self.shape)):
            if isinstance(index, slice):
                start, stop, step = index.indices(size)
                if step != 1:
                    raise IndexError("GPU reading supports slices of step 1 only.")
                starts.append(start)
                stops.append(max(start, stop))
            else:
                index = int(index)
                if not -size <= index < size:
                    raise IndexError(f"index {index} is out of bounds for axis {axis}")
                index %= size
                starts.append(index)
                stops.append(index + 1)
                dropped.append(axis)
        out = self._read_region(starts, stops)
        if dropped:
            out = out.reshape(
                tuple(n for axis, n in enumerate(out.shape) if axis not in dropped)
            )
        return out

    def _read_region(self, starts, stops):
        xp = self._xp
        region = tuple(stop - start for start, stop in zip(starts, stops))
        if 0 in region:
            return xp.empty(region, dtype=self._out_dtype)
        ranges = [
            range(start // c, (stop - 1) // c + 1)
            for start, stop, c in zip(starts, stops, self.chunks)
        ]
        indices = list(itertools.product(*ranges))
        buffers = self._raw.get_many([self._key(index) for index in indices])
        present = [k for k, buffer in enumerate(buffers) if buffer is not None]
        decoded = self._decode([buffers[k] for k in present])

        # Fast path: chunks of whole trailing axes, one element long in the
        # leading ones (one frame per chunk, as the DE camera writes), with
        # the selection covering the trailing axes. The chunks, in C order,
        # are then the result itself, and no copy is needed.
        lead = next(
            (
                axis
                for axis in range(self.ndim)
                if self.chunks[axis:] == self.shape[axis:]
            ),
            self.ndim,
        )
        if all(c == 1 for c in self.chunks[:lead]) and all(
            starts[axis] == 0 and stops[axis] == self.shape[axis]
            for axis in range(lead, self.ndim)
        ):
            if len(present) != len(indices):
                full = xp.full(
                    (len(indices),) + self.chunks, self._fill, self._out_dtype
                )
                if present:
                    full[xp.asarray(present)] = decoded
                decoded = full
            return decoded.reshape(region)

        out = xp.full(region, self._fill, dtype=self._out_dtype)
        for chunk, k in zip(decoded, present):
            dst, src = [], []
            for index, start, stop, c in zip(indices[k], starts, stops, self.chunks):
                origin = index * c
                low, high = max(origin, start), min(origin + c, stop)
                dst.append(slice(low - start, high - start))
                src.append(slice(low - origin, high - origin))
            out[tuple(dst)] = chunk[tuple(src)]
        return out

    def _decode(self, buffers):
        """Decode chunks to an ``xp`` array of shape ``(len(buffers), *chunks)``."""
        xp = self._xp
        n = len(buffers)
        if n == 0:
            flat = xp.empty((0, self._chunk_bytes), dtype=np.uint8)
        elif not self._filters and hasattr(self._codec, "decode_device"):
            flat = xp.from_dlpack(self._codec.decode_device(buffers, self._device))
        else:
            host = np.empty((n, self._chunk_bytes), dtype=np.uint8)
            for row, buffer in zip(host, buffers):
                chunk = self._codec.decode(buffer) if self._codec else buffer
                for f in reversed(self._filters):
                    chunk = f.decode(chunk)
                chunk = ensure_contiguous_ndarray(chunk).view(np.uint8).reshape(-1)
                if chunk.size != self._chunk_bytes:
                    raise ValueError(
                        f"A chunk decoded to {chunk.size} bytes, not {self._chunk_bytes}."
                    )
                row[:] = chunk
            flat = xp.asarray(host)
        if tuple(flat.shape) != (n, self._chunk_bytes):
            raise ValueError(
                f"Decoding gave shape {tuple(flat.shape)}, not {(n, self._chunk_bytes)}."
            )
        itemsize = self.dtype.itemsize
        if itemsize > 1 and not self.dtype.isnative:
            flat = xp.ascontiguousarray(flat.reshape(n, -1, itemsize)[..., ::-1])
        values = flat.reshape(n, -1).view(self._out_dtype)
        if self._order == "F":
            values = values.reshape((n,) + self.chunks[::-1])
            return values.transpose((0,) + tuple(range(self.ndim, 0, -1)))
        return values.reshape((n,) + self.chunks)


def gpu_dask_array(array, chunks="auto"):
    """A dask array of device blocks, each a whole number of zarr chunks.

    Every block is decoded with one call, so larger blocks mean fewer, larger
    GPU decodes. ``"auto"`` uses dask's ``array.chunk-size``.
    """
    import dask.array as da

    chunks = da.core.normalize_chunks(
        chunks, array.shape, dtype=array.dtype, previous_chunks=array.chunks
    )
    return da.from_array(
        array,
        chunks=chunks,
        asarray=False,
        fancy=False,
        meta=array.meta,
        name=f"zspy-gpu-{uuid.uuid4().hex}",
    )
