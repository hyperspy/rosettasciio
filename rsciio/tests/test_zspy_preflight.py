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

import json
import pickle
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

_zspy_api = pytest.importorskip("rsciio.zspy._api")
zarr = pytest.importorskip("zarr")
numcodecs = pytest.importorskip("numcodecs")

file_reader = _zspy_api.file_reader
_UnsafeCodecError = _zspy_api._UnsafeCodecError
_validate_zspy_codecs = _zspy_api._validate_zspy_codecs

ZARR_V3 = _zspy_api.ZARR_V3
n5_only = pytest.mark.skipif(
    not hasattr(zarr, "N5Store"), reason="N5 stores were removed in zarr 3"
)

DATA = Path(__file__).parent / "data" / "zspy"
ARRAY = "Experiments/security/data"


class _Payload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _n5_zszy(root, compression, payload=None, normalize_keys=False):
    store = zarr.N5Store(str(root), normalize_keys=normalize_keys)
    group = zarr.open_group(store=store, mode="w")
    group.attrs["file_format"] = "ZSpy"
    group.attrs["file_format_version"] = "3.3"
    experiment = group.require_group("Experiments/security")
    for name in ("metadata", "original_metadata", "axis-0"):
        experiment.require_group(name)
    experiment.create_dataset(
        "data",
        shape=(4,),
        chunks=(4,),
        dtype="f8",
        data=np.arange(4.0),
        compressor=None,
    )
    store = zarr.N5Store(str(root), normalize_keys=normalize_keys)
    key = f"{ARRAY}/attributes.json"
    attributes = json.loads(bytes(store[key]))
    attributes["compression"] = compression
    store[key] = json.dumps(attributes).encode()
    if payload is not None:
        header = struct.pack(">H", 0) + struct.pack(">H", 1) + struct.pack(">I", 4)
        store[f"{ARRAY}/0"] = header + pickle.dumps(payload)
    return root


def _add_array(store, path):
    if ZARR_V3:
        group = zarr.open_group(store=store, mode="a", zarr_format=2)
        group.create_array(path, shape=(4,), chunks=(4,), dtype="f8")[:] = np.arange(
            4.0
        )
    else:
        group = zarr.open_group(store=store, mode="a")
        group.create_dataset(
            path, shape=(4,), chunks=(4,), dtype="f8", data=np.arange(4.0)
        )


def _zarr_zszy(root):
    """Write a zarr format 2 file with one array, with either zarr."""
    if ZARR_V3:
        store = zarr.storage.LocalStore(str(root))
    else:
        store = zarr.DirectoryStore(str(root))
    _add_array(store, "Experiments/a/data")
    return store


def _get(store, key):
    if ZARR_V3:
        return (Path(store.root) / key).read_bytes()
    return store[key]


def _put(store, key, value):
    if ZARR_V3:
        (Path(store.root) / key).write_bytes(value)
    else:
        store[key] = value


def _set_zarray(store, key, **changes):
    metadata = json.loads(_get(store, key))
    metadata.update(changes)
    _put(store, key, json.dumps(metadata).encode())


@n5_only
@pytest.mark.parametrize(
    "compression",
    [
        {"type": "pickle"},
        {"type": "unused", "id": "pickle", "protocol": 5},
    ],
    ids=["declared-type", "id-override"],
)
def test_n5_pickle_codec_rejected(tmp_path, compression):
    root = _n5_zszy(tmp_path / "s.zspy", compression)

    with pytest.raises(_UnsafeCodecError, match=ARRAY):
        _validate_zspy_codecs(zarr.N5Store(str(root)))


@n5_only
def test_n5_pickle_codec_never_reaches_a_decoder(tmp_path, monkeypatch):
    monkeypatch.setattr(numcodecs.pickles, "ALLOW_UNSAFE_PICKLE_DECODE", True)
    marker = tmp_path / "PWNED"
    root = _n5_zszy(
        tmp_path / "s.zspy",
        {"type": "unused", "id": "pickle", "protocol": 5},
        payload=_Payload(str(marker)),
    )

    with pytest.raises(_UnsafeCodecError):
        file_reader(zarr.N5Store(str(root)))

    assert not marker.exists()


@n5_only
@pytest.mark.parametrize(
    "compression",
    [
        {"type": "gzip", "level": 1},
        {"type": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0},
        {"type": "zstd", "level": 3},
        {"type": "msgpack"},
        {"type": "raw"},
    ],
    ids=["gzip", "blosc", "zstd", "msgpack", "raw"],
)
def test_safe_n5_compressions_pass_the_preflight(tmp_path, compression):
    root = _n5_zszy(tmp_path / "s.zspy", compression)

    _validate_zspy_codecs(zarr.N5Store(str(root)))


@n5_only
def test_n5_group_attributes_are_not_codecs(tmp_path):
    root = _n5_zszy(tmp_path / "s.zspy", {"type": "raw"})

    # Saved original_metadata can carry any keys: a group attribute named
    # like an array codec is metadata (zarr warns it is a reserved N5
    # keyword but still stores it), not a codec to scan.
    group = zarr.open_group(store=zarr.N5Store(str(root)), mode="r+")
    group["Experiments/security/original_metadata"].attrs["compression"] = "gzip"

    _validate_zspy_codecs(zarr.N5Store(str(root)))


@n5_only
def test_n5_group_with_numeric_child_array_attributes_are_metadata(tmp_path):
    root = tmp_path / "s.zspy"
    store = zarr.N5Store(str(root))
    group = zarr.open_group(store=store, mode="w")
    group.attrs["file_format"] = "ZSpy"
    group.attrs["file_format_version"] = "3.3"
    experiment = group.require_group("Experiments/security")
    # A numerically named child array under a group whose attributes.json
    # also mentions compression: the child's chunks belong to the child,
    # so the parent stays a group and its attribute stays metadata.
    experiment.require_group("original_metadata").attrs["compression"] = "gzip"
    experiment.create_dataset(
        "0",
        shape=(4,),
        chunks=(4,),
        dtype="f8",
        data=np.arange(4.0),
        compressor=None,
    )

    _validate_zspy_codecs(zarr.N5Store(str(root)))


@n5_only
def test_selected_subtree_uses_store_key_normalization(tmp_path):
    # A normalizing store lowercases every key on disk, so Zarr resolves a
    # cased path against lowercased keys: the selection must use the same
    # normalization or it skips the subtree it selects.
    root = _n5_zszy(tmp_path / "s.zspy", {"type": "pickle"}, normalize_keys=True)
    store = zarr.N5Store(str(root), normalize_keys=True)

    # The lowercase keys carry a Pickle codec: selecting with the original
    # cased path must still reach and reject it instead of skipping the
    # subtree.
    with pytest.raises(_UnsafeCodecError, match="experiments/security/data"):
        _validate_zspy_codecs(store, path="EXPERIMENTS/SECURITY/DATA")


@n5_only
def test_selected_subtree_reaches_the_on_disk_casing(tmp_path):
    # Keys keep the casing they were written with; a normalizing store
    # lowercases only its lookups. On a case-insensitive filesystem Zarr
    # still opens the mixed-case subtree a cased path selects, so the
    # preflight must reach and reject it there instead of skipping the
    # subtree; the same selection fails closed at the read on a
    # case-sensitive filesystem, where Zarr cannot open it either.
    root = _n5_zszy(tmp_path / "s.zspy", {"type": "pickle"})
    store = zarr.N5Store(str(root), normalize_keys=True)

    with pytest.raises(ValueError, match="Experiments/security/data"):
        _validate_zspy_codecs(store, path="Experiments/security/data")


@pytest.mark.parametrize(
    "filename",
    [
        "signal1d_10x10-DirectoryStore.zspy",
        "signal1d_10x10-NestedDirectoryStore.zspy",
        "signal1d_10x10-ZipStore.zspy",
    ],
)
def test_ordinary_zspy_files_still_load(filename):
    result = file_reader(str(DATA / filename))

    np.testing.assert_array_equal(result[0]["data"], np.arange(100).reshape(10, 10))


def test_zarr_pickle_compressor_rejected(tmp_path):
    store = _zarr_zszy(tmp_path / "s.zspy")
    _set_zarray(store, "Experiments/a/data/.zarray", compressor={"id": "pickle"})

    with pytest.raises(_UnsafeCodecError, match="Experiments/a/data"):
        file_reader(str(tmp_path / "s.zspy"))


def test_zarr_pickle_filter_rejected(tmp_path):
    store = _zarr_zszy(tmp_path / "s.zspy")
    _set_zarray(store, "Experiments/a/data/.zarray", filters=[{"id": "pickle"}])

    with pytest.raises(_UnsafeCodecError, match="Experiments/a/data"):
        file_reader(str(tmp_path / "s.zspy"))


def test_malformed_metadata_names_the_array(tmp_path):
    store = _zarr_zszy(tmp_path / "s.zspy")
    _put(store, "Experiments/a/data/.zarray", b"{not json")

    with pytest.raises(ValueError, match="Experiments/a/data.*could not read"):
        file_reader(str(tmp_path / "s.zspy"))


def test_selected_subtree_ignores_arrays_outside_it(tmp_path):
    store = _zarr_zszy(tmp_path / "s.zspy")
    _add_array(store, "Experiments/b/data")
    _set_zarray(store, "Experiments/a/data/.zarray", compressor={"id": "pickle"})

    _validate_zspy_codecs(store, path="Experiments/b")
    with pytest.raises(_UnsafeCodecError, match="Experiments/a/data"):
        _validate_zspy_codecs(store)


def test_owned_zipstore_is_closed_when_the_file_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / "src"
    store = _zarr_zszy(root)
    _set_zarray(store, "Experiments/a/data/.zarray", compressor={"id": "pickle"})
    filename = tmp_path / "hostile.zspy"
    with zipfile.ZipFile(filename, "w") as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(root))

    closed = []
    real_close = zarr.storage.ZipStore.close
    monkeypatch.setattr(
        zarr.storage.ZipStore,
        "close",
        lambda self: (closed.append(self), real_close(self)),
    )

    with pytest.raises(_UnsafeCodecError):
        file_reader(str(filename))

    assert len(closed) == 1


@n5_only
@pytest.mark.parametrize("store_name", ["N5Store", "N5FSStore"])
def test_physical_zarray_inside_an_n5_store_fails_closed(tmp_path, store_name):
    root = tmp_path / "n5-physical"
    store = zarr.N5Store(str(root))
    store["a/attributes.json"] = json.dumps(
        {
            "dimensions": [4],
            "blockSize": [4],
            "dataType": "<f8",
            "compression": {"type": "raw"},
        }
    ).encode()
    # N5Store translates ".zarray" to attributes.json on read, so the raw
    # file is written through a plain DirectoryStore.
    zarr.storage.DirectoryStore(str(root))["a/.zarray"] = json.dumps(
        {
            "zarr_format": 2,
            "shape": [4],
            "chunks": [4],
            "dtype": "<f8",
            "compressor": {"id": "pickle"},
            "filters": None,
            "fill_value": 0,
            "order": "C",
        }
    ).encode()

    with pytest.raises(_UnsafeCodecError, match="'a'"):
        _validate_zspy_codecs(getattr(zarr, store_name)(str(root)))


@n5_only
@pytest.mark.parametrize(
    "patch, message",
    [
        ({"dimensions": [None]}, "invalid 'dimensions'"),
        ({"blockSize": [0]}, "invalid 'blockSize'"),
        ({"blockSize": [4, 4]}, "rank differs from 'dimensions'"),
        ({"dataType": "notatype"}, "invalid 'dataType'"),
    ],
    ids=["non-integer-dimension", "zero-chunk", "rank-mismatch", "bad-datatype"],
)
def test_malformed_n5_field_values_are_rejected_with_the_path(tmp_path, patch, message):
    root = _n5_zszy(tmp_path / "s.zspy", {"type": "raw"})
    store = zarr.N5Store(str(root))
    key = f"{ARRAY}/attributes.json"
    attributes = json.loads(bytes(store[key]))
    attributes.update(patch)
    store[key] = json.dumps(attributes).encode()

    with pytest.raises(ValueError, match=f"{ARRAY}.*{message}"):
        file_reader(zarr.N5Store(str(root)))
