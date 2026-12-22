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

"""Reading zspy data into device arrays (``device="cuda"``).

Most tests stand NumPy in for CuPy, so the chunk reading, decoding and
assembly run without a GPU. The last tests need CuPy, ``de-codecs`` and a
CUDA device, and read real rANS-compressed data on the GPU.
"""

import numpy as np
import pytest

zarr = pytest.importorskip("zarr", reason="zarr not installed")
numcodecs = pytest.importorskip("numcodecs", reason="numcodecs not installed")

from rsciio.zspy import _gpu  # noqa: E402
from rsciio.zspy._compat import ZARR_V3  # noqa: E402
from rsciio.zspy._gpu import GpuChunkArray, gpu_dask_array  # noqa: E402


class _GpuZlib(numcodecs.Zlib):
    """Zlib with a batch ``decode_device``, standing in for a GPU codec."""

    codec_id = "rsciio-test.gpu-zlib"
    batches = []

    def decode_device(self, buffers, device):
        _GpuZlib.batches.append(len(buffers))
        return np.stack(
            [np.frombuffer(self.decode(buffer), dtype=np.uint8) for buffer in buffers]
        )


numcodecs.register_codec(_GpuZlib)


def _create(path, data, chunks, compressor, filters=None, order="C", fill_value=0):
    """Write ``data`` as a zarr format 2 array at ``Experiments/t/data``."""
    if ZARR_V3:
        group = zarr.open_group(str(path), mode="w", zarr_format=2)
        array = group.create_array(
            "Experiments/t/data",
            shape=data.shape,
            chunks=chunks,
            dtype=data.dtype,
            compressors=compressor,
            filters=filters,
            order=order,
            fill_value=fill_value,
        )
    else:
        group = zarr.open_group(str(path), mode="w")
        array = group.create_dataset(
            "Experiments/t/data",
            shape=data.shape,
            chunks=chunks,
            dtype=data.dtype,
            compressor=compressor,
            filters=filters,
            order=order,
            fill_value=fill_value,
        )
    array[...] = data
    return array


def _open(path):
    kwds = {"zarr_format": 2} if ZARR_V3 else {}
    return zarr.open_group(str(path), mode="r", **kwds)["Experiments/t/data"]


def _frames(shape=(3, 4, 8, 6), dtype=np.uint16):
    return np.random.default_rng(0).poisson(2.0, shape).astype(dtype)


def test_one_frame_per_chunk_decodes_a_block_in_one_call(tmp_path):
    # The DE camera layout: one chunk per frame. The whole selection is
    # decoded with one decode_device call, and needs no reassembly.
    data = _frames()
    _create(tmp_path / "a.zarr", data, (1, 1, 8, 6), _GpuZlib())
    array = GpuChunkArray.from_zarr(_open(tmp_path / "a.zarr"), xp=np)
    _GpuZlib.batches.clear()
    np.testing.assert_array_equal(array[...], data)
    assert _GpuZlib.batches == [12]
    np.testing.assert_array_equal(array[1:3, 2:4], data[1:3, 2:4])
    assert _GpuZlib.batches[-1] == 4


def test_missing_chunks_read_as_fill_value(tmp_path):
    data = _frames()
    zarray = _create(tmp_path / "a.zarr", data, (1, 1, 8, 6), _GpuZlib(), fill_value=9)
    # Drop the chunks of two frames, as an aborted scan leaves them.
    store_path = tmp_path / "a.zarr" / "Experiments" / "t" / "data"
    for key in ("0.1.0.0", "2.3.0.0"):
        (store_path / key).unlink()
    expected = data.copy()
    expected[0, 1] = 9
    expected[2, 3] = 9
    array = GpuChunkArray.from_zarr(zarray, xp=np)
    np.testing.assert_array_equal(array[...], expected)
    np.testing.assert_array_equal(array[2:], expected[2:])


@pytest.mark.parametrize(
    "compressor",
    [None, numcodecs.Blosc(), _GpuZlib()],
    ids=["uncompressed", "host-codec", "gpu-codec"],
)
@pytest.mark.parametrize("dtype", ["<u2", ">u2", "<f4", ">i4", "u1"])
def test_selections_across_partial_chunks(tmp_path, compressor, dtype):
    # Chunks that split every axis, with partial chunks at the edges, and
    # selections that start and stop inside chunks.
    data = (np.arange(5 * 7 * 9) % 251).reshape(5, 7, 9).astype(dtype)
    _create(tmp_path / "a.zarr", data, (2, 3, 4), compressor)
    array = GpuChunkArray.from_zarr(_open(tmp_path / "a.zarr"), xp=np)
    for selection in [
        np.index_exp[...],
        np.index_exp[1:4, 2:6, 3:9],
        np.index_exp[4:, :, -3:],
        np.index_exp[2, 1:5],
        np.index_exp[..., 5],
        np.index_exp[0:0],
    ]:
        out = array[selection]
        assert out.dtype == data.dtype.newbyteorder("=")
        np.testing.assert_array_equal(out, data[selection])


def test_filters_and_fortran_order(tmp_path):
    data = _frames((4, 5, 6), np.int32)
    try:
        _create(
            tmp_path / "a.zarr",
            data,
            (3, 2, 6),
            numcodecs.Zlib(),
            filters=[numcodecs.Delta(dtype="<i4")],
            order="F",
        )
    except (ValueError, NotImplementedError, TypeError) as error:
        pytest.skip(f"this zarr can't write the array: {error}")
    array = GpuChunkArray.from_zarr(_open(tmp_path / "a.zarr"), xp=np)
    np.testing.assert_array_equal(array[...], data)
    np.testing.assert_array_equal(array[1:4, 1:3], data[1:4, 1:3])


def test_bad_selections_raise(tmp_path):
    _create(tmp_path / "a.zarr", _frames(), (1, 1, 8, 6), None)
    array = GpuChunkArray.from_zarr(_open(tmp_path / "a.zarr"), xp=np)
    with pytest.raises(IndexError, match="step 1"):
        array[::2]
    with pytest.raises(IndexError, match="out of bounds"):
        array[3]
    with pytest.raises(IndexError, match="too many"):
        array[0, 0, 0, 0, 0]


def test_object_arrays_are_refused(tmp_path):
    raw = {
        ".zarray": (
            '{"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "|O", '
            '"compressor": null, "fill_value": null, "order": "C", "filters": null}'
        ).encode()
    }

    class _Raw(dict):
        def get_many(self, keys):
            return [self.get(key) for key in keys]

    with pytest.raises(TypeError, match="dtype"):
        GpuChunkArray(_Raw(raw), "", xp=np)


def test_dask_blocks_are_whole_chunks(tmp_path):
    data = _frames((6, 4, 8, 6))
    _create(tmp_path / "a.zarr", data, (1, 1, 8, 6), _GpuZlib())
    array = GpuChunkArray.from_zarr(_open(tmp_path / "a.zarr"), xp=np)
    lazy = gpu_dask_array(array, chunks=(4, 2, -1, -1))
    assert lazy.chunks == ((4, 2), (2, 2), (8,), (6,))
    _GpuZlib.batches.clear()
    np.testing.assert_array_equal(lazy.compute(scheduler="sync"), data)
    assert sorted(_GpuZlib.batches) == [4, 4, 8, 8]


# Through file_reader and HyperSpy, still with NumPy standing in for CuPy.

hs = pytest.importorskip("hyperspy.api", reason="hyperspy not installed")


@pytest.fixture
def numpy_as_cupy(monkeypatch):
    import rsciio.zspy._api as zspy_api

    monkeypatch.setattr(_gpu, "import_cupy", lambda: np)
    monkeypatch.setattr(zspy_api, "import_cupy", lambda: np)
    decoded = []
    real_decode = GpuChunkArray._decode

    def counting_decode(self, buffers):
        decoded.append(len(buffers))
        return real_decode(self, buffers)

    monkeypatch.setattr(GpuChunkArray, "_decode", counting_decode)
    return decoded


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("store_type", ["local", "zip"])
def test_file_reader_gpu(tmp_path, numpy_as_cupy, lazy, store_type):
    from rsciio.zspy import file_reader

    data = _frames((4, 3, 8, 6))
    s = hs.signals.Signal2D(data)
    s.navigator = s.sum(axis=(2, 3))
    filename = tmp_path / "test.zspy"
    s.save(filename, store_type=store_type, chunks=(1, 1, 8, 6))

    signal = file_reader(filename, lazy=lazy, device="cuda", chunks=(2, -1, -1, -1))[0]
    out = signal["data"]
    if lazy:
        assert out.chunks == ((2, 2), (3,), (8,), (6,))
        out = out.compute(scheduler="sync")
    np.testing.assert_array_equal(out, data)
    # Only the signal's data went through the GPU reader: the navigator in
    # the metadata was read as usual.
    assert sum(numpy_as_cupy) == 12
    navigator = signal["metadata"]["_HyperSpy"]["_sig_navigator"]["data"]
    np.testing.assert_array_equal(np.asarray(navigator), data.sum(axis=(2, 3)))


def test_zip_store_is_memory_mapped(tmp_path, numpy_as_cupy, monkeypatch):
    # Single-file archives skip zarr's zip store: chunks are slices of a memory map.
    from rsciio.zspy import file_reader

    data = _frames((2, 2, 8, 6))
    filename = tmp_path / "test.zspy"
    hs.signals.Signal2D(data).save(filename, store_type="zip", chunks=(1, 1, 8, 6))
    seen = []
    real = _gpu.MappedZip.get_many

    def spy(self, keys):
        values = real(self, keys)
        seen.extend(type(v) for v in values)
        return values

    monkeypatch.setattr(_gpu.MappedZip, "get_many", spy)
    np.testing.assert_array_equal(file_reader(filename, device="cuda")[0]["data"], data)
    assert seen and all(t is memoryview for t in seen)


def test_bad_device_raises(tmp_path):
    from rsciio.zspy import file_reader

    with pytest.raises(ValueError, match="device must be"):
        file_reader(tmp_path / "missing.zspy", device="tpu")


def test_file_reader_gpu_keeps_ragged_on_host(tmp_path, numpy_as_cupy):
    from rsciio.zspy import file_reader

    ragged = np.empty((3,), dtype=object)
    for i in range(3):
        ragged[i] = np.arange(i + 1, dtype=float).reshape(-1, 1).repeat(2, axis=1)
    filename = tmp_path / "test.zspy"
    hs.signals.BaseSignal(ragged, ragged=True).save(filename)
    out = file_reader(filename, device="cuda")[0]["data"]
    assert numpy_as_cupy == []
    for i in range(3):
        np.testing.assert_array_equal(out[i], ragged[i])


def test_gpu_without_cupy_raises(tmp_path, monkeypatch):
    import builtins

    from rsciio.zspy import file_reader

    real_import = builtins.__import__

    def no_cupy(name, *args, **kwargs):
        if name == "cupy":
            raise ImportError("no cupy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_cupy)
    with pytest.raises(ImportError, match="needs CuPy"):
        file_reader(tmp_path / "missing.zspy", device="cuda")


# Real GPU decoding of rANS data, with CuPy, de-codecs and a CUDA device.


def _cuda_rans():
    cupy = pytest.importorskip("cupy", reason="cupy not installed")
    cuda = pytest.importorskip("decodecs.cuda", reason="de-codecs not installed")
    if not cuda.cuda_available():
        pytest.skip("no CUDA device")
    from decodecs.zspy import save_zspy

    return cupy, save_zspy


@pytest.mark.parametrize("lazy", [False, True])
def test_rans_zspy_decodes_into_cupy(tmp_path, lazy):
    # A single-file zspy in the DE camera's layout: one rANS chunk per frame,
    # some frames compressible and one constant frame stored raw.
    cupy, save_zspy = _cuda_rans()
    data = _frames((4, 5, 64, 48))
    data[1, 2] = 7
    filename = tmp_path / "test.zspy"
    save_zspy(filename, data)

    s = hs.load(filename, lazy=lazy, device="cuda")
    if lazy:
        assert isinstance(s.data._meta, cupy.ndarray)
        out = s.data.compute()
    else:
        out = s.data
    assert isinstance(out, cupy.ndarray)
    np.testing.assert_array_equal(out.get(), data)
    # The host path reads the same pixels.
    np.testing.assert_array_equal(hs.load(filename).data, data)
