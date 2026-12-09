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

import logging
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

hs = pytest.importorskip("hyperspy.api", reason="hyperspy not installed")
# zarr (because of numcodecs) is only supported on x86_64 machines
zarr = pytest.importorskip("zarr", reason="zarr not installed")

from rsciio.zspy._api import ZARR_V3  # noqa: E402

dname = Path(os.path.dirname(__file__)) / "data" / "zspy"

# Stores and behaviours that only exist under zarr 2. N5 support and the
# `DBMStore`/`LMDBStore`/`NestedDirectoryStore` classes were dropped in
# zarr 3 rather than renamed, and ragged arrays there rely on object codecs
# that have no zarr 3 equivalent.
zarr_v2_only = pytest.mark.skipif(ZARR_V3, reason="zarr 2 only API")
zarr_v3_only = pytest.mark.skipif(not ZARR_V3, reason="requires zarr 3")
_v2_stores = [] if ZARR_V3 else [zarr.N5Store, zarr.ZipStore]


class TestZspy:
    @pytest.fixture
    def signal(self):
        data = np.ones((10, 10, 10, 10))
        s = hs.signals.Signal1D(data)
        return s

    @zarr_v2_only
    @pytest.mark.parametrize("store_class", _v2_stores)
    def test_save_store(self, signal, tmp_path, store_class):
        filename = tmp_path / "test_save_store.zspy"
        store = store_class(path=filename)
        signal.save(store)

        if store_class is zarr.ZipStore:
            assert os.path.isfile(filename)
        else:
            assert os.path.isdir(filename)

        store2 = store_class(path=filename)
        signal2 = hs.load(store2)

        np.testing.assert_array_equal(signal2.data, signal.data)

    @zarr_v2_only
    @pytest.mark.parametrize("close_file", [True, False])
    def test_save_ZipStore_close_file(self, signal, tmp_path, close_file):
        filename = tmp_path / "test_zip_Store.zspy"
        store = zarr.ZipStore(path=filename)
        signal.save(store, close_file=close_file)

        assert os.path.isfile(filename)

        s2 = hs.load(filename)
        np.testing.assert_array_equal(s2.data, signal.data)

    @zarr_v2_only
    def test_save_ZipStore_mode_warning(self, signal, tmp_path, caplog):
        filename = tmp_path / "test.zspy"
        store = zarr.ZipStore(path=filename)
        signal.save(store)

        with caplog.at_level(logging.WARNING):
            _ = hs.load(filename, mode="r+")
            assert "Specifying `mode` " in caplog.text

    @zarr_v2_only
    def test_save_wrong_store(self, signal, tmp_path, caplog):
        filename = tmp_path / "testmodels.zspy"
        store = zarr.N5Store(path=filename)
        signal.save(store)

        store2 = zarr.N5Store(path=filename)
        s2 = hs.load(store2)
        np.testing.assert_array_equal(s2.data, signal.data)

        store2 = zarr.NestedDirectoryStore(path=filename)
        with pytest.raises(Exception):
            with caplog.at_level(logging.ERROR):
                _ = hs.load(store2)

    @pytest.mark.parametrize("overwrite", [None, True, False])
    def test_overwrite(self, signal, overwrite, tmp_path):
        filename = tmp_path / "testmodels.zspy"
        signal.save(filename=filename)
        signal2 = signal * 2
        signal2.save(filename=filename, overwrite=overwrite)
        if overwrite is None:
            np.testing.assert_array_equal(signal.data, hs.load(filename).data)
        elif overwrite:
            np.testing.assert_array_equal(signal2.data, hs.load(filename).data)
        else:
            np.testing.assert_array_equal(signal.data, hs.load(filename).data)

    @zarr_v2_only
    def test_compression_opts(self, tmp_path):
        self.filename = tmp_path / "testfile.zspy"
        from numcodecs import Blosc

        comp = Blosc(cname="zstd", clevel=1, shuffle=Blosc.SHUFFLE)
        hs.signals.BaseSignal([1, 2, 3]).save(self.filename, compressor=comp)
        f = zarr.open(self.filename.__str__(), mode="r+")
        d = f["Experiments/__unnamed__/data"]
        assert d.compressor == comp

    def test_ragged_vectors_use_csr_encoding(self, tmp_path):
        # A numeric ragged array with a uniform trailing shape (e.g. one
        # (N_i, 2) array of vectors per position) must be written with the
        # dense CSR (values + offsets) encoding, not the generic per-cell
        # object-dtype encoding (see `flatten_to_csr`).
        filename = tmp_path / "testfile.zspy"
        rng = np.random.default_rng(0)
        data = np.empty((4, 3), dtype=object)
        for ind in np.ndindex(data.shape):
            data[ind] = rng.random((rng.integers(0, 5), 2)).astype(np.float32)

        hs.signals.BaseSignal(data, ragged=True).save(filename)

        f = zarr.open(filename.__str__(), mode="r")
        d = f["Experiments/__unnamed__/data"]
        assert d.dtype != object
        assert d.attrs["_ragged_encoding"] == "csr"
        assert d.attrs["_ragged_nav_shape"] == [4, 3]
        assert "_ragged_offsets_data" in f["Experiments/__unnamed__"]
        assert "_ragged_shapes_data" not in f["Experiments/__unnamed__"]

    @pytest.mark.parametrize(
        "cells",
        [
            [np.array(["a", "bb"]), np.array(["ünïcode ✓", ""]), np.array([], "U1")],
            [["a", "bb"], ["c"], ["d", "e", "f"]],
            [
                np.array([["a", "b"]]),
                np.array([["c", "d"], ["e", "ffff"]]),
                np.empty((0, 2), "U1"),
            ],
            ["a", "bbb", ""],
        ],
        ids=["arrays", "lists", "2d", "single"],
    )
    @pytest.mark.parametrize("lazy", [False, True])
    def test_ragged_strings_use_csr_encoding(self, tmp_path, cells, lazy):
        # Ragged strings are stored as CSR with a vlen-utf8 `values` array, a
        # codec both zarr 2 and zarr 3 read (zarr 3 has no MsgPack type).
        filename = tmp_path / "strings.zspy"
        data = np.empty((3,), dtype=object)
        for i, cell in enumerate(cells):
            data[i] = cell
        hs.signals.BaseSignal(data, ragged=True).save(filename)

        f = zarr.open(filename.__str__(), mode="r")
        d = f["Experiments/__unnamed__/data"]
        assert d.attrs["_ragged_encoding"] == "csr"
        assert [c.codec_id for c in d.filters] == ["vlen-utf8"]
        assert "_ragged_shapes_data" not in f["Experiments/__unnamed__"]
        assert d.attrs.get("_ragged_scalar_cells", False) is isinstance(cells[0], str)

        s2 = hs.load(filename, lazy=lazy)
        out = s2.data.compute() if lazy else s2.data
        for i, cell in enumerate(cells):
            if isinstance(cell, str):
                assert isinstance(out[i], str)
                assert out[i] == cell
            else:
                # Unicode again, whichever string dtype zarr returned.
                assert out[i].dtype.kind == "U"
                np.testing.assert_array_equal(out[i], np.asarray(cell))

    @zarr_v2_only
    @pytest.mark.parametrize("heterogeneous", ["shape", "dtype"])
    def test_ragged_heterogeneous_uses_generic_encoding(self, tmp_path, heterogeneous):
        # Ragged data that doesn't fit the CSR encoding's "uniform trailing
        # shape, single dtype" requirement must fall back to the generic
        # object-dtype/shapes-sidecar mechanism. Mixed dtypes matter in
        # particular: CSR concatenates all cells into one buffer, which would
        # silently coerce them to a common dtype if the predicate accepted it.
        filename = tmp_path / "testfile.zspy"
        rng = np.random.default_rng(0)
        data = np.empty((5,), dtype=object)
        for index in np.ndindex(data.shape):
            i = index[0]
            if heterogeneous == "shape":
                data[index] = rng.random((i + 1, 2 + (i % 2)))
            else:
                dtype = np.int32 if i % 2 else np.float64
                data[index] = rng.random((i + 1, 2)).astype(dtype)

        hs.signals.BaseSignal(data, ragged=True).save(filename)

        f = zarr.open(filename.__str__(), mode="r")
        d = f["Experiments/__unnamed__/data"]
        assert d.dtype == object
        assert "_ragged_encoding" not in d.attrs
        assert "_ragged_shapes_data" in f["Experiments/__unnamed__"]
        assert "_ragged_offsets_data" not in f["Experiments/__unnamed__"]

    @pytest.mark.parametrize("compressor", (None, "default", "blosc"))
    def test_compression(self, compressor, tmp_path):
        if compressor == "blosc":
            from numcodecs import Blosc

            compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
        s = hs.signals.Signal1D(np.ones((3, 3)))
        s.save(
            tmp_path / "test_compression.zspy", overwrite=True, compressor=compressor
        )
        _ = hs.load(tmp_path / "test_compression.zspy")


def test_non_valid_zspy(tmp_path, caplog):
    filename = tmp_path / "testfile.zspy"
    data = np.arange(10)

    if ZARR_V3:
        f = zarr.create_group(filename)
        f.create_array("dataset", shape=data.shape, dtype=data.dtype)
    else:
        f = zarr.group(filename)
        f.create_dataset("dataset", data=data)

    with pytest.raises(IOError):
        with caplog.at_level(logging.ERROR):
            _ = hs.load(filename)


@pytest.mark.parametrize(
    "fname",
    [
        "signal1d_10x10-DirectoryStore.zspy",
        "signal1d_10x10-NestedDirectoryStore.zspy",
        "signal1d_10x10-ZipStore.zspy",
    ],
)
def test_read_zspy_saved_with_zarr_v2(fname):
    """Test reading a zspy file saved with zarr v2 and different stores."""
    fname = dname / fname

    s = hs.load(fname)
    assert s.data.shape == (10, 10)
    assert s.axes_manager.signal_shape == (10,)


def test_read_zspy_saved_with_zarr_v2_ragged_markers():
    """
    Test reading a zspy file with ragged markers saved with zarr v2.

    File created with the following code:

    import hyperspy.api as hs
    import numpy as np

    data = np.arange(20*10*10).reshape((20, 10, 10))
    s = hs.signals.Signal2D(data)

    offsets = np.empty(s.axes_manager.navigation_shape, dtype=object)
    for ind in np.ndindex(offsets.shape):
        i = ind[0] / 2
        offsets[ind] = [i, i]
    m = hs.plot.markers.Points(
        offsets=offsets,
        facecolor='orange',
        )

    s.plot()
    s.add_marker(m, permanent=True)
    s.save("signal2d_20x10x10-ragged_markers.zspy", store_type="zip")
    """
    fname = dname / "signal2d_20x10x10-ragged_markers.zspy"

    s = hs.load(fname)
    assert s.data.shape == (20, 10, 10)
    m = s.metadata.Markers.Points
    # The position of the markers increase by 0.5 in each dimension
    # with increase the navigation position
    for i, array in enumerate(m.kwargs["offsets"]):
        np.testing.assert_allclose(array, [i / 2, i / 2])


def test_read_zspy_saved_with_zarr_v2_ragged_markers_unicode():
    """
    Test reading a zspy file with ragged markers and unicode dtype
    saved with zarr v2.

    File created with the following code:

    import hyperspy.api as hs
    import numpy as np

    data = np.ones((5, 10, 10))
    s = hs.signals.Signal2D(data)

    offsets = np.empty(s.axes_manager.navigation_shape, dtype=object)
    texts = np.empty(s.axes_manager.navigation_shape, dtype=object)
    for index in np.ndindex(offsets.shape):
        i = index[0]
        offsets[index] = [i/2, i/2]
        texts[index] = np.array(["a" * (i + 1), "b",][: i + 2])
    m = hs.plot.markers.Texts(
        offsets=offsets,
        texts=texts,
        sizes=3,
        facecolor="black",
    )

    s.add_marker(m, permanent=True)
    s.save("signal2d_20x10x10-ragged_markers_unicode.zspy", store_type="zip")
    """
    fname = dname / "signal2d_20x10x10-ragged_markers_unicode.zspy"

    s = hs.load(fname)
    assert s.data.shape == (5, 10, 10)
    m = s.metadata.Markers.Texts
    assert m.kwargs["offsets"].dtype == object
    assert m.kwargs["texts"].dtype == object
    np.testing.assert_equal(m.kwargs["texts"][0], ["a", "b"])
    np.testing.assert_equal(m.kwargs["texts"][1], ["aa", "b"])


def test_read_zspy_saved_with_zarr_v2_structured_array():
    """
    Test reading a zspy file with structured arrays saved with zarr v2.
    A multidimensional model is good example of a structured array, because
    the parameters map is a structured array.

    import numpy as np
    import hyperspy.api as hs

    # Generate the data and make the spectrum
    data = np.arange(1000, dtype=np.int64).reshape((10, 100))
    s = hs.signals.Signal1D(data)
    s.add_poissonian_noise(random_state=0)

    m = s.create_model()
    line = hs.model.components1D.Expression("a * x + b", name="Affine")
    m.append(line)

    m.multifit()
    m.store()
    s.save("signal1d_10x100-model.zspy", store_type="zip")

    """
    fname = dname / "signal1d_10x100-model.zspy"

    s = hs.load(fname)
    m = s.models.restore("a")

    assert m[0].a.map.dtype == np.dtype(
        [("values", "<f8"), ("std", "<f8"), ("is_set", bool)]
    )


@pytest.mark.parametrize("store_type", ["local", "zip"])
def test_save_store(store_type, tmp_path):
    filename = tmp_path / f"test_save_{store_type}.zspy"

    data = np.ones((10, 10, 10, 10))
    s = hs.signals.Signal1D(data)
    s.save(filename, store_type=store_type)

    if store_type == "zip":
        assert zipfile.is_zipfile(filename)
    else:
        assert filename.is_dir()

    s2 = hs.load(filename)
    np.testing.assert_allclose(s2.data, s.data)


def test_save_store_error(tmp_path):
    # ValueError if store_type is not None and a zarr store
    # is passed to filename
    data = np.ones((10, 10, 10, 10))
    s = hs.signals.Signal1D(data)

    with pytest.raises(ValueError, match="one of 'local' or 'zip'."):
        s.save(tmp_path / "test0.zspy", store_type="unsupported_store_type")


@zarr_v2_only
def test_save_store_error_store_passed(tmp_path):
    # Passing a store object rather than a path. Skipped under zarr 3 because
    # hyperspy detects "a store was passed" with `isinstance(filename,
    # MutableMapping)`, and zarr 3 stores derive from `zarr.abc.store.Store`
    # instead, so the store never reaches rsciio -- hyperspy treats it as a
    # path and raises TypeError. Needs a fix on the hyperspy side.
    s = hs.signals.Signal1D(np.ones((10, 10, 10, 10)))
    store = zarr.storage.ZipStore(tmp_path / "test1.zspy")
    with pytest.raises(
        ValueError, match="The `store_type` parameter must be None if a zarr "
    ):
        s.save(filename=store, store_type="zip")


class TestConsolidateMetadata:
    """Tests for consolidated metadata in ZSPY files."""

    @pytest.fixture
    def signal(self):
        data = np.ones((10, 10, 10, 10))
        s = hs.signals.Signal1D(data)
        s.metadata.General.title = "test consolidate metadata"
        return s

    def test_consolidate_default_creates_zmetadata(self, signal, tmp_path):
        """consolidate=True (default) creates .zmetadata in the store."""
        filename = tmp_path / "test_consolidate_default.zspy"
        signal.save(filename, store_type="zip")
        # zarr.open() auto-detects consolidated metadata
        # but we verify .zmetadata exists in the store
        assert ".zmetadata" in zipfile.ZipFile(filename).namelist()

    def test_consolidate_false_no_zmetadata(self, signal, tmp_path):
        """consolidate=False does NOT create .zmetadata."""
        filename = tmp_path / "test_consolidate_false.zspy"
        signal.save(filename, store_type="zip", consolidate=False)
        assert ".zmetadata" not in zipfile.ZipFile(filename).namelist()

    def test_consolidate_explicit_true(self, signal, tmp_path):
        """consolidate=True explicitly creates .zmetadata."""
        filename = tmp_path / "test_consolidate_explicit.zspy"
        signal.save(filename, store_type="zip", consolidate=True)
        assert ".zmetadata" in zipfile.ZipFile(filename).namelist()

    def test_consolidate_round_trip_data_integrity(self, signal, tmp_path):
        """Data and metadata survive round-trip with consolidate=True."""
        filename = tmp_path / "test_consolidate_rt.zspy"
        signal.save(filename, store_type="zip")

        s2 = hs.load(filename)
        np.testing.assert_array_equal(s2.data, signal.data)
        assert s2.metadata.General.title == "test consolidate metadata"

    def test_consolidate_round_trip_no_consolidate(self, signal, tmp_path):
        """Data and metadata survive round-trip with consolidate=False."""
        filename = tmp_path / "test_consolidate_no_rt.zspy"
        signal.save(filename, store_type="zip", consolidate=False)

        s2 = hs.load(filename)
        np.testing.assert_array_equal(s2.data, signal.data)
        assert s2.metadata.General.title == "test consolidate metadata"

    def test_consolidate_with_complex_metadata(self, tmp_path):
        """Consolidated metadata works with nested metadata objects."""
        data = np.arange(12 * 25 * 48, dtype=float).reshape(12, 25, 48)
        s = hs.signals.Signal1D(data)
        s.axes_manager[0].name = "x"
        s.axes_manager[1].name = "y"
        s.axes_manager[2].name = "energy"
        s.axes_manager[2].units = "eV"
        s.metadata.General.title = "nested metadata test"
        s.metadata.Signal.quantity = "intensity"

        filename = tmp_path / "test_consolidate_complex.zspy"
        s.save(filename, store_type="zip")

        # Verify .zmetadata exists
        assert ".zmetadata" in zipfile.ZipFile(filename).namelist()

        # Round-trip
        s2 = hs.load(filename)
        np.testing.assert_allclose(s2.data, s.data)
        assert s2.metadata.General.title == "nested metadata test"
        assert s2.metadata.Signal.quantity == "intensity"
        assert s2.axes_manager["x"].name == "x"
        assert s2.axes_manager["energy"].units == "eV"

    def test_consolidate_preserves_metadata_across_formats(self, signal, tmp_path):
        """consolidate=True does not change data when saving with different settings."""
        # Save normally with consolidate=True
        f1 = tmp_path / "test_consolidate_cmp_a.zspy"
        signal.save(f1, store_type="zip", consolidate=True)
        s1 = hs.load(f1)

        # Save with consolidate=False
        f2 = tmp_path / "test_consolidate_cmp_b.zspy"
        signal.save(f2, store_type="zip", consolidate=False)
        s2 = hs.load(f2)

        # Data should be identical regardless of consolidate setting
        np.testing.assert_array_equal(s1.data, s2.data)
        assert s1.metadata.General.title == s2.metadata.General.title


@zarr_v3_only
@pytest.mark.parametrize("lazy", [False, True])
def test_save_ragged_numeric_zarr3(tmp_path, lazy):
    # Numeric ragged arrays sharing a trailing shape use the CSR encoding,
    # which needs no object codec, so zarr 3 can write them, lazily too.
    data = np.empty((2, 3), dtype=object)
    for i in np.ndindex(data.shape):
        data[i] = np.arange((i[0] + 1) * (i[1] + 2) * 2, dtype=float).reshape(-1, 2)
    s = hs.signals.BaseSignal(data, ragged=True)
    if lazy:
        s = s.as_lazy()
    s.save(tmp_path / "ragged.zspy")
    s2 = hs.load(tmp_path / "ragged.zspy")
    for i in np.ndindex(data.shape):
        np.testing.assert_array_equal(s2.data[i], data[i])


def _ragged_mixed_shapes():
    data = np.empty((2,), dtype=object)
    data[0] = np.zeros((2, 2))
    data[1] = np.zeros((1, 3))
    return data


@zarr_v3_only
@pytest.mark.parametrize("lazy", [False, True])
def test_save_ragged_mixed_shapes_zarr3_raises(tmp_path, lazy):
    # Cells of mixed trailing shapes still need zarr 2's VLenArray codec. The
    # failure must say so rather than surfacing an error from deep inside
    # zarr, and it must come before an existing file is opened for writing,
    # lazy data included.
    filename = tmp_path / "ragged.zspy"
    hs.signals.Signal1D(np.arange(10.0)).save(filename)
    s = hs.signals.BaseSignal(_ragged_mixed_shapes(), ragged=True)
    if lazy:
        s = s.as_lazy()
    with pytest.raises(
        NotImplementedError, match="cannot be saved to zspy with zarr 3"
    ):
        s.save(filename, overwrite=True)
    np.testing.assert_array_equal(hs.load(filename).data, np.arange(10.0))


@zarr_v3_only
def test_save_ragged_unsaveable_zarr3_write_dataset_false(tmp_path):
    # With write_dataset=False the main data is not written, so ragged data
    # zarr 3 cannot write there must not block a metadata-only save.
    filename = tmp_path / "ragged.zspy"
    numeric = np.empty((2,), dtype=object)
    numeric[0] = np.zeros((2, 2))
    numeric[1] = np.ones((3, 2))
    hs.signals.BaseSignal(numeric, ragged=True).save(filename)
    s = hs.signals.BaseSignal(_ragged_mixed_shapes(), ragged=True)
    s.metadata.Signal.quantity = "updated"
    s.save(filename, overwrite=True, write_dataset=False)
    s2 = hs.load(filename)
    assert s2.metadata.Signal.quantity == "updated"
    for i in range(2):
        np.testing.assert_array_equal(s2.data[i], numeric[i])


@pytest.mark.parametrize("lazy", [False, True])
def test_save_load_dict_store(lazy):
    # A plain mapping is a valid zarr store with either zarr version. HyperSpy
    # does not pass a dict through, so call the rsciio API directly.
    from rsciio.zspy import file_reader, file_writer

    s = hs.signals.Signal1D(np.arange(12.0).reshape(3, 4))
    signal = s._to_dictionary(add_models=True)
    signal["package_info"] = {"package": "hyperspy", "package_version": "2"}
    store = {}
    file_writer(store, signal)
    d = file_reader(store, lazy=lazy)[0]
    np.testing.assert_array_equal(np.asarray(d["data"]), s.data)


@pytest.mark.parametrize("trailing", [(0,), (2, 0)])
@pytest.mark.parametrize("extension", ["zspy", "hspy"])
def test_save_ragged_empty_trailing_dimension(tmp_path, trailing, extension):
    # Cells with a zero-length trailing dimension give an empty CSR buffer
    # such as (5, 0), which must not get an explicit (zero) chunk shape.
    data = np.empty((2,), dtype=object)
    data[0] = np.zeros((2,) + trailing)
    data[1] = np.zeros((3,) + trailing)
    filename = tmp_path / f"ragged.{extension}"
    hs.signals.BaseSignal(data, ragged=True).save(filename)
    s2 = hs.load(filename)
    for i in range(2):
        np.testing.assert_array_equal(s2.data[i], data[i])


LEGACY_RAGGED = Path(__file__).parent / "data" / "zspy" / "legacy_ragged_zarr2.zspy"


@pytest.mark.parametrize("lazy", [False, True])
def test_read_legacy_ragged_zarr2_file(lazy):
    # Written by rsciio 0.16 under zarr 2 (VLenArray/MsgPack object codecs).
    # zarr 3 cannot open these arrays, so they are decoded by rsciio itself.
    s = hs.load(LEGACY_RAGGED, lazy=lazy)
    if lazy:
        s.compute()
    assert s.data.shape == (2, 3)
    for i in np.ndindex(2, 3):
        expected = np.arange((i[0] * 3 + i[1] + 1) * 2, dtype=float).reshape(-1, 2)
        np.testing.assert_array_equal(s.data[i], expected)


@zarr_v3_only
def test_legacy_group_nested_membership():
    # The reader tests nested paths such as "Analysis/models" with `in`; the
    # wrapper used for legacy files must answer them like zarr.Group does.
    from rsciio.zspy._api import _open_zspy_group, _validate_zspy_codecs
    from rsciio.zspy._compat import LegacyAwareGroup

    store = zarr.storage.ZipStore(LEGACY_RAGGED, mode="r")
    try:
        group = _open_zspy_group(store, _validate_zspy_codecs(store), mode="r")
        assert isinstance(group, LegacyAwareGroup)
        assert "Experiments" in group
        assert "Experiments/legacy ragged/data" in group
        assert "/Experiments/legacy ragged/metadata/General" in group
        assert "Experiments/legacy ragged/missing" not in group
        assert "Experiments/legacy ragged/data/x" not in group
        assert "Analysis/models" not in group
    finally:
        store.close()


def test_consolidated_metadata_pickle_rejected(tmp_path):
    # zarr 3 opens arrays from .zmetadata by default, so a Pickle codec that
    # only appears there must be rejected as well as one in .zarray.
    import json

    filename = tmp_path / "poisoned.zspy"
    hs.signals.Signal1D(np.arange(10.0)).save(filename)
    zmeta = json.loads((filename / ".zmetadata").read_text())
    key = next(k for k in zmeta["metadata"] if k.endswith("data/.zarray"))
    zmeta["metadata"][key]["compressor"] = {"id": "pickle", "protocol": 5}
    (filename / ".zmetadata").write_text(json.dumps(zmeta))
    with pytest.raises(ValueError, match="Unsafe ZSPY codec 'pickle'"):
        hs.load(filename)
