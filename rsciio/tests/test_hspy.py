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

import importlib
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import dask.array as da
import numpy as np
import pytest

from rsciio.utils._tests import assert_deep_almost_equal
from rsciio.utils._tools import get_file_handle

hs = pytest.importorskip("hyperspy.api", reason="hyperspy not installed")
h5py = pytest.importorskip("h5py", reason="h5py not installed")

from hyperspy.axes import (  # noqa: E402
    AxesManager,
    DataAxis,
    FunctionalDataAxis,
    UniformDataAxis,
)
from hyperspy.decorators import lazifyTestClass  # noqa: E402
from hyperspy.exceptions import (  # noqa: E402
    UnsafeLegacyContent,
    VisibleDeprecationWarning,
)
from hyperspy.misc.test_utils import sanitize_dict as san_dict  # noqa: E402


def xfail_zarr3_ragged(request, file):
    """Ragged arrays of mixed shapes or dtypes need zarr 2 object codecs.

    Under zarr 3 the zspy writer must refuse them with NotImplementedError;
    strict, so these start failing once that is lifted.
    """
    try:
        from rsciio.zspy._compat import ZARR_V3
    except ImportError:
        return
    if ZARR_V3 and str(file).endswith("zspy"):
        request.applymarker(
            pytest.mark.xfail(
                raises=NotImplementedError,
                strict=True,
                reason="ragged arrays not CSR-encodable need zarr<3 for zspy",
            )
        )


from rsciio._hierarchical import get_signal_chunks  # noqa: E402

TEST_DATA_PATH = Path(__file__).parent / "data" / "hspy"
TEST_NPZ_DATA_PATH = Path(__file__).parent / "data" / "npz"


if importlib.util.find_spec("zarr") is None:
    zspy_marker = pytest.mark.parametrize("file", ["test.hspy"])
else:
    zspy_marker = pytest.mark.parametrize("file", ["test.hspy", "test.zspy"])


data = np.array(
    [
        4066.0,
        3996.0,
        3932.0,
        3923.0,
        5602.0,
        5288.0,
        7234.0,
        7809.0,
        4710.0,
        5015.0,
        4366.0,
        4524.0,
        4832.0,
        5474.0,
        5718.0,
        5034.0,
        4651.0,
        4613.0,
        4637.0,
        4429.0,
        4217.0,
    ]
)
example1_original_metadata = {
    "BEAMDIAM -nm": 100.0,
    "BEAMKV   -kV": 120.0,
    "CHOFFSET": -168.0,
    "COLLANGLE-mR": 3.4,
    "CONVANGLE-mR": 1.5,
    "DATATYPE": "XY",
    "DATE": "01-OCT-1991",
    "DWELLTIME-ms": 100.0,
    "ELSDET": "SERIAL",
    "EMISSION -uA": 5.5,
    "FORMAT": "EMSA/MAS Spectral Data File",
    "MAGCAM": 100.0,
    "NCOLUMNS": 1.0,
    "NPOINTS": 20.0,
    "OFFSET": 520.13,
    "OPERMODE": "IMAG",
    "OWNER": "EMSA/MAS TASK FORCE",
    "PROBECUR -nA": 12.345,
    "SIGNALTYPE": "ELS",
    "THICKNESS-nm": 50.0,
    "TIME": "12:00",
    "TITLE": "NIO EELS OK SHELL",
    "VERSION": "1.0",
    "XLABEL": "Energy",
    "XPERCHAN": 3.1,
    "XUNITS": "eV",
    "YLABEL": "Counts",
    "YUNITS": "Intensity",
}


class Example1:
    "Used as a base class for the TestExample classes below"

    def test_data(self):
        assert [
            4066.0,
            3996.0,
            3932.0,
            3923.0,
            5602.0,
            5288.0,
            7234.0,
            7809.0,
            4710.0,
            5015.0,
            4366.0,
            4524.0,
            4832.0,
            5474.0,
            5718.0,
            5034.0,
            4651.0,
            4613.0,
            4637.0,
            4429.0,
            4217.0,
        ] == self.s.data.tolist()

    def test_original_metadata(self):
        assert example1_original_metadata == self.s.original_metadata.as_dictionary()


class TestExample1_12(Example1):
    def setup_method(self, method):
        self.s = hs.load(TEST_DATA_PATH / "example1_v1.2.hdf5", reader="HSPY")

    def test_date(self):
        assert self.s.metadata.General.date == "1991-10-01"

    def test_time(self):
        assert self.s.metadata.General.time == "12:00:00"


class TestExample1_10(Example1):
    def setup_method(self, method):
        self.s = hs.load(TEST_DATA_PATH / "example1_v1.0.hdf5", reader="HSPY")


class TestExample1_11(Example1):
    def setup_method(self, method):
        self.s = hs.load(TEST_DATA_PATH / "example1_v1.1.hdf5", reader="HSPY")


class TestLoadingNewSavedMetadata:
    def setup_method(self, method):
        self.s = hs.load(TEST_DATA_PATH / "with_lists_etc.hdf5", reader="HSPY")

    def test_signal_inside(self):
        np.testing.assert_array_almost_equal(
            self.s.data, self.s.metadata.Signal.Noise_properties.variance.data
        )

    def test_empty_things(self):
        assert self.s.metadata.test.empty_list == []
        assert self.s.metadata.test.empty_tuple == ()

    def test_simple_things(self):
        assert self.s.metadata.test.list == [42]
        assert self.s.metadata.test.tuple == (1, 2)

    def test_inside_things(self):
        assert self.s.metadata.test.list_inside_list == [42, 137, [0, 1]]
        assert self.s.metadata.test.list_inside_tuple == (137, [42, 0])
        assert self.s.metadata.test.tuple_inside_tuple == (137, (123, 44))
        assert self.s.metadata.test.tuple_inside_list == [137, (123, 44)]

    @pytest.mark.xfail(reason="dill is not guaranteed to load across Python versions")
    def test_binary_string(self):
        import dill

        # apparently pickle is not "full" and marshal is not
        # backwards-compatible
        f = dill.loads(self.s.metadata.test.binary_string)
        assert f(3.5) == 4.5


class TestSavingMetadataContainers:
    def setup_method(self, method):
        self.s = hs.signals.BaseSignal([0.1])

    @zspy_marker
    def test_save_unicode(self, tmp_path, file):
        s = self.s
        s.metadata.set_item("test", ["a", "b", "\u6f22\u5b57"])
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        assert isinstance(s2.metadata.test[0], str)
        assert isinstance(s2.metadata.test[1], str)
        assert isinstance(s2.metadata.test[2], str)
        assert s2.metadata.test[2] == "\u6f22\u5b57"

    @pytest.mark.xfail(reason="osx is slow occasionally")
    @zspy_marker
    def test_save_long_list(self, tmp_path, file):
        s = self.s
        s.metadata.set_item("long_list", list(range(10000)))
        start = time.time()
        fname = tmp_path / file
        s.save(fname)
        end = time.time()
        # It should finish in less that 2 s on CI
        assert end - start < 2.0

    @zspy_marker
    def test_numpy_only_inner_lists(self, tmp_path, file):
        s = self.s
        s.metadata.set_item("test", [[1.0, 2], ("3", 4)])
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        assert isinstance(s2.metadata.test, list)
        assert isinstance(s2.metadata.test[0], list)
        assert isinstance(s2.metadata.test[1], tuple)

    @pytest.mark.xfail(sys.platform == "win32", reason="randomly fails in win32")
    @zspy_marker
    def test_numpy_general_type(self, tmp_path, file):
        s = self.s
        s.metadata.set_item("test", np.array([[1.0, 2], ["3", 4]]))
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        np.testing.assert_array_equal(s2.metadata.test, s.metadata.test)

    @pytest.mark.xfail(sys.platform == "win32", reason="randomly fails in win32")
    @zspy_marker
    def test_list_general_type(self, tmp_path, file):
        s = self.s
        s.metadata.set_item("test", [[1.0, 2], ["3", 4]])
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        assert isinstance(s2.metadata.test[0][0], float)
        assert isinstance(s2.metadata.test[0][1], float)
        assert isinstance(s2.metadata.test[1][0], str)
        assert isinstance(s2.metadata.test[1][1], str)

    @pytest.mark.xfail(sys.platform == "win32", reason="randomly fails in win32")
    @zspy_marker
    def test_general_type_not_working(self, tmp_path, file):
        s = self.s
        s.metadata.set_item("test", (hs.signals.BaseSignal([1]), 0.1, "test_string"))
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        assert isinstance(s2.metadata.test, tuple)
        assert isinstance(s2.metadata.test[0], hs.signals.Signal1D)
        assert isinstance(s2.metadata.test[1], float)
        assert isinstance(s2.metadata.test[2], str)

    @zspy_marker
    def test_unsupported_type(self, tmp_path, file):
        s = self.s
        s.metadata.set_item("test", hs.roi.Point2DROI(1, 2))
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        assert "test" not in s2.metadata

    @zspy_marker
    def test_date_time(self, tmp_path, file):
        s = self.s
        date, time = "2016-08-05", "15:00:00.450"
        s.metadata.General.date = date
        s.metadata.General.time = time
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        assert s2.metadata.General.date == date
        assert s2.metadata.General.time == time

    @zspy_marker
    def test_general_metadata(self, tmp_path, file):
        s = self.s
        notes = "Dummy notes"
        authors = "Author 1, Author 2"
        doi = "doi"
        s.metadata.General.notes = notes
        s.metadata.General.authors = authors
        s.metadata.General.doi = doi
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        assert s2.metadata.General.notes == notes
        assert s2.metadata.General.authors == authors
        assert s2.metadata.General.doi == doi

    @zspy_marker
    def test_quantity(self, tmp_path, file):
        s = self.s
        quantity = "Intensity (electron)"
        s.metadata.Signal.quantity = quantity
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        assert s2.metadata.Signal.quantity == quantity

    @zspy_marker
    def test_save_axes_manager(self, tmp_path, file):
        s = self.s
        s.metadata.set_item("test", s.axes_manager)
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        # strange because you need the encoding...
        assert isinstance(s2.metadata.test, AxesManager)

    @zspy_marker
    def test_title(self, tmp_path, file):
        s = self.s
        fname = tmp_path / file
        s.metadata.General.title = "__unnamed__"
        s.save(fname)
        s2 = hs.load(fname)
        assert s2.metadata.General.title == ""

    @zspy_marker
    def test_save_empty_tuple(self, tmp_path, file):
        s = self.s
        s.metadata.set_item("test", ())
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        # strange because you need the encoding...
        assert s2.metadata.test == s.metadata.test

    @zspy_marker
    def test_save_bytes(self, tmp_path, file):
        s = self.s
        byte_message = bytes("testing", "utf-8")
        s.metadata.set_item("test", byte_message)
        fname = tmp_path / file
        s.save(fname)
        s2 = hs.load(fname)
        assert s2.metadata.test == s.metadata.test.decode()

    def test_metadata_binned_deprecate(self):
        with pytest.warns(UserWarning, match="Loading old file"):
            s = hs.load(TEST_DATA_PATH / "example2_v2.2.hspy")
        assert s.metadata.has_item("Signal.binned") is False
        assert s.axes_manager[-1].is_binned is False

    def test_metadata_update_to_v3_1(self):
        md = {
            "Acquisition_instrument": {
                "SEM": {"Stage": {"tilt_alpha": 5.0}},
                "TEM": {
                    "Detector": {"Camera": {"exposure": 0.20000000000000001}},
                    "Stage": {"tilt_alpha": 10.0},
                    "acquisition_mode": "TEM",
                    "beam_current": 0.0,
                    "beam_energy": 200.0,
                    "camera_length": 320.00000000000006,
                    "microscope": "FEI Tecnai",
                },
            },
            "General": {
                "date": "2014-07-09",
                "original_filename": "test_diffraction_pattern.dm3",
                "time": "18:56:37",
                "title": "test_diffraction_pattern",
                "FileIO": {
                    "0": {
                        "operation": "load",
                        "hyperspy_version": hs.__version__,
                        "io_plugin": "rsciio.hspy",
                    }
                },
            },
            "Signal": {
                "Noise_properties": {
                    "Variance_linear_model": {"gain_factor": 1.0, "gain_offset": 0.0}
                },
                "quantity": "Intensity",
                "signal_type": "",
            },
            "_HyperSpy": {
                "Folding": {
                    "original_axes_manager": None,
                    "original_shape": None,
                    "signal_unfolded": False,
                    "unfolded": False,
                }
            },
        }
        s = hs.load(TEST_DATA_PATH / "example2_v3.1.hspy")
        # delete timestamp from metadata since it's runtime dependent
        del s.metadata.General.FileIO.Number_0.timestamp
        assert_deep_almost_equal(s.metadata.as_dictionary(), md)


def test_none_metadata():
    s = hs.load(TEST_DATA_PATH / "none_metadata.hdf5", reader="HSPY")
    assert s.metadata.should_be_None is None


def test_rgba16():
    print(TEST_DATA_PATH)  # noqa: T201
    with pytest.warns(VisibleDeprecationWarning):
        #  The binned attribute has been moved from metadata.Signal
        s = hs.load(TEST_DATA_PATH / "test_rgba16.hdf5", reader="HSPY")
    data = np.load(TEST_NPZ_DATA_PATH / "test_rgba16.npz")["a"]
    assert (s.data == data).all()


def test_non_valid_hspy(tmp_path, caplog):
    filename = tmp_path / "testfile.hspy"
    data = np.arange(10)

    with h5py.File(filename, mode="w") as f:
        f.create_dataset("dataset", data=data)

    with pytest.raises(IOError):
        with caplog.at_level(logging.ERROR):
            _ = hs.load(filename)


@zspy_marker
@pytest.mark.parametrize("lazy", [True, False])
def test_nonuniformaxis(tmp_path, file, lazy):
    fname = tmp_path / file
    data = np.arange(10)
    axis = DataAxis(axis=1 / np.arange(1, data.size + 1), navigate=False)
    s = hs.signals.Signal1D(data, axes=(axis.get_axis_dictionary(),))
    if lazy:
        s = s.as_lazy()
    s.save(fname, overwrite=True)
    s2 = hs.load(fname)
    np.testing.assert_array_almost_equal(
        s.axes_manager[0].axis, s2.axes_manager[0].axis
    )
    assert s2.axes_manager[0].is_uniform is False
    assert s2.axes_manager[0].navigate is False
    assert s2.axes_manager[0].size == data.size


@zspy_marker
@pytest.mark.parametrize("lazy", [True, False])
def test_nonuniformFDA(tmp_path, file, lazy):
    fname = tmp_path / file
    data = np.arange(10)
    x0 = UniformDataAxis(size=data.size, offset=1)
    axis = FunctionalDataAxis(expression="1/x", x=x0, navigate=False)
    s = hs.signals.Signal1D(data, axes=(axis.get_axis_dictionary(),))
    if lazy:
        s = s.as_lazy()
    print(axis.get_axis_dictionary())  # noqa: T201
    s.save(fname, overwrite=True)
    s2 = hs.load(fname)
    np.testing.assert_array_almost_equal(
        s.axes_manager[0].axis, s2.axes_manager[0].axis
    )
    assert s2.axes_manager[0].is_uniform is False
    assert s2.axes_manager[0].navigate is False
    assert s2.axes_manager[0].size == data.size


def test_lazy_loading(tmp_path):
    s = hs.signals.BaseSignal(np.empty((5, 5, 5)))
    fname = tmp_path / "tmp.hdf5"
    s.save(fname, overwrite=True, file_format="HSPY")
    shape = (10000, 10000, 100)
    del s
    f = h5py.File(fname, mode="r+")
    s = f["Experiments/__unnamed__"]
    del s["data"]
    s.create_dataset("data", shape=shape, dtype="float64", chunks=True)
    f.close()

    s = hs.load(fname, lazy=True, reader="HSPY")
    assert shape == s.data.shape
    assert isinstance(s.data, da.Array)
    assert s._lazy
    s.close_file()


def test_passing_compression_opts_saving(tmp_path):
    filename = tmp_path / "testfile.hdf5"
    hs.signals.BaseSignal([1, 2, 3]).save(
        filename, compression_opts=8, file_format="HSPY"
    )

    f = h5py.File(filename, mode="r+")
    d = f["Experiments/__unnamed__/data"]
    assert d.compression_opts == 8
    assert d.compression == "gzip"
    f.close()


@zspy_marker
def test_axes_configuration(tmp_path, file):
    fname = tmp_path / file
    s = hs.signals.BaseSignal(np.zeros((2, 2, 2, 2, 2)))
    s.axes_manager.signal_axes[0].navigate = True
    s.axes_manager.signal_axes[0].navigate = True

    s.save(fname, overwrite=True)
    s = hs.load(fname)
    assert s.axes_manager.navigation_axes[0].index_in_array == 4
    assert s.axes_manager.navigation_axes[1].index_in_array == 3
    assert s.axes_manager.signal_dimension == 3


@zspy_marker
def test_axes_configuration_binning(tmp_path, file):
    fname = tmp_path / file
    s = hs.signals.BaseSignal(np.zeros((2, 2, 2)))
    s.axes_manager.signal_axes[-1].is_binned = True
    s.save(fname)

    s = hs.load(fname)
    assert s.axes_manager.signal_axes[-1].is_binned


@lazifyTestClass
class TestPermanentMarkersIO:
    def setup_method(self, method):
        s = hs.signals.Signal2D(np.arange(100).reshape(10, 10))
        self.s = s

    @zspy_marker
    def test_save_permanent_markers(self, tmp_path, file):
        filename = tmp_path / file
        s = self.s
        m = hs.plot.markers.Points(offsets=np.array([5, 5]))
        s.add_marker(m, permanent=True)
        s.save(filename)

    @zspy_marker
    def test_save_load_empty_metadata_markers(self, tmp_path, file):
        filename = tmp_path / file
        s = self.s
        m = hs.plot.markers.Points(offsets=np.array([5, 5]))
        m.name = "test"
        s.add_marker(m, permanent=True)
        del s.metadata.Markers.test
        s.save(filename)
        s1 = hs.load(filename)
        assert len(s1.metadata.Markers) == 0

    @zspy_marker
    def test_save_load_permanent_markers(self, tmp_path, file):
        filename = tmp_path / file
        s = self.s
        x, y = 5, 2
        color = "red"
        sizes = 10
        name = "testname"
        m = hs.plot.markers.Points(offsets=np.array([x, y]), color=color, sizes=sizes)
        m.name = name
        s.add_marker(m, permanent=True)
        s.save(filename)
        s1 = hs.load(filename)
        assert len(s1.metadata.Markers) == len(s.metadata.Markers)
        assert s1.metadata.Markers.has_item(name)
        m1 = s1.metadata.Markers.get_item(name)
        np.testing.assert_allclose(m1.get_current_kwargs()["offsets"], np.array([x, y]))
        assert m1.get_current_kwargs()["sizes"] == (sizes,)
        # assert m1.get_current_kwargs()["color"] == (color, )
        assert m1.name == name

    @zspy_marker
    def test_save_load_permanent_markers_all_types(self, tmp_path, file):
        filename = tmp_path / file
        s = self.s
        x1, y1, x2, y2 = 5, 2, 1, 8
        offsets = np.array([x1, y1])
        rng = np.random.default_rng(0)
        segments = rng.random((10, 2, 2)) * 100
        X, Y = np.meshgrid(np.arange(0, 2 * np.pi, 0.2), np.arange(0, 2 * np.pi, 0.2))
        # For arrows
        offsets_arrow = np.column_stack((X.ravel(), Y.ravel()))
        U = np.cos(X).ravel() / 7.5
        V = np.sin(Y).ravel() / 7.5
        C = np.hypot(U, V)
        poylgon = [[1, 1], [20, 20], [1, 20], [25, 5]]
        m0_list = [
            hs.plot.markers.Arrows(offsets_arrow, U, V, C=C),
            hs.plot.markers.Points(offsets),
            hs.plot.markers.HorizontalLines(offsets=(y1,)),
            hs.plot.markers.Lines(segments=segments),
            hs.plot.markers.Rectangles(offsets, widths=(x2 - x1,), heights=(y2 - y1,)),
            hs.plot.markers.Texts(offsets, texts="test"),
            hs.plot.markers.VerticalLines(offsets=(y1,)),
            hs.plot.markers.Polygons(
                verts=[
                    poylgon,
                ]
            ),
        ]
        for m in m0_list:
            s.add_marker(m, permanent=True)
        s.save(filename)
        s1 = hs.load(filename)
        assert len(s1.metadata.Markers) == len(s.metadata.Markers)

        markers_dict = s1.metadata.Markers
        m0_dict_list = []
        m1_dict_list = []
        for m in m0_list:
            m0_dict_list.append(san_dict(m._to_dictionary()))
            m1_dict_list.append(
                san_dict(markers_dict.get_item(m.name)._to_dictionary())
            )
        assert len(list(s1.metadata.Markers)) == 8
        for m0_dict, m1_dict in zip(m0_dict_list, m1_dict_list):
            np.testing.assert_equal(m0_dict, m1_dict)

    @zspy_marker
    def test_save_load_horizontal_lines_marker(self, tmp_path, file):
        filename = tmp_path / file
        s = self.s
        y = 8
        color = "blue"
        linewidth = 2.5
        name = "horizontal_line_test"
        m = hs.plot.markers.HorizontalLines(
            offsets=(y,), color=color, linewidth=linewidth
        )
        m.name = name
        s.add_marker(m, permanent=True)
        s.save(filename)
        s1 = hs.load(filename)
        m1 = s1.metadata.Markers.get_item(name)
        np.testing.assert_equal(
            san_dict(m1._to_dictionary()), san_dict(m._to_dictionary())
        )

    @zspy_marker
    def test_save_load_vertical_lines_marker(self, tmp_path, file):
        filename = tmp_path / file
        s = self.s
        x = 9
        color = "black"
        linewidth = 3.5
        name = "vertical_line_test"
        m = hs.plot.markers.VerticalLines(
            offsets=(x,), color=color, linewidth=linewidth
        )
        m.name = name
        s.add_marker(m, permanent=True)
        s.save(filename)
        s1 = hs.load(filename)
        m1 = s1.metadata.Markers.get_item(name)
        np.testing.assert_equal(
            san_dict(m1._to_dictionary()), san_dict(m._to_dictionary())
        )

    @zspy_marker
    def test_save_load_lines_marker(self, tmp_path, file):
        filename = tmp_path / file
        s = self.s
        segments = np.array([[[1, 9], [4, 7]]])
        color = "cyan"
        linewidth = 0.7
        name = "line_segment_test"
        m = hs.plot.markers.Lines(segments=segments, color=color, linewidth=linewidth)
        m.name = name
        s.add_marker(m, permanent=True)
        s.save(filename)
        s1 = hs.load(filename)
        m1 = s1.metadata.Markers.get_item(name)
        np.testing.assert_equal(
            san_dict(m1._to_dictionary()), san_dict(m._to_dictionary())
        )

    @zspy_marker
    def test_save_load_points_marker(self, tmp_path, file):
        filename = tmp_path / file
        s = self.s
        offsets = [9, 8]
        color = "purple"
        name = "point test"
        m = hs.plot.markers.Points(offsets, color=color)
        m.name = name
        s.add_marker(m, permanent=True)
        s.save(filename)
        s1 = hs.load(filename)
        m1 = s1.metadata.Markers.get_item(name)
        np.testing.assert_equal(
            san_dict(m1._to_dictionary()), san_dict(m._to_dictionary())
        )

    @zspy_marker
    def test_save_load_rectangles_marker(self, tmp_path, file):
        filename = tmp_path / file
        s = self.s
        offsets = [2, 4]
        widths, heights = 1, 3
        color = "yellow"
        linewidth = 5
        name = "rectangle_test"
        m = hs.plot.markers.Rectangles(
            offsets=offsets,
            widths=widths,
            heights=heights,
            color=color,
            linewidth=linewidth,
        )
        m.name = name
        s.add_marker(m, permanent=True)
        s.save(filename)
        s1 = hs.load(filename)
        m1 = s1.metadata.Markers.get_item(name)
        np.testing.assert_equal(
            san_dict(m1._to_dictionary()), san_dict(m._to_dictionary())
        )

    @zspy_marker
    def test_save_load_text_marker(self, tmp_path, file):
        filename = tmp_path / file
        s = self.s
        offsets = [3, 9.5]
        color = "brown"
        name = "text_test"
        texts = [
            "a text",
        ]
        m = hs.plot.markers.Texts(offsets=offsets, texts=texts, color=color)
        m.name = name
        s.add_marker(m, permanent=True)
        s.save(filename)
        s1 = hs.load(filename)
        m1 = s1.metadata.Markers.get_item(name)
        np.testing.assert_equal(
            san_dict(m1._to_dictionary()), san_dict(m._to_dictionary())
        )

    @zspy_marker
    @pytest.mark.parametrize("lazy", [True, False])
    def test_save_load_multidim_navigation_marker(self, tmp_path, file, lazy):
        filename = tmp_path / file
        offsets = np.array([[1, 2, 3], [5, 6, 7]]).T
        name = "test point"
        s = hs.signals.Signal2D(np.arange(300).reshape(3, 10, 10))
        if lazy:
            s = s.as_lazy()
        m = hs.plot.markers.Points(offsets=offsets)
        m.name = name
        s.add_marker(m, permanent=True)
        s.save(filename)
        s1 = hs.load(filename)
        m1 = s1.metadata.Markers.get_item(name)
        np.testing.assert_equal(
            san_dict(m1._to_dictionary()), san_dict(m._to_dictionary())
        )
        for i, (offset_ref, offset) in enumerate(
            zip(offsets.T, m1.get_current_kwargs()["offsets"].T)
        ):
            s1.axes_manager.navigation_axes[0].index = i
            np.testing.assert_allclose(offset_ref, offset)

    def test_load_unknown_marker_type(self):
        # test_marker_bad_marker_type.hdf5 has 5 markers,
        # where one of them has an unknown marker type and raise an error
        fname = TEST_DATA_PATH / "test_marker_bad_marker_type.hdf5"
        with pytest.raises(AttributeError):
            _ = hs.load(fname, reader="HSPY")

    def test_load_missing_y2_value(self):
        # test_marker_point_y2_data_deleted.hdf5 has 5 markers,
        # where one of them is missing the y2 value, however the
        # the point marker only needs the x1 and y1 value to work
        # so this should load
        fname = TEST_DATA_PATH / "test_marker_point_y2_data_deleted.hdf5"
        with pytest.warns(VisibleDeprecationWarning):
            # The binned attribute has been moved from metadata.Signal
            s = hs.load(fname, reader="HSPY")
        assert len(s.metadata.Markers) == 5

    def test_save_variable_length_markers(self, tmp_path):
        fname = tmp_path / "test.hspy"
        rng = np.random.default_rng(0)
        data = np.arange(25 * 25 * 100 * 100).reshape((25, 25, 100, 100))
        s = hs.signals.Signal2D(data)

        offsets = np.empty(s.axes_manager.navigation_shape, dtype=object)
        for ind in np.ndindex(offsets.shape):
            num = rng.integers(3, 10)
            offsets[ind] = rng.random((num, 2)) * 100

        m = hs.plot.markers.Points(
            offsets=offsets,
            color="orange",
        )

        s.plot()
        s.add_marker(m, permanent=True)
        s.save(fname)

        s2 = hs.load(fname)
        s2.plot()

    @zspy_marker
    def test_texts_markers(self, tmp_path, file):
        # h5py doesn't support numpy unicode dtype and when saving ragged
        # array with
        fname = tmp_path / file

        # Create a Signal2D with 1 navigation dimension
        rng = np.random.default_rng(0)
        data = np.ones((5, 100, 100))
        s = hs.signals.Signal2D(data)

        # Create an navigation dependent (ragged) Texts marker
        offsets = np.empty(s.axes_manager.navigation_shape, dtype=object)
        texts = np.empty(s.axes_manager.navigation_shape, dtype=object)

        for index in np.ndindex(offsets.shape):
            i = index[0]
            offsets[index] = rng.random((5, 2))[: i + 2] * 100
            texts[index] = np.array(["a" * (i + 1), "b", "c", "d", "e"][: i + 2])

        m = hs.plot.markers.Texts(
            offsets=offsets,
            texts=texts,
            sizes=3,
            facecolor="black",
        )

        s.add_marker(m, permanent=True)
        s.plot()
        s.save(fname)

        s2 = hs.load(fname)

        m_texts = m.kwargs["texts"]
        m2_texts = s2.metadata.Markers.Texts.kwargs["texts"]

        for index in np.ndindex(m_texts.shape):
            np.testing.assert_equal(m_texts[index], m2_texts[index])


@zspy_marker
@pytest.mark.parametrize("use_list", [True, False])
def test_saving_ragged_array_string(tmp_path, file, use_list):
    # h5py doesn't support numpy unicode dtype and when saving ragged
    # array, we need to change the array dtype
    fname = tmp_path / file

    string_data = np.empty((5,), dtype=object)
    for index in np.ndindex(string_data.shape):
        i = index[0]
        data = np.array(["a" * (i + 1), "b", "c", "d", "e"][: i + 2])
        if use_list:
            data = data.tolist()
        string_data[index] = data

    s = hs.signals.BaseSignal(string_data, ragged=True)
    s.save(fname)

    s2 = hs.load(fname)
    for index in np.ndindex(s.data.shape):
        np.testing.assert_equal(s.data[index], s2.data[index])


@zspy_marker
def test_saving_ragged_array_single_string(tmp_path, file):
    fname = tmp_path / file

    string_data = np.empty((2, 5), dtype=object)
    for i, index in enumerate(np.ndindex(string_data.shape)):
        string_data[index] = "a" * (i + 1)

    s = hs.signals.BaseSignal(string_data, ragged=True)

    s.save(fname, overwrite=True)

    s2 = hs.load(fname)
    for index in np.ndindex(s.data.shape):
        np.testing.assert_equal(s.data[index], s2.data[index])


@zspy_marker
@pytest.mark.parametrize("lazy", [True, False])
def test_save_load_model(tmp_path, file, lazy):
    filename = tmp_path / file
    s = hs.signals.Signal1D(np.ones((10, 10, 10, 10)))
    if lazy:
        s = s.as_lazy()
    m = s.create_model()
    m.append(hs.model.components1D.Gaussian())
    m.store("test")
    s.save(filename)
    signal2 = hs.load(filename)
    m2 = signal2.models.restore("test")
    assert m.signal == m2.signal


@pytest.mark.parametrize("compression", (None, "gzip", "lzf"))
def test_compression(compression, tmp_path):
    s = hs.signals.Signal1D(np.ones((3, 3)))
    s.save(tmp_path / "test_compression.hspy", compression=compression)
    _ = hs.load(tmp_path / "test_compression.hspy")


def test_strings_from_py2():
    exspy = pytest.importorskip("exspy", reason="exspy not installed")
    s = exspy.data.EDS_TEM_FePt_nanoparticles()
    assert isinstance(s.metadata.Sample.elements, list)


@zspy_marker
def test_save_ragged_array(tmp_path, file):
    a = np.array([0, 1])
    b = np.array([0, 1, 2])
    s = hs.signals.BaseSignal(np.array([a, b], dtype=object), ragged=True)
    assert s.ragged
    fname = tmp_path / file
    s.save(fname)
    s1 = hs.load(fname)
    assert s1.ragged
    for i in range(len(s.data)):
        np.testing.assert_allclose(s.data[i], s1.data[i])
    assert s.__class__ == s1.__class__


@zspy_marker
@pytest.mark.parametrize("nav_dim", [1, 2])
@pytest.mark.parametrize("lazy", [True, False])
def test_save_ragged_dim(tmp_path, file, nav_dim, lazy):
    file = f"nav{nav_dim}_" + file
    rng = np.random.default_rng(0)
    nav_shape = np.arange(10, 10 * (nav_dim + 1), step=10)
    data = np.empty(nav_shape, dtype=object)
    for ind in np.ndindex(data.shape):
        num = rng.integers(3, 10)
        data[ind] = rng.random((num, 2)) * 100

    s = hs.signals.BaseSignal(data, ragged=True)
    if lazy:
        s = s.as_lazy()
    assert s.axes_manager.navigation_dimension == nav_dim
    np.testing.assert_allclose(s.axes_manager.navigation_shape, nav_shape[::-1])
    assert s.data.ndim == nav_dim
    np.testing.assert_allclose(s.data.shape, nav_shape)

    filename = tmp_path / file
    if ".hspy" in file and nav_dim == 1 and lazy:
        with pytest.raises(ValueError):
            s.save(filename)

    else:
        s.save(filename)
        s2 = hs.load(filename, lazy=lazy)
        assert s.axes_manager.navigation_shape == s2.axes_manager.navigation_shape
        assert s.data.shape == s2.data.shape
        if lazy:
            assert isinstance(s2.data, da.Array)

        for indices in np.ndindex(s.data.shape):
            np.testing.assert_allclose(s.data[indices], s2.data[indices])


@zspy_marker
def test_save_ragged_array_csr_lazy_read(tmp_path, file):
    # A uniform-trailing-shape numeric ragged array (e.g. one (N_i, 2) array
    # of vectors per position) is written using the dense CSR encoding
    # (see `flatten_to_csr`). Written eagerly, it must still be
    # readable back lazily.
    rng = np.random.default_rng(0)
    nav_shape = (7, 5)
    data = np.empty(nav_shape, dtype=object)
    for ind in np.ndindex(data.shape):
        num = rng.integers(0, 6)
        data[ind] = rng.random((num, 2)).astype(np.float32)

    s = hs.signals.BaseSignal(data, ragged=True)
    filename = tmp_path / file
    s.save(filename)

    s2 = hs.load(filename, lazy=True)
    assert isinstance(s2.data, da.Array)
    assert s2.data.dtype == object
    computed = s2.data.compute()
    for ind in np.ndindex(data.shape):
        np.testing.assert_allclose(data[ind], computed[ind])


def _signal_with_ragged_text_markers():
    # Texts markers whose offsets (numeric) and texts (non-ASCII unicode)
    # both vary in length with the navigation index.
    nav_shape = (2, 3)
    words = ["α", "bb", "µm", "dddd", "e"]
    offsets = np.empty(nav_shape, dtype=object)
    texts = np.empty(nav_shape, dtype=object)
    for n, ind in enumerate(np.ndindex(nav_shape)):
        k = n % 3 + 1
        offsets[ind] = np.full((k, 2), n, dtype=float)
        texts[ind] = np.array(words[n % 4 : n % 4 + k])
    # HyperSpy matches marker arrays to `navigation_shape`, the reverse of
    # the data's navigation dimensions.
    s = hs.signals.Signal1D(np.arange(3 * 2 * 4, dtype=float).reshape(3, 2, 4))
    s.metadata.General.title = "ragged"
    s.metadata.set_item(
        "Markers.Texts", hs.plot.markers.Texts(offsets=offsets, texts=texts)
    )
    return s, offsets, texts


_ragged_files = [("test.hspy", {})]
if importlib.util.find_spec("zarr") is not None:
    _ragged_files += [
        ("test.zspy", {"store_type": "local"}),
        ("test.zspy", {"store_type": "zip"}),
    ]


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    "file, kwds", _ragged_files, ids=[f + str(k) for f, k in _ragged_files]
)
def test_save_load_ragged_text_markers(tmp_path, file, kwds, lazy):
    s, offsets, texts = _signal_with_ragged_text_markers()
    filename = tmp_path / file
    s.save(filename, **kwds)

    s2 = hs.load(filename, lazy=lazy)
    if lazy:
        # Marker kwargs stay lazy: HyperSpy computes them per position.
        assert isinstance(s2.metadata.Markers.Texts.kwargs["texts"], da.Array)
        s2.compute()
    np.testing.assert_array_equal(s2.data, s.data)
    m = s2.metadata.Markers.Texts
    out_offsets, out_texts = da.compute(m.kwargs["offsets"], m.kwargs["texts"])
    for ind in np.ndindex(2, 3):
        np.testing.assert_array_equal(out_offsets[ind], offsets[ind])
        # Compare strictly: numpy's == on string arrays would also pass for
        # bytes or a single concatenated string.
        assert out_texts[ind].dtype.kind == "U"
        assert out_texts[ind].tolist() == texts[ind].tolist()

    # Saving the loaded signal again must give the same result.
    filename2 = tmp_path / ("again_" + file)
    s2.save(filename2, **kwds)
    s3 = hs.load(filename2)
    for ind in np.ndindex(2, 3):
        out = s3.metadata.Markers.Texts.kwargs["texts"][ind]
        assert out.dtype.kind == "U"
        assert out.tolist() == texts[ind].tolist()


@zspy_marker
def test_save_ragged_array_csr_all_empty(tmp_path, file):
    # Every cell has zero vectors (N_total == 0 across the whole array) --
    # an edge case the dense CSR encoding needs to handle explicitly since
    # some backends can't chunk a zero-length axis with automatic guessing.
    nav_shape = (4, 3)
    data = np.empty(nav_shape, dtype=object)
    for ind in np.ndindex(data.shape):
        data[ind] = np.zeros((0, 2), dtype=np.float32)

    s = hs.signals.BaseSignal(data, ragged=True)
    filename = tmp_path / file
    s.save(filename)

    s2 = hs.load(filename)
    for ind in np.ndindex(data.shape):
        assert s2.data[ind].shape == (0, 2)


@zspy_marker
def test_save_ragged_array_csr_fallback(tmp_path, file, request):
    xfail_zarr3_ragged(request, file)
    # Ragged arrays with heterogeneous per-cell shapes don't fit the CSR
    # encoding and must still round-trip through the generic (per-cell
    # object-dtype) fallback encoding.
    #
    # Mixed *dtypes* are covered by the encoding-selection tests in
    # test_zspy.py rather than here: the generic encoding stores a single
    # dtype for the whole dataset, so it has never round-tripped mixed-dtype
    # ragged data faithfully. What matters for the CSR path is only that it
    # declines such data (otherwise its concatenation would silently coerce).
    rng = np.random.default_rng(0)
    data = np.empty((5,), dtype=object)
    for index in np.ndindex(data.shape):
        i = index[0]
        data[index] = rng.random((i + 1, 2 + (i % 2)))

    s = hs.signals.BaseSignal(data, ragged=True)
    filename = tmp_path / file
    s.save(filename)

    s2 = hs.load(filename)
    for index in np.ndindex(data.shape):
        np.testing.assert_allclose(data[index], s2.data[index])


def _ragged(shapes, dtype=np.float64):
    data = np.empty((len(shapes),), dtype=object)
    for i, shape in enumerate(shapes):
        data[i] = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    return data


@contextmanager
def _scratch_group(path, file):
    """Yield ``(writer_cls, reader_cls, group)`` for a .hspy or .zspy file.

    These tests drive ``overwrite_dataset`` directly because rewriting an
    existing key isn't reachable through ``save()`` -- a full-file save
    recreates the signal group first.
    """
    if ".hspy" in file:
        from rsciio.hspy._api import HyperspyReader, HyperspyWriter

        with h5py.File(path, "w") as f:
            yield HyperspyWriter, HyperspyReader, f.create_group("group")
    else:
        zarr = pytest.importorskip("zarr")
        from rsciio.zspy._api import ZspyReader, ZspyWriter

        yield ZspyWriter, ZspyReader, zarr.group()


def _read_back(reader_cls, group, key):
    # The readers' __init__ validates a whole hspy/zspy file; these tests only
    # need the array-reconstruction half.
    reader = object.__new__(reader_cls)
    out = reader._read_array(group, key)
    return out.compute() if hasattr(out, "compute") else np.asarray(out)


@zspy_marker
def test_rewrite_csr_key_clears_stale_state(tmp_path, file):
    # Rewriting a key must not leave the previous encoding's bookkeeping
    # behind: a dense array written over a CSR-encoded key used to keep the
    # `_ragged_encoding` attribute (require_dataset reuses the dataset when
    # shape and dtype match) and was then silently read back as ragged.
    with _scratch_group(tmp_path / file, file) as (writer, reader_cls, group):
        writer.overwrite_dataset(
            group, _ragged([(1,), (2,), (3,)]), "data", show_progressbar=False
        )
        assert group["data"].attrs["_ragged_encoding"] == "csr"

        # A dense array of exactly the CSR values' shape and dtype.
        dense = np.arange(6, dtype=np.float64) * 10
        writer.overwrite_dataset(group, dense, "data", show_progressbar=False)
        assert "_ragged_encoding" not in group["data"].attrs
        assert "_ragged_offsets_data" not in group

        out = _read_back(reader_cls, group, "data")
        assert out.dtype == np.float64
        np.testing.assert_allclose(out, dense)


@zspy_marker
def test_rewrite_csr_key_with_heterogeneous_ragged(tmp_path, file, request):
    xfail_zarr3_ragged(request, file)
    # Overwriting a CSR-encoded key with ragged data that only the generic
    # encoding can represent must succeed: the existing dense dataset has a
    # different shape, so it has to be deleted and recreated.
    heterogeneous = _ragged([(1, 3), (2, 2)])

    with _scratch_group(tmp_path / file, file) as (writer, reader_cls, group):
        writer.overwrite_dataset(
            group, _ragged([(2, 2), (3, 2)]), "data", show_progressbar=False
        )
        writer.overwrite_dataset(group, heterogeneous, "data", show_progressbar=False)
        assert "_ragged_encoding" not in group["data"].attrs
        assert "_ragged_offsets_data" not in group

        out = _read_back(reader_cls, group, "data")
        for index in np.ndindex(heterogeneous.shape):
            np.testing.assert_allclose(heterogeneous[index], out[index])


@zspy_marker
def test_ragged_dataset_error_retry_is_bounded(tmp_path, file, monkeypatch):
    # The ragged write retries dataset creation once, to clear a conflicting
    # dataset left by the other encoding. A TypeError that a delete can't
    # resolve -- one coming from the data itself -- must propagate rather than
    # spin forever, which would hang the write instead of reporting the error.
    calls = []

    def always_raises(*args, **kwargs):
        calls.append(1)
        raise TypeError("unrelated to any existing dataset")

    with _scratch_group(tmp_path / file, file) as (writer, _reader_cls, group):
        monkeypatch.setattr(writer, "_get_object_dset", staticmethod(always_raises))
        with pytest.raises(TypeError, match="unrelated"):
            writer.overwrite_dataset(
                group, _ragged([(1, 3), (2, 2)]), "data", show_progressbar=False
            )

    # At most two attempts, each creating at most the data and shapes datasets.
    assert len(calls) <= 4


def test_rewrite_csr_string_key_with_numeric_ragged(request, tmp_path):
    # zspy stores ragged strings as CSR with a string codec. Rewriting the key
    # with ragged numbers of the same shape and dtype (object, (2,)) used to
    # reuse that array and its string codec, which can't store the numbers.
    strings = np.empty((2,), dtype=object)
    strings[0], strings[1] = "ab", "c"
    numbers = _ragged([(1, 3), (2, 2)])
    xfail_zarr3_ragged(request, "test.zspy")

    with _scratch_group(tmp_path / "test.zspy", "test.zspy") as (
        writer,
        reader_cls,
        group,
    ):
        writer.overwrite_dataset(group, strings, "data", show_progressbar=False)
        writer.overwrite_dataset(group, numbers, "data", show_progressbar=False)
        assert "_ragged_encoding" not in group["data"].attrs

        out = _read_back(reader_cls, group, "data")
        for index in np.ndindex(numbers.shape):
            np.testing.assert_allclose(numbers[index], out[index])


def test_ragged_maxshape_keeps_generic_encoding(tmp_path):
    # `maxshape` describes the ragged array, not the 2-D CSR values array, so
    # passing it must keep the generic encoding instead of failing in h5py.
    data = _ragged([(2, 2), (3, 2)])
    with _scratch_group(tmp_path / "test.hspy", "test.hspy") as (
        writer,
        reader_cls,
        group,
    ):
        writer.overwrite_dataset(
            group, data, "data", maxshape=(None,), show_progressbar=False
        )
        assert "_ragged_encoding" not in group["data"].attrs
        out = _read_back(reader_cls, group, "data")
        for index in np.ndindex(data.shape):
            np.testing.assert_allclose(data[index], out[index])


@zspy_marker
def test_csr_read_across_several_blocks(tmp_path, file, monkeypatch):
    # Small values chunks and many target blocks split the read into several
    # dask blocks, so each block's slice of `values` and its shifted offsets
    # are used, with empty cells next to the block boundaries.
    import rsciio._hierarchical as hierarchical

    rng = np.random.default_rng(1)
    nav_shape = (6, 4)
    data = np.empty(nav_shape, dtype=object)
    for n, index in enumerate(np.ndindex(nav_shape)):
        rows = 0 if n % 4 in (0, 3) else int(rng.integers(1, 4))
        data[index] = rng.random((rows, 2))

    monkeypatch.setattr(hierarchical, "_CSR_TARGET_BLOCKS", 1000)
    with _scratch_group(tmp_path / file, file) as (writer, reader_cls, group):
        monkeypatch.setattr(writer, "target_size", 32)
        writer.overwrite_dataset(group, data, "data", show_progressbar=False)
        assert group["data"].attrs["_ragged_encoding"] == "csr"

        reader = object.__new__(reader_cls)
        lazy = reader._read_array(group, "data")
        assert lazy.numblocks[0] > 1
        out = lazy.compute()
        later = lazy[4:].compute()
        for index in np.ndindex(nav_shape):
            np.testing.assert_array_equal(data[index], out[index])
        for index in np.ndindex(later.shape):
            np.testing.assert_array_equal(
                data[(index[0] + 4,) + index[1:]], later[index]
            )


@zspy_marker
@pytest.mark.parametrize(
    "nav_shape, offsets",
    [
        ([10**12, 0], None),  # no cells, but a huge loop if trusted
        ([3, 3], None),  # more cells than offsets
        ([-2, 2], None),
        (None, [0, 2, 1, 5]),  # decreasing
        (None, [0, 1, 2, 4]),  # doesn't end at the number of rows
    ],
)
def test_csr_reader_refuses_corrupt_layout(tmp_path, file, nav_shape, offsets):
    # `_ragged_nav_shape` and the offsets come from the file, so the reader
    # must check them against each other instead of trusting them.
    with _scratch_group(tmp_path / file, file) as (writer, reader_cls, group):
        writer.overwrite_dataset(
            group, _ragged([(1,), (2,), (2,)]), "data", show_progressbar=False
        )
        if nav_shape is not None:
            group["data"].attrs["_ragged_nav_shape"] = nav_shape
        if offsets is not None:
            group["_ragged_offsets_data"][:] = np.array(offsets)
        with pytest.raises(ValueError, match="corrupt"):
            _read_back(reader_cls, group, "data")


@pytest.mark.parametrize(
    ("cells", "fits"),
    [
        ([np.zeros((2, 2)), np.zeros((3, 2))], True),
        ([[[1.0, 2.0]], [[3.0, 4.0], [5.0, 6.0]]], True),  # lists, not arrays
        ([np.arange(2.0), np.arange(3.0)], True),  # 1-D cells, trailing ()
        ([np.zeros((2, 2)), np.zeros((2, 3))], False),  # trailing shape differs
        ([np.zeros((2, 2), "i4"), np.zeros((2, 2), "f8")], False),  # dtype differs
        ([np.zeros((3, 2)), np.zeros((3, 2, 4))], False),  # ndim differs
        ([np.float64(1.0), np.arange(3.0)], False),  # 0-d mixed with 1-D
        ([np.float64(1.0), np.float64(2.0)], False),  # all 0-d
        ([np.array(["a", "b"]), np.array(["c"])], False),  # strings
    ],
)
def test_csr_cells_detection(cells, fits):
    # csr_cells decides the encoding, so a wrong "fits" answer either loses
    # the optimisation or, worse, sends data down a path that would coerce
    # it. The 0-d cases matter in particular: a 0-d cell has an empty
    # trailing shape just like a 1-D one, so it is only distinguishable by
    # its ndim.
    from rsciio._hierarchical import csr_cells

    data = np.empty((len(cells),), dtype=object)
    for i, cell in enumerate(cells):
        data[i] = cell

    collected, trailing_shape, dtype = csr_cells(data)
    assert (collected is not None) is fits
    if fits:
        assert len(collected) == len(cells)
        assert trailing_shape == np.asarray(cells[0]).shape[1:]
        assert dtype == np.asarray(cells[0]).dtype


@pytest.mark.parametrize(
    ("cells", "fits"),
    [
        ([np.array(["a", "bb"]), np.array(["ccc"])], True),  # widths differ
        ([["a", "bb"], ["c"]], True),  # lists of strings
        ([np.array([["a", "b"]]), np.array([["c", "d"], ["e", "f"]])], True),
        ([np.str_("a"), np.str_("bb")], True),  # single strings
        ([np.array(["a"]), np.array([["b"]])], False),  # ndim differs
        ([np.array(["a"]), np.arange(2.0)], False),  # strings and numbers
        ([np.array(["a"]), np.str_("b")], False),  # array and single string
        ([np.array(["a"], dtype=object), np.array(["b"], dtype=object)], False),
    ],
)
def test_csr_cells_detection_strings(cells, fits):
    # Strings only fit when the backend asks for them (zspy); they are
    # returned with the generic unicode dtype, whatever their widths.
    from rsciio._hierarchical import csr_cells

    data = np.empty((len(cells),), dtype=object)
    for i, cell in enumerate(cells):
        data[i] = cell

    assert csr_cells(data)[0] is None
    collected, trailing_shape, dtype = csr_cells(data, strings=True)
    assert (collected is not None) is fits
    if fits:
        assert dtype == np.dtype("U")
        assert trailing_shape == np.asarray(cells[0]).shape[1:]


def test_ragged_strings_hspy_keep_generic_encoding(tmp_path):
    # The CSR string encoding is zspy only: hspy files are unchanged.
    import h5py

    data = np.empty((2,), dtype=object)
    data[0] = np.array(["a", "bb"])
    data[1] = np.array(["c"])
    fname = tmp_path / "strings.hspy"
    hs.signals.BaseSignal(data, ragged=True).save(fname)
    with h5py.File(fname, "r") as f:
        group = f["Experiments/__unnamed__"]
        assert "_ragged_encoding" not in group["data"].attrs
        assert "_ragged_shapes_data" in group


@zspy_marker
@pytest.mark.parametrize("trailing", [(0,), (2, 0)])
def test_save_ragged_empty_trailing_dimension(tmp_path, file, trailing):
    # Cells with a zero-length trailing dimension give an empty CSR buffer
    # such as (5, 0), which must not get an explicit (zero) chunk shape.
    data = np.empty((2,), dtype=object)
    data[0] = np.zeros((2,) + trailing)
    data[1] = np.zeros((3,) + trailing)
    fname = tmp_path / file
    hs.signals.BaseSignal(data, ragged=True).save(fname)
    s2 = hs.load(fname)
    for i in range(2):
        np.testing.assert_array_equal(s2.data[i], data[i])


def test_format_version_bumped_for_csr():
    # The CSR encoding is a new on-disk format: readers predating it would
    # silently misread such a dataset as a plain dense array, so the format
    # version must be ahead of 3.3 for their "newer version" warning to fire.
    from packaging.version import Version

    from rsciio._hierarchical import version

    assert Version(version) > Version("3.3")


def test_load_missing_extension(caplog):
    path = TEST_DATA_PATH / "hspy_ext_missing.hspy"
    with pytest.warns(UserWarning):
        s = hs.load(path)
    assert "This file contains a signal provided by the hspy_ext_missing" in caplog.text

    # HyperSpy rejects pickled components by default. This fixture is trusted,
    # so also check the missing-extension error with opt-in enabled.
    with pytest.raises(UnsafeLegacyContent, match="MyComponent"):
        s.models.restore("a")

    with pytest.raises(ImportError, match="hspy_ext_missing"):
        s.models.restore("a", trusted=True)


@zspy_marker
def test_save_chunks_signal_metadata(tmp_path, file):
    N = 10
    dim = 3
    s = hs.signals.Signal1D(np.arange(N**dim).reshape([N] * dim))
    s.navigator = s.sum(-1)
    s.change_dtype("float")
    s.decomposition()

    filename = tmp_path / file
    chunks = (5, 5, 10)
    s.save(filename, chunks=chunks)
    s2 = hs.load(filename, lazy=True)
    assert tuple([c[0] for c in s2.data.chunks]) == chunks


@zspy_marker
def test_chunking_saving_lazy(tmp_path, file):
    s = hs.signals.Signal2D(da.zeros((50, 100, 100))).as_lazy()
    s.data = s.data.rechunk([50, 25, 25])

    filename = tmp_path / "test_chunking_saving_lazy.hspy"
    filename2 = tmp_path / "test_chunking_saving_lazy_chunks_True.hspy"
    filename3 = tmp_path / "test_chunking_saving_lazy_chunks_specified.hspy"
    s.save(filename)
    s1 = hs.load(filename, lazy=True)
    assert s.data.chunks == s1.data.chunks

    # with chunks=True, use h5py chunking
    s.save(filename2, chunks=True)
    s2 = hs.load(filename2, lazy=True)
    assert tuple([c[0] for c in s2.data.chunks]) == (7, 25, 25)

    # specify chunks
    chunks = (50, 10, 10)
    s.save(filename3, chunks=chunks)
    s3 = hs.load(filename3, lazy=True)
    assert tuple([c[0] for c in s3.data.chunks]) == chunks


@pytest.mark.parametrize("show_progressbar", (True, False))
@zspy_marker
def test_saving_show_progressbar(tmp_path, file, show_progressbar):
    s = hs.signals.Signal2D(da.zeros((50, 100, 100))).as_lazy()

    filename = tmp_path / file

    s.save(filename, show_progressbar=show_progressbar)


def test_saving_close_file(tmp_path):
    # Setup that we will reopen
    s = hs.signals.Signal1D(da.zeros((10, 100))).as_lazy()
    fname = tmp_path / "test.hspy"
    s.save(fname, close_file=True)

    s2 = hs.load(fname, lazy=True, mode="a")
    assert get_file_handle(s2.data) is not None
    s2.save(fname, close_file=True, overwrite=True)
    assert get_file_handle(s2.data) is None

    s3 = hs.load(fname, lazy=True, mode="a")
    assert get_file_handle(s3.data) is not None
    s3.save(fname, close_file=False, overwrite=True)
    assert get_file_handle(s3.data) is not None
    s3.close_file()
    assert get_file_handle(s3.data) is None

    s4 = hs.load(fname, lazy=True)
    assert get_file_handle(s4.data) is not None
    with pytest.raises(OSError):
        s4.save(fname, overwrite=True)


@zspy_marker
def test_saving_overwrite_data(tmp_path, file):
    s = hs.signals.Signal1D(da.zeros((10, 100))).as_lazy()
    kwds = dict(close_file=True) if file == "test.hspy" else {}
    fname = tmp_path / file
    s.save(fname, **kwds)

    s2 = hs.load(fname, lazy=True, mode="a")
    s2.axes_manager[0].units = "nm"
    s2.data = da.ones((10, 100))
    s2.save(fname, overwrite=True, write_dataset=False)

    s3 = hs.load(fname)
    assert s3.axes_manager[0].units == "nm"
    # Still old data
    np.testing.assert_allclose(s3.data, np.zeros((10, 100)))

    s4 = hs.load(fname)
    s4.data = da.ones((10, 100))
    if file == "test.hspy":
        # try with opening non-lazily to check opening mode
        # only relevant for hdf5 file
        with pytest.raises(ValueError):
            s4.save(fname, overwrite=True, write_dataset=False, mode="w")

    s4.save(fname, overwrite=True, write_dataset=True)
    # make sure we can open it after, file haven't been corrupted
    _ = hs.load(fname)


@zspy_marker
def test_chunking_saving_lazy_specify(tmp_path, file):
    filename = tmp_path / file
    s = hs.signals.Signal2D(da.zeros((50, 100, 100))).as_lazy()
    # specify chunks
    chunks = (50, 10, 10)
    s.data = s.data.rechunk([50, 25, 25])
    s.save(filename, chunks=chunks)
    s1 = hs.load(filename, lazy=True)
    assert tuple([c[0] for c in s1.data.chunks]) == chunks


def test_lazy_then_reopen_with_truncate(tmp_path):
    fname = tmp_path / "test_lazy_reopen.hspy"

    s = hs.signals.Signal1D(np.zeros((5, 10)))
    s.save(fname)

    # keep reference to the file handle alive
    # to make the regression test stronger
    s2 = hs.load(fname, lazy=True, mode="a")  # noqa: F841

    s3 = hs.signals.Signal1D(np.full((5, 10), 42))
    s3.save(fname, overwrite=True)

    s4 = hs.load(fname)
    np.testing.assert_allclose(s4.data, np.full((5, 10), 42))


@pytest.mark.parametrize("target_size", (1e6, 1e7))
def test_get_signal_chunks(target_size):
    shape = (2, 150, 3, 200, 1, 600, 1)
    chunks = get_signal_chunks(
        shape=shape, dtype=np.int64, signal_axes=(2, 3), target_size=target_size
    )
    assert np.prod(chunks) * 8 < target_size
    # The chunks must be smaller or equal that the corresponding sizes
    assert (np.array(chunks) <= np.array(shape)).all()


def test_get_signal_chunks_big_signal():
    # One signal exceeds the target size
    shape = (10, 1000, 5, 1000)
    chunks = get_signal_chunks(
        shape=shape, dtype=np.int32, signal_axes=(1, 3), target_size=1e6
    )
    # The chunks must be smaller or equal that the corresponding sizes
    assert chunks == (1, 1000, 1, 1000)


def test_get_signal_chunks_small_dataset():
    # Whole dataset fits in one chunk
    shape = (10, 10, 2, 2)
    chunks = get_signal_chunks(
        shape=shape, dtype=np.int32, signal_axes=(2, 3), target_size=1e6
    )
    # The chunks must be smaller or equal that the corresponding sizes
    assert chunks == shape


@zspy_marker
def test_error_saving(tmp_path, file):
    filename = tmp_path / file
    s = hs.signals.Signal1D(np.arange(10))

    with pytest.raises(ValueError):
        s.save(filename, write_dataset="unsupported_type")
        assert not s.metadata.Signal.has_item("record_by")


def test_more_recent_version_warning(tmp_path):
    filename = tmp_path / "test.hspy"
    s = hs.signals.Signal1D(np.arange(10))
    s.save(filename)

    with h5py.File(filename, mode="a") as f:
        f.attrs["file_format_version"] = "99999999"

    with pytest.warns(UserWarning):
        s2 = hs.load(filename)
    np.testing.assert_allclose(s.data, s2.data)


@zspy_marker
def test_save_metadata_empty_array(tmp_path, file):
    filename = tmp_path / "test.hspy"

    s = hs.signals.Signal1D(np.arange(100 * 1024).reshape(100, 1024))
    s.metadata.set_item("Sample.xray_lines", np.array([]))

    s.save(filename)
    s2 = hs.load(filename)

    np.testing.assert_allclose(
        s.metadata.Sample.xray_lines, s2.metadata.Sample.xray_lines
    )
    np.testing.assert_allclose(s.data, s2.data)


@zspy_marker
def test_save_empty_signal(tmp_path, file):
    filename = tmp_path / "test.hspy"

    s = hs.signals.Signal1D([])

    s.save(filename)
    s2 = hs.load(filename)

    np.testing.assert_allclose(s.data, s2.data)
