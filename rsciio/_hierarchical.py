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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with RosettaSciIO. If not, see <https://www.gnu.org/licenses/#GPL>.

import ast
import datetime
import logging
import warnings

import h5py
import numpy as np
from packaging.version import Version

from rsciio._docstrings import SHOW_PROGRESSBAR_DOC
from rsciio.utils._array import is_dask_array
from rsciio.utils._tools import ensure_unicode

# 3.4 adds the CSR (dense values + offsets) encoding for ragged arrays with a
# uniform numeric per-position shape. Readers older than 3.4 don't know about
# the `_ragged_encoding` attribute and would silently misread such a dataset as
# a plain dense array, so the bump is what makes them warn.
version = "3.4"

default_version = Version(version)

not_valid_format = "The file is not a valid HyperSpy hdf5 file"

_logger = logging.getLogger(__name__)

# Functions to flatten and unflatten the data to allow for storing
# ragged arrays in hdf5 with dimensionality higher than 1


def flatten_data(x, is_hdf5=False):
    new_data = np.empty(shape=x.shape, dtype=object)
    shapes = np.empty(shape=x.shape, dtype=object)
    for i in np.ndindex(x.shape):
        data_ = np.array(x[i]).ravel()
        if np.issubdtype(data_.dtype, np.dtype("U")):
            if is_hdf5:
                # h5py doesn't support numpy unicode dtype, convert to
                # compatible dtype
                new_data[i] = data_.astype(h5py.string_dtype())
            else:
                # Convert to list to save ragged array of array with string dtype
                new_data[i] = data_.tolist()
        else:
            new_data[i] = data_
        shapes[i] = np.array(np.array(x[i]).shape)
    return new_data, shapes


def unflatten_data(data, shape, is_hdf5=False):
    new_data = np.empty(shape=data.shape, dtype=object)
    for i in np.ndindex(new_data.shape):
        try:
            # For hspy file, ragged array of string are saving with
            # "h5py.string_dtype()" type and we need to convert it back
            # to numpy unicode type. The only to know when this needs to be
            # done is look at the numpy metadata
            # This numpy feature is "not well supported in numpy"
            # https://numpy.org/doc/stable/reference/generated/numpy.dtype.metadata.html
            convert_to_unicode = (
                is_hdf5
                and data.dtype is not None
                and data.dtype.metadata.get("vlen") is not None
                and issubclass(data.dtype.metadata["vlen"].metadata.get("vlen"), str)
            )
        except (AttributeError, KeyError):
            # AttributeError in case `dtype.metadata`` is None (most of the time)
            # KeyError in case "vlen" is not a key
            convert_to_unicode = False
        data_ = _decode_utf8(data[i]) if convert_to_unicode else data[i]
        new_data[i] = np.reshape(np.array(data_), shape[i])
    return new_data


def _decode_utf8(cell):
    # h5py returns variable-length strings as UTF-8 ``bytes``; ``astype("U")``
    # would decode them as ASCII and fail on any non-ASCII character.
    cell = np.asarray(cell, dtype=object)
    decoded = [v.decode("utf-8") if isinstance(v, bytes) else v for v in cell.flat]
    return np.array(decoded, dtype="U").reshape(cell.shape)


# ---------------------------------
# CSR (dense buffer + offsets) encoding for "vector-shaped" ragged arrays:
# numeric ragged arrays where every cell shares the same trailing shape and
# only the leading (count) dimension varies, e.g. one (N_i, 2) array of point
# coordinates per navigation position. Stored as a single dense concatenation
# of every cell ("values") plus a cumulative row-count index ("offsets"),
# instead of one independent object-dtype/vlen blob per cell. This sidesteps
# per-cell codec overhead entirely and lets `values` be chunked/compressed
# like any ordinary array. Falls back to `flatten_data`/`unflatten_data` above
# for anything that doesn't fit (heterogeneous shapes, mixed dtypes, and
# ragged strings unless the backend opts in with ``_csr_strings``).
#
# Ragged strings: a backend that sets ``_csr_strings`` (zspy) stores ``values``
# as a variable-length UTF-8 string array instead, so the cells need no
# object codec. Cells that are single strings rather than arrays of them are
# stored one row each and flagged with ``_ragged_scalar_cells``.

# Rough number of dask blocks the CSR reader aims for when reconstructing a
# ragged array. Only a performance knob -- it trades per-task overhead against
# block size and read amplification.
_CSR_TARGET_BLOCKS = 16


def csr_cells(x, strings=False):
    """
    Check whether ragged array ``x`` (dtype=object, arbitrary nav shape) fits
    the CSR encoding, collecting its cells in the same pass.

    To fit, every cell must be a plain numeric array sharing the same trailing
    shape, with only the leading dimension free to vary. With ``strings``,
    cells that are all unicode string arrays (of any width) also fit, as do
    cells that are all single strings; the returned dtype then has kind
    ``"U"``.

    Returns ``(cells, trailing_shape, dtype)`` -- the cells in flattened
    row-major (C) order, the shared trailing shape (empty for 1-D cells) and
    the common dtype -- or ``(None, None, None)`` if ``x`` doesn't fit and
    callers should fall back to the generic object-dtype encoding.

    Inspecting a ``dtype=object`` array means touching every element, so some
    Python-level iteration is unavoidable. Rather than a branchy per-cell
    loop, reduce the cells to the set of their ``(dtype, ndim, trailing
    shape)`` signatures: they fit exactly when that set has one element. That
    is a single pass of cheap, uniform operations, and the per-cell
    comparisons collapse into the set's hashing.

    ``ndim`` has to be part of the signature, not just checked on one cell:
    a 0-d cell has an empty trailing shape too, so it would otherwise be
    indistinguishable from a 1-D one and blow up later with no leading
    dimension to count.
    """
    cells = list(x.flat)
    if not cells:
        return None, None, None
    try:
        signature = {(c.dtype, c.ndim, c.shape[1:]) for c in cells}
    except AttributeError:
        # A cell isn't an array (a list, say). Convert and retry, rather than
        # paying a type check per cell on the overwhelmingly common path.
        cells = [c if type(c) is np.ndarray else np.asarray(c) for c in cells]
        signature = {(c.dtype, c.ndim, c.shape[1:]) for c in cells}
    if len(signature) != 1 and strings:
        # String cells differ in width ("<U1", "<U5"), which is not a
        # difference CSR cares about: their values are stored by length.
        signature = {
            (np.dtype("U") if d.kind == "U" else d, n, t) for d, n, t in signature
        }
    if len(signature) != 1:
        return None, None, None
    common_dtype, ndim, trailing_shape = signature.pop()
    if strings and common_dtype.kind == "U":
        return cells, trailing_shape, np.dtype("U")
    if ndim == 0 or common_dtype.hasobject or common_dtype.kind in "US":
        return None, None, None
    return cells, trailing_shape, common_dtype


def flatten_to_csr(cells, trailing_shape, dtype):
    """
    Convert the cells collected by :func:`csr_cells` into a CSR
    (values, offsets) pair: ``values`` is their dense concatenation along
    axis 0, in flattened row-major (C) order; ``offsets`` is the
    ``(len(cells) + 1,)`` cumulative row-count index into ``values``, so cell
    ``i`` is ``values[offsets[i]:offsets[i + 1]]``.

    String cells (``dtype.kind == "U"``) give an object ``values`` array of
    Python strings, filled cell by cell: concatenating them would pad every
    string to the longest one. A single-string (0-d) cell takes one row.
    """
    offsets = np.zeros(len(cells) + 1, dtype=np.int64)
    np.cumsum(
        np.fromiter(
            (c.shape[0] if c.ndim else 1 for c in cells),
            dtype=np.int64,
            count=len(cells),
        ),
        out=offsets[1:],
    )
    if dtype.kind == "U":
        values = np.empty((int(offsets[-1]),) + trailing_shape, dtype=object)
        for cell, start, stop in zip(cells, offsets[:-1], offsets[1:]):
            values[start:stop] = cell.reshape((stop - start,) + trailing_shape)
        return values, offsets
    if offsets[-1] == 0:
        values = np.empty((0,) + trailing_shape, dtype=dtype)
    else:
        values = np.concatenate(cells, axis=0)
    return values, offsets


def unflatten_from_csr(values, offsets, nav_shape, scalar_cells=False):
    """
    Reconstruct a ragged (dtype=object) array of shape ``nav_shape`` from a
    CSR encoding: ``values`` is the dense ``(N_total, *trailing)`` buffer,
    ``offsets`` is the cumulative row-count index built by
    :func:`flatten_to_csr`.

    A string ``values`` (object dtype, or numpy's variable-width
    ``StringDType`` as zarr 3 returns ``vlen-utf8`` data)
    holds strings: each cell becomes a unicode array again, or a single
    string when ``scalar_cells`` is set.
    """
    values = np.asarray(values)
    strings = values.dtype == object or values.dtype.kind == "T"
    cells = np.split(values, offsets[1:-1], axis=0)
    new_data = np.empty(shape=nav_shape, dtype=object)
    for idx, i in enumerate(np.ndindex(nav_shape)):
        cell = cells[idx]
        if strings:
            # Through object: numpy cannot cast StringDType to "U" without
            # an explicit width.
            cell = cell.astype(object).astype(str)
            if scalar_cells:
                cell = cell[0]
        new_data[i] = cell
    return new_data


def _check_csr_layout(offsets, nav_shape, n_rows, key):
    """
    Check that CSR ``offsets`` match the navigation shape and the number of
    rows in ``values``.

    ``nav_shape`` and ``offsets`` come from the file, and the reader builds
    one dask task per block of navigation rows from them, so a file whose
    attributes disagree with its arrays must be refused, not trusted: it
    would otherwise give wrong cells, or a huge graph from a tiny file.
    """
    if any(n < 0 for n in nav_shape):
        n_cells = -1
    else:
        n_cells = int(np.prod(nav_shape, dtype=np.int64)) if nav_shape else 1
    if offsets.shape != (n_cells + 1,):
        raise ValueError(
            f"Ragged dataset '{key}' is corrupt: its navigation shape "
            f"{tuple(nav_shape)} doesn't match its {offsets.size} offsets."
        )
    if (
        offsets[0] != 0
        or offsets[-1] != n_rows
        or (offsets.size > 1 and np.any(np.diff(offsets) < 0))
    ):
        raise ValueError(
            f"Ragged dataset '{key}' is corrupt: its offsets don't index "
            f"its {n_rows} rows of values."
        )


def get_signal_chunks(shape, dtype, signal_axes=None, target_size=1e6):
    """
    Function that calculates chunks for the signal, preferably at least one
    chunk per signal space.

    Parameters
    ----------
    shape : tuple
        The shape of the dataset to be stored / chunked.
    dtype : {dtype, string}
        The numpy dtype of the data.
    signal_axes : {None, iterable of ints}
        The axes defining "signal space" of the dataset. If None, the default
        h5py chunking is performed.
    target_size : int
        The target number of bytes for one chunk
    """
    typesize = np.dtype(dtype).itemsize
    if shape == (0,) or signal_axes is None:
        # enable autochunking from h5py
        return True

    # largely based on the guess_chunk in h5py
    bytes_per_signal = np.prod([shape[i] for i in signal_axes]) * typesize
    signals_per_chunk = int(np.floor_divide(target_size, bytes_per_signal))
    navigation_axes = tuple(i for i in range(len(shape)) if i not in signal_axes)
    num_nav_axes = len(navigation_axes)
    num_signals = np.prod([shape[i] for i in navigation_axes])
    if signals_per_chunk < 2 or num_nav_axes == 0:
        # signal is larger than chunk max
        chunks = [s if i in signal_axes else 1 for i, s in enumerate(shape)]
        return tuple(chunks)
    elif signals_per_chunk > num_signals:
        return shape
    else:
        # signal is smaller than chunk max
        # Index of axes with size smaller than required to make all chunks equal
        small_idx = []
        # Sizes of axes with size smaller than required to make all chunks equal
        small_sizes = []
        iterate = True
        while iterate:
            iterate = False
            # Calculate the size of the chunks of the axes not in `small_idx`
            # The process is iterative because `nav_axes_chunks` can be bigger
            # than some axes sizes. If that is the case, the value must be
            # recomputed at the next iteration after having added the "offending"
            # axes to `small_idx`
            nav_axes_chunks = int(
                np.floor(
                    (signals_per_chunk / np.prod(small_sizes))
                    ** (1 / (num_nav_axes - len(small_sizes)))
                )
            )
            for index, size in enumerate(shape):
                if (
                    index not in (list(signal_axes) + small_idx)
                    and size < nav_axes_chunks
                ):
                    small_idx.append(index)
                    small_sizes.append(size)
                    iterate = True
        chunks = [
            s if i in signal_axes or i in small_idx else nav_axes_chunks
            for i, s in enumerate(shape)
        ]
        return tuple(int(x) for x in chunks)


class HierarchicalReader:
    """A generic Reader class for reading data from hierarchical file types."""

    _file_type = ""
    _is_hdf5 = False

    def __init__(self, file):
        """
        Initializes a general reader for hierarchical signals.

        Parameters
        ----------
        file: str
            A file to be read.
        """
        self.file = file
        # Getting version also check that this is a hyperspy format
        self.version = self.get_format_version()
        self.Dataset = None
        self.Group = None

        if self.version > Version(version):
            warnings.warn(
                "This file was written using a newer version of the "
                f"HyperSpy {self._file_type} file format. I will attempt to "
                "load it, but, if I fail, it is likely that I will be more "
                "successful at this and other tasks if you upgrade me."
            )

    def get_format_version(self):
        """Return the format version."""
        if "file_format_version" in self.file.attrs:
            version = self.file.attrs["file_format_version"]
            if isinstance(version, bytes):
                version = version.decode()
            if isinstance(version, float):
                version = str(round(version, 2))
        elif "Experiments" in self.file:
            # Chances are that this is a HSpy hdf5 file version 1.0
            version = "1.0"
        elif "Analysis" in self.file:
            # Starting version 2.0 we have "Analysis" field as well
            version = "2.0"
        else:
            raise IOError(not_valid_format)

        return Version(version)

    def read(self, lazy):
        """
        Read all data, metadata, models.

        Parameters
        ----------
        lazy : bool
            Return data as lazy signal.

        Raises
        ------
        IOError
            Raise an IOError when the file can't be read, if the file
            doesn't follow hspy format specification, etc.

        Returns
        -------
        list of dict
            A list of dictionary, which can be used to create a hspy signal.
        """
        models_with_signals = []
        standalone_models = []

        if "Analysis/models" in self.file:
            try:
                m_gr = self.file["Analysis/models"]
                for model_name in m_gr:
                    if "_signal" in m_gr[model_name].attrs:
                        key = m_gr[model_name].attrs["_signal"]
                        # del m_gr[model_name].attrs['_signal']
                        res = self._group2dict(m_gr[model_name], lazy=lazy)
                        del res["_signal"]
                        models_with_signals.append((key, {model_name: res}))
                    else:
                        standalone_models.append(
                            {model_name: self._group2dict(m_gr[model_name], lazy=lazy)}
                        )
            except TypeError:
                raise IOError(not_valid_format)

        experiments = []
        exp_dict_list = []

        if "Experiments" in self.file:
            for ds in self.file["Experiments"]:
                if isinstance(self.file["Experiments"][ds], self.Group):
                    if "data" in self.file["Experiments"][ds]:
                        experiments.append(ds)
            # Parse the file
            for experiment in experiments:
                exg = self.file["Experiments"][experiment]
                exp = self.group2signaldict(exg, lazy)
                # assign correct models, if found:
                _tmp = {}
                for key, _dict in reversed(models_with_signals):
                    if key == exg.name:
                        _tmp.update(_dict)
                        models_with_signals.remove((key, _dict))
                exp["models"] = _tmp

                exp_dict_list.append(exp)

        for _, m in models_with_signals:
            standalone_models.append(m)

        exp_dict_list.extend(standalone_models)

        if not len(exp_dict_list):
            raise IOError(f"This is not a valid {self._file_type} file.")

        return exp_dict_list

    def _read_csr_array(self, group, dataset_key):
        """
        Reconstruct a ragged (dtype=object) array from the dense CSR
        (values + offsets) encoding written by
        :meth:`HierarchicalWriter._write_ragged_csr`. Always returns a dask
        array (mirroring the generic ragged path in :meth:`_read_array`) --
        callers `.compute()` it when an eager result is wanted.
        """
        import dask
        import dask.array as da

        values = group[dataset_key]
        offsets = np.asarray(group[f"_ragged_offsets_{dataset_key}"][:])
        nav_shape = tuple(int(s) for s in values.attrs["_ragged_nav_shape"])
        scalar_cells = bool(values.attrs.get("_ragged_scalar_cells", False))
        _check_csr_layout(offsets, nav_shape, values.shape[0], dataset_key)
        values_da = da.from_array(values, chunks=values.chunks)

        if 0 in nav_shape:
            return da.from_array(np.empty(nav_shape, dtype=object), chunks=nav_shape)
        if not nav_shape:
            block = dask.delayed(unflatten_from_csr)(
                values_da[:], offsets, nav_shape, scalar_cells
            )
            return da.from_delayed(block, shape=nav_shape, dtype=object)

        n_outer = nav_shape[0]
        inner_shape = nav_shape[1:]
        inner_size = int(np.prod(inner_shape)) if inner_shape else 1

        # Chunk along the outermost nav axis only, keeping inner nav dims
        # whole per block: since `offsets` is in flattened row-major (C)
        # order, this keeps each block's row range in `values` contiguous,
        # with no need to special-case partial rows of a multi-D nav grid.
        # The block size itself is only a performance knob -- any value is
        # correct -- but it wants to be at least one physical chunk of
        # `values` (so a block doesn't straddle chunks needlessly) while
        # still emitting few enough blocks that per-task overhead stays
        # amortized. Sizing it purely from the physical chunk is not enough:
        # h5py's automatic chunking picks far smaller chunks than zarr's, and
        # the block size then collapses to a single outer index, i.e. one
        # dask task per nav row.
        values_chunk_rows = values_da.chunks[0][0] if values_da.chunks[0] else 1
        total_rows = int(offsets[-1])
        rows_per_block = max(values_chunk_rows, -(-total_rows // _CSR_TARGET_BLOCKS))
        frames_per_block = max(
            1, int(np.searchsorted(offsets, rows_per_block, side="right"))
        )
        outer_chunk = max(1, frames_per_block // max(inner_size, 1))
        outer_chunk = min(outer_chunk, n_outer) if n_outer else 1

        def _reconstruct(block_values, block_offsets, shape):
            local_offsets = block_offsets - block_offsets[0]
            return unflatten_from_csr(block_values, local_offsets, shape, scalar_cells)

        blocks = []
        for start in range(0, n_outer, outer_chunk):
            stop = min(n_outer, start + outer_chunk)
            frame_start = start * inner_size
            frame_stop = stop * inner_size
            s, e = int(offsets[frame_start]), int(offsets[frame_stop])
            block_offsets = offsets[frame_start : frame_stop + 1]
            block_shape = (stop - start,) + inner_shape
            delayed_block = dask.delayed(_reconstruct)(
                values_da[s:e], block_offsets, block_shape
            )
            blocks.append(
                da.from_delayed(delayed_block, shape=block_shape, dtype=object)
            )

        if not blocks:
            return da.from_array(np.empty(nav_shape, dtype=object), chunks=nav_shape)
        return da.concatenate(blocks, axis=0)

    def _read_array(self, group, dataset_key):
        # This is a workaround for the lack of support for n-d ragged array
        # in h5py and zarr. There is work in progress for implementation in zarr:
        # https://github.com/zarr-developers/zarr-specs/issues/62 which may be
        # relevant to implement here when available
        data = group[dataset_key]
        if data.attrs.get("_ragged_encoding") == "csr":
            return self._read_csr_array(group, dataset_key)
        key = f"_ragged_shapes_{dataset_key}"
        if "ragged_shapes" in group:
            # For file saved with rosettaSciIO <= 0.1
            # rename from `ragged_shapes` to `_ragged_shapes_{key}` in v3.3
            key = "ragged_shapes"
        if key in group:
            import dask.array as da

            ragged_shape = group[key]
            # Use same chunks as data so that apply_gufunc doesn't rechunk
            # Reduces the transfer of data between workers which
            # significantly improves performance for distributed loading
            data = da.from_array(data, chunks=data.chunks)
            shapes = da.from_array(ragged_shape, chunks=data.chunks)

            data = da.apply_gufunc(
                unflatten_data,
                "(),()->()",
                data,
                shapes,
                is_hdf5=self._is_hdf5,
                output_dtypes=object,
            )
        return data

    def group2signaldict(self, group, lazy=False):
        """
        Reads a h5py/zarr group and returns a signal dictionary.

        Parameters
        ----------
        group : :py:class:`h5py.Group` or :py:class:`zarr.hierarchy.Group`
            A group following hspy specification.
        lazy : bool, optional
            Return the data as dask array. The default is False.

        Raises
        ------
        IOError
            Raise an IOError when the group can't be read, if the group
            doesn't follow hspy format specification, etc.

        """
        if self.version < Version("1.2"):
            metadata = "mapped_parameters"
            original_metadata = "original_parameters"
        else:
            metadata = "metadata"
            original_metadata = "original_metadata"

        exp = {
            "metadata": self._group2dict(group[metadata], lazy=lazy),
            "original_metadata": self._group2dict(group[original_metadata], lazy=lazy),
        }
        if "attributes" in group:
            # RosettaSciIO version is > 0.1
            exp["attributes"] = self._group2dict(group["attributes"], lazy=lazy)
        else:
            exp["attributes"] = {}
        if "package" in group.attrs:
            # HyperSpy version is >= 1.5
            exp["package"] = group.attrs["package"]
            exp["package_version"] = group.attrs["package_version"]
        else:
            # Prior to v1.4 we didn't store the package information. Since there
            # were already external package we cannot assume any package provider so
            # we leave this empty.
            exp["package"] = ""
            exp["package_version"] = ""

        data = self._read_array(group, "data")
        if lazy:
            if not is_dask_array(data):
                import dask.array as da

                data = da.from_array(data, chunks=data.chunks)
            exp["attributes"]["_lazy"] = True
        else:
            if is_dask_array(data):
                data = data.compute()
            if not hasattr(data, "__cuda_array_interface__"):
                # A device array, such as zspy's `gpu=True` gives, stays on the
                # device.
                data = np.asanyarray(data)
            exp["attributes"]["_lazy"] = False
        exp["data"] = data
        axes = []
        for i in range(len(exp["data"].shape)):
            try:
                axes.append(self._group2dict(group[f"axis-{i}"]))
                axis = axes[-1]
                for key, item in axis.items():
                    if isinstance(item, np.bool_):
                        axis[key] = bool(item)
                    else:
                        axis[key] = ensure_unicode(item)
            except KeyError:
                break
        if len(axes) != len(exp["data"].shape):  # broke from the previous loop
            try:
                axes = [
                    i
                    for k, i in sorted(
                        iter(
                            self._group2dict(
                                group["_list_" + str(len(exp["data"].shape)) + "_axes"],
                                lazy=lazy,
                            ).items()
                        )
                    )
                ]
            except KeyError:
                raise IOError(not_valid_format)
        exp["axes"] = axes
        if "learning_results" in group.keys():
            exp["attributes"]["learning_results"] = self._group2dict(
                group["learning_results"], lazy=lazy
            )
        if "peak_learning_results" in group.keys():
            exp["attributes"]["peak_learning_results"] = self._group2dict(
                group["peak_learning_results"], lazy=lazy
            )

        # If the title was not defined on writing the Experiment is
        # then called __unnamed__. The next "if" simply sets the title
        # back to the empty string
        if "General" in exp["metadata"] and "title" in exp["metadata"]["General"]:
            if "__unnamed__" == exp["metadata"]["General"]["title"]:
                exp["metadata"]["General"]["title"] = ""

        if self.version < Version("1.1"):
            # Load the decomposition results written with the old name,
            # mva_results
            if "mva_results" in group.keys():
                exp["attributes"]["learning_results"] = self._group2dict(
                    group["mva_results"], lazy=lazy
                )
            if "peak_mva_results" in group.keys():
                exp["attributes"]["peak_learning_results"] = self._group2dict(
                    group["peak_mva_results"], lazy=lazy
                )
            # Replace the old signal and name keys with their current names
            if "signal" in exp["metadata"]:
                if "Signal" not in exp["metadata"]:
                    exp["metadata"]["Signal"] = {}
                exp["metadata"]["Signal"]["signal_type"] = exp["metadata"]["signal"]
                del exp["metadata"]["signal"]

            if "name" in exp["metadata"]:
                if "General" not in exp["metadata"]:
                    exp["metadata"]["General"] = {}
                exp["metadata"]["General"]["title"] = exp["metadata"]["name"]
                del exp["metadata"]["name"]

        if self.version < Version("1.2"):
            if "_internal_parameters" in exp["metadata"]:
                exp["metadata"]["_HyperSpy"] = exp["metadata"]["_internal_parameters"]
                del exp["metadata"]["_internal_parameters"]
                if "stacking_history" in exp["metadata"]["_HyperSpy"]:
                    exp["metadata"]["_HyperSpy"]["Stacking_history"] = exp["metadata"][
                        "_HyperSpy"
                    ]["stacking_history"]
                    del exp["metadata"]["_HyperSpy"]["stacking_history"]
                if "folding" in exp["metadata"]["_HyperSpy"]:
                    exp["metadata"]["_HyperSpy"]["Folding"] = exp["metadata"][
                        "_HyperSpy"
                    ]["folding"]
                    del exp["metadata"]["_HyperSpy"]["folding"]
            if "Variance_estimation" in exp["metadata"]:
                if "Noise_properties" not in exp["metadata"]:
                    exp["metadata"]["Noise_properties"] = {}
                exp["metadata"]["Noise_properties"]["Variance_linear_model"] = exp[
                    "metadata"
                ]["Variance_estimation"]
                del exp["metadata"]["Variance_estimation"]
            if "TEM" in exp["metadata"]:
                if "Acquisition_instrument" not in exp["metadata"]:
                    exp["metadata"]["Acquisition_instrument"] = {}
                exp["metadata"]["Acquisition_instrument"]["TEM"] = exp["metadata"][
                    "TEM"
                ]
                del exp["metadata"]["TEM"]
                tem = exp["metadata"]["Acquisition_instrument"]["TEM"]
                if "EELS" in tem:
                    if "dwell_time" in tem:
                        tem["EELS"]["dwell_time"] = tem["dwell_time"]
                        del tem["dwell_time"]
                    if "dwell_time_units" in tem:
                        tem["EELS"]["dwell_time_units"] = tem["dwell_time_units"]
                        del tem["dwell_time_units"]
                    if "exposure" in tem:
                        tem["EELS"]["exposure"] = tem["exposure"]
                        del tem["exposure"]
                    if "exposure_units" in tem:
                        tem["EELS"]["exposure_units"] = tem["exposure_units"]
                        del tem["exposure_units"]
                    if "Detector" not in tem:
                        tem["Detector"] = {}
                    tem["Detector"] = tem["EELS"]
                    del tem["EELS"]
                if "EDS" in tem:
                    if "Detector" not in tem:
                        tem["Detector"] = {}
                    if "EDS" not in tem["Detector"]:
                        tem["Detector"]["EDS"] = {}
                    tem["Detector"]["EDS"] = tem["EDS"]
                    del tem["EDS"]
                del tem
            if "SEM" in exp["metadata"]:
                if "Acquisition_instrument" not in exp["metadata"]:
                    exp["metadata"]["Acquisition_instrument"] = {}
                exp["metadata"]["Acquisition_instrument"]["SEM"] = exp["metadata"][
                    "SEM"
                ]
                del exp["metadata"]["SEM"]
                sem = exp["metadata"]["Acquisition_instrument"]["SEM"]
                if "EDS" in sem:
                    if "Detector" not in sem:
                        sem["Detector"] = {}
                    if "EDS" not in sem["Detector"]:
                        sem["Detector"]["EDS"] = {}
                    sem["Detector"]["EDS"] = sem["EDS"]
                    del sem["EDS"]
                del sem

            if (
                "Sample" in exp["metadata"]
                and "Xray_lines" in exp["metadata"]["Sample"]
            ):
                exp["metadata"]["Sample"]["xray_lines"] = exp["metadata"]["Sample"][
                    "Xray_lines"
                ]
                del exp["metadata"]["Sample"]["Xray_lines"]

            for key in ["title", "date", "time", "original_filename"]:
                if key in exp["metadata"]:
                    if "General" not in exp["metadata"]:
                        exp["metadata"]["General"] = {}
                    exp["metadata"]["General"][key] = exp["metadata"][key]
                    del exp["metadata"][key]
            for key in ["record_by", "signal_origin", "signal_type"]:
                if key in exp["metadata"]:
                    if "Signal" not in exp["metadata"]:
                        exp["metadata"]["Signal"] = {}
                    exp["metadata"]["Signal"][key] = exp["metadata"][key]
                    del exp["metadata"][key]

        if self.version < Version("3.0"):
            if "Acquisition_instrument" in exp["metadata"]:
                # Move tilt_stage to Stage.tilt_alpha
                # Move exposure time to Detector.Camera.exposure_time
                if "TEM" in exp["metadata"]["Acquisition_instrument"]:
                    tem = exp["metadata"]["Acquisition_instrument"]["TEM"]
                    exposure = None
                    if "tilt_stage" in tem:
                        tem["Stage"] = {"tilt_alpha": tem["tilt_stage"]}
                        del tem["tilt_stage"]
                    if "exposure" in tem:
                        exposure = "exposure"
                    # Digital_micrograph plugin was parsing to 'exposure_time'
                    # instead of 'exposure': need this to be compatible with
                    # previous behaviour
                    if "exposure_time" in tem:
                        exposure = "exposure_time"
                    if exposure is not None:
                        if "Detector" not in tem:
                            tem["Detector"] = {"Camera": {"exposure": tem[exposure]}}
                        tem["Detector"]["Camera"] = {"exposure": tem[exposure]}
                        del tem[exposure]
                # Move tilt_stage to Stage.tilt_alpha
                if "SEM" in exp["metadata"]["Acquisition_instrument"]:
                    sem = exp["metadata"]["Acquisition_instrument"]["SEM"]
                    if "tilt_stage" in sem:
                        sem["Stage"] = {"tilt_alpha": sem["tilt_stage"]}
                        del sem["tilt_stage"]

        return exp

    def _group2dict(self, group, dictionary=None, lazy=False):
        if dictionary is None:
            dictionary = {}
        for key, value in group.attrs.items():
            if isinstance(value, bytes):
                value = value.decode()
            if isinstance(value, (np.bytes_, str)):
                if value == "_None_":
                    value = None
            elif isinstance(value, np.bool_):
                value = bool(value)
            elif isinstance(value, np.ndarray) and value.dtype.char == "S":
                # Convert strings to unicode
                value = value.astype("U")
                if value.dtype.str.endswith("U1"):
                    value = value.tolist()
            # skip signals - these are handled below.
            if key.startswith("_sig_"):
                pass
            elif key.startswith("_list_empty_"):
                dictionary[key[len("_list_empty_") :]] = []
            elif key.startswith("_tuple_empty_"):
                dictionary[key[len("_tuple_empty_") :]] = ()
            elif key.startswith("_bs_"):
                dictionary[key[len("_bs_") :]] = value.tobytes()
            # The following two elif stataments enable reading date and time from
            # v < 2 of HyperSpy's metadata specifications
            elif key.startswith("_datetime_date"):
                date_iso = datetime.date(
                    *ast.literal_eval(value[value.index("(") :])
                ).isoformat()
                dictionary[key.replace("_datetime_", "")] = date_iso
            elif key.startswith("_datetime_time"):
                date_iso = datetime.time(
                    *ast.literal_eval(value[value.index("(") :])
                ).isoformat()
                dictionary[key.replace("_datetime_", "")] = date_iso
            else:
                dictionary[key] = value
        if not isinstance(group, self.Dataset):
            for key in group.keys():
                if key.startswith("_ragged_shapes_") or key.startswith(
                    "_ragged_offsets_"
                ):
                    # arrays used to parse ragged array, need to skip them
                    # otherwise, they will wrongly read kwargs when reading
                    # variable length markers as they uses ragged arrays
                    pass
                elif key.startswith("_sig_"):
                    dictionary[key] = self.group2signaldict(group[key])
                elif isinstance(group[key], self.Dataset):
                    data_ = self._read_array(group, key)
                    kn = key
                    if key.startswith("_list_"):
                        data_ = self._parse_iterable(data_)
                        data_ = data_.tolist()
                        kn = key[6:]
                    elif key.startswith("_tuple_"):
                        data_ = self._parse_iterable(data_)
                        data_ = tuple(data_.tolist())
                        kn = key[7:]
                    elif data_.dtype.char == "S":
                        data_ = np.array(data_)
                        try:
                            data_ = data_.astype("U")
                        except UnicodeDecodeError:
                            # There are some strings that must stay in binary,
                            # for example dill pickles. This will obviously also
                            # let "wrong" binary string fail somewhere else...
                            pass
                    elif lazy:
                        import dask.array as da

                        # CSR ragged arrays are already read as dask arrays.
                        if not isinstance(data_, da.Array):
                            data_ = da.from_array(data_, chunks=data_.chunks)
                    else:
                        data_ = np.array(data_)
                    dictionary[kn] = data_
                elif key.startswith("_hspy_AxesManager_"):
                    dictionary[key] = [
                        i
                        for k, i in sorted(
                            iter(self._group2dict(group[key], lazy=lazy).items())
                        )
                    ]
                elif key.startswith("_list_"):
                    dictionary[key[7 + key[6:].find("_") :]] = [
                        i
                        for k, i in sorted(
                            iter(self._group2dict(group[key], lazy=lazy).items())
                        )
                    ]
                elif key.startswith("_tuple_"):
                    dictionary[key[8 + key[7:].find("_") :]] = tuple(
                        [
                            i
                            for k, i in sorted(
                                iter(self._group2dict(group[key], lazy=lazy).items())
                            )
                        ]
                    )
                else:
                    dictionary[key] = {}
                    self._group2dict(group[key], dictionary[key], lazy=lazy)

        return dictionary

    @staticmethod
    def _parse_iterable(data):
        if h5py.check_string_dtype(data.dtype) and hasattr(data, "asstr"):
            # h5py 3.0 and newer
            # https://docs.h5py.org/en/3.0.0/strings.html
            data = data.asstr()[:]
        return np.array(data)


class HierarchicalWriter:
    """
    An object used to simplify and organize the process for writing a
    Hierarchical signal, such as hspy/zspy format.
    """

    target_size = 1e6
    _unicode_kwds = None
    _is_hdf5 = False
    # Whether ragged strings use the CSR encoding (see `_write_csr_strings`).
    _csr_strings = False

    def __init__(self, file, signal, group, **kwds):
        """Initialize a generic file writer for hierarchical data storage types.

        Parameters
        ----------
        file: str
            The file where the signal is to be saved
        signal: BaseSignal
            A BaseSignal to be saved
        group: Group
            A group to where the experimental data will be saved.
        kwds:
            Any additional keywords used for saving the data.
        """
        self.file = file
        self.signal = signal
        self.group = group
        self.Dataset = None
        self.Group = None
        self.kwds = kwds

    @staticmethod
    def _get_object_dset(*args, **kwargs):  # pragma: no cover
        raise NotImplementedError("This method must be implemented by subclasses.")

    @staticmethod
    def _store_data(*arg):  # pragma: no cover
        raise NotImplementedError("This method must be implemented by subclasses.")

    @staticmethod
    def _clear_ragged_state(group, key):
        """
        Drop any ragged-array bookkeeping left over from a previous write of
        ``key``: the CSR marker attributes and both flavours of sidecar
        dataset.

        Rewriting a key doesn't necessarily recreate its dataset -- when the
        new shape and dtype happen to match, ``require_dataset`` reuses the
        existing one -- so without this the old encoding's metadata can
        survive and make the reader reconstruct the new data the wrong way
        (e.g. a plain dense array read back as a ragged one). Sidecars from
        the encoding *not* used by this write would also linger as dead
        datasets in the file.

        A CSR-encoded dataset is deleted outright: a reused CSR string
        ``values`` array would keep its string codec, which can't store the
        next write's cells even when shape and dtype match.
        """
        if key in group:
            if "_ragged_encoding" in group[key].attrs:
                del group[key]
            else:
                for attr in ("_ragged_nav_shape", "_ragged_scalar_cells"):
                    if attr in group[key].attrs:
                        del group[key].attrs[attr]
        for sidecar in (f"_ragged_offsets_{key}", f"_ragged_shapes_{key}"):
            if sidecar in group:
                del group[sidecar]

    @classmethod
    def _write_ragged_csr(
        cls,
        group,
        nav_shape,
        cells,
        key,
        trailing_shape,
        dtype,
        show_progressbar=True,
        **kwds,
    ):
        """
        Write the cells of a ragged array using the dense CSR
        (values + offsets) encoding (see :func:`flatten_to_csr`) instead of
        the generic per-cell object-dtype encoding. Only called for eager
        (non-dask), numeric, uniform-trailing-shape ragged arrays -- the
        caller already established that, and collected ``cells``, via
        :func:`csr_cells`. ``values``/``offsets`` are concrete-dtype arrays,
        so they're written through the ordinary (non-ragged) branch of
        `overwrite_dataset`, chunked and compressed like any other dataset.
        """
        values, offsets = flatten_to_csr(cells, trailing_shape, dtype)
        strings = dtype.kind == "U"
        # Chunk `values` explicitly rather than leaving it to the backend's
        # automatic chunking, which has no idea this is a row-oriented buffer:
        # h5py splits the trailing dimension (e.g. (2492, 1) for an (N, 2)
        # array), so every row-range read has to touch one chunk per column.
        # Keep whole rows together and size the chunk by the writer's usual
        # target, as `get_signal_chunks` would for a normal dataset.
        # An empty buffer keeps the backend's automatic chunking: chunk
        # lengths must be positive, and h5py rejects an explicit chunk larger
        # than the dataset in any dimension, which a zero-length one (in the
        # first dimension or a trailing one, e.g. (N, 0)) can never satisfy.
        if values.size > 0:
            row_bytes = values.dtype.itemsize * max(1, int(np.prod(trailing_shape)))
            rows_per_chunk = max(1, int(cls.target_size // max(row_bytes, 1)))
            rows_per_chunk = min(rows_per_chunk, values.shape[0])
            values_chunks = (rows_per_chunk,) + trailing_shape
        else:
            values_chunks = None
        if strings:
            # An object array would be taken for ragged data again.
            cls._write_csr_strings(group, values, key, values_chunks, **kwds)
        else:
            cls.overwrite_dataset(
                group,
                values,
                key,
                chunks=values_chunks,
                show_progressbar=show_progressbar,
                **kwds,
            )
        cls.overwrite_dataset(
            group,
            offsets,
            f"_ragged_offsets_{key}",
            show_progressbar=show_progressbar,
            **kwds,
        )
        group[key].attrs["_ragged_encoding"] = "csr"
        group[key].attrs["_ragged_nav_shape"] = list(nav_shape)
        if strings and cells[0].ndim == 0:
            group[key].attrs["_ragged_scalar_cells"] = True

    @classmethod
    def _write_csr_strings(cls, group, values, key, chunks, **kwds):
        """Write the object ``values`` of a ragged string array as strings.

        Only called for backends that set ``_csr_strings``, which must
        implement it.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not store ragged strings with the CSR encoding."
        )

    # Compute lazy ragged arrays before writing so they can use the CSR
    # encoding. Set by backends that cannot write the generic encoding.
    _compute_lazy_ragged = False

    @classmethod
    def _create_dataset(cls, group, key, data=None, **kwds):
        """Create ``key`` in ``group``; overridden like ``_require_dataset``."""
        return group.create_dataset(key, data=data, **kwds)

    @staticmethod
    def _prepare_attr(value):
        """Convert an attribute value to what the backend can store."""
        return value

    @classmethod
    def _require_dataset(cls, group, key, **kwds):
        """
        Create ``key`` in ``group``, reusing an existing dataset when it
        already matches.

        Backends whose API differs from :py:meth:`h5py.Group.require_dataset`
        override this -- zarr 3 renamed it to ``require_array`` and changed
        how compressors are specified -- so that all version handling stays
        inside the backend rather than leaking into this shared code.
        """
        return group.require_dataset(key, **kwds)

    @classmethod
    def overwrite_dataset(
        cls,
        group,
        data,
        key,
        signal_axes=None,
        chunks=None,
        show_progressbar=True,
        **kwds,
    ):
        """
        Overwrites a dataset into a hierarchical structure following the h5py
        API.

        Parameters
        ----------
        group : :py:class:`zarr.hierarchy.Group` or :py:class:`h5py.Group`
            The group to write the data to.
        data : Array-like
            The data to be written.
        key : str
            The key for the dataset.
        signal_axes : tuple
            The indexes of the signal axes.
        chunks : tuple, None
            The chunks for the dataset. If ``None`` and saving lazy signal,
            the chunks of the dask array will be used otherwise the chunks
            will be determined by the
            :py:func:`~.io_plugins._hierarchical.get_signal_chunks` function.
        %s
        kwds : dict
            Any additional keywords for to be passed to the
            :py:meth:`h5py.Group.require_dataset` or
            :py:meth:`zarr.hierarchy.Group.require_dataset` method.
        """ % SHOW_PROGRESSBAR_DOC
        # Whatever encoding this write ends up using, any bookkeeping from a
        # previous write of the same key is now stale and must not survive.
        cls._clear_ragged_state(group, key)
        if chunks is None:
            if is_dask_array(data):
                # For lazy dataset, by default, we use the current dask chunking
                chunks = tuple([c[0] for c in data.chunks])
            else:
                # If signal_axes=None, use automatic h5py chunking, otherwise
                # optimise the chunking to contain at least one signal per chunk
                chunks = get_signal_chunks(
                    data.shape, data.dtype, signal_axes, cls.target_size
                )
        if np.issubdtype(data.dtype, np.dtype("U")):
            # Saving numpy unicode type is not supported in h5py
            data = data.astype(np.dtype("S"))

        if data.dtype != np.dtype("O"):
            # Retry exactly once: if the shape or dtype/etc of an existing
            # dataset do not match, delete it and create a new one. A
            # TypeError that survives the delete comes from the request
            # itself, not from a conflicting dataset, and must propagate.
            # This used to loop unbounded, relying on `del group[key]` raising
            # KeyError to escape -- which zarr 3 does not do for a missing
            # key, so the loop would spin forever there instead of reporting
            # the error.
            for last_attempt in (False, True):
                try:
                    these_kwds = kwds.copy()
                    these_kwds.update(
                        dict(
                            shape=data.shape,
                            dtype=data.dtype,
                            exact=True,
                            chunks=chunks,
                        )
                    )

                    # If chunks is True, the `chunks` attribute of `dset` below
                    # contains the chunk shape guessed by h5py
                    dset = cls._require_dataset(group, key, **these_kwds)
                    break
                except TypeError:
                    if last_attempt:
                        raise
                    if key in group:
                        del group[key]

        _logger.info(f"Chunks used for saving: {chunks}")
        if data.dtype == np.dtype("O"):
            if is_dask_array(data) and cls._compute_lazy_ragged:
                # Backends that cannot write the generic per-cell encoding
                # (zspy under zarr 3) compute lazy ragged arrays so that they
                # can take the CSR path below.
                data = data.compute()
            if not is_dask_array(data):
                # Numeric ragged arrays with a uniform trailing shape (e.g.
                # one (N_i, 2) array of vectors per navigation position) get a
                # dense CSR (values + offsets) encoding instead. Lazy
                # (dask-backed) ragged arrays keep using the generic per-cell
                # encoding below unless the backend sets
                # ``_compute_lazy_ragged``. `maxshape` describes the ragged
                # array's shape, which the CSR `values` array doesn't have, so
                # a write that asks for it keeps the generic encoding too.
                cells, trailing_shape, common_dtype = (
                    csr_cells(data, strings=cls._csr_strings)
                    if "maxshape" not in kwds
                    else (None, None, None)
                )
                if cells is not None:
                    cls._write_ragged_csr(
                        group,
                        data.shape,
                        cells,
                        key,
                        trailing_shape,
                        common_dtype,
                        show_progressbar=show_progressbar,
                        **kwds,
                    )
                    return
            if is_dask_array(data):
                import dask.array as da

                new_data, shapes = da.apply_gufunc(
                    flatten_data,
                    "()->(),()",
                    data,
                    is_hdf5=cls._is_hdf5,
                    output_dtypes=[object, object],
                    allow_rechunk=False,
                )
            else:
                new_data, shapes = flatten_data(data, is_hdf5=cls._is_hdf5)

            # If the shape or dtype/etc of an existing dataset don't match,
            # delete it and create a new one -- needed when the key previously
            # held a CSR-encoded (dense) array, whose shape never matches the
            # ragged one written here. Retry exactly once: a TypeError that
            # survives the delete comes from the data itself, not from a
            # conflicting dataset, and must propagate rather than spin.
            for last_attempt in (False, True):
                try:
                    dset = cls._get_object_dset(group, new_data, key, chunks, **kwds)
                    shape_dset = cls._get_object_dset(
                        group,
                        shapes,
                        f"_ragged_shapes_{key}",
                        chunks,
                        dtype=int,
                        **kwds,
                    )
                    break
                except TypeError:
                    if last_attempt:
                        raise
                    for key_ in (key, f"_ragged_shapes_{key}"):
                        if key_ in group:
                            del group[key_]

            cls._store_data(
                (new_data, shapes),
                (dset, shape_dset),
                group,
                (key, f"_ragged_shapes_{key}"),
                (chunks, chunks),
                show_progressbar,
            )
        else:
            cls._store_data(data, dset, group, key, chunks, show_progressbar)

    def write(self):
        self.write_signal(self.signal, self.group, **self.kwds)

    def write_signal(
        self,
        signal,
        group,
        write_dataset=True,
        chunks=None,
        show_progressbar=True,
        **kwds,
    ):
        """Writes a signal dict to a hdf5/zarr group"""
        group.attrs.update(signal["package_info"])

        for i, axis_dict in enumerate(signal["axes"]):
            group_name = f"axis-{i}"
            # delete existing group in case the file have been open in 'a' mode
            # and we are saving a different type of axis, to avoid having
            # incompatible axis attributes from previously saved axis.
            if group_name in group.keys():
                del group[group_name]
            coord_group = group.create_group(group_name)
            self.dict2group(axis_dict, coord_group, **kwds)

        mapped_par = group.require_group("metadata")
        metadata_dict = signal["metadata"]

        if write_dataset:
            self.overwrite_dataset(
                group,
                signal["data"],
                "data",
                signal_axes=[
                    idx
                    for idx, axis in enumerate(signal["axes"])
                    if not axis["navigate"]
                ],
                chunks=chunks,
                show_progressbar=show_progressbar,
                **kwds,
            )

        if default_version < Version("1.2"):
            metadata_dict["_internal_parameters"] = metadata_dict.pop("_HyperSpy")

        self.dict2group(metadata_dict, mapped_par, **kwds)
        original_par = group.require_group("original_metadata")
        self.dict2group(signal["original_metadata"], original_par, **kwds)
        learning_results = group.require_group("learning_results")
        self.dict2group(signal["learning_results"], learning_results, **kwds)
        attributes = group.require_group("attributes")
        self.dict2group(signal["attributes"], attributes, **kwds)

        if signal["models"]:
            model_group = self.file.require_group("Analysis/models")
            self.dict2group(signal["models"], model_group, **kwds)
            # Groups of zarr 3 have no ``values()``; index by key instead.
            for model_key in model_group.keys():
                model_group[model_key].attrs["_signal"] = group.name

    def dict2group(self, dictionary, group, **kwds):
        "Recursive writer of dicts and signals"
        for key, value in dictionary.items():
            _logger.debug("Saving item: {}".format(key))
            if isinstance(value, dict):
                self.dict2group(value, group.require_group(key), **kwds)
            elif isinstance(value, (np.ndarray, self.Dataset)) or is_dask_array(value):
                self.overwrite_dataset(group, value, key, **kwds)

            elif value is None:
                group.attrs[key] = "_None_"

            elif isinstance(value, bytes):
                try:
                    # binary string if has any null characters (otherwise not
                    # supported by hdf5)
                    value.index(b"\x00")
                    group.attrs["_bs_" + key] = np.void(value)
                except ValueError:
                    group.attrs[key] = value.decode()

            elif isinstance(value, str):
                group.attrs[key] = value

            elif isinstance(value, list):
                if len(value):
                    self.parse_structure(key, group, value, "_list_", **kwds)
                else:
                    group.attrs["_list_empty_" + key] = "_None_"

            elif isinstance(value, tuple):
                if len(value):
                    self.parse_structure(key, group, value, "_tuple_", **kwds)
                else:
                    group.attrs["_tuple_empty_" + key] = "_None_"

            else:
                try:
                    group.attrs[key] = self._prepare_attr(value)
                except Exception:
                    _logger.exception(
                        "The writer could not write the following "
                        f"information in the file: {key} : {value}"
                    )

    def parse_structure(self, key, group, value, _type, **kwds):
        try:
            # Here we check if there are any signals in the container, as
            # casting a long list of signals to a numpy array takes a very long
            # time. So we check if there are any, and save numpy the trouble
            if np.any([isinstance(t, dict) and "_sig_" in t for t in value]):
                tmp = np.array([[0]])
            else:
                tmp = np.array(value)
        except ValueError:
            tmp = np.array([[0]])

        if np.issubdtype(tmp.dtype, object) or tmp.ndim != 1:
            self.dict2group(
                dict(zip([str(i) for i in range(len(value))], value)),
                group.require_group(_type + str(len(value)) + "_" + key),
                **kwds,
            )
        elif np.issubdtype(tmp.dtype, np.dtype("U")):
            if _type + key in group:
                del group[_type + key]
            self._create_dataset(
                group, _type + key, shape=tmp.shape, **self._unicode_kwds, **kwds
            )
            group[_type + key][:] = tmp[:]
        else:
            if _type + key in group:
                del group[_type + key]
            self._create_dataset(group, _type + key, data=tmp, **kwds)
