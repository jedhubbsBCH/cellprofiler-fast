"""Pure-RAM drop-in replacement for CellProfiler's HDF5Dict during headless per-FOV runs.

Eliminates ~4,400 h5py B-tree/dataset writes + temp HDF5 lifecycle per FOV (~3.8-4.0 s/FOV)
while preserving exact CellProfiler 4.2.8 Measurements / ExportToSpreadsheet semantics.
Only intercepts temporary or memory-backed HDF5Dict instances (`copy is None` and
`hdf5_filename is None or is_temporary=True`); explicit persistent `.h5` files still use
stock HDF5Dict untouched.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np

_VLEN_STR_DTYPE = h5py.special_dtype(vlen=str)
_VLEN_BYTES_DTYPE = h5py.special_dtype(vlen=bytes)


class _MemDataset:
    """Minimal h5py.Dataset shim for Measurements RELATIONSHIP vector storage."""

    def __init__(self, data: Any, dtype: Any = None) -> None:
        arr = np.asarray(data, dtype=dtype)
        if arr.ndim == 0:
            arr = arr.reshape((1,))
        self._arr = arr.copy()

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._arr.shape

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    def resize(self, new_shape: Tuple[int, ...]) -> None:
        n = int(new_shape[0])
        if n == self._arr.shape[0]:
            return
        out = np.zeros((n,), dtype=self._arr.dtype)
        k = min(n, self._arr.shape[0])
        if k > 0:
            out[:k] = self._arr[:k]
        self._arr = out

    def __getitem__(self, item: Any) -> Any:
        return self._arr[item]

    def __setitem__(self, item: Any, value: Any) -> None:
        self._arr[item] = value

    def __len__(self) -> int:
        return int(self._arr.shape[0])


class _MemGroup:
    """Minimal h5py.Group shim for Measurements.top_group[RELATIONSHIP]."""

    def __init__(self) -> None:
        self._children: Dict[str, Any] = {}
        self.attrs: Dict[str, Any] = {}

    def __contains__(self, key: str) -> bool:
        return key in self._children

    def __getitem__(self, key: str) -> Any:
        return self._children[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._children[key] = value

    def __delitem__(self, key: str) -> None:
        del self._children[key]

    def keys(self) -> List[str]:
        return list(self._children.keys())

    def values(self) -> List[Any]:
        return list(self._children.values())

    def items(self):
        return self._children.items()

    def require_group(self, name: str) -> "_MemGroup":
        if name not in self._children:
            self._children[name] = _MemGroup()
        return self._children[name]

    def create_dataset(
        self,
        name: str,
        data: Any = None,
        dtype: Any = None,
        chunks: Any = None,
        maxshape: Any = None,
        **kwargs: Any,
    ) -> _MemDataset:
        ds = _MemDataset(data if data is not None else [], dtype=dtype)
        self._children[name] = ds
        return ds


def _coerce_value_array(val: Any, data_type: Any = None) -> Tuple[Optional[np.ndarray], Optional[np.dtype]]:
    """Normalize a single image-set measurement payload to 1D ndarray + HDF5-compatible dtype."""
    if val is None:
        return None, None

    if data_type is not None:
        # Handle h5py vlen string/bytes dtypes cleanly
        vlen_kind = h5py.check_dtype(vlen=data_type)
        if vlen_kind is str or data_type is str:
            if isinstance(val, (str, bytes)):
                s = val.decode("utf-8") if isinstance(val, bytes) else val
                return np.array([s], dtype=object), _VLEN_STR_DTYPE
            arr_list = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in val]
            return np.array(arr_list, dtype=object), _VLEN_STR_DTYPE
        if vlen_kind is bytes:
            if isinstance(val, bytes):
                return np.array([val], dtype=object), _VLEN_BYTES_DTYPE
            if isinstance(val, str):
                return np.array([val.encode("utf-8")], dtype=object), _VLEN_BYTES_DTYPE
            return np.array(list(val), dtype=object), _VLEN_BYTES_DTYPE
        dt = np.dtype(data_type)
        arr = np.asarray(val, dtype=dt)
        if arr.ndim == 0:
            arr = arr.reshape((1,))
        return arr, dt

    if isinstance(val, str):
        return np.array([val], dtype=object), _VLEN_STR_DTYPE
    if isinstance(val, bytes):
        return np.array([val], dtype=object), _VLEN_BYTES_DTYPE
    if np.isscalar(val):
        arr = np.asarray([val])
        if arr.dtype.kind in ("U", "S", "O"):
            return np.array([str(val)], dtype=object), _VLEN_STR_DTYPE
        return arr, arr.dtype

    arr = np.asarray(val)
    if arr.ndim == 0:
        arr = arr.reshape((1,))
    if arr.dtype.kind in ("U", "S"):
        items = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr.tolist()]
        return np.array(items, dtype=object), _VLEN_STR_DTYPE
    if arr.dtype.kind == "O":
        if arr.size > 0 and isinstance(arr.flat[0], (str, bytes)):
            items = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr.tolist()]
            return np.array(items, dtype=object), _VLEN_STR_DTYPE
        return arr, _VLEN_STR_DTYPE
    return arr, arr.dtype


class FastMemoryHDF5Dict:
    """In-memory Python/NumPy drop-in replacement for cellprofiler_core.utilities.hdf5_dict.HDF5Dict."""

    def __init__(
        self,
        hdf5_filename: Optional[str] = None,
        top_level_group_name: str = "Measurements",
        run_group_name: Optional[str] = None,
        is_temporary: bool = False,
        copy: Any = None,
        mode: str = "w",
        image_numbers: Any = None,
    ) -> None:
        self.mode = mode
        self.is_temporary = is_temporary
        self.filename = hdf5_filename
        # If Measurements created a temp file on disk before calling HDF5Dict, unlink it immediately
        if is_temporary and hdf5_filename:
            try:
                if os.path.exists(hdf5_filename):
                    os.unlink(hdf5_filename)
            except OSError:
                pass
        self.lock = threading.RLock()
        self.hdf5_file = _MemGroup()
        self.top_group = _MemGroup()
        # _store[object_name][feature_name] = {img_num: Optional[np.ndarray]}
        self._store: Dict[str, Dict[str, Dict[int, Optional[np.ndarray]]]] = {}
        self._dtypes: Dict[Tuple[str, str], np.dtype] = {}
        self.indices: Dict[Tuple[str, str], Dict[int, Tuple[int, int]]] = {}

    def add_object(self, object_name: str) -> None:
        if object_name not in self._store:
            self._store[object_name] = {}

    def add_feature(self, object_name: str, feature_name: str) -> None:
        self.add_object(object_name)
        if feature_name not in self._store[object_name]:
            self._store[object_name][feature_name] = {}

    def has_object(self, object_name: str) -> bool:
        return object_name in self._store

    def has_feature(self, object_name: str, feature_name: str) -> bool:
        return object_name in self._store and feature_name in self._store[object_name]

    def has_data(self, object_name: str, feature_name: str, num_idx: int) -> bool:
        obj = self._store.get(object_name)
        if obj is None:
            return False
        feat = obj.get(feature_name)
        if feat is None:
            return False
        return int(num_idx) in feat

    def top_level_names(self) -> List[str]:
        names = list(self._store.keys())
        for k in self.top_group.keys():
            if k not in self._store:
                names.append(k)
        return names

    def second_level_names(self, object_name: str) -> List[str]:
        if object_name in self._store:
            return list(self._store[object_name].keys())
        if object_name in self.top_group:
            return list(self.top_group[object_name].keys())
        return []

    def get_indices(self, object_name: str, feature_name: str) -> Dict[int, Tuple[int, int]]:
        obj = self._store.get(object_name)
        if obj is None:
            return {}
        feat = obj.get(feature_name)
        if feat is None:
            return {}
        out: Dict[int, Tuple[int, int]] = {}
        offset = 0
        for idx in sorted(feat.keys()):
            arr = feat[idx]
            n = 0 if arr is None else int(arr.shape[0])
            out[idx] = (offset, offset + n)
            offset += n
        return out

    def get_feature_dtype(self, object_name: str, feature_name: str) -> np.dtype:
        dt = self._dtypes.get((object_name, feature_name))
        if dt is not None:
            return dt
        return np.dtype(np.float64)

    def __setitem__(self, idxs: Tuple[Any, ...], vals: Any) -> None:
        object_name, feature_name, num_idx = idxs[:3]
        data_type = idxs[3] if len(idxs) > 3 else None
        self.add_feature(object_name, feature_name)
        feat = self._store[object_name][feature_name]

        if np.isscalar(num_idx):
            ni = int(num_idx)
            if vals is None:
                feat[ni] = None
                return
            arr, dt = _coerce_value_array(vals, data_type=data_type)
            feat[ni] = arr
            if dt is not None:
                prev_dt = self._dtypes.get((object_name, feature_name))
                if prev_dt is None:
                    self._dtypes[(object_name, feature_name)] = dt
                elif prev_dt != dt and dt == np.float64 and np.issubdtype(prev_dt, np.number):
                    self._dtypes[(object_name, feature_name)] = dt
        else:
            for ni, v in zip(num_idx, vals):
                ni_int = int(ni)
                if v is None:
                    feat[ni_int] = None
                    continue
                arr, dt = _coerce_value_array(v, data_type=data_type)
                feat[ni_int] = arr
                if dt is not None and (object_name, feature_name) not in self._dtypes:
                    self._dtypes[(object_name, feature_name)] = dt

    def __getitem__(self, idxs: Tuple[Any, ...]) -> Any:
        object_name, feature_name, num_idx = idxs[:3]
        if not self.has_feature(object_name, feature_name):
            raise AssertionError(f"Feature {feature_name} for {object_name} does not exist")
        feat = self._store[object_name][feature_name]
        if np.isscalar(num_idx):
            return feat.get(int(num_idx), None)
        return [feat.get(int(ni), None) for ni in num_idx]

    def __delitem__(self, idxs: Tuple[Any, ...]) -> None:
        if len(idxs) == 1:
            self._store.pop(idxs[0], None)
        elif len(idxs) == 2:
            obj = self._store.get(idxs[0])
            if obj is not None:
                obj.pop(idxs[1], None)
            self._dtypes.pop((idxs[0], idxs[1]), None)
        elif len(idxs) == 3:
            obj = self._store.get(idxs[0])
            if obj is not None and idxs[1] in obj:
                obj[idxs[1]].pop(int(idxs[2]), None)

    def add_all(
        self,
        object_name: str,
        feature_name: str,
        values: Iterable[Any],
        idxs: Optional[Iterable[int]] = None,
        data_type: Any = None,
    ) -> None:
        self.add_object(object_name)
        vals_list = list(values)
        if idxs is None:
            idxs_list = list(range(1, len(vals_list) + 1))
        else:
            idxs_list = [int(i) for i in idxs]
        feat: Dict[int, Optional[np.ndarray]] = {}
        chosen_dt = None
        for ni, v in zip(idxs_list, vals_list):
            if v is None:
                feat[ni] = None
                continue
            arr, dt = _coerce_value_array(v, data_type=data_type)
            feat[ni] = arr
            if chosen_dt is None and dt is not None:
                chosen_dt = dt
        self._store[object_name][feature_name] = feat
        if chosen_dt is not None:
            self._dtypes[(object_name, feature_name)] = chosen_dt

    def erase(self, object_name: str, first_idx: int, mask: np.ndarray) -> None:
        if object_name not in self._store:
            return
        idx_int = int(first_idx)
        for feat_dict in self._store[object_name].values():
            arr = feat_dict.get(idx_int)
            if arr is not None and len(arr) == len(mask):
                feat_dict[idx_int] = arr[~mask]

    def reorder(self, object_name: str, feature_name: str, image_numbers: Iterable[int]) -> None:
        if not self.has_feature(object_name, feature_name):
            return
        old = self._store[object_name][feature_name]
        new_feat: Dict[int, Optional[np.ndarray]] = {}
        for new_i, old_i in enumerate(image_numbers, start=1):
            if int(old_i) in old:
                new_feat[new_i] = old[int(old_i)]
        self._store[object_name][feature_name] = new_feat

    def clear(self) -> None:
        self._store.clear()
        self._dtypes.clear()
        self.top_group = _MemGroup()

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self._store.clear()
        self._dtypes.clear()


_ORIG_HDF5_DICT = None


def patch_fast_measurements() -> None:
    """Replace temporary/in-memory HDF5Dict with FastMemoryHDF5Dict in cellprofiler_core."""
    global _ORIG_HDF5_DICT
    import cellprofiler_core.measurement._measurements as cm_mod
    import cellprofiler_core.utilities.hdf5_dict as hd_mod

    if _ORIG_HDF5_DICT is None:
        _ORIG_HDF5_DICT = hd_mod.HDF5Dict

    orig_cls = _ORIG_HDF5_DICT

    def _fast_hdf5_factory(
        hdf5_filename=None,
        top_level_group_name="Measurements",
        run_group_name=None,
        is_temporary=False,
        copy=None,
        mode="w",
        image_numbers=None,
    ):
        # Only intercept ephemeral per-FOV memory/temp measurement stores.
        # Any persistent file or HDF5 copy uses stock HDF5Dict untouched.
        if copy is None and (hdf5_filename is None or is_temporary):
            return FastMemoryHDF5Dict(
                hdf5_filename=hdf5_filename,
                top_level_group_name=top_level_group_name,
                run_group_name=run_group_name,
                is_temporary=is_temporary,
                copy=copy,
                mode=mode,
                image_numbers=image_numbers,
            )
        return orig_cls(
            hdf5_filename=hdf5_filename,
            top_level_group_name=top_level_group_name,
            run_group_name=run_group_name,
            is_temporary=is_temporary,
            copy=copy,
            mode=mode,
            image_numbers=image_numbers,
        )

    cm_mod.HDF5Dict = _fast_hdf5_factory
    hd_mod.HDF5Dict = _fast_hdf5_factory
