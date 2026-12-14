"""Timestamped model inputs and slice-backed evaluation results."""
import copy
from typing import Union

import numpy as np
import pandas as pd

from .constants import MSIDX, S, SEPARATOR_VARIABLES, SW, T, W, X, Y, Z


# Locate contiguous runs of observations belonging to each sequence.
def msidx_to_table(msidx: np.ndarray):
    """Return [start, stop) row bounds for each contiguous sequence."""
    changes = np.flatnonzero(msidx[1:] != msidx[:-1]) + 1
    bounds = np.r_[0, changes, msidx.size]
    return np.column_stack((bounds[:-1], bounds[1:]))


# Divide the observation calendar into fold boundaries.
def split_ts(ts, k_folds=4):
    if not isinstance(k_folds, (int, np.integer)) or not 2 <= k_folds <= len(ts):
        raise ValueError("Need at least two nonempty folds")
    return [(f[0], f[-1]) for f in np.array_split(ts, k_folds)]


# Convert observation times to whole Unix seconds.
def datetime_to_int(index):
    if index.hasnans:
        raise ValueError("Missing timestamp")
    seconds = index.as_unit("s").asi8
    if np.any(seconds[1:] <= seconds[:-1]):
        raise ValueError("Use strictly increasing, unique epoch seconds")
    return seconds


# Convert stored Unix seconds back to a datetime index.
def int_to_datetime(ts):
    return pd.to_datetime(ts, unit="s")

# Extract the column prefix used to classify inputs.
def _prefix(name):
    if not isinstance(name, str):
        raise ValueError("Column names must be strings")
    return "".join(filter(str.isalpha, name.split(SEPARATOR_VARIABLES)[0]))


# Validate and normalize the input as a matrix.
def _matrix(value, names, prefix, n):
    if value is None:
        return None, None
    a = np.asarray(value, dtype=None if prefix == Z else float)
    invalid = pd.isna(a).any() or (np.issubdtype(a.dtype, np.number) and not np.isfinite(a).all())
    if a.ndim != 2 or len(a) != n or not a.shape[1] or invalid:
        raise ValueError(f"{prefix} must be a finite matrix with {n} rows")
    if names is None or not len(names):
        names = [f"{prefix}{i+1}" for i in range(a.shape[1])]
    if (len(names) != a.shape[1] or len(set(names)) != len(names)
            or any(_prefix(name) != prefix for name in names)):
        raise ValueError(f"Invalid or duplicate {prefix} names")
    return a, np.asarray(names)


class Data:
    # Configure Data with ts, y, s and related settings.
    def __init__(self,
                 ts, y, s=None, x=None, z=None, t=None,
                 msidx=None, sw=None, w=None,
                 y_cols=None, x_cols=None, t_cols=None, w_cols=None, z_cols=None, evaluated=None):

        self.ts = np.asarray(ts)
        if self.ts.ndim != 1 or not np.issubdtype(self.ts.dtype, np.integer):
            raise ValueError("Expected integer epoch seconds")
        n = len(self.ts)
        if np.any(self.ts[1:] <= self.ts[:-1]):
            raise ValueError("Timestamps must be strictly increasing")
        if y is None:
            raise ValueError("Missing targets")
        self.y, self.y_cols = _matrix(y, y_cols, Y, n)
        self.x, self.x_cols = _matrix(x, x_cols, X, n)
        self.t, self.t_cols = _matrix(t, t_cols, T, n)
        self.z, self.z_cols = _matrix(z, z_cols, Z, n)
        self.s = np.zeros(n) if s is None else np.asarray(s, dtype=float)
        self.sw = np.ones(n) if sw is None else np.asarray(sw, dtype=float)
        self.w = np.zeros_like(self.y) if w is None else np.asarray(w, dtype=float)
        self.msidx = np.zeros(n, dtype=int) if msidx is None else np.asarray(msidx)
        self.w_cols = np.asarray(w_cols if w_cols is not None else [f"{W}_{e}" for e in self.y_cols])
        if (self.s.shape != (n,) or self.sw.shape != (n,) or self.w.shape != self.y.shape
                or self.msidx.shape != (n,) or self.w_cols.shape != (self.y.shape[1],)):
            raise ValueError("Inconsistent sequence or result dimensions")
        if not np.isfinite(self.sw).all():
            raise ValueError("Invalid strategy weights")
        if pd.isna(self.msidx).any():
            raise ValueError("Missing sequence identifier")
        self.evaluated = np.full(n, s is not None) if evaluated is None else np.asarray(evaluated, dtype=bool)
        if self.evaluated.shape != (n,):
            raise ValueError("Invalid evaluation mask")

        self.n, self.p = self.y.shape
        self.msidx_start = None
        self.msidx_start_lookup = None
        self.folds_ts = None
        self._process_msidx()

    # List the input column names in their storage order.
    @property
    def columns(self):
        # get columns in data
        c = []
        if self.y is not None:
            c.extend(self.y_cols)
        if self.x is not None:
            c.extend(self.x_cols)
        if self.z is not None:
            c.extend(self.z_cols)
        if self.t is not None:
            c.extend(self.t_cols)
        if self.msidx is not None:
            c.extend([MSIDX])
        return c

    # Divide the observation calendar into fold boundaries.
    def split_ts(self, k_folds, **kwargs):
        self.folds_ts = split_ts(self.ts, k_folds = k_folds)

    # Select the training and test observations for one fold.
    def split(
            self,
            test_fold_idx: int,
            burn_fraction: float = 0.1,
            min_burn_points: int = 1,
            seq_path: bool = False,
            use_remaining_folds_on_seq_path: bool = False,
            folds_ts: list = None,
            rng=None,
            **kwargs
            ):

        if seq_path and test_fold_idx == 0 and not use_remaining_folds_on_seq_path:
            raise ValueError("Cannot start at fold 0 when path is sequential and not using the last fold")
        folds_ts = self.folds_ts if folds_ts is None else folds_ts
        if folds_ts is None:
            raise ValueError("Need to split before getting the split")

        ts_lower, ts_upper = folds_ts[test_fold_idx]

        # get test data
        test_data = self.between(ts_lower, ts_upper)

        # create training data
        if not seq_path:
            train_data = self.before(ts = ts_lower).random_segment(burn_fraction, min_burn_points, rng=rng)
            train_data_add = self.after(ts = ts_upper).random_segment(burn_fraction, min_burn_points, rng=rng)
            train_data.stack(train_data_add, allow_both_empty = True)
        else:
            if test_fold_idx == 0 and use_remaining_folds_on_seq_path:
                train_data = self.after(ts = ts_upper).random_segment(burn_fraction, min_burn_points, rng=rng)
            else:
                train_data = self.before(ts = ts_lower).random_segment(burn_fraction, min_burn_points, rng=rng)

        return train_data, test_data

    # Restore saved attributes and supply defaults for older serialized objects.
    def __setstate__(self, state):
        self.__dict__.update(state)
        if "evaluated" not in state:
            self.evaluated = np.zeros(self.n, dtype=bool)

    # Number contiguous sequences and cache their starting rows for history lookups.
    def _process_msidx(self):
        if self.empty:
            self.msidx_start = np.array([0])
        else:
            change = np.r_[False, self.msidx[1:] != self.msidx[:-1]]
            self.msidx = np.cumsum(change)
            mask = np.r_[True, self.msidx[1:] != self.msidx[:-1]]
            self.msidx_start = np.where(mask)[0]
        self.msidx_start_lookup = self.msidx_start[np.searchsorted(self.msidx_start, np.arange(self.n+1), side='right') - 1]

    # Report whether the series contains any observations.
    @property
    def empty(self):
        return self.n == 0

    # Identify evaluated rows with finite returns and positions.
    @property
    def valid(self):
        return self.evaluated & np.isfinite(self.s) & np.isfinite(self.w).all(axis=1)

    # Clear evaluation flags and restore the initial positions, returns and allocations.
    def reset_results(self):
        self.evaluated.fill(False)
        self.s.fill(0.)
        self.w.fill(0.)
        self.sw.fill(1.)

    # Rebuild the observation dates from stored timestamps.
    def index(self):
        return int_to_datetime(self.ts)

    # Assemble inputs and evaluation results in a date-indexed frame.
    def to_df(self):
        fields = {}
        for prefix in (Y, X, Z, T, W):
            values = getattr(self, prefix)
            if values is not None:
                fields.update(zip(getattr(self, prefix + "_cols"), values.T))
        fields.update({MSIDX: self.msidx, S: self.s, SW: self.sw,
                       "evaluated": self.evaluated, "valid": self.valid})
        return pd.DataFrame(fields, index=self.index())

    # Build the printable representation of the data.
    def __repr__(self):
        return self.to_df().__repr__()

    # Select and reorder the named input columns.
    def _get_columns(self, columns):
        missing = set(columns) - set(self.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        selected = {}
        for prefix in (Y, X, T, Z):
            names = [c for c in columns if _prefix(c) == prefix]
            if not names:
                continue
            available = pd.Index(getattr(self, prefix + "_cols"))
            if not available.is_unique:
                raise ValueError(f"Duplicate {prefix} columns")
            indices = available.get_indexer(names)
            if (indices < 0).any():
                raise ValueError(f"Missing {prefix} columns")
            selected[prefix] = getattr(self, prefix)[:, indices]
            selected[prefix + "_cols"] = np.asarray(names)
        if list(self.y_cols) != list(selected["y_cols"]):
            raise ValueError("Target names and order must match training")
        return Data(ts=self.ts, msidx=self.msidx, **selected)

    # Build a data series from a dated frame using column prefixes to identify inputs.
    @classmethod
    def from_df(cls, df: pd.DataFrame):

        if isinstance(df.columns, pd.MultiIndex) or not df.columns.is_unique:
            raise ValueError("Expected unique, single-level columns")
        ts = datetime_to_int(pd.to_datetime(df.index))
        fields = {}
        for prefix in (Y, X, Z, T):
            names = [name for name in df if _prefix(name) == prefix]
            if names:
                fields[prefix] = df[names].to_numpy(dtype=None if prefix == Z else float, copy=True)
                fields[prefix + "_cols"] = names
        if Y not in fields:
            raise ValueError("Missing y columns")
        msidx = df[MSIDX].to_numpy(copy=True) if MSIDX in df else None
        return cls(ts=ts, msidx=msidx, **fields)

    # Slice the aligned observations and their evaluation results together.
    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            idx = [idx]
        if isinstance(idx, tuple):
            idx = idx[0]
        return Data(
            ts=self.ts[idx], y=self.y[idx],
            x=self.x[idx] if self.x is not None else None,
            z=self.z[idx] if self.z is not None else None,
            t=self.t[idx] if self.t is not None else None,
            s=self.s[idx], sw=self.sw[idx], w=self.w[idx],
            msidx=self.msidx[idx], evaluated=self.evaluated[idx],
            y_cols=self.y_cols, x_cols=self.x_cols,
            t_cols=self.t_cols, w_cols=self.w_cols, z_cols = self.z_cols)

    # Create an independent copy including nested state.
    def copy(self):
        return copy.deepcopy(self)

    # Select observations strictly later than the cutoff.
    def after(self, ts: int):
        if self.n == 0:
            return self
        idx = np.searchsorted(self.ts, ts, side='right')
        return self[idx:] if idx < self.n else self[:0]

    # Select observations strictly earlier than the cutoff.
    def before(self, ts: int):
        if self.n == 0:
            return self
        idx = np.searchsorted(self.ts, ts, side='left')
        return self[:idx] if idx > 0 else self[:0]

    # Select observations within the inclusive timestamp bounds.
    def between(self, ts_lower: int, ts_upper: int):
        if self.n == 0:
            return self
        mask = (self.ts >= ts_lower) & (self.ts <= ts_upper)
        if not mask.any():
            return self[:0]
        first, last = np.where(mask)[0][[0, -1]]
        return self[first:last+1]

    # Trim a random number of observations from each end of the training segment.
    def random_segment(self, burn_fraction: float, min_burn_points: int, rng=None):
        if (not isinstance(min_burn_points, (int, np.integer)) or min_burn_points < 0
                or not 0 <= burn_fraction <= 1):
            raise ValueError("Invalid burn parameters")
        if self.n == 0:
            return self
        if self.n <= 2 * min_burn_points:
            return self[:0]
        upper = min(max(int(self.n * burn_fraction), min_burn_points + 1),
                    (self.n - 1) // 2 + 1)
        draw = np.random.randint if rng is None else rng.integers
        start, end = draw(min_burn_points, upper, size=2)
        return self[start:self.n - end]

    # Append aligned observations in place and preserve a sequence boundary at the join.
    def stack(self, data: 'Data', allow_both_empty: bool = False):
        if self.n == 0 and data.n == 0:
            if allow_both_empty:
                return self
            raise ValueError("Both Data objects are empty. Cannot stack.")
        if self.n == 0:
            vars(self).update(vars(data))
            return self
        if data.n == 0:
            return self

        if self.columns != data.columns:
            raise ValueError("Align column names and order before stacking")
        self.ts = np.hstack((self.ts, data.ts))
        self.y = np.vstack((self.y, data.y))
        if self.x is not None:
            self.x = np.vstack((self.x, data.x))
        if self.t is not None:
            self.t = np.vstack((self.t, data.t))
        if self.z is not None:
            self.z = np.vstack((self.z, data.z))# np.hstack((self.z, data.z))

        self.evaluated = np.r_[self.evaluated, data.evaluated]
        self.s = np.hstack((self.s, data.s))
        self.sw = np.hstack((self.sw, data.sw))
        self.w = np.vstack((self.w, data.w))

        offset = self.msidx[-1] - data.msidx[0] + 1
        self.msidx = np.hstack((self.msidx, data.msidx + offset))

        self.n, self.p = self.y.shape
        self._process_msidx()
        return self

    # Expose the input arrays, column names and live flag as estimator arguments.
    def as_dict(self, is_live:bool = False):
        return {'y': self.y, 'x': self.x, 't': self.t, 'z': self.z, 'msidx': self.msidx, 'is_live': is_live, 'y_cols': self.y_cols, 'x_cols': self.x_cols, 't_cols': self.t_cols, 'z_cols':self.z_cols}

    # Locate the history from the current sequence start through the requested row.
    def _history_slice(self, idx):
        if idx is None:
            if self.empty:
                return slice(0, 0)
            idx = self.n - 1
        idx = range(self.n)[idx]
        return slice(self.msidx_start_lookup[idx], idx + 1)

    # Extract the model inputs available through the selected observation.
    def input_at(self, idx: int = None):
        history = self._history_slice(idx)
        return {
            'y': self.y[history],
            'x': self.x[history] if self.x is not None else None,
            't': self.t[history] if self.t is not None else None,
            'z': self.z[history] if self.z is not None else None,
            'msidx': self.msidx[history]
        }

    # Select the sequence history ending at the requested row.
    def at(self, idx: int = None):
        return self[self._history_slice(idx)]


# dict of Data with properties
class Dataset(dict):

    # Initialize the state used by Dataset.
    def __init__(self):
        self.folds_ts = None
        # methods to behave like dict

    # Create an independent copy including nested state.
    def copy(self):
        """
        Return a deep copy of the Data instance.
        Use this method when you need an independent copy of the data.
        """
        return copy.deepcopy(self)

    # Register the supplied item in the collection.
    def add(self, key:str, item: Union[pd.DataFrame,Data]):
        if isinstance(item, pd.DataFrame):
            item = Data.from_df(item)
        else:
            if not isinstance(item, Data):
                raise TypeError("Item must be an instance of pd.DataFrame or Data")
        self[key] = item

    # Divide the observation calendar into fold boundaries.
    def split_ts(self, k_folds = 3):
        if not self:
            raise ValueError("Cannot split an empty dataset")
        ts = np.unique(np.concatenate([data.ts for data in self.values()]))
        self.folds_ts = split_ts(ts, k_folds=k_folds)
        return self

    # Select the training and test observations for one fold.
    def split(
            self,
            test_fold_idx: int,
            burn_fraction: float = 0.1,
            min_burn_points: int = 1,
            seq_path: bool = False,
            use_remaining_folds_on_seq_path: bool = False,
            rng=None
            ):

        if seq_path and test_fold_idx == 0 and not use_remaining_folds_on_seq_path:
            raise ValueError("Cannot start at fold 0 when path is sequential")
        if self.folds_ts is None:
            raise ValueError("Need to split before getting the split")

        train_dataset = Dataset()
        test_dataset = Dataset()

        for key, data in self.items():
            train_data, test_data = data.split(
                                                rng=rng,
                                                test_fold_idx = test_fold_idx,
                                                burn_fraction = burn_fraction,
                                                min_burn_points = min_burn_points,
                                                seq_path = seq_path,
                                                use_remaining_folds_on_seq_path = use_remaining_folds_on_seq_path,
                                                folds_ts = self.folds_ts
                                                )

            train_dataset.add(key, train_data)
            test_dataset.add(key, test_data)

        return train_dataset, test_dataset
