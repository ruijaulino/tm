"""Fit independent or pooled strategies and allocate across them."""
import copy
import pickle
import warnings

import numpy as np

from ..allocation.portfolio import compute_sw
from ..containers import Dataset
from ..workflows import cvbt_path


def compute_oos_statistics(sw_signed, dataset, modelset, k_folds=2, seq_path=False,
                           burn_fraction=0.1, min_burn_points=3, min_points_oos=51, **kwargs):
    if not sw_signed:
        return {key: dict(mean=1., std=1., var=1., n=0) for key in dataset}
    inner = modelset.copy()
    inner._aux_inner_cv = False
    path = cvbt_path(dataset.copy(), inner, k_folds=k_folds, seq_path=seq_path,
                     burn_fraction=burn_fraction, min_burn_points=min_burn_points, **kwargs)
    stats = {}
    for key, data in path.items():
        returns = data.s[data.valid]
        n = len(returns)
        if n < min_points_oos:
            warnings.warn(f"{key}: {n} evaluated rows, need {min_points_oos}. Allocation disabled.",
                          RuntimeWarning, stacklevel=2)
            stats[key] = dict(mean=0., std=1., var=1., n=n)
        else:
            stats[key] = dict(mean=returns.mean(), std=returns.std(), var=returns.var(), n=n)
    return stats


class ModelSet(dict):
    def __init__(self, model=None, models_map=None, sw_clip_quantile=0.8, sw_method="k",
                 sw_signed=True, inner_cv_params=None, min_points_oos=51):
        super().__init__()
        if model is not None and models_map is not None:
            raise ValueError("Select one pooling mode")
        if sw_method not in {"k", "sr", "eq", "iv", "g"} or not 0 <= sw_clip_quantile <= 1:
            raise ValueError("Invalid portfolio settings")
        if not isinstance(min_points_oos, int) or min_points_oos < 1:
            raise ValueError("min_points_oos must be a positive integer")
        self.model, self.models_map = model, models_map
        self.sw_clip_quantile, self.sw_method = sw_clip_quantile, sw_method
        self.sw_signed = sw_signed or sw_method in {"sr", "iv", "g"}
        self.inner_cv_params = dict(inner_cv_params or {})
        self.min_points_oos = min_points_oos
        self.estimation_dataset = self.sw = self.oos_stats = None
        self._aux_inner_cv = True

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("min_points_oos", 51)
        self.__dict__.setdefault("oos_stats", None)

    def copy(self):
        return copy.deepcopy(self)

    def view(self, plot=False, **kwargs):
        if self.sw is None:
            raise RuntimeError("Fit the model set first")
        if plot:
            import matplotlib.pyplot as plt
            plt.bar(list(self.sw), list(self.sw.values()))
            plt.show()
        for key, weight in self.sw.items():
            print(key, weight)
            self[key].view(plot=plot, **kwargs)

    def add(self, key, model=None):
        if self.model is not None or self.models_map is not None or key in self or model is None:
            raise ValueError("Each independent strategy requires a unique key and a model")
        if any(existing is model for existing in self.values()):
            raise ValueError("This model is already registered. Use model.copy() for another strategy.")
        self[key] = model

    def _fit_pool(self, master, keys, dataset):
        schema = dataset[keys[0]].columns
        training = {}
        pooled = None
        for key in keys:
            original = dataset[key]
            if set(original.columns) != set(schema):
                raise ValueError(f"Incompatible pooled columns for {key}")
            aligned = original._get_columns(schema)
            member = master.copy()
            member.needed_columns = list(schema)
            member.estimate_transforms(aligned)
            training[key] = member.transform(aligned)
            if pooled is None:
                pooled = training[key].copy()
            else:
                pooled.stack(training[key], allow_both_empty=True)
            self[key] = member
        if pooled.empty:
            raise ValueError("Empty pooled training data")
        master.needed_columns = list(schema)
        master.estimate_base_model(pooled)
        for key, data in training.items():
            member = self[key]
            member.set_base_model(master.base_model)
            member.set_allocation(master.allocation)
            member.estimate_allocation(data)
            member._is_estimated = True

    def estimate(self, dataset, store_details=True):
        if not isinstance(dataset, Dataset) or not dataset:
            raise ValueError("Expected a nonempty Dataset")
        groups = self.models_map
        if self.model is not None:
            groups = [{"model": self.model, "apply_to": list(dataset)}]
        if groups is not None:
            keys = [k for group in groups for k in group["apply_to"]]
            if len(keys) != len(dataset) or set(keys) != set(dataset) or any(
                    not group["apply_to"] for group in groups):
                raise ValueError("Assign each dataset key to exactly one nonempty group")
            self.clear()
        elif set(self) != set(dataset):
            raise ValueError("Model and dataset keys must match")
        if groups is None and len({id(model) for model in self.values()}) != len(self):
            raise ValueError("Independent strategies require distinct model instances")
        self.estimation_dataset = None
        options = dict(self.inner_cv_params)
        options.setdefault("min_points_oos", self.min_points_oos)
        stats = compute_oos_statistics(self.sw_signed and self._aux_inner_cv,
                                       dataset, self, **options)
        if groups is None:
            for key, data in dataset.items():
                if not data.empty:
                    self[key].estimate(data)
                else:
                    self[key]._is_estimated = False
        else:
            for group in groups:
                self._fit_pool(group["model"], group["apply_to"], dataset)
        for key in dataset:
            stats[key]["k"] = getattr(self[key].allocation, "k", 1.)
        self.oos_stats = stats
        initial = {key: float(not data.empty) for key, data in dataset.items()}
        self.sw = compute_sw(dataset, stats, self.sw_method, self.sw_signed,
                             initial, self.sw_clip_quantile)
        if store_details:
            self.estimation_dataset = dataset.copy()
        return self

    def evaluate(self, dataset):
        for key, data in dataset.items():
            self[key].evaluate(data)
            data.sw[:] = self.sw.get(key, 0.)
        return dataset

    def live(self, dataset):
        return {key: {"w": self[key].live(data), "w_cols": data.w_cols,
                      "sw": self.sw.get(key, 0.)} for key, data in dataset.items()}

    def save(self, filepath):
        with open(filepath, "wb") as stream:
            pickle.dump(self, stream, pickle.HIGHEST_PROTOCOL)
