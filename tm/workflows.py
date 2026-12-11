"""Cross-validation and model loading."""
import copy
import pickle
from typing import TYPE_CHECKING, Union

import numpy as np
import tqdm

from tm.containers import Data, Dataset
from tm.post_process import Paths

if TYPE_CHECKING:
    from tm.model import Model, ModelSet


def load_model(filepath):
    """Load a trusted model saved by Model.save or ModelSet.save."""
    with open(filepath, "rb") as f:
        return pickle.load(f)


def _trim_training(train, test, bounds, gap, fold, key=None):
    if gap:
        lo, hi = bounds
        before = np.flatnonzero(train.ts < lo)
        after = np.flatnonzero(train.ts > hi)
        train = train[np.r_[before[:-gap], after[gap:]]]
    if train.empty and not test.empty:
        label = "" if key is None else f" for {key}"
        raise ValueError(f"No training rows{label} in fold {fold}")
    return train


def cvbt_path(
    dataset: Union[Data, Dataset],
    modelset: Union["Model", "ModelSet"],
    k_folds: int = 4,
    seq_path: bool = False,
    use_remaining_folds_on_seq_path: bool = False,
    start_fold: int = 0,
    burn_fraction: float = 0.1,
    min_burn_points: int = 3,
    view_after_estimate: bool = False,
    plot: bool = False,
    gap: int = 0,
    seed=None,
) -> Union[Data, Dataset]:
    """Evaluate in place using all other folds by default. Set seq_path=True for walk-forward splits."""
    if not 0 <= start_fold < k_folds:
        raise ValueError("Invalid start_fold")
    if min_burn_points < 0 or not 0 <= burn_fraction <= 1:
        raise ValueError("Invalid burn parameters")
    if not isinstance(gap, (int, np.integer)) or gap < 0:
        raise ValueError("gap must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    dataset.split_ts(k_folds)
    if seq_path and not use_remaining_folds_on_seq_path:
        start_fold = max(1, start_fold)

    for fold in range(start_fold, k_folds):
        train, test = dataset.split(
            fold, rng=rng, burn_fraction=burn_fraction,
            min_burn_points=min_burn_points, seq_path=seq_path,
            use_remaining_folds_on_seq_path=use_remaining_folds_on_seq_path,
        )
        bounds = dataset.folds_ts[fold]
        if isinstance(train, Data):
            train = _trim_training(train, test, bounds, gap, fold)
        else:
            for key in train:
                train[key] = _trim_training(train[key], test[key], bounds, gap, fold, key)

        fitted = copy.deepcopy(modelset)
        fitted.estimate(train)
        if view_after_estimate:
            fitted.view(plot=plot)
        # Test slices share their output arrays with the original dataset.
        fitted.evaluate(test)
    return dataset


def cvbt(
    dataset: Union[Data, Dataset],
    modelset: Union["Model", "ModelSet"],
    n_paths: int = 5,
    k_folds: int = 4,
    seq_path: bool = False,
    use_remaining_folds_on_seq_path: bool = False,
    start_fold: int = 0,
    burn_fraction: float = 0.1,
    min_burn_points: int = 3,
    view_after_estimate: bool = False,
    plot: bool = False,
    gap: int = 0,
    seed=None,
) -> Paths:
    """Run independent paths using all other folds by default. The seed controls outer trimming."""
    paths = Paths()
    for path_seed in tqdm.tqdm(np.random.SeedSequence(seed).spawn(n_paths)):
        paths.add(cvbt_path(
            dataset=dataset.copy(), modelset=modelset, k_folds=k_folds,
            seq_path=seq_path,
            use_remaining_folds_on_seq_path=use_remaining_folds_on_seq_path,
            start_fold=start_fold, burn_fraction=burn_fraction,
            min_burn_points=min_burn_points, view_after_estimate=view_after_estimate,
            plot=plot, gap=gap, seed=path_seed,
        ))
    return paths
