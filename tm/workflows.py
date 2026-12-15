"""Cross-validation and model loading."""
import copy
import pickle
from typing import TYPE_CHECKING, Union

import numpy as np
import tqdm

from tm.containers import Data, Dataset
from tm.evaluation import Paths

if TYPE_CHECKING:
    from tm.models import Model, ModelSet


# Load a trusted model saved by Model.save or ModelSet.save.
def load_model(filepath):
    """Load a trusted model saved by Model.save or ModelSet.save."""
    with open(filepath, "rb") as f:
        return pickle.load(f)


# Remove training observations closest to the test fold to enforce the gap.
def _trim_training(train, bounds, gap):
    if gap:
        lo, hi = bounds
        before = np.flatnonzero(train.ts < lo)
        after = np.flatnonzero(train.ts > hi)
        train = train[np.r_[before[:-gap], after[gap:]]]
    return train


# Evaluate in place using all other folds by default. Set seq_path=True for walk-forward splits.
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
    if not isinstance(k_folds, (int, np.integer)) or k_folds < 2:
        raise ValueError("Invalid fold count")
    if not isinstance(start_fold, (int, np.integer)) or not 0 <= start_fold < k_folds:
        raise ValueError("Invalid start_fold")
    if not isinstance(min_burn_points, (int, np.integer)) or min_burn_points < 0 or not 0 <= burn_fraction <= 1:
        raise ValueError("Invalid burn parameters")
    if not isinstance(gap, (int, np.integer)) or gap < 0:
        raise ValueError("gap must be a nonnegative integer")
    sequence = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    outer, inner = sequence.spawn(2)
    rng = np.random.default_rng(outer)
    inner_seeds = inner.spawn(k_folds)
    dataset.split_ts(k_folds)
    if seq_path and not use_remaining_folds_on_seq_path:
        start_fold = max(1, start_fold)

    for series in ([dataset] if isinstance(dataset, Data) else dataset.values()):
        series.reset_results()

    for fold in range(start_fold, k_folds):
        train, test = dataset.split(
            fold, rng=rng, burn_fraction=burn_fraction,
            min_burn_points=min_burn_points, seq_path=seq_path,
            use_remaining_folds_on_seq_path=use_remaining_folds_on_seq_path,
        )
        bounds = dataset.folds_ts[fold]
        if isinstance(train, Data):
            train = _trim_training(train, bounds, gap)
            if train.empty:
                # Positions and returns were reset above. Record a flat test fold.
                test.sw[:] = 0.
                test.evaluated[:] = True
                continue
        else:
            for key in train:
                train[key] = _trim_training(train[key], bounds, gap)
                if train[key].empty:
                    test[key].sw[:] = 0.
                    test[key].evaluated[:] = True
                    test[key] = test[key][:0]
            if all(series.empty for series in train.values()):
                continue

        fitted = copy.deepcopy(modelset)
        if hasattr(fitted, "inner_cv_params"):
            fitted.inner_cv_params.setdefault("seed", inner_seeds[fold])
        fitted.estimate(train)
        if view_after_estimate:
            fitted.view(plot=plot)
        # Test slices share their output arrays with the original dataset.
        fitted.evaluate(test)
        for series in ([test] if isinstance(test, Data) else test.values()):
            series.evaluated[:] = True
    return dataset


# Run independent paths using all other folds by default. Seeds cover outer and inner splits.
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
    """Run independent paths using all other folds by default. Seeds cover outer and inner splits."""
    if not isinstance(n_paths, (int, np.integer)) or n_paths < 1:
        raise ValueError("n_paths must be positive")
    paths = Paths()
    children = np.random.SeedSequence(seed).spawn(n_paths + 1)
    paths.bootstrap_seed = children[-1]
    for path_seed in tqdm.tqdm(children[:-1]):
        paths.add(cvbt_path(
            dataset=dataset.copy(), modelset=modelset, k_folds=k_folds,
            seq_path=seq_path,
            use_remaining_folds_on_seq_path=use_remaining_folds_on_seq_path,
            start_fold=start_fold, burn_fraction=burn_fraction,
            min_burn_points=min_burn_points, view_after_estimate=view_after_estimate,
            plot=plot, gap=gap, seed=path_seed,
        ))
    return paths
