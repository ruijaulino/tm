# Manual changes for tm 0.1.0

These changes are implemented. The snippets record the migration from the earlier behavior. See the package source for the current implementation. Keep a copy of prior research results and rerun them after changing defaults.

## 1. Declare runtime requirements

In `pyproject.toml`, replace `dependencies = []` under `[project]` with the following. Pandas 2 provides the timestamp conversion used below. These are suggested minimums, not a tested version matrix.

```toml
dependencies = ["numpy>=1.22", "pandas>=2", "scipy", "matplotlib", "tqdm"]

[project.optional-dependencies]
test = ["pytest"]
```

## 2. Add the workflow arguments

- In both `cvbt_path` and `cvbt`, change `seq_path:bool = False` to `seq_path:bool = True`. Append `gap: int = 0, seed = None` after `plot`, adding the preceding comma. Keep the low-level split defaults unchanged. Explicit `seq_path=False` still allows future training. The separate inner CV in ModelSet already passes its own flag. Set it explicitly for chronological inner estimates.
- In `cvbt`, insert `seeds = np.random.SeedSequence(seed).spawn(n_paths)` before the path loop. Inside its call to `cvbt_path`, insert `gap=gap, seed=seeds[p],` before `dataset = dataset.copy(),`.
- In `cvbt_path`, add `rng=rng,` before `burn_fraction = burn_fraction,` in the call to `dataset.split`.
- In `tm/containers.py`, append `rng=None` to the signatures of `Dataset.split` and `Data.random_segment`. In `Data.split`, insert `rng=None,` before `**kwargs`. In `Dataset.split`, add `rng=rng,` before `test_fold_idx = test_fold_idx,` in the call to `data.split`. In all four calls inside `Data.split`, use `.random_segment(burn_fraction, min_burn_points, rng=rng)`.
- The seed covers outer fold trimming only. Stochastic estimators, bootstrap draws and inner CV have separate random state.

## 3. Time and folds

In `tm/containers.py`, replace the first three functions, ending before `contiguous_prefix_slices`. Store whole seconds and reject ambiguous times. The conversion returns UTC-naive dates.

```python
def split_ts(ts, k_folds=4):
    if not 2 <= k_folds <= len(ts):
        raise ValueError("Need at least two nonempty folds")
    return [(f[0], f[-1]) for f in np.array_split(ts, k_folds)]


def datetime_to_int(index):
    if index.hasnans:
        raise ValueError("Missing timestamp")
    seconds = index.as_unit("s").asi8
    if np.any(seconds[1:] <= seconds[:-1]):
        raise ValueError("Use strictly increasing, unique epoch seconds")
    return seconds


def int_to_datetime(ts):
    return pd.to_datetime(ts, unit="s")
```

## 4. Feature alignment

Replace `Data._get_columns`. Select features by training order. Reject changed target order because weights are written into the original target layout.

```python
    def _get_columns(self, columns):
        missing = set(columns) - set(self.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        selected = {}
        for prefix in (Y, X, T, Z):
            names = [c for c in columns if
                     ''.join(filter(str.isalpha, c.split(SEPARATOR_VARIABLES)[0])) == prefix]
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
```

## 5. Duplicate labels

Inside `Data.from_df`, replace the `df.index = pd.to_datetime(df.index)` line.

```python
        if not df.columns.is_unique:
            raise ValueError("Duplicate column names")
        df.index = pd.to_datetime(df.index)
```

## 6. Shared predictions

In `tm/model.py`, replace `Model.evaluate` and `Model.live` together. Keep `save`. This preserves the existing EMA formula and first-row zero. Supply the entire history since the evaluation boundary for live filtering. Custom predictors and allocators must return full histories, even for live prediction. The built-in `Optimal` uses the last row of its batch result for live output.

```python
    def _weights(self, data, live=False):
        if not self._is_estimated or data.empty:
            raise ValueError("Need a fitted model and nonempty data")
        aligned = data._get_columns(self.needed_columns)
        if live:
            if not np.all(aligned.y[-1] == Y_LIVE_VALUE):
                raise ValueError("Invalid live target")
            if aligned.t is not None and not np.all(aligned.t[-1] == T_LIVE_VALUE):
                raise ValueError("Invalid live auxiliary target")
        transformed = self.transform(aligned)
        if live:
            transformed.y[-1] = Y_LIVE_VALUE
            if transformed.t is not None:
                transformed.t[-1] = T_LIVE_VALUE
        mu, cov = self.base_model.posterior_predictive(
            **transformed.as_dict(is_live=live))
        if mu.ndim == 1:
            mu = mu[:, None]
        if cov.ndim == 1:
            cov = cov[:, None, None]
        mu, cov = self.transforms.scale_back_moments(mu, cov)
        w = np.asarray(self.allocation.get_weight(mu, cov), dtype=float).copy()
        if w.shape != aligned.y.shape:
            raise ValueError("Expected one weight per row and target")
        if self.performance_alpha:
            past = np.einsum("ij,ij->i", w[:-1], aligned.y[:-1])
            gate = ema(past, alpha=self.performance_alpha) > 0
            w[0] = 0
            w[1:] *= gate[:, None]
        return w

    def evaluate(self, data):
        if data.empty:
            return data
        w = self._weights(data)
        data.s[:] = np.einsum("ij,ij->i", w, data.y)
        data.w[:] = w
        return data

    def live(self, data, **kwargs):
        return self._weights(data, live=True)[-1].copy()
```

## 7. Portfolio weights

In `ModelSet.evaluate`, replace the line containing `data.sw[:] *=`. This treats `sw` as output. If you also need external multipliers, store them separately.

```python
            data.sw[:] = self.sw.get(k, 0)
```

## 8. Live portfolio fallback

In `ModelSet.live`, replace the line updating `sw`. Unknown weights now default to zero in both paths.

```python
            out[k].update({"sw": self.sw.get(k, 0)})
```

## 9. Path validation

In `tm/workflows.py`, replace `dataset.split_ts(k_folds)` in `cvbt_path` after making the signature edits above.

```python
    if not 0 <= start_fold < k_folds:
        raise ValueError("Invalid start_fold")
    if min_burn_points < 0 or not 0 <= burn_fraction <= 1:
        raise ValueError("Invalid burn parameters")
    if gap < 0:
        raise ValueError("gap must be nonnegative")
    rng = np.random.default_rng(seed)
    dataset.split_ts(k_folds)
```

## 10. Gap and training guard

In `cvbt_path`, replace `tmp_model_set = copy.deepcopy(modelset)`. The optional gap removes additional retained rows on either side per series after random trimming. It counts observations, not calendar days. Empty training with a nonempty test now raises, including for newly listed instruments.

```python
        if gap:
            for train_key in ([None] if isinstance(train_dataset, Data) else list(train_dataset)):
                train = train_dataset if train_key is None else train_dataset[train_key]
                lo, hi = dataset.folds_ts[fold_index]
                before = np.flatnonzero(train.ts < lo)
                after = np.flatnonzero(train.ts > hi)
                keep = np.r_[before[:-gap], after[gap:]]
                if train_key is None:
                    train_dataset = train[keep]
                else:
                    train_dataset[train_key] = train[keep]
        items = ([(None, train_dataset, test_dataset)]
                 if isinstance(train_dataset, Data) else
                 [(k, train_dataset[k], test_dataset[k]) for k in test_dataset])
        for key, train, test in items:
            if train.empty and not test.empty:
                raise ValueError(f"No training rows for {key} in fold {fold_index}")
        tmp_model_set = copy.deepcopy(modelset)
```

## 11. Burn limits

In `tm/containers.py`, replace only the body of `Data.random_segment`. Cap the random trim so it cannot discard all rows when the minimum permits a usable window.

```python
        if self.n == 0:
            return self
        if self.n <= 2 * min_burn_points:
            return self[:0]
        upper = min(max(int(self.n * burn_fraction), min_burn_points + 1),
                    (self.n - 1) // 2 + 1)
        draw = np.random.randint if rng is None else rng.integers
        start, end = draw(min_burn_points, upper, size=2)
        return self[start:self.n - end]
```
