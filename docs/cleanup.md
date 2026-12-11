# Repository cleanup checklist

No deletion is required to run the fixes. Paths below are relative to the repository root.

## Remove after a quick check

| Path | Reason and check |
| --- | --- |
| tm/base/to_check/gaussian.py | Byte-identical to tm/base/gaussian.py at review time. Redirect any external imports to the maintained module first. |
| notes.txt | The editable-install instruction is covered in usage.md. |
| tm.egg-info/ | Generated installation metadata. Reinstall after removal if needed. |
| **/__pycache__/ and **/*.pyc | Generated Python caches. |
| **/.ipynb_checkpoints/ | Notebook autosaves. Confirm the latest edits are in the notebooks before clearing. |

Generated files were absent from the tracked file list. Removing local caches alone will not change the repository.

## Move outside the importable package for review

Preserve unique experiments in a separate research directory or archive branch. Review external imports, notebook cells and saved model compatibility before removing any original path.

- `tm/dev/post_process.py` is a separate implementation. Compare its public functions against `tm/post_process.py` before retiring it.
- `tm/base/to_check/` contains the following additional candidates. None is assumed equivalent to an active module.

```text
bayes_lr.py
hmm.py
laplace_regr.py
lr.py
mixture_of_linear_experts.py
mlr.py
state_gaussian.py
trends.py
```

- Review `tm/base/notebooks/Untitled.ipynb`, `Untitled1.ipynb` and `Untitled2.ipynb` first. Rename useful work by topic and archive the rest. Check references in Untitled2 before moving modules.
- Move `bayes_lin_reg.ipynb`, `param_init_hmm.ipynb`, `ughmm.ipynb` and `univariate_seq.ipynb` from that directory to a research folder. Update any relative paths.
- Keep `tm_example.ipynb` and `tm_example_multi.ipynb` as examples. Move them to an examples folder once they run cleanly from a fresh environment.

## Keep or clean in place

- Keep `tm/base/rollvar.py` as a compatibility module while older imports or saved models may rely on it.
- Keep `tm/post_process.py`, `tm/base/gaussian.py`, package initializers, LICENSE and project metadata.
- Remove the duplicate NumPy import in `tm/base/rolling.py` and the commented legacy allocation implementation in `tm/allocation/allocation.py` after confirming version control preserves it.
- Retire the demonstration functions at the bottom of `tm/workflows.py` after migrating useful examples. They reference an obsolete model name, unsupported allocation arguments and model classes that are not imported there.
- Before committing cleanup, run the regression suite and reopen both examples. Check downstream projects separately because a repository search cannot prove that external consumers have migrated.
