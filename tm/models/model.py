"""Single-strategy fitting, prediction and allocation."""
import copy
import pickle

import numpy as np

from .estimators import BaseModel
from ..allocation import Allocation, Optimal
from ..transforms import Transforms
from ..containers import Data
from ..constants import Y_LIVE_VALUE, T_LIVE_VALUE


# Smooth successive observations with an exponential moving average.
def ema(x, decay=0):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be a 1D array")
    if not 0 < decay <= 1:
        raise ValueError("decay must be in (0, 1]")

    result = np.empty_like(x)
    if x.size == 0:
        return result

    result[0] = x[0]
    for i in range(1, x.size):
        result[i] = (1-decay) * x[i] + decay * result[i - 1]
    return result


class Model:
    sw_multiplier = 1.0  # Default for models saved before this setting existed.

    # Configure Model with base_model, transforms, allocation and related settings.
    def __init__(self, base_model:BaseModel = None, transforms:Transforms = None, allocation:Allocation = None, performance_decay=0,
                 sw_multiplier=1.0):
        self.set_sw_multiplier(sw_multiplier)
        self.base_model = copy.deepcopy(base_model)
        self.transforms = Transforms() if transforms is None else copy.deepcopy(transforms)
        self.allocation = Optimal() if allocation is None else copy.deepcopy(allocation)
        if hasattr(self.base_model, 'use_M'):
            self.allocation.set_use_M(use_M = self.base_model.use_M)
        if not 0 <= performance_decay <= 1:
            raise ValueError("Invalid performance_decay")
        self.performance_decay = performance_decay
        self.needed_columns = None
        self._is_estimated = False

    # Read the allocation's fitted position scale.
    @property
    def k(self):
        return self.allocation.k

    # Set the allocation's position scale.
    def set_k(self, k):
        if not np.isfinite(k) or k <= 0:
            raise ValueError("k must be positive and finite")
        self.allocation.k = k

    # Set the external multiplier applied to position sizing.
    def set_external_multiplier(self, v):
        self.allocation.set_external_multiplier(v)

    def set_sw_multiplier(self, value):
        """Set the multiplier applied to this strategy's portfolio weight at fit time."""
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError("sw_multiplier must be finite and nonnegative")
        self.sw_multiplier = value

    # Return the model's leverage scaling factor.
    @property
    def leverage_scale(self):
        return self.allocation.leverage_scale

    # Create an independent copy including nested state.
    def copy(self):
        return copy.deepcopy(self)

    # Install a copy of the estimator for this strategy.
    def set_base_model(self, base_model:BaseModel):
        self.base_model = copy.deepcopy(base_model)

    # Install the input and target transformations for this strategy.
    def set_transforms(self, transforms:Transforms):
        self.transforms = copy.deepcopy(transforms)

    # Install the allocation rule for this strategy.
    def set_allocation(self, allocation:Allocation):
        self.allocation = copy.deepcopy(allocation)

    # Display the configuration or fitted parameters of Model.
    def view(self, plot = False, **kwargs):
        print()
        print()
        print("* Model *")
        self.base_model.view(plot = plot)
        print()
        self.transforms.view()
        print()
        self.allocation.view()
        print()
        print()

    # Fit the configured transformations on the training data.
    def estimate_transforms(self, data:Data):
        self._validate_target_transform()
        self.transforms.estimate(data)

    # Check that the estimator supports the configured target transformation.
    def _validate_target_transform(self):
        if (getattr(self.base_model, "risk_kind", "covariance") == "scaling"
                and self.transforms.y_transform is not None):
            raise ValueError("Risk-scaling models require returns in their original units. Remove the target transform.")

    # Apply the fitted transformation to the supplied inputs.
    def transform(self, data:Data):
        self._validate_target_transform()
        return self.transforms.transform(data)

    # Fit the return estimator on the prepared inputs.
    def estimate_base_model(self, data:Data):
        self.base_model.estimate(**data.as_dict())

    # Calibrate position sizing from fitted predictive moments in the original target units.
    def estimate_allocation(self, data:Data):
        # get predictive distribution on training data to get a measure of weight variation
        mu, cov = self.base_model.posterior_predictive(**data.as_dict())
        # transform back into appropriate scale
        if mu.ndim == 1:
            mu = mu.reshape((mu.size, 1))
        if cov.ndim == 1:
            cov = cov.reshape((cov.size, 1, 1))
        # put back in the original scale
        mu, cov = self.transforms.scale_back_moments(mu, cov)
        self.allocation.estimate(mu, cov, **self._risk_options(mu))

    # Supply risk-matrix semantics and any inactive-signal mask to the allocator.
    def _risk_options(self, mu):
        if isinstance(self.allocation, Optimal):
            options = {"risk_kind": getattr(self.base_model, "risk_kind", "covariance")}
            if getattr(self.base_model, "zero_signal_is_inactive", False):
                options["active"] = mu != 0
            return options
        return {}

    # Fit transformations, the return estimator and the allocation rule on the training series.
    def estimate(self, data:Data):

        if data.empty:
            raise ValueError("Empty training data")
        self._is_estimated = False
        self.needed_columns = data.columns
        self.estimate_transforms(data)
        transformed = self.transform(data)
        self.estimate_base_model(transformed)
        self.estimate_allocation(transformed)
        self._is_estimated = True
        return self

    # Compute positions from the estimator and allocation settings.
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
        w = np.asarray(self.allocation.get_weight(mu, cov, **self._risk_options(mu)), dtype=float).copy()
        if w.shape != aligned.y.shape:
            raise ValueError("Expected one weight per row and target")
        if getattr(self.base_model, "zero_signal_is_inactive", False):
            w[mu == 0] = 0.
        if live and not np.isfinite(w[-1]).all():
            raise ValueError("Unavailable live position")
        if self.performance_decay:
            for segment in np.split(np.arange(data.n), data.msidx_start[1:]):
                past = np.einsum("ij,ij->i", w[segment[:-1]], aligned.y[segment[:-1]])
                gate = ema(past, decay=self.performance_decay) > 0
                w[segment[0]] = 0
                w[segment[1:]] *= gate[:, None]
        return w

    # Write positions and realized strategy returns into the supplied observations.
    def evaluate(self, data):
        if data.empty:
            return data
        w = self._weights(data)
        data.s[:] = np.einsum("ij,ij->i", w, data.y)
        data.w[:] = w
        data.evaluated[:] = True
        return data

    # Compute the latest position using the supplied observation history.
    def live(self, data, **kwargs):
        return self._weights(data, live=True)[-1].copy()

    # Serialize the fitted model and its configuration to disk.
    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump(self, f, pickle.HIGHEST_PROTOCOL)
