"""Interface shared by the estimators used by tm.Model."""
from abc import ABC, abstractmethod


class BaseModel(ABC):
    """Models consume named arrays from Data.as_dict and ignore unused fields."""

    def view(self, plot=False, **kwargs):
        """Optionally display fitted parameters."""

    @abstractmethod
    def estimate(self, **kwargs):
        """Fit on training observations."""

    @abstractmethod
    def posterior_predictive(self, **kwargs):
        """Return per-row means and variances or covariance matrices."""
