"""Regression, state and rolling estimators for tm.Model."""
from .base import BaseModel
from .regression import BayesianLinearRegression, ConstantRegression, LinearRegression
from .state_model import EnsembleStateModel, StateModel, ThresholdStateModel, toStateModel
from .rolling import (
    RollingCovariance,
    RollingEqualSharpe,
    RollingInverseMultivariateVolatility,
    RollingInverseVolatility,
    RollingMean,
    RollingPrecisionWeightedMean,
    RollingVariance,
    RollingVarianceEnsembleStateModel,
    RollingVarianceLinearRegression,
    RollingVarianceStateModel,
    RollCov, RollInvMultiVol, RollInvVol, RollMean, RollVar,
    RollVarEnsembleStateModel, RollVarLinRegr, RollVarMean, RollVarStateModel,
)

# Preserve the original public name for the intercept-only regression.
uGaussian = ConstantRegression
