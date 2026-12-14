from abc import ABC, abstractmethod

# BaseModel class
# probabilistic base models must implement this
class BaseModel(ABC):

    # then this can be overridden
    # Provide a no-op display hook for BaseModel.
    def view(self, plot = False, **kwargs):
        pass

    # Define how implementations fit their parameters from training observations.
    @abstractmethod
    def estimate(self, y, x, z, t, msidx, **kwargs):
        """fit model parameters"""
        pass

    # Compute predictive moments for BaseModel from y, x, z.
    @abstractmethod
    def posterior_predictive(self, y, x, z, t, **kwargs):
        """posterior predictive distribution"""
        pass
