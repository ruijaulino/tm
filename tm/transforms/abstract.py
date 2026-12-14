from abc import ABC, abstractmethod
import numpy as np
import copy
from tm.containers import Data
from tm.constants import *

# Transform class
class Transform(ABC):
    
    # Define how implementations display their configuration or fitted state.
    @abstractmethod
    def view(self):
        pass

    # Return the factor used to express costs in transformed target units.
    @abstractmethod
    def cost_scale(self):
        pass

    # Define how implementations fit their parameters from training observations.
    @abstractmethod
    def estimate(self, arr:np.ndarray, **kwargs):
        """Subclasses must implement this method"""
        pass

    # Apply the fitted transformation to the supplied inputs.
    @abstractmethod
    def transform(self, arr:np.ndarray, **kwargs):
        """Subclasses must implement this method"""
        pass
    
    # Restore transformed observations to their original units.
    @abstractmethod
    def inverse_transform(self, arr:np.ndarray, **kwargs):
        """Subclasses must implement this method"""
        pass

    # Convert predictive means and covariance matrices to the original target units.
    @abstractmethod
    def scale_back_moments(self, mu:np.ndarray, cov:np.ndarray):
        """Subclasses must implement this method"""
        pass        


# Transforms class: a dict of transforms
class Transforms():

    # Configure Transforms with y_transform, x_transform, t_transform.
    def __init__(self, y_transform:Transform = None, x_transform:Transform = None, t_transform:Transform = None):
        self.y_transform = y_transform
        self.x_transform = x_transform
        self.t_transform = t_transform

    # Report whether any target, feature or auxiliary transformation is configured.
    @property
    def has_transforms(self):
        return any((self.y_transform, self.x_transform, self.t_transform))

    # Display the configuration or fitted parameters of Transforms.
    def view(self):
        if self.y_transform:
            print('y transform')
            self.y_transform.view()

        if self.x_transform:
            print('x transform')
            self.x_transform.view()

        if self.t_transform:
            print('t transform')
            self.t_transform.view()

    # Return the factor used to express costs in transformed target units.
    def cost_scale(self):
        if self.y_transform:
            return self.y_transform.cost_scale()
        else:
            return 1

    # Fit Transforms using data.
    def estimate(self, data:Data):
        # maybe refactor a bit Data class to make this more clear!
        if self.y_transform:
            self.y_transform.estimate(data.y) 
        if self.x_transform:
            if data.x is None: raise Exception('x_transform is defined for data without x...')
            self.x_transform.estimate(data.x) 
        if self.t_transform:
            if data.t is None: raise Exception('t_transform is defined for data without t...')
            self.t_transform.estimate(data.t) 

    # Apply the fitted transformation to the supplied inputs.
    def transform(self, data:Data):
        # maybe refactor a bit Data class to make this more clear!
        if self.has_transforms:
            data = data.copy()
        if self.y_transform:
            data.y[:] = self.y_transform.transform(data.y)
        if self.x_transform:
            data.x[:] = self.x_transform.transform(data.x)
        if self.t_transform:
            data.t[:] = self.t_transform.transform(data.t)
        return data

    # Convert predictive means and covariance matrices to the original target units.
    def scale_back_moments(self, mu:np.ndarray, cov:np.ndarray):
        if self.y_transform:
            return self.y_transform.scale_back_moments(mu, cov)
        else:
            return mu, cov

