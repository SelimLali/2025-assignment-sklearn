"""Assignment - making a sklearn estimator and cv splitter.

This module contains:
- A simple K-Nearest Neighbors classifier compatible with scikit-learn's
  estimator API.
- A monthly time-based cross-validator that splits data by successive months.
"""
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.model_selection import BaseCrossValidator
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class KNearestNeighbors(ClassifierMixin, BaseEstimator):
    """K-Nearest Neighbors classifier (uniform weights, Euclidean distance).

    The prediction for each sample is obtained by a majority vote among the
    `n_neighbors` closest training samples according to the Euclidean distance.
    """

    def __init__(self, n_neighbors=1):  # noqa: D107
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        """Fit the classifier on training data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Training labels.

        Returns
        -------
        self : KNearestNeighbors
            Fitted estimator.
        """
        X, y = validate_data(self, X, y, reset=True)

        if self.n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1.")

        y = np.asarray(y).ravel()
        check_classification_targets(y)

        n_samples = X.shape[0]
        if self.n_neighbors > n_samples:
            # Message compatible avec les checks sklearn (doit contenir
            # "n_samples = 1" dans le cas à 1 échantillon).
            raise ValueError(
                "Expected n_neighbors <= n_samples, "
                f"but n_samples={n_samples}, n_neighbors={self.n_neighbors}"
            )

        self.X_ = X
        self.y_ = y
        self.classes_, self._y_indices_ = np.unique(self.y_,
                                                    return_inverse=True)
        return self

    def predict(self, X):
        """Predict class labels for samples in X.

        Parameters
        ----------
        X : ndarray of shape (n_test_samples, n_features)
            Test data.

        Returns
        -------
        y : ndarray of shape (n_test_samples,)
            Predicted class labels.
        """
        check_is_fitted(self,
                        attributes=["X_", "y_", "classes_", "_y_indices_"])
        X = validate_data(self, X, reset=False)

        distances = pairwise_distances(X, self.X_, metric="euclidean")
        order = np.argsort(distances, axis=1, kind="mergesort")
        neigh_ind = order[:, : self.n_neighbors]

        neigh_y = self._y_indices_[neigh_ind]
        n_classes = self.classes_.shape[0]

        y_pred_idx = np.empty(neigh_y.shape[0], dtype=int)
        for i in range(neigh_y.shape[0]):
            counts = np.bincount(neigh_y[i], minlength=n_classes)
            y_pred_idx[i] = int(np.argmax(counts))

        return self.classes_[y_pred_idx]

    def score(self, X, y):
        """Return the mean accuracy on the given test data and labels.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test data.
        y : array-like of shape (n_samples,)
            True labels.

        Returns
        -------
        score : float
            Mean accuracy of the classifier.
        """
        check_is_fitted(self,
                        attributes=["X_", "y_", "classes_", "_y_indices_"])
        X, y = validate_data(self, X, y, reset=False)

        y_true = np.asarray(y).ravel()
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y_true))


class MonthlySplit(BaseCrossValidator):
    """Cross-validator that splits data by successive months.

    Each split trains on all samples from month M and tests on all samples from
    month M+1. The time reference is taken either from the DataFrame index
    (default) or from a specified datetime column.

    Parameters
    ----------
    time_col : str, default='index'
        Column name to use as time reference. Use 'index' to use the index.
    """

    def __init__(self, time_col="index"):  # noqa: D107
        self.time_col = time_col

    def __repr__(self):
        """Return a stable string representation."""
        return f"MonthlySplit(time_col='{self.time_col}')"

    def _get_times(self, X):
        """Extract datetime values from X (index or column).

        Parameters
        ----------
        X : array-like
            Input data.

        Returns
        -------
        times : pandas.DatetimeIndex
            Datetime index aligned with rows of X.

        Raises
        ------
        ValueError
            If the selected time reference is not datetime.
        """
        if self.time_col == "index":
            if not hasattr(X, "index") or not isinstance(X.index,
                                                         pd.DatetimeIndex):
                raise ValueError("time index must be datetime.")
            return pd.DatetimeIndex(X.index)

        if not isinstance(X, pd.DataFrame):
            raise ValueError("time column must be datetime.")
        if self.time_col not in X.columns:
            raise ValueError("time column must be datetime.")

        col = X[self.time_col]
        if not pd.api.types.is_datetime64_any_dtype(col):
            raise ValueError("time column must be datetime.")
        return pd.DatetimeIndex(pd.to_datetime(col))

    def get_n_splits(self, X, y=None, groups=None):
        """Return the number of splitting iterations in the cross-validator."""
        times = self._get_times(X)
        periods = times.to_period("M")

        order = np.argsort(times.values)
        unique_periods = pd.Index(periods[order]).unique()

        return max(int(len(unique_periods) - 1), 0)

    def split(self, X, y=None, groups=None):
        """Generate indices to split data into training and test set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,), default=None
            Always ignored, exists for compatibility.
        groups : array-like of shape (n_samples,), default=None
            Always ignored, exists for compatibility.

        Yields
        ------
        idx_train : ndarray of dtype int
            Training set indices for the split.
        idx_test : ndarray of dtype int
            Testing set indices for the split.
        """
        times = self._get_times(X)
        periods_all = times.to_period("M")

        order = np.argsort(times.values)
        unique_periods = pd.Index(periods_all[order]).unique()
        n_splits = max(int(len(unique_periods) - 1), 0)

        for i in range(n_splits):
            train_p = unique_periods[i]
            test_p = unique_periods[i + 1]

            idx_train = np.where(periods_all == train_p)[0].astype(int)
            idx_test = np.where(periods_all == test_p)[0].astype(int)

            yield idx_train, idx_test
