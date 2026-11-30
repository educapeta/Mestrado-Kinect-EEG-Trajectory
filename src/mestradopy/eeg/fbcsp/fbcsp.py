"""FBCSP (Filter Bank Common Spatial Pattern) implementation."""
from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple, Dict, Any
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.model_selection import StratifiedKFold
import warnings

from .filters import FilterBank


class CSP(BaseEstimator):
    """
    Common Spatial Pattern (CSP) for two-class EEG classification.
    
    CSP finds spatial filters that maximize variance for one class
    while minimizing for the other.
    """
    
    def __init__(self, n_components: int = 4, reg: float = 1e-2, log_var_norm: bool = True):
        """
        Initialize CSP.
        
        Parameters
        ----------
        n_components : int
            Number of CSP components (spatial filters) to keep per class.
            Total features = 2 * n_components.
        reg : float
            Regularization parameter for covariance estimation (shrinkage towards identity).
        log_var_norm : bool
            Whether to standardize log-variance features using training statistics.
        """
        self.n_components = n_components
        self.reg = reg
        self.log_var_norm = log_var_norm
        self.filters_ = None  # Shape: (n_channels, n_components * 2)
        self.patterns_ = None
        self.mean_log_var_ = None
        self.std_log_var_ = None
        self.classes_ = None
    
    def _compute_covariances(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute class-averaged normalized covariance matrices."""
        n_trials, n_channels, n_samples = X.shape
        self.classes_ = np.unique(y)
        
        covs = []
        for cls in self.classes_:
            X_cls = X[y == cls]
            cov_cls = np.zeros((n_channels, n_channels))
            for trial in X_cls:
                # Normalized covariance (trace = 1)
                cov_trial = trial @ trial.T
                trace = np.trace(cov_trial)
                if trace > 0:
                    cov_trial = cov_trial / trace
                cov_cls += cov_trial
            cov_cls /= len(X_cls)
            covs.append(cov_cls)
        
        return covs[0], covs[1]
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "CSP":
        """
        Fit CSP spatial filters.
        
        Parameters
        ----------
        X : np.ndarray
            Shape (n_trials, n_channels, n_samples)
        y : np.ndarray
            Shape (n_trials,) with two classes
        
        Returns
        -------
        self
        """
        X, y = check_X_y(X, y, allow_nd=True)
        self.classes_ = np.unique(y)
        
        if len(self.classes_) != 2:
            raise ValueError("CSP requires exactly 2 classes")
        
        n_trials, n_channels, n_samples = X.shape
        
        # Compute class-specific covariance matrices
        cov0, cov1 = self._compute_covariances(X, y)
        cov_sum = cov0 + cov1
        
        # Regularized composite covariance
        # Shrinkage towards scaled identity
        reg_val = self.reg * np.trace(cov_sum) / n_channels
        cov_sum_reg = cov_sum + reg_val * np.eye(n_channels)
        
        # Whitening using eigendecomposition of regularized composite covariance
        eigvals, eigvecs = np.linalg.eigh(cov_sum_reg)
        eigvals = np.maximum(eigvals, reg_val)
        whiten = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        
        # Transform covariances to whitened space
        cov0_w = whiten @ cov0 @ whiten.T
        cov1_w = whiten @ cov1 @ whiten.T
        
        # Eigen decomposition of whitened cov0 (or generalized eigenproblem)
        eigvals_csp, eigvecs_csp = np.linalg.eigh(cov0_w)
        
        # Sort eigenvalues (and corresponding eigenvectors)
        idx = np.argsort(eigvals_csp)
        
        # Select n_components smallest and n_components largest
        n_comp = min(self.n_components, n_channels // 2)
        idx_selected = np.concatenate([idx[:n_comp], idx[-n_comp:][::-1]])
        
        # CSP filters in whitened space
        filters_w = eigvecs_csp[:, idx_selected]
        
        # Transform back to original space
        self.filters_ = whiten.T @ filters_w  # (n_channels, 2*n_comp)
        
        # Compute patterns (activation patterns = mixing matrix)
        w = self.filters_
        self.patterns_ = np.linalg.pinv(w.T @ w) @ w.T
        
        # Compute log-variance features for standardization
        X_csp = np.einsum('tcs,cf->tfs', X, self.filters_)
        var = np.var(X_csp, axis=2)
        log_var = np.log(var + 1e-10)
        
        if self.log_var_norm:
            self.mean_log_var_ = log_var.mean(axis=0)
            self.std_log_var_ = log_var.std(axis=0) + 1e-10
        else:
            self.mean_log_var_ = np.zeros(log_var.shape[1])
            self.std_log_var_ = np.ones(log_var.shape[1])
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply CSP filters and compute log-variance features.
        
        Parameters
        ----------
        X : np.ndarray
            Shape (n_trials, n_channels, n_samples)
        
        Returns
        -------
        np.ndarray
            Shape (n_trials, 2 * n_components) - log-variance features
        """
        check_is_fitted(self, "filters_")
        X = check_array(X, allow_nd=True)
        
        n_trials, n_channels, n_samples = X.shape
        
        if self.filters_.shape[0] != n_channels:
            raise ValueError(f"Number of channels mismatch: {n_channels} vs {self.filters_.shape[0]}")
        
        # Apply spatial filters: (n_trials, n_components, n_samples)
        X_csp = np.einsum('tcs,cf->tfs', X, self.filters_)
        
        # Compute variance for each component
        var = np.var(X_csp, axis=2)  # (n_trials, n_components)
        
        # Log-variance features
        log_var = np.log(var + 1e-10)
        
        # Standardize using training statistics
        log_var = (log_var - self.mean_log_var_) / self.std_log_var_
        
        return log_var
    
    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)


class FBCSP(BaseEstimator, ClassifierMixin):
    """
    Filter Bank Common Spatial Pattern (FBCSP) with LDA classifier.
    
    FBCSP applies CSP to multiple frequency bands and concatenates
    the log-variance features, followed by LDA classification.
    
    Supports internal cross-validation for band selection and hyperparameter tuning.
    """
    
    def __init__(
        self,
        bands: Optional[List[Tuple[float, float]]] = None,
        fs: float = 250.0,
        filter_order: int = 4,
        n_csp_components: int = 4,
        csp_reg: float = 1e-2,
        lda_solver: str = "lsqr",
        lda_shrinkage: Optional[float] = "auto",
        log_var_norm: bool = True,
        select_bands: bool = False,
        n_bands_to_select: Optional[int] = None,
        cv_folds: int = 3,
        random_state: Optional[int] = None
    ):
        """
        Initialize FBCSP+LDA.
        
        Parameters
        ----------
        bands : list of tuples, optional
            Frequency bands as (low, high) in Hz.
            Default: 9 bands covering 4-40 Hz.
        fs : float
            Sampling frequency in Hz.
        filter_order : int
            Order of Butterworth bandpass filters.
        n_csp_components : int
            Number of CSP components per class per band.
        csp_reg : float
            Regularization for CSP covariance estimation.
        lda_solver : str
            LDA solver ('svd', 'lsqr', 'eigen').
        lda_shrinkage : float or 'auto' or None
            Shrinkage parameter for LDA (only with 'lsqr' or 'eigen').
        log_var_norm : bool
            Whether to standardize log-variance features.
        select_bands : bool
            Whether to perform band selection via internal CV.
        n_bands_to_select : int or None
            Number of bands to select if select_bands=True. Default: all.
        cv_folds : int
            Number of CV folds for internal validation.
        random_state : int or None
            Random seed for reproducibility.
        """
        self.bands = bands
        self.fs = fs
        self.filter_order = filter_order
        self.n_csp_components = n_csp_components
        self.csp_reg = csp_reg
        self.lda_solver = lda_solver
        self.lda_shrinkage = lda_shrinkage
        self.log_var_norm = log_var_norm
        self.select_bands = select_bands
        self.n_bands_to_select = n_bands_to_select
        self.cv_folds = cv_folds
        self.random_state = random_state
        
        # Internal components
        self.filter_bank_ = None
        self.csps_ = []  # List of CSP objects, one per band
        self.lda_ = None
        self.classes_ = None
        self.n_features_in_ = None
        self.selected_band_indices_ = None
    
    def _create_filter_bank(self) -> FilterBank:
        """Create filter bank instance."""
        return FilterBank(
            bands=self.bands,
            fs=self.fs,
            order=self.filter_order
        )
    
    def _select_bands_internal_cv(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        bands_to_test: List[Tuple[float, float]]
    ) -> List[int]:
        """
        Select best bands using internal cross-validation.
        
        Returns
        -------
        List[int]
            Indices of selected bands.
        """
        n_bands = len(bands_to_test)
        n_select = self.n_bands_to_select or n_bands
        
        if n_select >= n_bands:
            return list(range(n_bands))
        
        # Create filter bank for all bands
        fb = FilterBank(bands=bands_to_test, fs=self.fs, order=self.filter_order)
        X_all_bands = fb.apply(X)  # List of (n_trials, n_ch, n_samples)
        
        # Evaluate each band individually with CV
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        band_scores = []
        
        for band_idx in range(n_bands):
            X_band = X_all_bands[band_idx]
            fold_scores = []
            
            for train_idx, val_idx in cv.split(X_band, y):
                X_train, X_val = X_band[train_idx], X_band[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                # Fit CSP + LDA on this band
                csp = CSP(n_components=self.n_csp_components, reg=self.csp_reg, log_var_norm=self.log_var_norm)
                X_train_feat = csp.fit_transform(X_train, y_train)
                X_val_feat = csp.transform(X_val)
                
                lda = LinearDiscriminantAnalysis(
                    solver=self.lda_solver,
                    shrinkage=self.lda_shrinkage
                )
                lda.fit(X_train_feat, y_train)
                score = lda.score(X_val_feat, y_val)
                fold_scores.append(score)
            
            band_scores.append(np.mean(fold_scores))
        
        # Select top bands
        top_indices = np.argsort(band_scores)[-n_select:][::-1].tolist()
        return sorted(top_indices)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "FBCSP":
        """
        Fit FBCSP+LDA model.
        
        Parameters
        ----------
        X : np.ndarray
            Shape (n_trials, n_channels, n_samples)
        y : np.ndarray
            Shape (n_trials,) with two classes
        
        Returns
        -------
        self
        """
        X, y = check_X_y(X, y, allow_nd=True)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1] * X.shape[2]  # channels * samples
        
        if len(self.classes_) != 2:
            raise ValueError("FBCSP requires exactly 2 classes")
        
        # Create filter bank
        self.filter_bank_ = self._create_filter_bank()
        
        # Apply filter bank
        X_bands = self.filter_bank_.apply(X)  # List of (n_trials, n_channels, n_samples)
        
        # Band selection if enabled
        if self.select_bands and self.bands is not None:
            self.selected_band_indices_ = self._select_bands_internal_cv(X, y, self.bands)
            X_bands = [X_bands[i] for i in self.selected_band_indices_]
        else:
            self.selected_band_indices_ = list(range(len(X_bands)))
        
        # Fit CSP for each selected band
        self.csps_ = []
        features_list = []
        
        for X_band in X_bands:
            csp = CSP(
                n_components=self.n_csp_components, 
                reg=self.csp_reg, 
                log_var_norm=self.log_var_norm
            )
            features = csp.fit_transform(X_band, y)
            self.csps_.append(csp)
            features_list.append(features)
        
        # Concatenate features from all selected bands
        X_features = np.concatenate(features_list, axis=1)  # (n_trials, n_bands * 2 * n_comp)
        
        # Fit LDA
        self.lda_ = LinearDiscriminantAnalysis(
            solver=self.lda_solver,
            shrinkage=self.lda_shrinkage
        )
        self.lda_.fit(X_features, y)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Parameters
        ----------
        X : np.ndarray
            Shape (n_trials, n_channels, n_samples)
        
        Returns
        -------
        np.ndarray
            Shape (n_trials,) - predicted class labels
        """
        check_is_fitted(self, "lda_")
        X = check_array(X, allow_nd=True)
        
        # Apply filter bank
        X_bands = self.filter_bank_.apply(X)
        
        # Select only the bands used during training
        if self.selected_band_indices_ is not None:
            X_bands = [X_bands[i] for i in self.selected_band_indices_]
        
        # Transform with each CSP
        features_list = []
        for i, X_band in enumerate(X_bands):
            features = self.csps_[i].transform(X_band)
            features_list.append(features)
        
        # Concatenate features
        X_features = np.concatenate(features_list, axis=1)
        
        # Predict with LDA
        return self.lda_.predict(X_features)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Parameters
        ----------
        X : np.ndarray
            Shape (n_trials, n_channels, n_samples)
        
        Returns
        -------
        np.ndarray
            Shape (n_trials, n_classes) - class probabilities
        """
        check_is_fitted(self, "lda_")
        X = check_array(X, allow_nd=True)
        
        # Apply filter bank
        X_bands = self.filter_bank_.apply(X)
        
        # Select only the bands used during training
        if self.selected_band_indices_ is not None:
            X_bands = [X_bands[i] for i in self.selected_band_indices_]
        
        # Transform with each CSP
        features_list = []
        for i, X_band in enumerate(X_bands):
            features = self.csps_[i].transform(X_band)
            features_list.append(features)
        
        # Concatenate features
        X_features = np.concatenate(features_list, axis=1)
        
        # Predict probabilities with LDA
        return self.lda_.predict_proba(X_features)
    
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Get parameters for sklearn compatibility."""
        return {
            "bands": self.bands,
            "fs": self.fs,
            "filter_order": self.filter_order,
            "n_csp_components": self.n_csp_components,
            "csp_reg": self.csp_reg,
            "lda_solver": self.lda_solver,
            "lda_shrinkage": self.lda_shrinkage,
            "log_var_norm": self.log_var_norm,
            "select_bands": self.select_bands,
            "n_bands_to_select": self.n_bands_to_select,
            "cv_folds": self.cv_folds,
            "random_state": self.random_state
        }
    
    def set_params(self, **params) -> "FBCSP":
        """Set parameters for sklearn compatibility."""
        for key, value in params.items():
            setattr(self, key, value)
        return self