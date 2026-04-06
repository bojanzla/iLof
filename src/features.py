import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.base import BaseEstimator, TransformerMixin


def apply_pca(X: np.ndarray, n_components: int = 20) -> np.ndarray:
    """Reduces feature dimensionality using Principal Component Analysis (PCA).

    Args:
        X (np.ndarray): Input feature matrix (samples × features).
        n_components (int, optional): Number of principal components to retain.
        Defaults to 20.

    Returns:
        np.ndarray: Transformed data in the PCA space.
    """
    pca = PCA(n_components=n_components)
    return pca.fit_transform(X)


def apply_lda(X: np.ndarray, y: np.ndarray, n_components: int = 1) -> np.ndarray:
    """Projects features into a lower-dimensional space using Linear Discriminant
    Analysis (LDA).

    Args:
        X (np.ndarray): Input feature matrix (samples × features).
        y (np.ndarray): Class labels.
        n_components (int, optional): Number of LDA components. Defaults to 1.

    Returns:
        np.ndarray: Transformed data in the LDA space.
    """
    lda = LDA(n_components=n_components)
    return lda.fit_transform(X, y)


def apply_pca_then_lda(X: np.ndarray, y: np.ndarray, pca_components: int = 30,
                       lda_components: int = 1) -> np.ndarray:
    """Combines PCA followed by LDA for compact, discriminative feature extraction.

    Args:
        X (np.ndarray): Input feature matrix.
        y (np.ndarray): Class labels.
        pca_components (int, optional): Number of PCA components to retain.
        Defaults to 30.
        lda_components (int, optional): Number of LDA components. Defaults to 1.

    Returns:
        np.ndarray: Transformed data in the reduced PCA → LDA space.
    """
    X_pca = apply_pca(X, n_components=pca_components)
    return apply_lda(X_pca, y, n_components=lda_components)


def select_k_best(X: np.ndarray, y: np.ndarray, k: int = 30) -> np.ndarray:
    """Selects the top-k most relevant features using univariate statistical tests.

    Args:
        X (np.ndarray): Input feature matrix.
        y (np.ndarray): Class labels.
        k (int, optional): Number of features to select. Defaults to 30.

    Returns:
        np.ndarray: Reduced feature matrix with top-k selected features.
    """
    selector = SelectKBest(score_func=f_classif, k=k)
    return selector.fit_transform(X, y)


class LDATransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible wrapper for Linear Discriminant Analysis (LDA)."""

    def __init__(self, n_components=1):
        self.n_components = n_components
        self.lda = LDA(n_components=n_components)

    def fit(self, X, y):
        self.lda.fit(X, y)
        return self

    def transform(self, X):
        return self.lda.transform(X)
