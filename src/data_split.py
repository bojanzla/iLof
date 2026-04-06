from sklearn.model_selection import StratifiedShuffleSplit


def stratified_split(X, y, test_size=0.1, random_state=42):
    """Returns train/val and test splits with stratified class balance."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size,
                                 random_state=random_state)
    for train_val_idx, test_idx in sss.split(X, y):
        X_train_val, X_test = X[train_val_idx], X[test_idx]
        y_train_val, y_test = y[train_val_idx], y[test_idx]
    return X_train_val, X_test, y_train_val, y_test
