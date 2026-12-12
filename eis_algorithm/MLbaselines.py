"""Optional machine-learning comparison baselines, kept separate from the main statistical model."""

from __future__ import annotations

import numpy as np   # Numerical computing
import pandas as pd  # Table processing

from .datasets import DatasetBundle  # Dataset information


def _matrix(df: pd.DataFrame, bundle: DatasetBundle):  # Build X/y for ML
    meta = [c for c in ("SOC", "OCV", "Cycles", "Temp") if c in df.columns]                 # Available metadata
    cols = meta + bundle.feature_cols                                                       # Metadata + all mid/high-frequency features
    X = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)                # Convert to a numeric matrix
    y = df[bundle.target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)  # Target matrix
    return X, y                                                                             # Return X/y


def run_baseline(train: pd.DataFrame, test: pd.DataFrame,  # Train/test tables
                 bundle: DatasetBundle, model: str,  # Dataset information and model name
                 seeds=(0, 1, 2, 3, 4)):             # Average over multiple random seeds
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor  # Tree models
    from sklearn.linear_model import Ridge                                         # Linear model
    from sklearn.multioutput import MultiOutputRegressor                           # Multi-output wrapper
    from sklearn.neural_network import MLPRegressor                                # Neural network
    from sklearn.preprocessing import StandardScaler                               # Standardization
    from sklearn.svm import SVR                                                    # Support vector regression
    from xgboost import XGBRegressor                                               # XGBoost

    factories = {  # Model factory: create a new instance for each seed
        "rf": lambda seed: RandomForestRegressor(  # Random forest
            n_estimators=100, random_state=seed, n_jobs=-1),  # 100 trees
        "ridge": lambda seed: Ridge(alpha=1.0),  # Ridge regression
        "mlp": lambda seed: MLPRegressor(        # Multilayer perceptron
            hidden_layer_sizes=(100, 50), max_iter=1000, random_state=seed),  # Two hidden layers
        "gb": lambda seed: MultiOutputRegressor(  # Gradient boosting
            GradientBoostingRegressor(random_state=seed)),  # Multi-output wrapper
        "svr": lambda seed: MultiOutputRegressor(  # SVR
            SVR(kernel="rbf", C=10.0, epsilon=0.1)),  # RBF kernel
        "xgb": lambda seed: MultiOutputRegressor(  # XGBoost
            XGBRegressor(n_estimators=100, learning_rate=0.1,  # 100 trees
                         random_state=seed, n_jobs=-1)),  # Parallel
    }
    if model not in factories:  # Invalid model name
        raise KeyError(f"Unknown model '{model}'. Choose from {sorted(factories)}")  # Raise an error

    X_train, y_train = _matrix(train, bundle)  # Training X/y
    X_test, y_test = _matrix(test, bundle)     # Test X/y
    scaler = StandardScaler()                  # Standardizer
    X_train = scaler.fit_transform(X_train)    # Fit the standardization on the training set only
    X_test = scaler.transform(X_test)          # Apply the same standardization to the test set

    pred = np.zeros((len(X_test), y_train.shape[1]), dtype=float)  # Accumulate predictions across models
    for seed in seeds:                                             # Iterate over the random seeds
        m = factories[model](seed)                          # Create a new model
        m.fit(X_train, y_train)                             # Train
        pred += np.asarray(m.predict(X_test), dtype=float)  # Accumulate the predictions
    pred /= len(seeds)  # Take the average

    M = len(bundle.low_freqs)                  # Number of low-frequency points
    pred_mag = pred[:, 0::2]                   # Even columns are MAG
    pred_ang = pred[:, 1::2]                   # Odd columns are ANG
    assert pred_mag.shape == (len(X_test), M)  # Check the shape
    return pred_mag, pred_ang                  # Return the magnitude/phase predictions
