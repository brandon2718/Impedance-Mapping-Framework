"""Workflow that chains data loading, splitting, fitting, prediction, and evaluation together."""

from __future__ import annotations  # Deferred type annotations

from dataclasses import dataclass  # Store all the results of one run
from pathlib import Path           # Data directory type

import numpy as np   # Numeric arrays
import pandas as pd  # Table type

from .config import DATA_DIR, RANDOM_STATE, TEST_SIZE           # Default data directory, random seed, and test ratio
from .datasets import DatasetBundle, load_bundle, split_bundle  # Data loading and splitting
from .math_model import TransferModel, true_arrays              # Core model and true-value extraction
from .metrics import evaluate                                   # Evaluation metrics


@dataclass        # Dataclass: the return object of one full experiment
class RunResult:  # Run result
    bundle: DatasetBundle  # Dataset info
    train: pd.DataFrame    # Training set
    test: pd.DataFrame     # Test set
    model: TransferModel   # Fitted model
    pred_mag: np.ndarray   # Predicted magnitude
    pred_ang: np.ndarray   # Predicted phase
    true_mag: np.ndarray   # True magnitude
    true_ang: np.ndarray   # True phase
    metrics: dict          # Evaluation metrics


def run(dataset: str, data_dir: Path = DATA_DIR,  # Dataset name and data directory
        test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE) -> RunResult:  # Split parameters
    bundle      = load_bundle(dataset, data_dir)             # Load and prepare the data
    train, test = split_bundle(bundle, test_size=test_size,  # Get the training set
                               random_state=random_state)  # Get the test set
    model              = TransferModel(bundle).fit(train)                  # Fit the coefficients using the training set only
    pred_mag, pred_ang = model.predict(test)                               # Reconstruct the test set
    true_mag, true_ang = true_arrays(test, bundle)                         # Get the true values of the test set
    metrics            = evaluate(true_mag, true_ang, pred_mag, pred_ang)  # Compute the metrics
    return RunResult(                                                      # Package and return
        bundle   = bundle, train=train, test=test, model=model,  # Data and model
        pred_mag = pred_mag, pred_ang=pred_ang,                  # Predictions
        true_mag = true_mag, true_ang=true_ang,                  # True values
        metrics  = metrics,                                      # Metrics
    )
