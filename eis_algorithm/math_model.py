"""Core statistical model for low-frequency EIS reconstruction (no plotting code)."""
from __future__ import annotations

from dataclasses import dataclass, field  # Dataclass, used to store the model parameters
from typing import Dict, List             # Type hints: dict and list

import numpy as np   # Numerical computing
import pandas as pd  # Tabular data processing

from .datasets import DatasetBundle, col  # Dataset metadata and column-name utilities


@dataclass            # Automatically generates dataclass methods such as __init__
class TransferModel:  # Transfer model: SOC baseline + multi-frequency magnitude transfer + phase decay
    bundle: DatasetBundle                                          # Dataset info: frequencies, column names, feature frequencies, etc.
    socs: np.ndarray                          = field(init=False)  # SOC grid seen in the training set
    base_mag: Dict[float, Dict[float, float]] = field(init=False)  # Magnitude baseline for each SOC
    base_ang: Dict[float, Dict[float, float]] = field(init=False)  # Phase baseline for each SOC
    W: np.ndarray                             = field(init=False)  # Magnitude transfer coefficients: a and w1..wK
    g: np.ndarray                             = field(init=False)  # Phase decay coefficients

    def fit(self, train: pd.DataFrame) -> "TransferModel":                              # Estimate all coefficients from the training data
        b             = self.bundle                                                     # Shorthand, used frequently below
        self.socs     = np.array(sorted(train["SOC"].unique()), dtype=float)            # Record the SOC grid of the training set
        self.base_mag = {}                                                              # Initialize the magnitude baseline dict
        self.base_ang = {}                                                              # Initialize the phase baseline dict
        for soc, group in train.groupby("SOC"):                                         # Compute the baselines per SOC group
            soc = float(soc)                                                            # Convert to float uniformly
            self.base_mag[soc] = {                                                      # Magnitude baseline for the current SOC
                f: float(group[col(f, "MAG")].mean()) for f in b.all_freqs              # Take the mean at each frequency
            }
            self.base_ang[soc] = {                                                      # Phase baseline for the current SOC
                f: float(group[col(f, "ANG")].mean()) for f in b.all_freqs              # Take the mean at each frequency
            }

        xs, ys, ps, pans = [], [], [], []                                               # Hold the feature deviations, magnitude deviations, phase deviations, and anchor phase deviations
        for _, row in train.iterrows():                                                 # Compute the regression samples from each training spectrum
            soc = float(row["SOC"])                                                     # SOC of the current spectrum
            x   = [np.log(row[col(f, "MAG")]) - np.log(self._base_mag(soc, f))          # Log-magnitude deviation at the feature frequencies
                 for f in b.feature_freqs]                                              # Feature points near 1 Hz, 100 Hz, and 1000 Hz
            y = [np.log(row[col(f, "MAG")]) - np.log(self._base_mag(soc, f))            # Log-magnitude deviation at the target low-frequency points
                 for f in b.low_freqs]                                                  # Reconstruction points at 0.1–0.8254 Hz
            p = [row[col(f, "ANG")] - self._base_ang(soc, f)                            # Phase deviation at the target low-frequency points
                 for f in b.low_freqs]                                                  # Each low-frequency point is modeled separately
            pan = row[col(b.anchor_freq, "ANG")] - self._base_ang(soc, b.anchor_freq)   # Anchor phase deviation
            xs.append(x)                                                                # Collect the feature deviations
            ys.append(y)                                                                # Collect the magnitude deviations
            ps.append(p)                                                                # Collect the phase deviations
            pans.append(pan)                                                            # Collect the anchor phase deviations

        X   = np.asarray(xs, dtype=float)                                               # Convert to a 2D array (N, K)
        Y   = np.asarray(ys, dtype=float)                                               # Convert to a 2D array (N, M)                                       
        P   = np.asarray(ps, dtype=float)                                               # Convert to a 2D array (N, M)
        Pan = np.asarray(pans, dtype=float)                                             # Convert to a 1D array (N,)

        A          = np.column_stack([np.ones(len(X)), X])                              # Design matrix: [1, x1, x2, x3]
        self.W, *_ = np.linalg.lstsq(A, Y, rcond=None)                                  # Least-squares estimate of a and W
        den        = float(np.dot(Pan, Pan))                                            # Denominator of the phase regression
        self.g     = (Pan @ P) / den if den > 1e-12 else np.zeros(len(b.low_freqs))     # Estimate g through the origin
        return self                                                                     # Return self, to allow chaining

    def _soc_bounds(self, soc: float):  # Find the known baseline points on both sides of the SOC
        if soc <= self.socs[0]:  # Below the minimum SOC
            return self.socs[0], self.socs[0], 0.0  # Use the minimum-SOC baseline directly
        if soc >= self.socs[-1]:  # Above the maximum SOC
            return self.socs[-1], self.socs[-1], 0.0  # Use the maximum-SOC baseline directly
        s2 = float(self.socs[self.socs >= soc][0])        # Nearest SOC on the right
        s1 = float(self.socs[self.socs <= soc][-1])       # Nearest SOC on the left
        w  = 0.0 if s2 == s1 else (soc - s1) / (s2 - s1)  # Linear interpolation weight
        return s1, s2, w                                  # Return the left and right points and the weight

    def _base_mag(self, soc: float, freq: float) -> float:  # Interpolate the magnitude baseline at the given SOC/frequency
        s1, s2, w = self._soc_bounds(float(soc))                                  # Find the SOC interval
        return (1.0 - w) * self.base_mag[s1][freq] + w * self.base_mag[s2][freq]  # Linear interpolation

    def _base_ang(self, soc: float, freq: float) -> float:  # Interpolate the phase baseline at the given SOC/frequency
        s1, s2, w = self._soc_bounds(float(soc))                                  # Find the SOC interval
        return (1.0 - w) * self.base_ang[s1][freq] + w * self.base_ang[s2][freq]  # Linear interpolation

    def predict(self, df: pd.DataFrame):  # Reconstruct the low frequencies for the test spectra
        b   = self.bundle                          # Shorthand for the dataset info
        M   = len(b.low_freqs)                     # Number of low-frequency target points
        mag = np.empty((len(df), M), dtype=float)  # Hold the reconstructed magnitudes
        ang = np.empty((len(df), M), dtype=float)  # Hold the reconstructed phases

        for i, (_, row) in enumerate(df.iterrows()):  # Reconstruct spectrum by spectrum
            soc = float(row["SOC"])  # SOC of the current spectrum
            x = np.array([           # Log-magnitude deviation at the feature frequencies
                np.log(row[col(f, "MAG")]) - np.log(self._base_mag(soc, f))  # Current magnitude relative to the baseline
                for f in b.feature_freqs                                     # The three mid/high-frequency features
            ])
            dphi = row[col(b.anchor_freq, "ANG")] - self._base_ang(soc, b.anchor_freq)  # Anchor phase deviation
            dm   = self.W[0] + x @ self.W[1:, :]                                        # Predict the log-magnitude deviation at each low-frequency point with the linear transfer
            for j, f in enumerate(b.low_freqs):                                         # Reconstruct each low-frequency point in turn
                mag[i, j] = self._base_mag(soc, f) * np.exp(dm[j])     # Baseline × exp(deviation)
                ang[i, j] = self._base_ang(soc, f) + self.g[j] * dphi  # Baseline + g × anchor deviation
        return mag, ang  # Return the magnitude and phase matrices


def true_arrays(df: pd.DataFrame, bundle: DatasetBundle):  # Extract the true magnitudes and phases of the test set
    mag = np.column_stack([df[col(f, "MAG")].to_numpy(dtype=float) for f in bundle.low_freqs])  # True magnitude
    ang = np.column_stack([df[col(f, "ANG")].to_numpy(dtype=float) for f in bundle.low_freqs])  # True phase
    return mag, ang                                                                             # Return the two matrices
