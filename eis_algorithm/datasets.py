"""Dataset loading, normalization, frequency splitting, and train/test partitioning."""

from __future__ import annotations

import math                                  # Only used for rounding up when sklearn is unavailable
from dataclasses import dataclass            # Dataclass, stores the dataset information after splitting
from pathlib import Path                     # Cross-platform paths
from typing import Iterable, List, Sequence  # Type hints

import numpy as np   # Numerical computing
import pandas as pd  # CSV reading and table processing

from .config import CUTOFF_HZ, DATASETS, DatasetSpec, FEATURE_REQUESTS  # Project constants and dataset registry


SUFFIX_ALIASES = {  # Unified mapping of column suffixes across datasets
    "REAL": "REAL", "ReZ": "REAL",    # Real part
    "IMAG": "IMAG", "ImZ": "IMAG",    # Imaginary part
    "MAG": "MAG", "|Z|": "MAG",       # Magnitude
    "ANG": "ANG", "Phase(Z)": "ANG",  # Phase
}

############ 5:5 (comment out if not used)##################
CELL_SPLITS = {                                   # Dataset -> (training batteries, validation batteries)
    "nvt":      ((1, 2, 3), (4, 5, 6)),           #   6 batteries, 3/3
    "mls":      ((1, 2, 3, 4, 5), (6, 7, 8)),     #   8 batteries, 5/3
    "michigan": ((1, 2, 3), (4, 5)),              #   5 batteries, 3/2
    "stanford": ((1, 2, 3), (4, 5, 6)),           #   6 batteries, 3/3
    "lfp":      ((1, 2, 3, 4, 5, 6, 7), (8, 9, 10, 11)),   # 11 batteries, 7/4
}
############################################################


def col(freq: float, suffix: str) -> str:  # Generate a unified column name, e.g. 1_MAG
    s = f"{float(freq):.6f}".rstrip("0").rstrip(".")  # Strip redundant trailing decimal zeros
    return f"{s}_{suffix}"                            # Join as frequency_suffix


def discover_freqs(df: pd.DataFrame) -> List[float]:  # Extract all frequency points from the column names
    freqs = set()            # Use a set to deduplicate
    for name in df.columns:  # Iterate over all columns
        name = str(name)     # Convert to string uniformly
        if "_" not in name:  # No underscore means it is not a frequency column
            continue  # Skip
        prefix, suffix = name.rsplit("_", 1)          # Split frequency and suffix from the right
        if suffix in ("REAL", "IMAG", "MAG", "ANG"):  # Only recognize the four impedance column types
            try:  # Guard against non-numeric prefixes
                freqs.add(float(prefix))  # Convert to float and add to the set
            except ValueError:  # Not a number
                pass  # Ignore
    return sorted(freqs)  # Return the list of frequencies in ascending order


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:  # Unify the column names across datasets
    rename = {}           # Record the columns that need renaming
    for c in df.columns:  # Iterate over the original columns
        c = str(c)        # Convert to string
        if "_" not in c:  # Not a frequency column
            continue  # Skip
        prefix, suffix = c.rsplit("_", 1)            # Split frequency and suffix
        new_suffix     = SUFFIX_ALIASES.get(suffix)  # Look up the alias mapping
        if new_suffix is None:                       # Unrecognized column
            continue  # Skip
        try:  # The frequency prefix must be numeric
            f = float(prefix)  # Convert to float
        except ValueError:  # Not a number
            continue  # Skip
        rename[c] = col(f, new_suffix)  # Generate the unified column name
    return df.rename(columns=rename)  # Return the table with renamed columns


def normalize_dataset(df: pd.DataFrame, dataset: str) -> pd.DataFrame:  # Unify signs/units/fields across data from different sources
    """Follows the normalization rules of the original math_model.py."""  # Keep the original algorithm behavior
    df = standardize_columns(df)     # First unify the column names

    if dataset == "stanford":  # Stanford data uses the voltage column in place of SOC
        df = df.rename(columns={  # Rename the metadata
            "Voltage (V)": "SOC",  # Voltage column used as the SOC column
            "OCV (V)": "OCV",      # Open-circuit voltage
            "Temp (C)": "Temp",    # Temperature
        })
    elif dataset == "michigan":  # Michigan data uses Group to denote the battery number
        if "Group" in df.columns:  # Only process if a Group column exists
            df["Battery Number"] = (  # Create the battery number column
                df["Group"].astype(str).str.extract(r"(\d+)").astype(float).astype(int)  # Extract 1 from Group1
            )

    if dataset in ("stanford", "michigan"):  # These two datasets use the standard Im(Z) sign
        for c in df.columns:  # Iterate over the columns
            c = str(c)               # Convert to string
            if c.endswith("_IMAG"):  # Imaginary part column
                df[c] = -df[c]  # Flip the sign, unified as -Z''
            elif c.endswith("_ANG"):  # Phase column
                df[c] = -df[c]  # Flip the phase sign accordingly
        for c in df.columns:  # Unify the units
            c = str(c)                                  # Convert to string
            if c.endswith(("_REAL", "_IMAG", "_MAG")):  # Impedance quantities
                df[c] = df[c] * 1000.0  # Ohm to milliohm

    return df  # Return the normalized data


def choose_features(mid_high: Sequence[float],  # Candidate mid/high frequencies
                    requested: Iterable[float],     # Desired feature frequencies
                    anchor: float) -> List[float]:  # Anchor frequency
    feat = [float(anchor)]  # The anchor must be the first feature
    for req in requested:   # Match the desired frequencies in turn
        if len(feat) >= 3:  # At most three features
            break  # Stop once there are enough
        match = float(min(mid_high, key=lambda f: abs(float(f) - float(req))))  # Find the nearest actual frequency
        if not any(abs(match - f) < 1e-9 for f in feat):                        # Avoid duplicates
            feat.append(match)  # Add to the feature list
    if len(feat) < 3:  # If there are fewer than three
        for f in mid_high:  # Fill up from the candidates
            if len(feat) >= 3:  # Stop once there are three
                break  # Break out
            if not any(abs(float(f) - x) < 1e-9 for x in feat):  # Not a duplicate
                feat.append(float(f))  # Add
    return feat[:3]  # Take only the first three


@dataclass            # Dataclass: holds all the information from one dataset load
class DatasetBundle:  # Dataset bundle
    spec: DatasetSpec           # Dataset registration info
    df: pd.DataFrame            # Full table after normalization
    all_freqs: List[float]      # All frequencies
    low_freqs: List[float]      # Low-frequency targets
    high_freqs: List[float]     # Mid/high-frequency features
    feature_freqs: List[float]  # The three selected feature frequencies
    anchor_freq: float          # Anchor frequency
    target_cols: List[str]      # Target column names (MAG/ANG)
    feature_cols: List[str]     # Feature column names (all mid/high-frequency MAG/ANG)
    metadata_cols: List[str]    # Metadata column names


def load_bundle(dataset: str, data_dir: Path) -> DatasetBundle:  # Load and prepare one dataset
    if dataset not in DATASETS:  # Check the dataset name
        raise KeyError(f"Unknown dataset '{dataset}'. Choose from {sorted(DATASETS)}")  # Raise an error and list the available options
    spec = DATASETS[dataset]               # Get the dataset configuration
    path = Path(data_dir) / spec.filename  # Build the CSV path
    if not path.exists():                  # File does not exist
        raise FileNotFoundError(f"Dataset not found: {path}")  # Raise an explicit error
    df        = normalize_dataset(pd.read_csv(path, encoding="utf-8-sig"), dataset)  # Read the CSV and normalize it
    all_freqs = discover_freqs(df)                                                   # Extract all frequencies
    low       = [f for f in all_freqs if f < CUTOFF_HZ]                              # Low-frequency targets
    high      = [f for f in all_freqs if f >= CUTOFF_HZ]                             # Mid/high-frequency features
    if not low or not high:                                                          # Either segment is empty
        raise ValueError(f"{dataset}: frequency split failed (low={len(low)}, high={len(high)})")  # Raise an error
    if "SOC" not in df.columns:  # SOC is required
        raise ValueError(f"{dataset}: no SOC column after normalization")  # Raise an error

    anchor        = float(high[0])                                                    # The anchor is the lowest mid/high-frequency point
    feature_freqs = choose_features(high, FEATURE_REQUESTS, anchor)                   # Select the three feature frequencies
    target_cols   = [col(f, s) for f in low for s in ("MAG", "ANG")]                  # Low-frequency target columns
    feature_cols  = [col(f, s) for f in high for s in ("MAG", "ANG")]                 # All mid/high-frequency columns
    metadata_cols = [c for c in ("SOC", "OCV", "Cycles", "Temp") if c in df.columns]  # Available metadata

    need = metadata_cols[:1] + feature_cols + target_cols  # Key columns that must be non-null
    df   = df.dropna(subset=need).copy()                   # Drop the rows with missing key columns
    if df.empty:                                           # Empty after dropping
        raise ValueError(f"{dataset}: no rows after dropping NaNs")  # Raise an error

    return DatasetBundle(  # Package and return
        spec          = spec,           # Dataset configuration
        df            = df,             # Cleaned table
        all_freqs     = all_freqs,      # All frequencies
        low_freqs     = low,            # Low-frequency targets
        high_freqs    = high,           # Mid/high-frequency features
        feature_freqs = feature_freqs,  # The three feature frequencies
        anchor_freq   = anchor,         # Anchor
        target_cols   = target_cols,    # Target columns
        feature_cols  = feature_cols,   # Feature columns
        metadata_cols = metadata_cols,  # Metadata
    )


def split_bundle(bundle: DatasetBundle, test_size: float = 0.2,  # Data bundle
                 random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:  # Test ratio and random seed
    
###################### 5:5 battery experiment (comment out if not used)####################################### 
    split = CELL_SPLITS.get(bundle.spec.key)                      # Split by battery if configured
    if split is not None:
        cell  = pd.to_numeric(bundle.df["Battery Number"], errors="coerce")
        train = bundle.df[cell.isin(split[0])].copy()             # Training batteries
        test  = bundle.df[cell.isin(split[1])].copy()             # Validation batteries
        if train.empty or test.empty:                             # Raise immediately if the numbers are wrong
            raise ValueError(f"{bundle.spec.key}: cell split gave "
                             f"train={len(train)}, test={len(test)}; check CELL_SPLITS")
        return train, test
############################################################################## 
    
    n = len(bundle.df)  # Total number of samples
    try:                # Prefer sklearn, to keep the split consistent with the original code
        from sklearn.model_selection import train_test_split  # Deferred import
        train_idx, test_idx = train_test_split(               # Split by index
            np.arange(n), test_size=test_size, random_state=random_state)  # Fixed random seed
    except ImportError:  # Fallback when sklearn is not installed
        n_test              = int(math.ceil(test_size * n))        # Round the test set size up
        n_test              = min(max(n_test, 1), n - 1)           # At least 1, at most n-1
        rng                 = np.random.default_rng(random_state)  # Fixed random number generator
        idx                 = rng.permutation(n)                   # Randomly shuffle the indices
        test_idx, train_idx = idx[:n_test], idx[n_test:]           # Slice out the test/train indices
    train = bundle.df.iloc[train_idx].copy()  # Training table
    test  = bundle.df.iloc[test_idx].copy()   # Test table
    return train, test                        # Return the two datasets


def battery_column(df: pd.DataFrame):  # Automatically find the battery number column
    for c in ("Battery Number", "Battery ID", "Cell"):  # Try the common column names in turn
        if c in df.columns:  # Found
            return c  # Return the column name
    return None  # Return None if there is none


def cycle_column(df: pd.DataFrame):  # Automatically find the cycle number column
    for c in ("Cycles", "Cycle", "RPT"):  # Common column names
        if c in df.columns:  # Exists
            return c  # Return the column name
    return None  # Return None if there is none
