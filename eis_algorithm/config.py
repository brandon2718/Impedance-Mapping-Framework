"""Project configuration and dataset registry."""

from dataclasses import dataclass  # Dataclass, stores the dataset configuration
from pathlib import Path           # Path handling

ROOT = Path(__file__).resolve().parents[1]  # Project root directory
DATA_DIR = ROOT / "datasets"                # Dataset directory
OUTPUT_DIR = ROOT / "outputs"               # Output directory

CUTOFF_HZ = 1.0                          # Boundary between low and mid/high frequencies: 1 Hz
FEATURE_REQUESTS = (1.0, 100.0, 1000.0)  # The three desired feature frequencies

TEST_SIZE = 0.2    # Test set ratio, 8:2
RANDOM_STATE = 42  # Random seed


@dataclass(frozen=True)  # Immutable dataclass
class DatasetSpec:       # Configuration of a single dataset
    key: str       # Key used on the command line
    filename: str  # CSV file name
    label: str     # Name shown in figures


DATASETS = {  # Registry of the five datasets
    "nvt": DatasetSpec("nvt", "NVT-CHI760F-25C_aug.csv", "NVT"),              # NVT
    "mls": DatasetSpec("mls", "MLS_25C_ML_Data_user_aug.csv", "MLS"),         # MLS
    "michigan": DatasetSpec("michigan", "Michigan_EIS_BOL.csv", "Michigan"),  # Michigan
    "stanford": DatasetSpec("stanford", "Stanford_EIS.csv", "Stanford"),      # Stanford
    "lfp": DatasetSpec("lfp", "LFP_IFR14500_EIS_data.csv", "LFP"),            # Lithium iron phosphate
}
