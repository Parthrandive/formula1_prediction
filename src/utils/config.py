import os
from pathlib import Path

# Base Paths
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = WORKSPACE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = DATA_DIR / "models"

# Sub-data directories
JOLPICA_CACHE_DIR = RAW_DATA_DIR / "jolpica"
FASTF1_CACHE_DIR = RAW_DATA_DIR / "fastf1_cache"
OPENF1_CACHE_DIR = RAW_DATA_DIR / "openf1"

# Ensure all directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, 
                  JOLPICA_CACHE_DIR, FASTF1_CACHE_DIR, OPENF1_CACHE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# API Configurations
JOLPICA_BASE_URL = "https://api.jolpi.ca/ergast/f1"
OPENF1_BASE_URL = "https://api.openf1.org/v1"

# Model and Data Scope Constraints (based on user selections)
START_YEAR = 2022  # Ground effect era onwards
CPU_ONLY = True    # Run training on CPU only
N_JOBS = -1        # Use all available CPU cores

# Stacking Model Hyperparameters & Meta Config
RANDOM_STATE = 42
TEST_SIZE = 0.2
CROSS_VAL_SPLITS = 5

# XGBoost CPU Params
XGB_CPU_PARAMS = {
    "n_jobs": N_JOBS,
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
}

# LightGBM CPU Params
LGB_CPU_PARAMS = {
    "n_jobs": N_JOBS,
    "device": "cpu",
    "random_state": RANDOM_STATE,
}

# Target and Preprocessing Constants
TARGET_COL = "position"  # Race finish position as primary target
FEATURE_MATRIX_FILE = PROCESSED_DATA_DIR / "features.parquet"
RACES_METADATA_FILE = PROCESSED_DATA_DIR / "races.parquet"
LAPS_METADATA_FILE = PROCESSED_DATA_DIR / "laps.parquet"
