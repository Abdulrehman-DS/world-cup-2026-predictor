"""Shared configuration and constants for the World Cup predictor."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Match model
FEATURE_COLS = ["elo_diff", "form_diff", "gd_diff", "neutral", "is_friendly"]
TRAIN_SINCE = "2006-01-01"
HOSTS = {"United States", "Mexico", "Canada"}

# Elo engine
ELO_START = 1500
ELO_K = 30
FORM_WINDOW = 5

# Simulation
N_SIMULATIONS = 10000
SEED = 42
