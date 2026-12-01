"""Central configuration for Radar Vital Signs AI system."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "vitalnet_fusion.pt"
METRICS_PATH = MODELS_DIR / "training_metrics.json"
PROJECT_ROOT = BASE_DIR.parent
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"

# Physical & Signal Processing Constants
SPEED_OF_LIGHT_MPS = 299_792_458.0
DEFAULT_FS_HZ = 50.0
DEFAULT_WINDOW_SEC = 10.0
DEFAULT_WINDOW_SAMPLES = int(DEFAULT_FS_HZ * DEFAULT_WINDOW_SEC)  # 500 samples
DEFAULT_CARRIER_FREQ_HZ = 60e9  # 60 GHz mmWave default

# Physiological Frequency Bands (Hz)
RESP_BAND_HZ = (0.08, 0.60)   # 4.8 to 36.0 BrPM
HEART_BAND_HZ = (0.75, 3.00)  # 45.0 to 180.0 BPM

# OpenCV Spectrogram Dimensions fed to 2D CNN Branch
SPEC_HEIGHT = 64
SPEC_WIDTH = 96

# State Labels
STATE_CLASSES = [
    "Normal",
    "Apnea / Shallow",
    "Elevated / Tachycardia",
    "Motion Artifact",
]

