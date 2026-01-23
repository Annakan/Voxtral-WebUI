"""Path constants for the Voxtral transcription pipeline."""

import os

# Base directories
PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
CONFIGS_DIR = os.path.join(PROJECT_DIR, "configs")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

# Model directories
VOXTRAL_MODELS_DIR = os.path.join(MODELS_DIR, "Voxtral")
DIARIZATION_MODELS_DIR = os.path.join(MODELS_DIR, "Diarization")
UVR_MODELS_DIR = os.path.join(MODELS_DIR, "UVR", "MDX_Net_Models")

# Output directories
UVR_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "UVR")

# Ensure directories exist
for dir_path in [
    MODELS_DIR,
    VOXTRAL_MODELS_DIR,
    DIARIZATION_MODELS_DIR,
    UVR_MODELS_DIR,
    CONFIGS_DIR,
    OUTPUT_DIR,
    UVR_OUTPUT_DIR,
]:
    os.makedirs(dir_path, exist_ok=True)
