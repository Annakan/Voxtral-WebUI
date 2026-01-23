"""Path constants for the Voxtral transcription pipeline."""

import os

# Base directories
PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_CACHE_DIR = os.path.join(PROJECT_DIR, "model_cache")
CONFIGS_DIR = os.path.join(PROJECT_DIR, "configs")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

# Model directories
VOXTRAL_MODELS_DIR = os.path.join(MODEL_CACHE_DIR, "voxtral")
DIARIZATION_MODELS_DIR = os.path.join(MODEL_CACHE_DIR, "diarization")
UVR_MODELS_DIR = os.path.join(MODEL_CACHE_DIR, "uvr")

# Output directories
UVR_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "uvr")

# Ensure directories exist
for dir_path in [
    MODEL_CACHE_DIR,
    VOXTRAL_MODELS_DIR,
    DIARIZATION_MODELS_DIR,
    UVR_MODELS_DIR,
    CONFIGS_DIR,
    OUTPUT_DIR,
    UVR_OUTPUT_DIR,
]:
    os.makedirs(dir_path, exist_ok=True)
