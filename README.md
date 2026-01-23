# Voxtral-WebUI

A simplified REST API for audio transcription and speaker diarization using [Voxtral](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507).

## Features

- **Voxtral Transcription**: Multilingual speech recognition using Mistral AI's Voxtral-Mini-3B
- **Speaker Diarization**: Identify and label different speakers using [pyannote](https://huggingface.co/pyannote/speaker-diarization-3.1)
- **Voice Activity Detection (VAD)**: Pre-process audio with [Silero VAD](https://github.com/snakers4/silero-vad) to filter silence
- **Background Music Separation**: Remove background music with [UVR](https://github.com/Anjok07/ultimatevocalremovergui)
- **FastAPI with OpenAPI**: Full API documentation via Swagger UI

### Output Format

```
[SPEAKER_00][00:00:05 - 00:00:10] Hello, how are you?
[SPEAKER_01][00:00:11 - 00:00:15] I'm doing well, thanks!
```

If diarization is disabled:
```
[00:00:05 - 00:00:10] Hello, how are you?
```

## Quick Start

### Prerequisites

- Python 3.10 - 3.12
- FFmpeg installed and in PATH
- CUDA (recommended for GPU acceleration)
- HuggingFace token (for diarization model)

### Installation

```bash
# Clone the repository
git clone https://github.com/OlivierAlbertini/Voxtral-WebUI.git
cd Voxtral-WebUI

# Create virtual environment
uv venv --python 3.12 .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\Activate.ps1  # Windows

# Install dependencies
uv sync
```

### Running the API

```bash
python run_api.py
```

Then open http://localhost:8000/docs for the Swagger UI.

### API Usage

**POST /transcribe** - Transcribe an audio file

```bash
curl -X POST "http://localhost:8000/transcribe" \
  -F "file=@audio.wav" \
  -F "diarization_enabled=true" \
  -F "diarization_hf_token=YOUR_HF_TOKEN"
```

### Python Usage

```python
from modules.voxtral_pipeline import transcribe

result = transcribe(
    audio="path/to/audio.wav",
    diarization_enabled=True,
    diarization_hf_token="YOUR_HF_TOKEN",
)

print(result.to_text())
```

## Configuration

### Diarization Setup

To use speaker diarization, you need a HuggingFace token and must accept the model terms:

1. Create a HuggingFace account and get an access token
2. Accept terms at:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
3. Set `HF_TOKEN` environment variable or pass `diarization_hf_token` parameter

### VRAM Usage

| Model           | Precision | Max GPU Memory |
|-----------------|-----------|----------------|
| voxtral-mini-3b | bfloat16  | ~9500MB        |

## Project Structure

```
Voxtral-WebUI/
├── modules/
│   ├── api.py              # FastAPI application
│   ├── voxtral_pipeline.py # Main transcription pipeline
│   ├── diarize/            # Speaker diarization
│   ├── vad/                # Voice activity detection
│   ├── uvr/                # Background music separation
│   └── utils/              # Utilities
├── run_api.py              # API entry point
└── models/                 # Downloaded models
```

## License

See [LICENSE](LICENSE) file.
