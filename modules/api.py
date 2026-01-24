"""
FastAPI application for Voxtral transcription and diarization.

Provides a simple REST API with OpenAPI/Swagger documentation.
"""

import functools
import os
from typing import Optional
from enum import Enum

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
import tempfile

from modules.voxtral_pipeline import (
    VoxtralPipeline,
    VoxtralParams,
    VadParams,
    DiarizationParams,
    BGMSeparationParams,
    VOXTRAL_MODELS,
    QUANTIZATION_OPTIONS,
    DEFAULT_VOXTRAL_MODEL,
    DEFAULT_QUANTIZATION,
)

# Default instances for single source of truth
_DEFAULT_VOXTRAL = VoxtralParams()
_DEFAULT_VAD = VadParams()
_DEFAULT_DIARIZATION = DiarizationParams()
_DEFAULT_BGM = BGMSeparationParams()
from modules.utils.logger import get_logger

logger = get_logger()


class ResponseFormat(str, Enum):
    """Output format for transcription response."""

    json = "json"
    text = "text"


class TranscriptionSegmentResponse(BaseModel):
    """A single transcription segment."""

    text: str = Field(description="Transcribed text")
    start: float = Field(description="Start time in seconds")
    end: float = Field(description="End time in seconds")
    speaker: Optional[str] = Field(
        default=None, description="Speaker label (e.g., SPEAKER_00)"
    )
    formatted: str = Field(description="Formatted output: [SPEAKER][timestamp] text")


class TranscriptionResponse(BaseModel):
    """Response from transcription endpoint."""

    segments: list[TranscriptionSegmentResponse] = Field(
        description="List of transcription segments"
    )
    elapsed_time: float = Field(description="Total processing time in seconds")
    language_detected: Optional[str] = Field(
        default=None, description="Detected language code"
    )
    text: str = Field(description="Full formatted transcription text")

    class Config:
        json_schema_extra = {
            "example": {
                "segments": [
                    {
                        "text": "Hello, how are you today?",
                        "start": 0.0,
                        "end": 2.5,
                        "speaker": "SPEAKER_00",
                        "formatted": "[SPEAKER_00][00:00:00 - 00:00:02] Hello, how are you today?",
                    }
                ],
                "elapsed_time": 5.23,
                "language_detected": "en",
                "text": "[SPEAKER_00][00:00:00 - 00:00:02] Hello, how are you today?",
            }
        }


@functools.lru_cache(maxsize=1)
def get_pipeline() -> VoxtralPipeline:
    """Get or create the singleton VoxtralPipeline instance."""
    logger.info("Initializing VoxtralPipeline...")
    return VoxtralPipeline()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    app = FastAPI(
        title="Voxtral Transcription API",
        description="""
## Voxtral Audio Transcription & Diarization API

Transcribe audio files using Voxtral with optional:
- **Voice Activity Detection (VAD)**: Filter out silent parts
- **Background Music Separation (UVR)**: Remove background music before transcription
- **Speaker Diarization**: Identify and label different speakers

### Output Format
```
[SPEAKER_00][00:00:05 - 00:00:10] Hello, how are you?
[SPEAKER_01][00:00:11 - 00:00:15] I'm doing well, thanks!
```

If diarization is disabled:
```
[00:00:05 - 00:00:10] Hello, how are you?
```
        """,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    async def root():
        """Redirect to docs."""
        from fastapi.responses import RedirectResponse

        return RedirectResponse(url="/docs")

    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        return {"status": "healthy"}

    @app.post(
        "/transcribe",
        response_model=TranscriptionResponse,
        summary="Transcribe Audio File",
        description="""
Transcribe an audio file using Voxtral with optional VAD, BGM separation, and diarization.

### Supported Audio Formats
- WAV, MP3, FLAC, OGG, M4A, and most common audio formats
- Video files (audio will be extracted)

### Parameters
All parameters except `file` are optional and have sensible defaults.

### Notes
- For long audio files (>25 minutes), the audio is automatically chunked
- Diarization requires a HuggingFace token (set via `diarization_hf_token` or `HF_TOKEN` env var)
- First request may be slow as models are loaded into memory
        """,
        responses={
            200: {"description": "Transcription successful"},
            400: {"description": "Invalid request"},
            500: {"description": "Transcription failed"},
        },
    )
    async def transcribe(
        file: UploadFile = File(..., description="Audio or video file to transcribe"),
        response_format: ResponseFormat = Form(
            default=ResponseFormat.json,
            description="Response format: 'json' for structured data, 'text' for plain formatted text",
        ),
        # Voxtral parameters
        model: str = Form(
            default=DEFAULT_VOXTRAL_MODEL,
            description=f"Voxtral model to use. Available: {', '.join(VOXTRAL_MODELS.keys())}",
        ),
        quantization: str = Form(
            default=DEFAULT_QUANTIZATION,
            description=f"Quantization level. Available: {', '.join(QUANTIZATION_OPTIONS.keys())}. Use '4bit' or '8bit' for reduced memory usage (requires bitsandbytes)",
        ),
        language: Optional[str] = Form(
            default=None,
            description="Language code (e.g., 'en', 'fr', 'es'). Leave empty for auto-detection",
        ),
        temperature: float = Form(
            default=_DEFAULT_VOXTRAL.temperature,
            ge=0.0,
            le=1.0,
            description="Sampling temperature. 0.0 for deterministic output",
        ),
        max_new_tokens: int = Form(
            default=_DEFAULT_VOXTRAL.max_new_tokens,
            gt=0,
            description="Maximum number of tokens to generate",
        ),
        chunk_length: int = Form(
            default=_DEFAULT_VOXTRAL.chunk_length,
            gt=0,
            description="Chunk length in seconds for long audio",
        ),
        compute_type: Optional[str] = Form(
            default=None,
            description="Compute type: 'bfloat16', 'float16', 'float32'. Leave empty for auto-detection",
        ),
        # VAD parameters
        vad_enabled: bool = Form(
            default=_DEFAULT_VAD.enabled,
            description="Enable Voice Activity Detection to filter silent parts",
        ),
        vad_threshold: float = Form(
            default=_DEFAULT_VAD.threshold,
            ge=0.0,
            le=1.0,
            description="VAD speech detection threshold",
        ),
        vad_min_speech_duration_ms: int = Form(
            default=_DEFAULT_VAD.min_speech_duration_ms,
            ge=0,
            description="Minimum speech duration in milliseconds",
        ),
        vad_min_silence_duration_ms: int = Form(
            default=_DEFAULT_VAD.min_silence_duration_ms,
            ge=0,
            description="Minimum silence duration to split segments",
        ),
        vad_speech_pad_ms: int = Form(
            default=_DEFAULT_VAD.speech_pad_ms,
            ge=0,
            description="Padding around speech segments in milliseconds",
        ),
        # Diarization parameters
        diarization_enabled: bool = Form(
            default=_DEFAULT_DIARIZATION.enabled,
            description="Enable speaker diarization",
        ),
        diarization_hf_token: Optional[str] = Form(
            default=None,
            description="HuggingFace token for diarization model (or set HF_TOKEN env var)",
        ),
        diarization_device: Optional[str] = Form(
            default=None,
            description="Device for diarization: 'cuda', 'cpu', etc. Leave empty for auto-detection",
        ),
        diarization_min_speakers: int = Form(
            default=_DEFAULT_DIARIZATION.min_speakers,
            ge=1,
            description="Minimum number of speakers to detect",
        ),
        diarization_max_speakers: Optional[int] = Form(
            default=_DEFAULT_DIARIZATION.max_speakers,
            ge=1,
            description="Maximum number of speakers (leave empty for no limit)",
        ),
        # BGM separation parameters
        bgm_separation_enabled: bool = Form(
            default=_DEFAULT_BGM.enabled,
            description="Enable background music separation before transcription",
        ),
        bgm_model_name: str = Form(
            default=_DEFAULT_BGM.model_name,
            description="UVR model for BGM separation",
        ),
        bgm_device: Optional[str] = Form(
            default=None,
            description="Device for BGM separation. Leave empty for auto-detection",
        ),
        bgm_segment_size: int = Form(
            default=_DEFAULT_BGM.segment_size,
            gt=0,
            description="Segment size for BGM separation",
        ),
    ):
        """Transcribe an audio file with optional preprocessing and diarization."""

        # Save uploaded file to temp location
        temp_file = None
        try:
            suffix = os.path.splitext(file.filename)[1] if file.filename else ".wav"
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            content = await file.read()
            temp_file.write(content)
            temp_file.close()

            pipeline = get_pipeline()
            
            logger.info(f"API received diarization params: min_speakers={diarization_min_speakers}, max_speakers={diarization_max_speakers}")

            result = pipeline.transcribe(
                audio=temp_file.name,
                voxtral_params=VoxtralParams(
                    model_size=model,
                    quantization=quantization,
                    language=language,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    chunk_length=chunk_length,
                    compute_type=compute_type,
                ),
                vad_params=VadParams(
                    enabled=vad_enabled,
                    threshold=vad_threshold,
                    min_speech_duration_ms=vad_min_speech_duration_ms,
                    min_silence_duration_ms=vad_min_silence_duration_ms,
                    speech_pad_ms=vad_speech_pad_ms,
                ),
                diarization_params=DiarizationParams(
                    enabled=diarization_enabled,
                    hf_token=diarization_hf_token,
                    device=diarization_device,
                    min_speakers=diarization_min_speakers,
                    max_speakers=diarization_max_speakers,
                ),
                bgm_params=BGMSeparationParams(
                    enabled=bgm_separation_enabled,
                    model_name=bgm_model_name,
                    device=bgm_device,
                    segment_size=bgm_segment_size,
                ),
            )

            if response_format == ResponseFormat.text:
                return PlainTextResponse(
                    content=result.to_text(), media_type="text/plain"
                )

            return TranscriptionResponse(
                segments=[
                    TranscriptionSegmentResponse(
                        text=seg.text,
                        start=seg.start,
                        end=seg.end,
                        speaker=seg.speaker,
                        formatted=seg.to_formatted_string(),
                    )
                    for seg in result.segments
                ],
                elapsed_time=result.elapsed_time,
                language_detected=result.language_detected,
                text=result.to_text(),
            )

        except Exception as e:
            logger.exception("Transcription failed")
            raise HTTPException(status_code=500, detail=str(e) or repr(e))

        finally:
            if temp_file and os.path.exists(temp_file.name):
                os.unlink(temp_file.name)

    return app


# Create the app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "modules.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
