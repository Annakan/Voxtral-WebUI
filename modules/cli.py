"""
CLI for Voxtral transcription and diarization.

Provides the same parameters as the REST API via command line.
"""

from pathlib import Path
from typing import Optional

import typer
from typing_extensions import Annotated

from modules.utils.logger import get_logger

logger = get_logger()

app = typer.Typer(
    name="voxtral",
    help="Voxtral Audio Transcription & Diarization CLI",
    add_completion=False,
)


@app.command()
def transcribe(
    file: Annotated[
        Path,
        typer.Argument(
            help="Audio or video file to transcribe",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    # Output options
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output file path (default: stdout)"),
    ] = None,
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: text or json"),
    ] = "text",
    # Voxtral parameters
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Voxtral model: voxtral-mini (default), voxtral-small",
        ),
    ] = "voxtral-mini",
    language: Annotated[
        Optional[str],
        typer.Option(
            "--language",
            "-l",
            help="Language code (e.g., en, fr). Auto-detect if not set",
        ),
    ] = None,
    temperature: Annotated[
        float,
        typer.Option(
            "--temperature", "-t", help="Sampling temperature (0.0 for deterministic)"
        ),
    ] = 0.0,
    max_new_tokens: Annotated[
        int,
        typer.Option("--max-tokens", help="Maximum tokens to generate"),
    ] = 32000,
    chunk_length: Annotated[
        int,
        typer.Option("--chunk-length", help="Chunk length in seconds for long audio"),
    ] = 1500,
    compute_type: Annotated[
        Optional[str],
        typer.Option("--compute-type", help="Compute type: bfloat16, float16, float32"),
    ] = None,
    # VAD parameters
    vad: Annotated[
        bool,
        typer.Option("--vad/--no-vad", help="Enable Voice Activity Detection"),
    ] = False,
    vad_threshold: Annotated[
        float,
        typer.Option("--vad-threshold", help="VAD speech detection threshold"),
    ] = 0.5,
    vad_min_speech_ms: Annotated[
        int,
        typer.Option("--vad-min-speech", help="Minimum speech duration (ms)"),
    ] = 250,
    vad_min_silence_ms: Annotated[
        int,
        typer.Option(
            "--vad-min-silence", help="Minimum silence duration to split (ms)"
        ),
    ] = 2000,
    vad_speech_pad_ms: Annotated[
        int,
        typer.Option("--vad-pad", help="Padding around speech segments (ms)"),
    ] = 400,
    # Diarization parameters
    diarize: Annotated[
        bool,
        typer.Option("--diarize/--no-diarize", help="Enable speaker diarization"),
    ] = True,
    hf_token: Annotated[
        Optional[str],
        typer.Option(
            "--hf-token", envvar="HF_TOKEN", help="HuggingFace token for diarization"
        ),
    ] = None,
    diarize_device: Annotated[
        Optional[str],
        typer.Option("--diarize-device", help="Device for diarization (cuda, cpu)"),
    ] = None,
    min_speakers: Annotated[
        int,
        typer.Option("--min-speakers", help="Minimum number of speakers"),
    ] = 1,
    max_speakers: Annotated[
        Optional[int],
        typer.Option("--max-speakers", help="Maximum number of speakers"),
    ] = None,
    # BGM separation parameters
    bgm: Annotated[
        bool,
        typer.Option("--bgm/--no-bgm", help="Enable background music separation"),
    ] = False,
    bgm_model: Annotated[
        str,
        typer.Option("--bgm-model", help="UVR model for BGM separation"),
    ] = "UVR-MDX-NET-Inst_HQ_4",
    bgm_device: Annotated[
        Optional[str],
        typer.Option("--bgm-device", help="Device for BGM separation"),
    ] = None,
    bgm_segment_size: Annotated[
        int,
        typer.Option("--bgm-segment", help="Segment size for BGM separation"),
    ] = 256,
):
    """
    Transcribe an audio file using Voxtral.

    Output format:
        [SPEAKER_00][00:00:05 - 00:00:10] Hello, how are you?
        [SPEAKER_01][00:00:11 - 00:00:15] I'm doing well, thanks!

    Examples:
        voxtral transcribe audio.wav
        voxtral transcribe audio.mp3 --no-diarize
        voxtral transcribe audio.wav --vad --bgm -o output.txt
        voxtral transcribe interview.mp3 --max-speakers 2 --format json
    """
    try:
        from modules.voxtral_pipeline import (
            VoxtralPipeline,
            VoxtralParams,
            VadParams,
            DiarizationParams,
            BGMSeparationParams,
        )

        logger.info(f"Transcribing: {file}")

        pipeline = VoxtralPipeline()

        result = pipeline.transcribe(
            audio=str(file),
            voxtral_params=VoxtralParams(
                model_size=model,
                language=language,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                chunk_length=chunk_length,
                compute_type=compute_type,
            ),
            vad_params=VadParams(
                enabled=vad,
                threshold=vad_threshold,
                min_speech_duration_ms=vad_min_speech_ms,
                min_silence_duration_ms=vad_min_silence_ms,
                speech_pad_ms=vad_speech_pad_ms,
            ),
            diarization_params=DiarizationParams(
                enabled=diarize,
                hf_token=hf_token,
                device=diarize_device,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            ),
            bgm_params=BGMSeparationParams(
                enabled=bgm,
                model_name=bgm_model,
                device=bgm_device,
                segment_size=bgm_segment_size,
            ),
        )

        if format == "json":
            import json

            output_data = {
                "segments": [
                    {
                        "text": seg.text,
                        "start": seg.start,
                        "end": seg.end,
                        "speaker": seg.speaker,
                        "formatted": seg.to_formatted_string(),
                    }
                    for seg in result.segments
                ],
                "elapsed_time": result.elapsed_time,
                "language_detected": result.language_detected,
                "text": result.to_text(),
            }
            output_text = json.dumps(output_data, indent=2, ensure_ascii=False)
        else:
            output_text = result.to_text()

        if output:
            output.write_text(output_text, encoding="utf-8")
            logger.info(f"Output written to: {output}")
        else:
            print(output_text)

        logger.info(f"Completed in {result.elapsed_time:.2f}s")

    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        raise typer.Exit(code=1)


@app.command()
def serve(
    host: Annotated[
        str,
        typer.Option("--host", "-h", help="Host to bind to"),
    ] = "0.0.0.0",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Port to bind to"),
    ] = 8000,
    reload: Annotated[
        bool,
        typer.Option("--reload", help="Enable auto-reload for development"),
    ] = False,
):
    """
    Start the Voxtral API server.

    The server provides a REST API with Swagger UI at /docs.
    """
    import uvicorn

    logger.info(f"Starting Voxtral API server on {host}:{port}")
    uvicorn.run(
        "modules.api:app",
        host=host,
        port=port,
        reload=reload,
    )


def main():
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
