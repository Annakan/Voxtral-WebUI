"""
Simplified Voxtral Pipeline for transcription and diarization.

This module provides a clean API for:
- Audio transcription using Voxtral
- Voice Activity Detection (VAD) preprocessing
- Background Music Removal (UVR) preprocessing
- Speaker Diarization post-processing

Output format: [SPEAKER_XX][HH:MM:SS - HH:MM:SS] <speech>
If diarization is disabled: [HH:MM:SS - HH:MM:SS] <speech>
"""

import os
import time
import gc
import tempfile
from typing import Optional, List, Union, BinaryIO
from dataclasses import dataclass

import torch
import numpy as np
import librosa
import soundfile as sf
from faster_whisper.vad import VadOptions

from modules.utils.paths import (
    VOXTRAL_MODELS_DIR,
    DIARIZATION_MODELS_DIR,
    UVR_MODELS_DIR,
)
from modules.utils.logger import get_logger
from modules.vad.silero_vad import SileroVAD
from modules.uvr.music_separator import MusicSeparator
from modules.diarize.diarizer import Diarizer

logger = get_logger()

# Supported Voxtral models registry
VOXTRAL_MODELS = {
    "voxtral-mini": "mistralai/Voxtral-Mini-3B-2507",
    "voxtral-small": "mistralai/Voxtral-Small-24B-2507",
}

# Supported quantization options (requires bitsandbytes)
QUANTIZATION_OPTIONS = {
    "default": None,  # Full precision (bf16/fp16/fp32 based on compute_type)
    "4bit": "4bit",   # 4-bit quantization (NF4)
    "8bit": "8bit",   # 8-bit quantization
}

DEFAULT_VOXTRAL_MODEL = "voxtral-mini"
DEFAULT_QUANTIZATION = "default"

try:
    from transformers import VoxtralForConditionalGeneration, AutoProcessor

    VOXTRAL_AVAILABLE = True
except ImportError:
    logger.warning(
        "VoxtralForConditionalGeneration not available. Please install latest transformers:\n"
        "pip uninstall transformers -y\n"
        "pip install git+https://github.com/huggingface/transformers.git"
    )
    VOXTRAL_AVAILABLE = False
    VoxtralForConditionalGeneration = None
    AutoProcessor = None


@dataclass
class VoxtralParams:
    """Parameters for Voxtral transcription model."""

    model_size: str = DEFAULT_VOXTRAL_MODEL
    quantization: str = DEFAULT_QUANTIZATION  # 'default', '4bit', or '8bit'
    language: Optional[str] = None  # None = auto-detect
    temperature: float = 0.0
    max_new_tokens: int = 8192  # Reduced from 32000 to save VRAM
    chunk_length: int = 600  # seconds (10 minutes) - reduce for lower VRAM
    compute_type: Optional[str] = None  # None = auto-detect


@dataclass
class VadParams:
    """Voice Activity Detection parameters."""

    enabled: bool = False
    threshold: float = 0.5
    min_speech_duration_ms: int = 250
    max_speech_duration_s: float = float("inf")
    min_silence_duration_ms: int = 2000
    speech_pad_ms: int = 400


@dataclass
class DiarizationParams:
    """Speaker diarization parameters."""

    enabled: bool = True
    hf_token: Optional[str] = None  # Or use HF_TOKEN env var
    device: Optional[str] = None  # None = auto-detect
    min_speakers: int = 1
    max_speakers: Optional[int] = None  # None = no limit
    enable_offload: bool = True


@dataclass
class BGMSeparationParams:
    """Background music separation (UVR) parameters."""

    enabled: bool = False
    model_name: str = "UVR-MDX-NET-Inst_HQ_4"
    device: Optional[str] = None  # None = auto-detect
    segment_size: int = 256
    enable_offload: bool = True


@dataclass
class TranscriptionSegment:
    """A single transcription segment with optional speaker label."""

    text: str
    start: float
    end: float
    speaker: Optional[str] = None

    def to_formatted_string(self) -> str:
        """Format as [SPEAKER][timestamp] speech or [timestamp] speech."""
        timestamp = f"[{self._format_time(self.start)} - {self._format_time(self.end)}]"
        if self.speaker:
            return f"[{self.speaker}]{timestamp} {self.text}"
        return f"{timestamp} {self.text}"

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format seconds as HH:MM:SS."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker,
            "formatted": self.to_formatted_string(),
        }


@dataclass
class TranscriptionResult:
    """Result of a transcription operation."""

    segments: List[TranscriptionSegment]
    elapsed_time: float
    language_detected: Optional[str] = None

    def to_text(self) -> str:
        """Return formatted text output."""
        return "\n".join(seg.to_formatted_string() for seg in self.segments)

    def to_dict(self) -> dict:
        return {
            "segments": [seg.to_dict() for seg in self.segments],
            "elapsed_time": self.elapsed_time,
            "language_detected": self.language_detected,
            "text": self.to_text(),
        }


class VoxtralPipeline:
    """
    Simplified pipeline for Voxtral transcription with optional VAD, UVR, and diarization.

    Pipeline: Audio → UVR (optional) → VAD (optional) → Voxtral → Diarization (optional)
    """

    def __init__(
        self,
        voxtral_model_dir: str = VOXTRAL_MODELS_DIR,
        diarization_model_dir: str = DIARIZATION_MODELS_DIR,
        uvr_model_dir: str = UVR_MODELS_DIR,
    ):
        if not VOXTRAL_AVAILABLE:
            raise ImportError(
                "Voxtral is not available. Please install the latest transformers:\n"
                "pip uninstall transformers -y\n"
                "pip install git+https://github.com/huggingface/transformers.git"
            )

        self.voxtral_model_dir = voxtral_model_dir
        os.makedirs(self.voxtral_model_dir, exist_ok=True)

        # Voxtral model
        self.model = None
        self.processor = None
        self.current_model_size = None
        self.current_quantization = None
        self.repo_id = None
        self.device = self._get_device()

        # Sub-components (lazy loaded)
        self._vad = None
        self._diarizer = None
        self._music_separator = None
        self._diarization_model_dir = diarization_model_dir
        self._uvr_model_dir = uvr_model_dir

    @property
    def vad(self) -> SileroVAD:
        if self._vad is None:
            self._vad = SileroVAD()
        return self._vad

    @property
    def diarizer(self) -> Diarizer:
        if self._diarizer is None:
            self._diarizer = Diarizer(model_dir=self._diarization_model_dir)
        return self._diarizer

    @property
    def music_separator(self) -> MusicSeparator:
        if self._music_separator is None:
            self._music_separator = MusicSeparator(model_dir=self._uvr_model_dir)
        return self._music_separator

    def transcribe(
        self,
        audio: Union[str, BinaryIO, np.ndarray],
        voxtral_params: Optional[VoxtralParams] = None,
        vad_params: Optional[VadParams] = None,
        diarization_params: Optional[DiarizationParams] = None,
        bgm_params: Optional[BGMSeparationParams] = None,
        progress_callback: Optional[callable] = None,
    ) -> TranscriptionResult:
        """
        Transcribe audio with optional preprocessing and diarization.

        Parameters
        ----------
        audio : Union[str, BinaryIO, np.ndarray]
            Audio file path, file object, or numpy array
        voxtral_params : VoxtralParams, optional
            Voxtral model parameters
        vad_params : VadParams, optional
            Voice activity detection parameters
        diarization_params : DiarizationParams, optional
            Speaker diarization parameters
        bgm_params : BGMSeparationParams, optional
            Background music separation parameters
        progress_callback : callable, optional
            Callback function(progress: float, message: str) for progress updates

        Returns
        -------
        TranscriptionResult
            Transcription result with segments and timing
        """
        start_time = time.time()

        # Use defaults if not provided
        voxtral_params = voxtral_params or VoxtralParams()
        vad_params = vad_params or VadParams()
        diarization_params = diarization_params or DiarizationParams()
        bgm_params = bgm_params or BGMSeparationParams()

        def report_progress(progress: float, message: str):
            if progress_callback:
                progress_callback(progress, message)
            logger.info(f"[{progress:.0%}] {message}")

        report_progress(0.0, "Starting transcription pipeline...")

        # Keep original audio for diarization
        original_audio = audio

        # Step 1: Background music separation (UVR)
        if bgm_params.enabled:
            report_progress(0.05, "Separating background music...")
            audio = self._apply_bgm_separation(audio, bgm_params)
            if bgm_params.enable_offload:
                self.music_separator.offload()

        # Step 2: Voice Activity Detection
        speech_chunks = None
        if vad_params.enabled:
            report_progress(0.15, "Applying voice activity detection...")
            audio, speech_chunks = self._apply_vad(audio, vad_params)

        # Step 3: Voxtral transcription
        report_progress(0.25, "Loading Voxtral model...")
        self._ensure_model_loaded(voxtral_params)

        report_progress(0.30, "Transcribing audio...")
        segments, language = self._transcribe_audio(
            audio, voxtral_params, report_progress
        )

        # Step 4: Restore VAD timestamps
        if vad_params.enabled and speech_chunks:
            report_progress(0.85, "Restoring timestamps...")
            segments = self._restore_vad_timestamps(segments, speech_chunks)

        # Step 5: Speaker diarization
        if diarization_params.enabled:
            report_progress(0.90, "Diarizing speakers...")
            segments = self._apply_diarization(
                original_audio, segments, diarization_params
            )
            if diarization_params.enable_offload:
                self.diarizer.offload()

        report_progress(1.0, "Transcription complete!")

        elapsed_time = time.time() - start_time

        return TranscriptionResult(
            segments=segments, elapsed_time=elapsed_time, language_detected=language
        )

    def _apply_bgm_separation(
        self, audio: Union[str, np.ndarray], params: BGMSeparationParams
    ) -> np.ndarray:
        """Separate vocals from background music."""
        device = params.device or self.device

        _, vocals, _ = self.music_separator.separate(
            audio=audio,
            model_name=params.model_name,
            device=device,
            segment_size=params.segment_size,
            save_file=False,
        )

        # Convert stereo to mono if needed
        if vocals.ndim >= 2:
            vocals = vocals.mean(axis=1)
            # Resample to 16kHz for Voxtral
            if self.music_separator.audio_info is not None:
                original_sr = self.music_separator.audio_info.sample_rate
                if original_sr != 16000:
                    vocals = librosa.resample(
                        vocals, orig_sr=original_sr, target_sr=16000
                    )

        return vocals

    def _apply_vad(self, audio: Union[str, np.ndarray], params: VadParams) -> tuple:
        """Apply voice activity detection."""
        vad_options = VadOptions(
            threshold=params.threshold,
            min_speech_duration_ms=params.min_speech_duration_ms,
            max_speech_duration_s=params.max_speech_duration_s,
            min_silence_duration_ms=params.min_silence_duration_ms,
            speech_pad_ms=params.speech_pad_ms,
        )

        processed_audio, speech_chunks = self.vad.run(
            audio=audio,
            vad_parameters=vad_options,
        )

        if processed_audio.size > 0:
            return processed_audio, speech_chunks
        else:
            logger.warning("VAD detected no speech, using original audio")
            return audio, None

    def _restore_vad_timestamps(
        self, segments: List[TranscriptionSegment], speech_chunks: List[dict]
    ) -> List[TranscriptionSegment]:
        """Restore original timestamps after VAD processing."""
        from modules.schemas.data_classes import Segment

        # Convert to Segment objects expected by VAD restore
        seg_objects = [Segment(start=s.start, end=s.end, text=s.text) for s in segments]

        restored = self.vad.restore_speech_timestamps(
            segments=seg_objects,
            speech_chunks=speech_chunks,
        )

        if restored:
            return [
                TranscriptionSegment(
                    text=s.text or "", start=s.start or 0, end=s.end or 0, speaker=None
                )
                for s in restored
            ]
        return segments

    def _apply_diarization(
        self,
        audio: Union[str, np.ndarray],
        segments: List[TranscriptionSegment],
        params: DiarizationParams,
    ) -> List[TranscriptionSegment]:
        """Apply speaker diarization to segments."""
        device = params.device or self.device
        hf_token = params.hf_token or os.environ.get("HF_TOKEN")

        # Convert segments to format expected by diarizer
        from modules.schemas.data_classes import Segment

        input_segments = [
            Segment(start=s.start, end=s.end, text=s.text) for s in segments
        ]

        diarized_segments, _ = self.diarizer.run(
            audio=audio,
            transcribed_result=input_segments,
            use_auth_token=hf_token,
            device=device,
            min_speakers=params.min_speakers,
            max_speakers=params.max_speakers,
        )

        # Parse diarizer output (format: "SPEAKER_XX|text")
        result = []
        for seg in diarized_segments:
            text = seg.text or ""
            speaker = None
            if "|" in text:
                parts = text.split("|", 1)
                speaker = parts[0] if parts[0] != "None" else None
                text = parts[1] if len(parts) > 1 else ""

            result.append(
                TranscriptionSegment(
                    text=text.strip(),
                    start=seg.start,
                    end=seg.end,
                    speaker=speaker,
                )
            )

        return result

    def _ensure_model_loaded(self, params: VoxtralParams):
        """Ensure Voxtral model is loaded with correct parameters."""
        # Check if we need to reload (model size or quantization changed)
        if (
            self.model is not None
            and self.current_model_size == params.model_size
            and self.current_quantization == params.quantization
        ):
            return

        # Validate model_size
        model_size = params.model_size
        if model_size not in VOXTRAL_MODELS:
            available = ", ".join(VOXTRAL_MODELS.keys())
            raise ValueError(
                f"Unknown model '{model_size}'. Available models: {available}"
            )

        # Validate quantization
        quantization = params.quantization
        if quantization not in QUANTIZATION_OPTIONS:
            available = ", ".join(QUANTIZATION_OPTIONS.keys())
            raise ValueError(
                f"Unknown quantization '{quantization}'. Available: {available}"
            )

        # Offload existing model if switching
        if self.model is not None:
            self.offload()

        self.repo_id = VOXTRAL_MODELS[model_size]
        logger.info(f"Loading Voxtral model: {model_size} ({self.repo_id}), quantization: {quantization}")

        # Determine compute type
        compute_type = params.compute_type
        if compute_type is None:
            compute_type = "bfloat16" if self.device == "cuda" else "float32"

        dtype = (
            torch.bfloat16
            if "bfloat16" in compute_type
            else torch.float16
            if "float16" in compute_type
            else torch.float32
        )

        self.processor = AutoProcessor.from_pretrained(self.repo_id)

        # Load model with quantization if requested
        if quantization == "4bit":
            self.model = self._load_model_4bit(dtype)
        elif quantization == "8bit":
            self.model = self._load_model_8bit(dtype)
        else:
            # Default: full precision
            self.model = VoxtralForConditionalGeneration.from_pretrained(
                self.repo_id,
                torch_dtype=dtype,
                device_map=self.device,
            )

        self.current_model_size = params.model_size
        self.current_quantization = params.quantization

    def _load_model_4bit(self, dtype: torch.dtype):
        logger.info("Loading model with 4-bit quantization using bitsandbytes.")
        """Load model with 4-bit quantization using bitsandbytes."""
        try:
            from transformers import BitsAndBytesConfig
        except ImportError:
            raise ImportError(
                "bitsandbytes is required for 4-bit quantization. "
                "Install with: pip install bitsandbytes"
            )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        return VoxtralForConditionalGeneration.from_pretrained(
            self.repo_id,
            quantization_config=bnb_config,
            device_map="auto",
        )

    def _load_model_8bit(self, dtype: torch.dtype):
        """Load model with 8-bit quantization using bitsandbytes."""
        logger.info("Loading model with 8-bit quantization using bitsandbytes.")
        try:
            from transformers import BitsAndBytesConfig
        except ImportError:
            raise ImportError(
                "bitsandbytes is required for 8-bit quantization. "
                "Install with: pip install bitsandbytes"
            )

        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )

        return VoxtralForConditionalGeneration.from_pretrained(
            self.repo_id,
            quantization_config=bnb_config,
            device_map="auto",
        )

    def _transcribe_audio(
        self,
        audio: Union[str, np.ndarray],
        params: VoxtralParams,
        report_progress: callable,
    ) -> tuple:
        """Transcribe audio using Voxtral model."""
        # Prepare audio file
        audio_path = self._prepare_audio(audio)
        temp_files = []

        try:
            audio_duration = self._get_audio_duration(audio_path)
            segments = []
            language = params.language or "en"

            # Check if we need to segment long audio
            if audio_duration > params.chunk_length:
                chunks = self._segment_audio(audio_path, params.chunk_length)
                temp_files.extend([c[2] for c in chunks])

                for i, (chunk_start, chunk_end, chunk_path) in enumerate(chunks):
                    progress = 0.30 + (0.55 * i / len(chunks))
                    report_progress(
                        progress, f"Transcribing chunk {i + 1}/{len(chunks)}"
                    )

                    text = self._transcribe_chunk(chunk_path, language, params)
                    if text:
                        segments.append(
                            TranscriptionSegment(
                                text=text,
                                start=chunk_start,
                                end=chunk_end,
                            )
                        )

                    # Clear GPU memory between chunks
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            else:
                # Single chunk processing
                report_progress(0.50, "Transcribing...")
                text = self._transcribe_chunk(audio_path, language, params)
                if text:
                    segments.append(
                        TranscriptionSegment(
                            text=text,
                            start=0.0,
                            end=audio_duration,
                        )
                    )

            return segments, language

        finally:
            # Cleanup temp files
            if isinstance(audio, np.ndarray) or (
                isinstance(audio, str) and audio_path != audio
            ):
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
            for temp_file in temp_files:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)

    def _transcribe_chunk(
        self, audio_path: str, language: str, params: VoxtralParams
    ) -> str:
        """Transcribe a single audio chunk."""
        inputs = self.processor.apply_transcription_request(
            language=language,
            audio=audio_path,
            model_id=self.repo_id,
        )
        inputs = inputs.to(self.device, dtype=torch.bfloat16)

        # Clear cache before generation to reduce fragmentation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=params.max_new_tokens,
                temperature=params.temperature if params.temperature > 0 else 0.0,
                do_sample=params.temperature > 0,
            )

        decoded = self.processor.batch_decode(
            outputs[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
        )

        return decoded[0].strip() if decoded else ""

    def _prepare_audio(self, audio: Union[str, BinaryIO, np.ndarray]) -> str:
        """Prepare audio as a file path."""
        if isinstance(audio, str):
            return audio
        elif isinstance(audio, np.ndarray):
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            sf.write(temp_file.name, audio, 16000)
            temp_file.close()
            return temp_file.name
        else:
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            audio.seek(0)
            temp_file.write(audio.read())
            temp_file.close()
            return temp_file.name

    def _get_audio_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds."""
        try:
            audio_data, sr = librosa.load(audio_path, sr=None)
            return len(audio_data) / sr
        except Exception:
            return 30.0

    def _segment_audio(
        self, audio_path: str, chunk_length: int, chunk_overlap: int = 2
    ) -> List[tuple]:
        """Segment audio into chunks for processing."""
        audio_data, sr = librosa.load(audio_path, sr=None)
        duration = len(audio_data) / sr

        chunks = []
        chunk_start = 0.0

        while chunk_start < duration:
            chunk_end = min(chunk_start + chunk_length, duration)

            start_sample = int(chunk_start * sr)
            end_sample = int(chunk_end * sr)
            chunk_data = audio_data[start_sample:end_sample]

            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            sf.write(temp_file.name, chunk_data, sr)
            temp_file.close()

            chunks.append((chunk_start, chunk_end, temp_file.name))

            chunk_start = chunk_end - chunk_overlap
            if chunk_start >= duration - chunk_overlap:
                break

        return chunks

    def offload(self):
        """Offload model and free memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None

        if self.device == "cuda":
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "reset_peak_memory_stats"):
                torch.cuda.reset_peak_memory_stats()

        gc.collect()

    @staticmethod
    def _get_device() -> str:
        """Detect best available device."""
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"


def transcribe(
    audio: Union[str, BinaryIO, np.ndarray],
    language: Optional[str] = None,
    temperature: float = 0.0,
    max_new_tokens: int = 32000,
    chunk_length: int = 1500,
    vad_enabled: bool = False,
    vad_threshold: float = 0.5,
    diarization_enabled: bool = True,
    diarization_hf_token: Optional[str] = None,
    diarization_min_speakers: int = 1,
    diarization_max_speakers: Optional[int] = None,
    bgm_separation_enabled: bool = False,
    bgm_model_name: str = "UVR-MDX-NET-Inst_HQ_4",
    progress_callback: Optional[callable] = None,
) -> TranscriptionResult:
    """
    Convenience function to transcribe audio with Voxtral.

    Parameters
    ----------
    audio : Union[str, BinaryIO, np.ndarray]
        Audio file path, file object, or numpy array
    language : str, optional
        Language code (None for auto-detect)
    temperature : float
        Sampling temperature (0.0 for deterministic)
    max_new_tokens : int
        Maximum tokens to generate
    chunk_length : int
        Chunk length in seconds for long audio
    vad_enabled : bool
        Enable voice activity detection
    vad_threshold : float
        VAD speech detection threshold
    diarization_enabled : bool
        Enable speaker diarization
    diarization_hf_token : str, optional
        HuggingFace token for diarization model
    diarization_min_speakers : int
        Minimum speakers to detect
    diarization_max_speakers : int, optional
        Maximum speakers (None for no limit)
    bgm_separation_enabled : bool
        Enable background music separation
    bgm_model_name : str
        UVR model name
    progress_callback : callable, optional
        Progress callback function(progress, message)

    Returns
    -------
    TranscriptionResult
        Transcription result
    """
    pipeline = VoxtralPipeline()

    return pipeline.transcribe(
        audio=audio,
        voxtral_params=VoxtralParams(
            language=language,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            chunk_length=chunk_length,
        ),
        vad_params=VadParams(
            enabled=vad_enabled,
            threshold=vad_threshold,
        ),
        diarization_params=DiarizationParams(
            enabled=diarization_enabled,
            hf_token=diarization_hf_token,
            min_speakers=diarization_min_speakers,
            max_speakers=diarization_max_speakers,
        ),
        bgm_params=BGMSeparationParams(
            enabled=bgm_separation_enabled,
            model_name=bgm_model_name,
        ),
        progress_callback=progress_callback,
    )
