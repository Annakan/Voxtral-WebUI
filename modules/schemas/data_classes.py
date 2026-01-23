"""
Simplified data classes for Voxtral transcription pipeline.
"""

from typing import Optional, List
from pydantic import BaseModel, Field, ConfigDict
import faster_whisper.transcribe


class Word(BaseModel):
    """A single transcribed word with timing information."""

    start: Optional[float] = Field(default=None, description="Start time of the word")
    end: Optional[float] = Field(default=None, description="End time of the word")
    word: Optional[str] = Field(default=None, description="Word text")
    probability: Optional[float] = Field(
        default=None, description="Probability of the word"
    )


class Segment(BaseModel):
    """A transcription segment with timing and optional word-level details."""

    model_config = ConfigDict(protected_namespaces=())

    id: Optional[int] = Field(
        default=None, description="Incremental id for the segment"
    )
    seek: Optional[int] = Field(
        default=None, description="Seek of the segment from chunked audio"
    )
    text: Optional[str] = Field(
        default=None, description="Transcription text of the segment"
    )
    start: Optional[float] = Field(
        default=None, description="Start time of the segment"
    )
    end: Optional[float] = Field(default=None, description="End time of the segment")
    tokens: Optional[List[int]] = Field(default=None, description="List of token IDs")
    temperature: Optional[float] = Field(
        default=None, description="Temperature used during decoding"
    )
    avg_logprob: Optional[float] = Field(
        default=None, description="Average log probability of the tokens"
    )
    compression_ratio: Optional[float] = Field(
        default=None, description="Compression ratio of the segment"
    )
    no_speech_prob: Optional[float] = Field(
        default=None, description="Probability that it is not speech"
    )
    words: Optional[List[Word]] = Field(
        default=None, description="List of words in the segment"
    )

    @classmethod
    def from_faster_whisper(cls, seg: faster_whisper.transcribe.Segment):
        """Create a Segment from a faster-whisper Segment."""
        words = None
        if seg.words is not None:
            words = [
                Word(start=w.start, end=w.end, word=w.word, probability=w.probability)
                for w in seg.words
            ]

        return cls(
            id=seg.id,
            seek=seg.seek,
            text=seg.text,
            start=seg.start,
            end=seg.end,
            tokens=seg.tokens,
            temperature=seg.temperature,
            avg_logprob=seg.avg_logprob,
            compression_ratio=seg.compression_ratio,
            no_speech_prob=seg.no_speech_prob,
            words=words,
        )
