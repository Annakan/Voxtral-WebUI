# Adapted from https://github.com/m-bain/whisperX/blob/main/whisperx/diarize.py

import numpy as np
import pandas as pd
from pyannote.audio import Pipeline
from typing import Optional, Union
import torch
import logging

from modules.schemas.data_classes import Segment

logger = logging.getLogger("Voxtral-WebUI")
from modules.utils.paths import DIARIZATION_MODELS_DIR
from modules.diarize.audio_loader import load_audio, SAMPLE_RATE


class DiarizationPipeline:
    def __init__(
        self,
        model_name="pyannote/speaker-diarization-3.1",
        cache_dir: str = DIARIZATION_MODELS_DIR,
        token=None,
        device: Optional[Union[str, torch.device]] = "cpu",
    ):
        if isinstance(device, str):
            device = torch.device(device)
        self.model = Pipeline.from_pretrained(
            model_name, token=token, cache_dir=cache_dir
        ).to(device)

    def __call__(
        self, audio: Union[str, np.ndarray], min_speakers=None, max_speakers=None
    ):
        if isinstance(audio, str):
            audio = load_audio(audio)
        
        logger.info(f"Diarization input: audio shape={audio.shape}, dtype={audio.dtype}, "
                    f"duration={len(audio)/SAMPLE_RATE:.1f}s, min_speakers={min_speakers}, max_speakers={max_speakers}")
        
        audio_data = {
            "waveform": torch.from_numpy(audio[None, :]),
            "sample_rate": SAMPLE_RATE,
        }
        output = self.model(
            audio_data, min_speakers=min_speakers, max_speakers=max_speakers
        )
        
        # Explore the output object to understand its structure
        logger.info(f"Diarization output type: {type(output)}")
        logger.info(f"Diarization output attributes: {[a for a in dir(output) if not a.startswith('_')]}")
        
        # Handle both old API (Annotation with itertracks) and new API (DiarizeOutput with speaker_diarization)
        if hasattr(output, 'speaker_diarization'):
            # New pyannote-audio API (v3.4+)
            raw_data = list(output.speaker_diarization)
            logger.info(f"speaker_diarization first 3: {raw_data[:3]}")
            
            # Check if there are unique speakers in the raw data
            unique_speakers = set(item[1] for item in raw_data)
            logger.info(f"Unique speakers in raw data: {unique_speakers}")
            
            segments_data = [
                (turn, f"SPEAKER_{speaker:02d}" if isinstance(speaker, int) else str(speaker))
                for turn, speaker in raw_data
            ]
            diarize_df = pd.DataFrame(segments_data, columns=["segment", "speaker"])
        else:
            # Old pyannote-audio API (v3.3 and earlier)
            diarize_df = pd.DataFrame(
                output.itertracks(yield_label=True),
                columns=["segment", "label", "speaker"],
            )
        diarize_df["start"] = diarize_df["segment"].apply(lambda x: x.start)
        diarize_df["end"] = diarize_df["segment"].apply(lambda x: x.end)
        logger.info(f"Diarization found {len(diarize_df)} segments with speakers: {diarize_df['speaker'].unique().tolist()}")
        return diarize_df


def split_transcript_by_diarization(diarize_df, transcript_segments):
    """
    Split large transcript segments based on diarization boundaries.
    This allows assigning different speakers to different parts of a large transcript chunk.
    """
    if diarize_df.empty or not transcript_segments:
        return transcript_segments
    
    result_segments = []
    
    for seg in transcript_segments:
        seg_start = seg["start"]
        seg_end = seg["end"]
        seg_text = seg["text"]
        seg_duration = seg_end - seg_start
        
        # Find all diarization segments that overlap with this transcript segment
        overlapping = diarize_df[
            (diarize_df["start"] < seg_end) & (diarize_df["end"] > seg_start)
        ].sort_values("start")
        
        if len(overlapping) <= 1 or seg_duration < 60:
            # Short segment or single speaker - keep as is
            result_segments.append(seg)
        else:
            # Multiple speakers in this segment - split by diarization boundaries
            # Since we don't have word timestamps, we estimate text position by time ratio
            total_chars = len(seg_text)
            
            for _, diar_row in overlapping.iterrows():
                # Calculate overlap region
                overlap_start = max(seg_start, diar_row["start"])
                overlap_end = min(seg_end, diar_row["end"])
                
                if overlap_end <= overlap_start:
                    continue
                
                # Estimate text portion based on time ratio
                start_ratio = (overlap_start - seg_start) / seg_duration
                end_ratio = (overlap_end - seg_start) / seg_duration
                
                char_start = int(start_ratio * total_chars)
                char_end = int(end_ratio * total_chars)
                
                # Find word boundaries to avoid cutting words
                while char_start > 0 and seg_text[char_start] not in ' \n':
                    char_start -= 1
                while char_end < total_chars and seg_text[char_end - 1] not in ' \n':
                    char_end += 1
                
                text_portion = seg_text[char_start:char_end].strip()
                
                if text_portion:
                    result_segments.append({
                        "start": overlap_start,
                        "end": overlap_end,
                        "text": text_portion,
                        "speaker": diar_row["speaker"],
                    })
    
    logger.info(f"Split {len(transcript_segments)} transcript segments into {len(result_segments)} speaker segments")
    return result_segments


def assign_word_speakers(diarize_df, transcript_result, fill_nearest=False):
    transcript_segments = transcript_result["segments"]
    if transcript_segments and isinstance(transcript_segments[0], Segment):
        transcript_segments = [seg.model_dump() for seg in transcript_segments]
    
    # Log segment info for debugging
    if transcript_segments:
        seg_durations = [s["end"] - s["start"] for s in transcript_segments]
        logger.info(f"assign_word_speakers: {len(transcript_segments)} transcript segments, "
                    f"avg duration: {sum(seg_durations)/len(seg_durations):.1f}s")
    
    # Split large segments by diarization boundaries first
    transcript_segments = split_transcript_by_diarization(diarize_df, transcript_segments)
    
    for seg in transcript_segments:
        # assign speaker to segment (if any)
        diarize_df["intersection"] = np.minimum(
            diarize_df["end"], seg["end"]
        ) - np.maximum(diarize_df["start"], seg["start"])
        diarize_df["union"] = np.maximum(diarize_df["end"], seg["end"]) - np.minimum(
            diarize_df["start"], seg["start"]
        )

        intersected = diarize_df[diarize_df["intersection"] > 0]

        speaker = None
        if len(intersected) > 0:
            # Choosing most strong intersection
            speaker = (
                intersected.groupby("speaker")["intersection"]
                .sum()
                .sort_values(ascending=False)
                .index[0]
            )
        elif fill_nearest:
            # Otherwise choosing closest
            speaker = diarize_df.sort_values(by=["intersection"], ascending=False)[
                "speaker"
            ].values[0]

        if speaker is not None:
            seg["speaker"] = speaker

        # assign speaker to words
        if "words" in seg and seg["words"] is not None:
            for word in seg["words"]:
                if "start" in word:
                    diarize_df["intersection"] = np.minimum(
                        diarize_df["end"], word["end"]
                    ) - np.maximum(diarize_df["start"], word["start"])
                    diarize_df["union"] = np.maximum(
                        diarize_df["end"], word["end"]
                    ) - np.minimum(diarize_df["start"], word["start"])

                    intersected = diarize_df[diarize_df["intersection"] > 0]

                    word_speaker = None
                    if len(intersected) > 0:
                        # Choosing most strong intersection
                        word_speaker = (
                            intersected.groupby("speaker")["intersection"]
                            .sum()
                            .sort_values(ascending=False)
                            .index[0]
                        )
                    elif fill_nearest:
                        # Otherwise choosing closest
                        word_speaker = diarize_df.sort_values(
                            by=["intersection"], ascending=False
                        )["speaker"].values[0]

                    if word_speaker is not None:
                        word["speaker"] = word_speaker

    return {"segments": transcript_segments}


class DiarizationSegment:
    def __init__(self, start, end, speaker=None):
        self.start = start
        self.end = end
        self.speaker = speaker
