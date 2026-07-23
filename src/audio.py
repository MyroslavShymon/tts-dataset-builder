import logging
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad
from tqdm.auto import tqdm

from src.config import MIN_SAMPLES, TARGET_SAMPLE_RATE
from src.models import AudioSegment, AudioStats

logger = logging.getLogger("advanced_tts_builder")


class AudioAnalyzer:
    def __init__(self, filepath: Path) -> None:
        self.filepath = filepath

    def analyze(self) -> AudioStats:
        logger.info(f"Analyzing input audio: {self.filepath}")
        info = sf.info(str(self.filepath))
        audio, _ = librosa.load(str(self.filepath), sr=None, mono=False)
        mono_audio = audio if audio.ndim == 1 else np.mean(audio, axis=0)

        rms = float(np.sqrt(np.mean(mono_audio.astype(np.float64) ** 2)))
        dbfs = 20 * np.log10(rms + 1e-12)

        stats = AudioStats(
            duration_sec=info.frames / info.samplerate,
            sample_rate=info.samplerate,
            channels=1 if audio.ndim == 1 else audio.shape[0],
            rms=rms,
            dbfs=dbfs,
            n_samples=info.frames,
        )
        logger.info(f"EDA: {stats.summary()}")
        return stats


class AudioPreprocessor:
    VAD_SAMPLE_RATE: int = 16000

    def __init__(self, target_sr: int = TARGET_SAMPLE_RATE, min_segments: int = MIN_SAMPLES):
        self.target_sr = target_sr
        self.min_segments = min_segments
        self._vad_model = None

    def segment_and_save(self, filepath: Path, out_dir: Path) -> list[Path]:
        logger.info(f"Resampling {filepath.name} to {self.target_sr} Hz mono...")
        audio, _ = librosa.load(str(filepath), sr=self.target_sr, mono=True)

        if self._vad_model is None:
            self._vad_model = load_silero_vad()

        audio_for_vad = librosa.resample(audio, orig_sr=self.target_sr, target_sr=self.VAD_SAMPLE_RATE)
        timestamps = get_speech_timestamps(
            torch.from_numpy(audio_for_vad), self._vad_model,
            sampling_rate=self.VAD_SAMPLE_RATE, threshold=0.5
        )

        segments = []
        for i, ts in enumerate(timestamps):
            start_idx = int(round((ts["start"] / self.VAD_SAMPLE_RATE) * self.target_sr))
            end_idx = min(int(round((ts["end"] / self.VAD_SAMPLE_RATE) * self.target_sr)), len(audio))
            segments.append(
                AudioSegment(
                    index=i, 
                    audio=audio[start_idx:end_idx], 
                    sample_rate=self.target_sr, 
                    start_sec=0,
                    end_sec=0
                )
            )

        if len(segments) < self.min_segments:
            segments = self._split_to_minimum(segments)

        paths = []
        for seg in tqdm(segments, desc="Trimming and Saving"):
            trimmed, _ = librosa.effects.trim(seg.audio, top_db=30)
            if len(trimmed) == 0: 
                trimmed = seg.audio
            out_path = out_dir / f"sample_{seg.index + 1:03d}.wav"
            sf.write(str(out_path), trimmed, samplerate=self.target_sr, subtype="PCM_16")
            paths.append(out_path)

        logger.info(f"Generated {len(paths)} normalized audio samples.")
        return paths

    def _split_to_minimum(self, segments: list[AudioSegment]) -> list[AudioSegment]:
        segments = sorted(segments, key=lambda s: len(s.audio))
        while len(segments) < self.min_segments:
            seg = segments.pop()
            mid = len(seg.audio) // 2
            segments.extend([
                AudioSegment(index=0, audio=seg.audio[:mid], sample_rate=seg.sample_rate, start_sec=0, end_sec=0),
                AudioSegment(index=0, audio=seg.audio[mid:], sample_rate=seg.sample_rate, start_sec=0, end_sec=0)
            ])
            segments = sorted(segments, key=lambda s: len(s.audio))
        for i, seg in enumerate(segments): 
            seg.index = i
        return segments