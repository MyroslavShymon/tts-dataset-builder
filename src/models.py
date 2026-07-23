from dataclasses import dataclass, field
from typing import Any
import numpy as np

@dataclass
class AudioStats:
    duration_sec: float
    sample_rate: int
    channels: int
    rms: float
    dbfs: float
    n_samples: int

    def summary(self) -> str:
        return (f"Duration: {self.duration_sec:.2f}s | SR: {self.sample_rate} Hz | "
                f"Ch: {self.channels} | dBFS: {self.dbfs:.2f} dB")

@dataclass
class AudioSegment:
    index: int
    audio: np.ndarray
    sample_rate: int
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return len(self.audio) / self.sample_rate

@dataclass
class TranscriptionCandidate:
    model_name: str
    text: str

@dataclass
class GlobalMetrics:
    total_samples_evaluated: int = 0
    exact_agreements: int = 0
    model_stats: dict[str, dict[str, Any]] = field(default_factory=dict)

    def init_model(self, model_name: str) -> None:
        if model_name not in self.model_stats:
            self.model_stats[model_name] = {
                "clear_wins": 0,
                "tie_break_wins": 0,
                "total_wer_sum": 0.0
            }

@dataclass
class SampleRecord:
    id: str
    audio_file: str
    text: str
    normalized_text: str

@dataclass
class DetailedSampleRecord:
    id: str
    audio_file: str
    consensus_model: str
    is_tie_break: bool
    text: str
    normalized_text: str
    model_scores_wer: dict[str, float]
    all_transcriptions: dict[str, str]
