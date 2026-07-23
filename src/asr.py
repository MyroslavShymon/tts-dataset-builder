import gc
import logging
from abc import ABC, abstractmethod
from pathlib import Path

import torch
from faster_whisper import WhisperModel
from jiwer import wer as jiwer_wer
from tqdm.auto import tqdm
from transformers import pipeline

from src.models import GlobalMetrics, TranscriptionCandidate

logger = logging.getLogger("advanced_tts_builder")

class ASRProvider(ABC):
    """Abstract base class for different ASR architectures."""
    def __init__(self, model_name: str, device: str):
        self.model_name = model_name
        self.device = device

    @abstractmethod
    def load_model(self) -> None: pass

    @abstractmethod
    def transcribe(self, audio_path: Path) -> str: pass

    @abstractmethod
    def free_memory(self) -> None: pass


class FasterWhisperProvider(ASRProvider):
    def __init__(self, model_name: str, device: str, compute_type: str = None):
        super().__init__(model_name, device)
        if compute_type is None:
            self.compute_type = "float16" if self.device == "cuda" else "int8"
        else:
            self.compute_type = compute_type

        self.model = None

    def load_model(self) -> None:
        logger.info(f"Loading FasterWhisper: {self.model_name} ({self.device} / {self.compute_type})")

        try:
            self.model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type
            )
        except ValueError as e:
            fallback_type = "int8" if self.device == "cpu" else "float32"
            logger.warning(
                f"Failed to load {self.model_name} with {self.compute_type}. "
                f"Falling back to {fallback_type}. Error: {e}"
            )
            self.compute_type = fallback_type
            self.model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type
            )

    def transcribe(self, audio_path: Path) -> str:
        segments, _ = self.model.transcribe(str(audio_path), language="uk", beam_size=5, vad_filter=False)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def free_memory(self) -> None:
        del self.model
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

class TransformersProvider(ASRProvider):
    def __init__(self, model_name: str, device: str):
        super().__init__(model_name, device)
        self.pipe = None
        self.device_id = 0 if self.device == "cuda" else -1

    def load_model(self) -> None:
        logger.info(f"Loading HF Transformer: {self.model_name}")
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_name,
            device=self.device_id
        )

    def transcribe(self, audio_path: Path) -> str:
        result = self.pipe(str(audio_path))
        return result["text"].strip()

    def free_memory(self) -> None:
        del self.pipe
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

class TranscriptionEnsemble:
    def __init__(self, providers: list[ASRProvider]):
        self.providers = providers
        self.metrics = GlobalMetrics()
        for p in self.providers:
            self.metrics.init_model(p.model_name)

    def transcribe_all(self, audio_paths: list[Path]) -> dict[Path, list[TranscriptionCandidate]]:
        results: dict[Path, list[TranscriptionCandidate]] = {p: [] for p in audio_paths}

        for provider in self.providers:
            provider.load_model()
            for audio_path in tqdm(audio_paths, desc=f"[{provider.model_name}]"):
                text = provider.transcribe(audio_path)
                results[audio_path].append(TranscriptionCandidate(provider.model_name, text))
            provider.free_memory()

        return results

    def select_consensus(self, candidates: list[TranscriptionCandidate]) -> tuple[
        str, str, bool, dict[str, float], dict[str, str]]:
        all_transcriptions = {c.model_name: c.text for c in candidates}
        valid = [c for c in candidates if c.text]

        if not valid:
            return "", "None", False, {m: 1.0 for m in all_transcriptions}, all_transcriptions

        wer_scores: dict[str, float] = {}
        for cand in valid:
            others = [c.text for c in valid if c.model_name != cand.model_name]
            scores = [jiwer_wer(cand.text, hyp) if hyp else 1.0 for hyp in others]
            wer_scores[cand.model_name] = round(sum(scores) / len(scores), 4)

        # Metrics accumulation
        min_wer = min(wer_scores.values())
        best_models = [m for m, w in wer_scores.items() if w == min_wer]
        is_tie = len(best_models) > 1
        is_perfect_agreement = all(w == 0.0 for w in wer_scores.values())

        if is_perfect_agreement:
            self.metrics.exact_agreements += 1

        for model, wer in wer_scores.items():
            self.metrics.model_stats[model]["total_wer_sum"] += wer

        winning_model = best_models[0]  # Default to first if tied

        if is_tie:
            self.metrics.model_stats[winning_model]["tie_break_wins"] += 1
        else:
            self.metrics.model_stats[winning_model]["clear_wins"] += 1

        self.metrics.total_samples_evaluated += 1

        return all_transcriptions[winning_model], winning_model, is_tie, wer_scores, all_transcriptions
