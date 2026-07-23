import json
from pathlib import Path

from src.asr import ASRProvider, TranscriptionEnsemble
from src.audio import AudioAnalyzer, AudioPreprocessor
from src.config import SAMPLES_DIR_NAME
from src.text import TextNormalizer

class DatasetBuilder:
    def __init__(self, input_wav: Path, output_dir: Path, providers: list[ASRProvider]):
        self.input_wav = Path(input_wav)
        self.output_dir = Path(output_dir)
        self.samples_dir = self.output_dir / SAMPLES_DIR_NAME
        self.meta_std = self.output_dir / "metadata.json"
        self.meta_adv = self.output_dir / "metadata_advanced.json"

        self.analyzer = AudioAnalyzer(self.input_wav)
        self.preprocessor = AudioPreprocessor()
        self.ensemble = TranscriptionEnsemble(providers)
        self.normalizer = TextNormalizer()

    def build(self) -> None:
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.analyzer.analyze()

        segment_paths = self.preprocessor.segment_and_save(self.input_wav, self.samples_dir)
        raw_results = self.ensemble.transcribe_all(segment_paths)

        std_records, adv_records = [], []
        for out_path in segment_paths:
            best_txt, winner, is_tie, wer_scores, all_txt = self.ensemble.select_consensus(raw_results[out_path])
            norm_txt = self.normalizer.normalize(best_txt)

            std_records.append(
                {"id": out_path.stem, "audio_file": out_path.name, "text": best_txt, "normalized_text": norm_txt})
            adv_records.append({
                "id": out_path.stem, "audio_file": out_path.name,
                "consensus_model": winner, "is_tie_break": is_tie,
                "text": best_txt, "normalized_text": norm_txt,
                "model_scores_wer": wer_scores, "all_transcriptions": all_txt
            })

        with open(self.meta_std, "w", encoding="utf-8") as f:
            json.dump(std_records, f, ensure_ascii=False, indent=2)
        with open(self.meta_adv, "w", encoding="utf-8") as f:
            json.dump(adv_records, f, ensure_ascii=False, indent=2)

        self._print_analytics()

    def _print_analytics(self) -> None:
        m = self.ensemble.metrics
        total = m.total_samples_evaluated
        if total == 0: return

        print("\n" + "=" * 90)
        print(" " * 25 + "ADVANCED ASR ENSEMBLE ANALYTICS")
        print("=" * 90)
        print(f"Total Samples Evaluated:    {total}")
        print(f"Absolute Consensus (Tie 0%): {m.exact_agreements} samples "
              f"({(m.exact_agreements / total) * 100:.1f}%)\n")

        print(f"{'Model Name':<45} | {'Avg Global WER':<15} | {'Clear Wins':<10} | {'Tie-Breaks'}")
        print("-" * 90)

        for name, stats in m.model_stats.items():
            avg_wer = (stats["total_wer_sum"] / total) * 100
            print(f"{name:<45} | {avg_wer:<14.2f}% | {stats['clear_wins']:<10} | {stats['tie_break_wins']}")
        print("=" * 90 + "\n")

