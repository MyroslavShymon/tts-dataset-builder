import logging
import torch
from src.config import RAW_AUDIO_PATH, OUTPUT_DIR
from src.asr import FasterWhisperProvider, TransformersProvider
from src.pipeline import DatasetBuilder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    providers = [
        FasterWhisperProvider("large-v2", device, compute_type="int8"),
        FasterWhisperProvider("large-v3", device, compute_type="int8"),
        FasterWhisperProvider("deepdml/faster-whisper-large-v3-turbo-ct2", device, compute_type="int8"),
        TransformersProvider("Respeecher/ukrainian-data2vec-asr", device),
        TransformersProvider("anton-l/wav2vec2-large-xlsr-53-ukrainian", device),
        TransformersProvider("Yehor/w2v-xls-r-uk", device),
    ]

    if RAW_AUDIO_PATH.exists():
        builder = DatasetBuilder(input_wav=RAW_AUDIO_PATH, output_dir=OUTPUT_DIR, providers=providers)
        builder.build()
        print(f"Dataset successfully created in: {OUTPUT_DIR}")
    else:
        print(f"Error: Please place input_voice.wav in {RAW_AUDIO_PATH.parent}")