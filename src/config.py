from pathlib import Path

TARGET_SAMPLE_RATE: int = 22050
MIN_SAMPLES: int = 20
SAMPLES_DIR_NAME: str = "samples"

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_AUDIO_PATH = DATA_DIR / "raw" / "input_voice.wav"
OUTPUT_DIR = DATA_DIR / "output"