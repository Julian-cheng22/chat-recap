"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("CHATRECAP_DATA_DIR", ROOT / "data"))
DB_PATH = DATA_DIR / "corpus.sqlite"
EMB_PATH = DATA_DIR / "embeddings.npy"

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = "http://" + OLLAMA_HOST
GEN_MODEL = os.getenv("CHATRECAP_GEN_MODEL", "llama3.2:3b")
EMB_MODEL = os.getenv("CHATRECAP_EMB_MODEL", "nomic-embed-text")

# The train + validation splits are indexed; the test splits are held out for evaluation.
DATASETS = {"samsum": "knkarthick/samsum", "dialogsum": "knkarthick/dialogsum"}
INDEX_SPLITS = ("train", "validation")

CHUNK_LINES = 8            # a passage is up to 8 consecutive chat lines
CHUNK_STRIDE = 6           # consecutive passages overlap by 2 lines
TOP_K = int(os.getenv("CHATRECAP_TOP_K", "5"))
MAX_EXAMPLE_CHARS = 1200   # each retrieved example dialogue is cut to this length in a prompt
MAX_CHAT_CHARS = 8000      # a longer pasted chat keeps only its last part


def hf_url(source: str, split: str, row: int) -> str:
    """Link to the exact row in the Hugging Face dataset viewer."""
    return f"https://huggingface.co/datasets/{DATASETS[source]}/viewer/default/{split}?row={row}"
