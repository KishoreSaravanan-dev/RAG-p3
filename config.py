from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_DIR = DATA_DIR / "sample_documents"
UPLOAD_DIR = DATA_DIR / "uploads"
STORAGE_DIR = BASE_DIR / "storage"
REPORT_DIR = BASE_DIR / "reports"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM = "llama3.2:1b"
OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 3
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 256
DEFAULT_CONTEXT_WINDOW = 2048
