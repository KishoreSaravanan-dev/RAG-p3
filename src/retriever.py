import time
from typing import Dict


def retrieve(store, model, question: str, top_k: int = 3):
    start = time.perf_counter()
    embedding = model.encode([question], normalize_embeddings=True)
    results = store.search(embedding, top_k)
    elapsed = time.perf_counter() - start
    return results, elapsed
