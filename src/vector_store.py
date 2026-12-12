from pathlib import Path
import json
import pickle
from typing import List, Dict

import faiss
import numpy as np


class FAISSStore:
    def __init__(self, storage_dir: Path):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.storage_dir / "faiss.index"
        self.meta_path = self.storage_dir / "metadata.json"
        self.index = None
        self.metadata: List[Dict] = []

    def build(self, embeddings: np.ndarray, metadata: List[Dict]) -> None:
        embeddings = np.asarray(embeddings, dtype="float32")
        faiss.normalize_L2(embeddings)
        if len(embeddings) == 0:
            raise ValueError("No chunks are available to build the index")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.metadata = metadata
        self.save()

    def save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> bool:
        if not self.index_path.exists() or not self.meta_path.exists():
            return False
        self.index = faiss.read_index(str(self.index_path))
        self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
        return True

    def search(self, query_embedding: np.ndarray, top_k: int = 3):
        if self.index is None:
            raise ValueError("Vector index is not loaded")
        query_embedding = np.asarray(query_embedding, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(query_embedding)
        top_k = min(top_k, len(self.metadata))
        scores, ids = self.index.search(query_embedding, top_k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            item = dict(self.metadata[int(idx)])
            item["score"] = float(score)
            item["chunk_id"] = int(idx)
            results.append(item)
        return results
