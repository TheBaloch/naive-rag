import json
from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    def __init__(self, dimension=None):
        self.index = faiss.IndexFlatIP(dimension) if dimension else None
        self.chunks = []

    def add(self, vectors, chunks):
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vector, top_k=3):
        query_vector = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        scores, ids = self.index.search(query_vector, top_k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            result = dict(self.chunks[idx])
            result["score"] = float(score)
            results.append(result)
        return results

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        (folder / "chunks.json").write_text(json.dumps(self.chunks, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        store = cls()
        store.index = faiss.read_index(str(folder / "index.faiss"))
        store.chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        return store

    def __len__(self):
        return 0 if self.index is None else self.index.ntotal
