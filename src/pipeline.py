from pathlib import Path

from .chunker import chunk_documents
from .embedder import Embedder
from .generator import Generator, build_prompt
from .loader import load_documents
from .vector_store import VectorStore

INDEX_DIR = Path("index")


class NaiveRAG:
    def __init__(self, data_dir="data", index_dir=INDEX_DIR, top_k=3, max_words=120, overlap=25):
        self.data_dir = Path(data_dir)
        self.index_dir = Path(index_dir)
        self.top_k = top_k
        self.max_words = max_words
        self.overlap = overlap
        self.embedder = Embedder()
        self.store = None
        self.generator = None

    def build_index(self, verbose=True):
        documents = load_documents(self.data_dir)
        chunks = chunk_documents(documents, self.max_words, self.overlap)
        vectors = self.embedder.encode([c["text"] for c in chunks])
        self.store = VectorStore(vectors.shape[1])
        self.store.add(vectors, chunks)
        self.store.save(self.index_dir)
        if verbose:
            print(f"Loaded documents   : {len(documents)}")
            for d in documents:
                print(f"  - {d['source']} ({len(d['text'].split())} words)")
            print(f"Chunks created     : {len(chunks)}")
            print(f"Embedding model    : {self.embedder.model_name}")
            print(f"Vector dimension   : {vectors.shape[1]}")
            print(f"Vectors in index   : {len(self.store)}")
            print(f"Index saved to     : {self.index_dir.resolve()}")
            print("\nExample chunk:")
            print(f"  id   : {chunks[0]['id']}")
            print(f"  text : {chunks[0]['text'][:300]}...")
        return self.store

    def load_index(self):
        if (self.index_dir / "index.faiss").exists():
            self.store = VectorStore.load(self.index_dir)
        else:
            self.build_index(verbose=False)
        return self.store

    def retrieve(self, question, top_k=None):
        if self.store is None:
            self.load_index()
        query_vector = self.embedder.encode([question])[0]
        return self.store.search(query_vector, top_k or self.top_k)

    def answer(self, question, top_k=None):
        if self.generator is None:
            self.generator = Generator()
        retrieved = self.retrieve(question, top_k)
        used = list(retrieved)
        prompt = build_prompt(question, used)
        answer = self.generator.generate(prompt)
        return {"question": question, "retrieved": retrieved, "used": used, "prompt": prompt, "answer": answer}
