from pathlib import Path

from .chunker import chunk_documents
from .embedder import Embedder
from .generator import Generator, build_prompt
from .loader import load_documents
from .vector_store import VectorStore


class NaiveRAG:
    def __init__(self, data_dir="data", index_dir="index", top_k=3):
        self.data_dir = Path(data_dir)
        self.index_dir = Path(index_dir)
        self.top_k = top_k
        self.embedder = Embedder()
        self.store = None
        self.llm = None

    def build_index(self, verbose=True):
        docs = load_documents(self.data_dir)
        chunks = chunk_documents(docs, max_words=120, overlap=25)
        vectors = self.embedder.encode([c["text"] for c in chunks])
        self.store = VectorStore(vectors.shape[1])
        self.store.add(vectors, chunks)
        self.store.save(self.index_dir)
        if verbose:
            print(f"{len(docs)} documents loaded")
            for d in docs:
                print("  ", d["source"])
            print(f"{len(chunks)} chunks, embedding size {vectors.shape[1]}")
            print("sample chunk:", chunks[0]["text"][:200], "...")
            print("index saved to", self.index_dir)

    def load_index(self):
        if (self.index_dir / "index.faiss").exists():
            self.store = VectorStore.load(self.index_dir)
        else:
            self.build_index(verbose=False)

    def retrieve(self, question):
        if self.store is None:
            self.load_index()
        q = self.embedder.encode([question])[0]
        return self.store.search(q, self.top_k)

    def answer(self, question):
        if self.llm is None:
            self.llm = Generator()
        chunks = self.retrieve(question)
        prompt = build_prompt(question, chunks)
        return chunks, prompt, self.llm.generate(prompt)
