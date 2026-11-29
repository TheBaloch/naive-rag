# Naive RAG - Employee Handbook Assistant

A question-answering assistant built with the **Naive (standard) Retrieval-Augmented Generation** approach. It answers employee questions about a company handbook by retrieving the most relevant passages from a vector index and passing them to a language model as context.

## Approach

Naive RAG is a single, linear pipeline. The user's question is embedded as it is, the closest chunks are fetched by vector similarity, and those chunks go straight into the prompt. There is no query rewriting and no reranking.

```
Documents -> Clean -> Chunk -> Embed -> FAISS index        (offline indexing)

Question -> Embed -> Top-k similarity search -> Prompt (question + chunks) -> LLM -> Answer + sources
```

| Stage | What happens | File |
|---|---|---|
| 1. Load and clean | Reads `.txt`, `.md` and `.pdf` files from `data/`, normalises whitespace | `src/loader.py` |
| 2. Chunk | Splits each document into sections (heading + paragraph), packs them into chunks of up to 120 words, and carries the last sentence into the next chunk as overlap. The document title is added to every chunk | `src/chunker.py` |
| 3. Embed and index | Encodes chunks with `all-MiniLM-L6-v2` (384-dimension, normalised vectors) and stores them in a FAISS `IndexFlatIP` index, so inner product equals cosine similarity. The index and chunk metadata are saved to `index/` | `src/embedder.py`, `src/vector_store.py` |
| 4. Retrieve | Embeds the question with the same model and returns the top-k (default 3) chunks with their similarity scores | `src/pipeline.py` |
| 5. Augment and generate | Builds a prompt that tells the model to answer only from the context and to say when the answer is missing, then generates the answer | `src/generator.py` |

## Document collection

`data/` holds six policy documents from the employee handbook of Horizon Textiles Ltd., a fictional company created for this project: leave, working hours, travel and expenses, IT security, health and safety, and performance and training. You can replace them with your own `.txt`, `.md` or `.pdf` files and rebuild the index.

## Language model

Answers are generated with the **Groq API** using `openai/gpt-oss-20b`. A free API key can be created at https://console.groq.com/keys. The key and model are read from a `.env` file, so no key is written in the code.

## Setup

Requires Python 3.9 or newer.

```bash
git clone https://github.com/thebaloch/naive-rag.git
cd naive-rag
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Add your Groq key to the `.env` file in the project folder:

```
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

`.env` is listed in `.gitignore`, so the key is never uploaded to GitHub. `.env.example` shows the format for anyone who clones the repository: copy it to `.env` and add a key.

## Dependencies

| Package | Use |
|---|---|
| sentence-transformers | Embedding model |
| faiss-cpu | Vector index and similarity search |
| groq | Groq API client for answer generation |
| python-dotenv | Loads the API key from `.env` |
| pypdf | Reading PDF documents |
| numpy | Vector handling |

## Running

```bash
python main.py --demo                 # runs every stage and answers 5 sample questions
python main.py --build                # rebuild the index after changing data/
python main.py --ask "How many sick leave days do employees get?"
python main.py --ask "What is the overtime rate on public holidays?" --show-prompt
python main.py --chat                 # interactive mode
python main.py --ask "..." --top-k 5  # retrieve more chunks
```

The demo prints the documents loaded, number of chunks, vector dimension, an example chunk, the retrieved chunks with similarity scores, the full augmented prompt for the first question, the answer and its sources. The last demo question is not covered by the handbook, so it shows how the system responds when the answer is not in the documents.

## Project structure

```
naive-rag/
├── data/                 handbook documents
├── src/
│   ├── loader.py         loading and cleaning
│   ├── chunker.py        section-aware chunking with overlap
│   ├── embedder.py       sentence-transformers wrapper
│   ├── vector_store.py   FAISS index, save and load
│   ├── generator.py      prompt template and Groq client
│   └── pipeline.py       NaiveRAG class
├── main.py               command-line interface
├── .env.example          template for the API key
└── requirements.txt
```

## Limitations of Naive RAG

- The raw question is used for search, so vague or badly worded questions can retrieve the wrong chunks.
- All top-k chunks are sent to the model, even low-relevance ones, which can add noise.
- Pure vector search can miss exact terms such as codes or IDs. The companion Hybrid RAG repository addresses this by adding BM25 keyword search.
