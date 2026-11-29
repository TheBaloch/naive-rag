# Naive RAG

A basic retrieval-augmented generation (RAG) setup that answers questions about an employee handbook. It's the simplest version of RAG. The question is embedded, the closest chunks are pulled from a FAISS index, and those chunks are passed to an LLM (through the Groq API) along with the question.

Made for Assignment 2 of Tools and Techniques for Data Science.

## How it works

1. **Loading:** `src/loader.py` reads every `.txt`, `.md` or `.pdf` file in `data/` and cleans up the whitespace.
2. **Chunking:** `src/chunker.py` splits each document into sections (heading + paragraph) and packs them into chunks of up to about 120 words. The last sentence of each chunk is repeated at the start of the next one as overlap. The document title is added to every chunk so it keeps its context.
3. **Embedding and indexing:** the chunks are embedded with `all-MiniLM-L6-v2` from sentence-transformers and stored in a FAISS inner-product index. The vectors are normalised, so the inner product is the same as cosine similarity. The index is saved in `index/`.
4. **Retrieval:** the question is embedded with the same model and the top 3 chunks are returned.
5. **Generation:** the chunks and the question go into a prompt that tells the model to answer only from the context and to say so if the answer isn't there. The answer comes from `openai/gpt-oss-20b` on Groq.

There is no query rewriting or reranking. That's what makes it "naive".

## Data

`data/` has six policy documents for a made-up company, Horizon Textiles Ltd.: leave, working hours, travel and expenses, IT security, health and safety, and performance reviews. You can drop your own files in there and run `--build` again.

## Setup

```
git clone https://github.com/thebaloch/naive-rag.git
cd naive-rag
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and put your Groq API key in it (you can get one free at console.groq.com):

```
GROQ_API_KEY=...
GROQ_MODEL=openai/gpt-oss-20b
```

Dependencies: sentence-transformers, faiss-cpu, groq, python-dotenv, pypdf, numpy.

## Running

```
python main.py --demo                     # build the index and run 5 sample questions
python main.py --ask "How many sick leave days do we get?"
python main.py --ask "..." --show-prompt  # also print the full prompt
python main.py --build                    # rebuild the index after changing data/
python main.py                            # ask questions interactively
```

The demo prints how many documents and chunks were created, the retrieved chunks with their similarity scores, the full prompt for the first question, and each answer. The last sample question isn't covered by the handbook, to check that the model says it can't find the answer instead of making something up.

## Limitations

- The question is used for search exactly as typed, so a badly worded question can pull the wrong chunks.
- All top-k chunks go to the model, even weak matches.
- Vector search isn't great with exact codes or IDs. The hybrid-rag repo adds BM25 keyword search to deal with this.
