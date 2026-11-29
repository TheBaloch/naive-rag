import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

NOT_FOUND = "I could not find this in the documents."

PROMPT_TEMPLATE = """Answer the question using only the context below.
If the answer is not in the context, reply exactly: "{not_found}"
Keep the answer short and mention the source file in square brackets.

Context:
{context}

Question: {question}
Answer:"""


def build_context(chunks):
    return "\n\n".join(f"[{c['source']}] {c['text']}" for c in chunks)


def build_prompt(question, chunks):
    return PROMPT_TEMPLATE.format(not_found=NOT_FOUND, context=build_context(chunks), question=question)


class Generator:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key == "your_groq_api_key_here":
            raise RuntimeError("GROQ_API_KEY is missing. Put your key in the .env file.")
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
        self.client = Groq(api_key=api_key)
        self.backend = f"Groq API ({self.model})"

    def generate(self, prompt, max_tokens=1024):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()
