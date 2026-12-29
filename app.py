import os
from pathlib import Path
import numpy as np
import faiss
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from openai import OpenAI

DOC_DIR = Path("knowledge")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

embedder = SentenceTransformer(MODEL_NAME)
client = OpenAI()
app = FastAPI(title="Grounded RAG Assistant")


def load_chunks():
    chunks = []
    for path in DOC_DIR.glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        # Simple paragraph chunking; use overlap for larger production docs.
        chunks.extend([p.strip() for p in text.split("\n\n") if p.strip()])
    return chunks


CHUNKS = load_chunks()
if not CHUNKS:
    raise RuntimeError("Add at least one .txt file to knowledge/")

VECTORS = embedder.encode(CHUNKS, normalize_embeddings=True)
VECTORS = np.asarray(VECTORS, dtype="float32")
INDEX = faiss.IndexFlatIP(VECTORS.shape[1])
INDEX.add(VECTORS)


def retrieve(question, k=3):
    q = embedder.encode([question], normalize_embeddings=True)
    scores, ids = INDEX.search(np.asarray(q, dtype="float32"), min(k, len(CHUNKS)))
    return [(CHUNKS[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=1500)


@app.post("/query")
def query(body: Query):
    matches = retrieve(body.question)
    context = "\n\n".join(
        f"[Source {i+1}] {text}" for i, (text, _) in enumerate(matches)
    )
    prompt = f"""
Answer the question using only the supplied context.
If the context does not contain the answer, say:
"I cannot find that information in the approved documents."
Do not use outside knowledge. Refer to source labels when possible.

CONTEXT:
{context}

QUESTION:
{body.question}
"""
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return {
        "answer": response.choices[0].message.content,
        "retrieved_sources": [x[0] for x in matches],
    }
