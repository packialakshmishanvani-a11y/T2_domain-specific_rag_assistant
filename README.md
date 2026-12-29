# T2 — Domain-Specific RAG Assistant

**MEGSYRA | Domain:** AI/ML & Generative AI | **Domain ID:** 26T-M2-AIML

## Aim
Create a retrieval-augmented generation (RAG) assistant that retrieves relevant passages from approved documents in `knowledge/` and uses them as the only answer context.

## Architecture
`Documents → chunks → embeddings → FAISS. Question → retrieval → context-constrained LLM → answer and source passages`

## Project Structure
```text
.
├── app.py
├── knowledge/
│   └── handbook.txt
├── requirements.txt
├── .env.example
├── .gitignore
└── T2_domain-specific_rag_assistant.pdf
```

## Setup & Run
```bash
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
# Set OPENAI_API_KEY in your environment, and add approved .txt files to knowledge/
uvicorn app:app --reload
```
Test `POST /query` with:
```json
{"question": "What should a project report include?"}
```

## Expected Results
- Questions covered by `knowledge/` retrieve the relevant paragraph and return a grounded answer.
- Unrelated questions produce: `"I cannot find that information in the approved documents."`
- Retrieved source passages are returned for verification.
