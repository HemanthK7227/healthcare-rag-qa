# Healthcare Policy Q&A RAG System

> A production-grade Retrieval-Augmented Generation (RAG) pipeline that answers natural language questions over healthcare policy documents, clinical guidelines, and prior authorization PDFs — with source citations and medical guardrails.

Built by **Hemanth Kumar** | Machine Learning Engineer

---

## Overview

This system allows healthcare staff and patients to ask plain-English questions like:

- *"What is the prior authorization process for MRI scans?"*
- *"Does my plan cover out-of-network specialist visits?"*
- *"What are the step-therapy requirements for biologics?"*

The pipeline retrieves the most relevant policy chunks from a vector store, passes them as context to an LLM, and returns a cited, grounded answer — never hallucinating medical advice.

---

## Architecture

```
User Query
    │
    ▼
FastAPI Endpoint (/ask)
    │
    ▼
Query Embedding (OpenAI / HuggingFace)
    │
    ▼
FAISS Vector Store (semantic search, top-k chunks)
    │
    ▼
Guardrails Check (block harmful/out-of-scope queries)
    │
    ▼
LLM (GPT-4o / Claude) with retrieved context
    │
    ▼
Response + Source Citations
```

---

## Folder Structure

```
healthcare-rag-qa/
│
├── app/
│   ├── main.py                    # FastAPI app entry point
│   ├── api/
│   │   ├── routes.py              # /ask, /ingest, /health endpoints
│   │   └── schemas.py             # Pydantic request/response models
│   ├── core/
│   │   ├── config.py              # Settings via pydantic-settings (.env)
│   │   └── logging.py             # Structured logging setup
│   ├── models/
│   │   └── embeddings.py          # Embedding model wrapper (OpenAI / HF)
│   ├── services/
│   │   ├── document_loader.py     # PDF ingestion via PyMuPDF
│   │   ├── vector_store.py        # FAISS index — build, save, load, query
│   │   ├── rag_pipeline.py        # End-to-end RAG chain (LangChain)
│   │   └── guardrails.py          # Input/output safety checks
│   └── utils/
│       ├── chunker.py             # Recursive text splitter with overlap
│       └── citation.py            # Format source metadata into citations
│
├── data/
│   ├── raw/                       # Drop raw PDFs here (gitignored)
│   └── processed/                 # Chunked JSON + FAISS index files
│
├── scripts/
│   ├── ingest_documents.py        # CLI: ingest all PDFs into vector store
│   └── evaluate_retrieval.py      # Evaluate MRR, Hit@K on test queries
│
├── tests/
│   ├── unit/
│   │   ├── test_chunker.py
│   │   └── test_guardrails.py
│   └── integration/
│       └── test_rag_pipeline.py
│
├── notebooks/
│   └── exploration.ipynb          # Prototyping and chunk quality analysis
│
├── docs/
│   └── architecture.md
│
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Tech Stack

| Layer | Tool |
|---|---|
| LLM | OpenAI GPT-4o / Anthropic Claude |
| Embeddings | text-embedding-3-small (OpenAI) |
| Vector Store | FAISS (local) / Pinecone (cloud) |
| RAG Framework | LangChain |
| PDF Parsing | PyMuPDF (fitz) |
| API | FastAPI + Uvicorn |
| Cloud Storage | AWS S3 |
| Infra | Docker + Docker Compose |
| Experiment Tracking | MLflow |
| Testing | Pytest |

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/hemanthkumar/healthcare-rag-qa.git
cd healthcare-rag-qa
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in your API keys in .env
```

### 3. Ingest documents

```bash
# Drop your PDFs into data/raw/
python scripts/ingest_documents.py --input data/raw/ --output data/processed/
```

### 4. Run the API

```bash
uvicorn app.main:app --reload --port 8000
```

### 5. Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the prior authorization process for MRI scans?"}'
```

Response:
```json
{
  "answer": "Prior authorization for MRI scans requires a physician referral...",
  "sources": [
    {"document": "cigna_policy_2024.pdf", "page": 12, "section": "Imaging Services"},
    {"document": "clinical_guidelines_radiology.pdf", "page": 3}
  ],
  "confidence": 0.91
}
```

### 6. Run with Docker

```bash
docker-compose up --build
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | /ask | Submit a natural language query |
| POST | /ingest | Upload and index a new PDF |
| GET | /health | Health check |
| GET | /docs | Swagger UI (auto-generated) |

---

## Key Implementation Details

### Chunking Strategy
Documents split using RecursiveCharacterTextSplitter:
- chunk_size = 512 tokens
- chunk_overlap = 64 tokens
- Section headers preserved as metadata

### Guardrails
- Input: blocks queries requesting diagnoses, prescriptions, or legal advice
- Output: strips content that claims to diagnose or prescribe
- Lightweight classifier + rule-based filter

### Citation Format
Every answer includes source document name, page number, section heading, and similarity score of retrieved chunk.

### Retrieval Evaluation
Run scripts/evaluate_retrieval.py to compute MRR, Hit@3, Hit@5, and Faithfulness score.

---

## Environment Variables

```env
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_S3_BUCKET=healthcare-rag-docs
FAISS_INDEX_PATH=data/processed/faiss_index
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o
TOP_K_CHUNKS=5
CHUNK_SIZE=512
CHUNK_OVERLAP=64
```

---

## Roadmap

- [ ] Add Pinecone for cloud-scale retrieval
- [ ] AWS Lambda for serverless ingestion triggers
- [ ] Streaming responses via FastAPI StreamingResponse
- [ ] Fine-tune embedding model on healthcare corpus
- [ ] RAGAS evaluation framework integration
- [ ] Multi-modal support for tables and charts in PDFs

---

## License

MIT License

---

*Built to demonstrate production-grade RAG engineering for healthcare enterprise systems.*
