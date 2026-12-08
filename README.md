# Sourcebound: Hybrid RAG Document Intelligence

A PDF question answering application with PostgreSQL vector and full-text retrieval, Reciprocal Rank Fusion (RRF), page citations, Redis rate limiting and exact query caching. Built with FastAPI and React without an orchestration framework.

## What works

- Upload text-based PDFs up to 5 MB. PyMuPDF extracts text by page, overlapping chunks preserve local context, and Gemini creates embeddings.
- Store each chunk with its page number, pgvector embedding, and generated PostgreSQL `tsvector`. HNSW and GIN indexes support the two retrieval paths.
- Search within one selected document using vector search or hybrid RRF. The hybrid query fuses the top 20 results from each method by rank and keeps results unique to either search.
- Generate answers from the top five passages with source-number citations. Click a citation to inspect the extracted passage and page number.
- Limit requests by client IP when Redis is available. Repeated identical questions return an exact cached answer; semantically similar questions can reuse one of up to 100 recent answers per document and mode when cosine similarity reaches 0.95.
- Compare modes with the evaluation runner once you have labeled PDF questions.

## Architecture

```text
PDF → page text → overlapping chunks → Gemini embeddings → PostgreSQL
                                            ├─ pgvector HNSW
                                            └─ tsvector GIN
Question → rate limit → exact cache → query embedding → semantic cache → vector + text search
         → RRF top 5 → Gemini answer → cited answer + source excerpts
```

RRF uses `1 / (60 + rank)` for each list. Scores from cosine similarity and `ts_rank_cd` are never averaged. The document filter is applied in both retrieval branches before fusion.

## Run locally

1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`.
2. Run `docker compose up --build`.
3. Open [http://localhost:5173](http://localhost:5173). The API is at [http://localhost:8000/docs](http://localhost:8000/docs).

The first run starts an empty workspace. Upload a small, text-based PDF to begin. Scanned PDFs need OCR, which is not included. The Postgres and Redis services are local Docker containers; a hosted deployment needs managed service URLs and a separate frontend/API deployment configuration.

### Local development without Docker for the app

Start `db` and `redis` with `docker compose up db redis`. Then:

```powershell
Copy-Item .env.example .env
pip install -r backend/requirements.txt
uvicorn app.main:app --app-dir backend --reload
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

The Vite development server proxies `/api` to `localhost:8000`. For a separately hosted frontend, configure an API proxy or set `VITE_API_URL` at build time and add the frontend origin to `CORS_ORIGINS`.

## API

| Route | Purpose |
| --- | --- |
| `GET /api/health` | Database health |
| `GET /api/documents` | List documents |
| `POST /api/documents` | Upload multipart field `file` |
| `POST /api/query` | Ask `{document_id, question, mode}`; mode is `hybrid` or `vector` |
| `POST /api/query/stream` | Sends one SSE `result` event after completion |

## Evaluation

Copy `evals/golden_dataset.example.json` to `evals/golden_dataset.json`. Upload the reference PDFs, replace the example UUID and page/answer labels with verified values, and add at least 50 representative questions before reporting a benchmark. Run:

```powershell
python evals/run_eval.py evals/golden_dataset.json
```

The current runner measures **citation page hit rate** and client-side p95 latency. It does not claim Recall@5 or faithfulness. A rigorous extension should expose retrieved top-five pages separately, label answer claims, avoid warming one mode's cache with the other, and report confidence intervals. No benchmark numbers are published until they are measured against an actual corpus.

## Current limits

- Page citations point to extracted chunks; they do not independently prove every claim in generated text. Verify important answers against the source passage.
- Semantic caching uses a bounded Redis scan and is intended for a small demo. A larger corpus needs an indexed vector cache. Similar questions may have different intent despite high embedding similarity, so verify cached answers against their citations.
- The SSE endpoint returns one completed event; token-by-token streaming is not yet implemented.
- There is no login or tenant isolation. Deploy as a private or controlled demo until authentication and document ownership are added.
- A PDF with many chunks can take time to embed because uploads process chunks sequentially. The UI shows an indexing state but no numeric progress.
- The app is not deployed by this repository alone. Configure hosted PostgreSQL with `vector`, Redis, the API key, and CORS before publishing.

## Environment

See `.env.example` for all settings. Keep the API key server-side and never commit `.env`.
