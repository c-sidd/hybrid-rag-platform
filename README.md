# Sourcebound — Hybrid RAG Document Intelligence

[Live demo](https://sourcebound-demo.vercel.app) · [GitHub](https://github.com/c-sidd/hybrid-rag-platform) · [API health](https://sourcebound-api.vercel.app/api/health)

A document research workspace built with React, FastAPI, PostgreSQL (`pgvector` and `tsvector`), Redis, and direct Gemini API calls. It retrieves both semantic and exact matches, fuses ranked results with Reciprocal Rank Fusion (RRF), streams cited answers, and measures retrieval on a labeled PDF corpus.

## Demo flow

1. Open the demo workspace in one click. The public NIST CSF 2.0 and AWS Managed Services SLA samples are ready to query.
2. Pick a document and ask a question, or upload a text-based PDF. Guest sessions last 24 hours and custom uploads are visible only to their session.
3. Watch an answer stream in, then open a page badge to inspect the extracted source passage. The telemetry bar shows latency, cache status, source count, and retrieval mode.

The demo is anonymous. It does not identify a user or provide durable accounts. Important claims still need human source review.

## Quick start

Copy `.env.example` to `.env`, add your `GEMINI_API_KEY`, then start the full local stack with one command:

```powershell
docker compose up --build -d
```

Open [http://localhost:5173](http://localhost:5173). API docs are at [http://localhost:8000/docs](http://localhost:8000/docs). Keep `.env` and `.env.cloud` out of Git.

## Architecture

```text
PDF → page extraction → overlapping chunks → Gemini embeddings → PostgreSQL
                                                       ├─ HNSW vector index
                                                       └─ GIN full-text index
Question → session + IP limit → exact/semantic cache → embedding
         → vector + full-text top 20 → RRF top 5 → Gemini SSE → citations
```

Each document chunk stores its PDF page number. Both retrieval branches filter by document before fusion. RRF adds `1/(60 + rank)` from each branch; it never combines incomparable raw similarity and text-rank scores. Returned source numbers are checked against the retrieved chunks before they become clickable citations.

Redis handles local sessions, limits, and caching. When `REDIS_URL` is empty, the backend uses private PostgreSQL tables for the same functions. The cloud schema is not exposed to Supabase's Data API; `anon` and `authenticated` have no schema or table access.

## Measured retrieval results

The dataset contains **55 unique, synthetic questions** generated from two public PDFs. Every question has an expected page and an exact source quote that was checked against that page. These labels still need human review before using the numbers as a production claim.

| Mode | Recall@5 | Retrieval p95 | Gemini judged source support |
| --- | ---: | ---: | ---: |
| Vector only | 96.4% | 50.4 ms | 98.2% (54/55) |
| Hybrid RRF | 98.2% | 55.8 ms | 100% (55/55) |

Recall and latency come from `evals/retrieval_report.json` on the local PostgreSQL instance. They exclude embedding, generation, network, and cache time. Source support comes from a separate full run in `evals/faithfulness_report.json`: Gemini generated an answer for each question in each mode, then judged whether every factual claim was supported by retrieved passages. That full run used the earlier inline grounding prompt. The current version sends the same rules through Gemini's `systemInstruction`; a new full judge run completed 103 of 110 checks before Gemini returned HTTP 429, so the table's source-support figures are a baseline, not a current-version remeasurement. The current version did abstain with zero citations on an out-of-document question in a local smoke check. The judge is automated and can make mistakes; the 55 synthetic labels and answers have not been independently reviewed by humans. The two completed runs' retrieval p95 values differ slightly because they were measured at different times.

## Run locally

The project keeps a 5 MB public upload cap locally. To index a trusted larger sample from the `documents` folder without raising that cap:

```powershell
docker compose exec backend python -m app.seed /app/documents/your-document.pdf
```

The supplied AWS Well-Architected PDF is 850 pages and was not loaded into the demo; indexing it would require a substantial embedding batch and quota. The two smaller PDFs form the current sample corpus. Scanned PDFs require OCR, which is not included.

### Development without Docker for the app

Start Postgres and Redis with `docker compose up db redis`, then run `pip install -r backend/requirements.txt` and `uvicorn app.main:app --app-dir backend --reload`. In a second terminal, run `npm install` and `npm run dev` in `frontend`. Vite proxies `/api` to port 8000.

## Evaluation

The checked questions are in `evals/golden_dataset.json`. Run the retrieval comparison inside the backend container:

```powershell
docker compose exec backend python /app/evals/run_eval.py /app/evals/golden_dataset.json
```

Add `--judge` to generate answers and have Gemini judge whether every factual claim is supported by the retrieved passages. This is an automated judge, not human verification. The evaluation resolves document names to current database IDs, so it can run after seeding another database. A new corpus should have independently reviewed labels and a fresh report.

## Deployment

The live demo runs as two public Vercel projects: [`sourcebound-demo`](https://sourcebound-demo.vercel.app) for the React frontend and [`sourcebound-api`](https://sourcebound-api.vercel.app/api/health) for FastAPI. Data is stored in a Supabase PostgreSQL project in Mumbai, with two public sample PDFs and 49 indexed chunks. The API accepts 24-hour guest sessions and limits queries and PDF uploads per client IP (10 queries and 2 uploads per hour in the hosted configuration). Public access is intended for the sample-document demo; do not upload private documents to a guest workspace.

For another deployment, create separate Vercel projects with `backend` and `frontend` as their root directories. The FastAPI entry point is `backend/index.py`. Set frontend `VITE_API_URL` to the backend origin at build time. Set backend `DATABASE_URL`, `DB_SCHEMA=rag`, `GEMINI_API_KEY`, `CORS_ORIGINS` to the frontend origin, and `MAX_UPLOAD_BYTES=4000000`. Leave `REDIS_URL` unset to use the PostgreSQL session, limit, and cache fallback. Keep database and Gemini credentials in sensitive server-side environment variables. Vercel Functions cap request bodies at 4.5 MB, so the hosted upload limit is 4 MB. The private Supabase schema is in `backend/schema_supabase.sql`.

The hosted flow was checked in the browser: opening the demo listed both samples, a NIST question streamed a cited answer, and clicking a page badge opened the supporting passage. The API health, guest session, document listing, SSE events, and frontend CORS response were also checked on the public deployment.

## API

| Route | Purpose |
| --- | --- |
| `GET /api/health` | Database health |
| `POST /api/demo` | Open a 24-hour guest session |
| `GET /api/session` | Check the bearer session |
| `GET /api/documents` | List public samples and session uploads |
| `POST /api/documents` | Upload a PDF as multipart field `file` |
| `POST /api/query` | Ask with `document_id`, `question`, and `mode` (`hybrid` or `vector`) |
| `POST /api/query/stream` | SSE `delta` events, then a cited `result` event |

Send the demo token in `Authorization: Bearer <token>` for all document and query routes.

## Current limits

- The page badge opens extracted text, not the original PDF rendering. Citation presence does not guarantee every claim is supported.
- Guest sessions are anonymous and expire. Uploaded documents persist in the database after session expiry until cleaned up; account management and deletion are future work.
- Semantic caching uses a 0.93 cosine threshold. In a local smoke check, two equivalent CSF questions scored 0.934 cosine similarity and the second request hit the first answer's cache entry; an unrelated question scored 0.620. This is a small check, not a tuned paraphrase benchmark. Similar questions can still have different intent, so check the cited passages before relying on a cached answer.
- PDF extraction is text based and sequential embedding can be slow on long files. Upload progress is an activity state, not a numeric percentage.
- Fresh answers depend on the configured Gemini API quota. If the provider returns HTTP 429, the demo shows a retry-later message; existing cached answers may still work. A quota limit interrupted the full system-instruction evaluation rerun.
