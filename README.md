# KnowledgeHub AI

Enterprise document intelligence: upload company documents, ask natural-language questions across them, and get answers that are grounded in retrieved evidence, cited to the exact source chunk, or declined when the documents do not contain the answer.

## Features
<img width="959" height="436" alt="Screenshot 2026-12-29 004102" src="https://github.com/user-attachments/assets/c79dd19a-a3e8-411e-a5b7-9c4f0cb5ec20" />

- Upload PDF, DOCX, TXT, MD, CSV, XLSX and PPTX. File extension and real content (magic bytes) are both validated; size limit is configurable; SHA-256 hashing detects duplicates.
- Structure-aware extraction: PDF page numbers, DOCX heading hierarchy and tables, PPTX slide numbers and titles, spreadsheet sheet names / columns / rows.
- Hybrid retrieval (pgvector cosine + PostgreSQL full-text, fused with Reciprocal Rank Fusion), local reranking, relevance thresholds, duplicate removal, multi-document coverage, collection and document filters.
- Grounded generation with enforced abstention, validated citations, and follow-up question rewriting.
- Exact numeric answers for spreadsheets: totals, averages, maximum, minimum and counts are computed in Python from stored cell values, not by the LLM.
- Accounts with sign-in / sign-out. Passwords are hashed with scrypt, sessions are server-side and revoked on sign-out, repeated failed logins are throttled. Documents, conversations, statistics and search results are private to each user.
- Light by default; switches to dark automatically when the laptop or phone is in dark mode. Mobile-friendly layout (phone, tablet, desktop).
- Persistent documents, embeddings, conversations and sources (PostgreSQL + Docker volumes).
- Three optional MCP tools (web search, webpage extraction, documentation research), always explicitly chosen by the user and always labelled as external.
- Streamlit UI (Python and CSS only, no JavaScript): dashboard, assistant, documents, collections, history, settings.

## Architecture

```
Streamlit  --HTTP-->  FastAPI  --+-- Document services (extract, chunk, embed, store)
                                 +-- LangGraph RAG pipeline -- PostgreSQL + pgvector
                                 +-- MCP client --stdio--> MCP server --> Tavily / Firecrawl
```

Modular monolith. The UI contains no business logic. Every document and conversation belongs to a user (`owner_id`); the backend checks ownership on every request and returns 404 for other users' records. Collections are shared labels; their document counts are per user.

## RAG workflow

`question_input -> conversation_context -> query_processing -> retrieval -> reranking -> evidence_validation -> answer_generation -> citation_validation -> final_response`

- Evidence validation routes to **abstain** when nothing passes the thresholds (the LLM is not called).
- Entering with an explicit external tool choice routes to `external_research` instead; external results never enter document-grounded answers.
- The model never writes citations. It emits markers such as `[S1]`; the backend renders `[Document | Page | Section]` from stored chunk metadata. Unknown markers or hand-written citations cause the answer to be rejected. Missing page metadata is shown as `n/a`, never invented.
- Unavailable answers return exactly: `I don't have that information. It is not mentioned in your uploaded documents.`
- Document text is delimited as untrusted data in the prompt. Only a structured request field can trigger an MCP tool, so text inside documents cannot.

## MCP tools

Run over the real MCP protocol (stdio) using the Python SDK (`mcp>=1.2,<2`; version 2 renamed core APIs). Credentials come from environment variables; without them the tools report a clear error and nothing is fabricated.

| Tool | Provider | Notes |
|---|---|---|
| `web_search_tool` | Tavily (`TAVILY_API_KEY`) | titles, URLs, snippets |
| `extract_webpage_tool` | Firecrawl (`FIRECRAWL_API_KEY`) | public http(s) only; localhost, private, link-local, metadata and internal hostnames are refused, including DNS names resolving to private addresses |
| `doc_research_tool` | Tavily (`TAVILY_API_KEY`) | documentation-oriented query, optional domain filter, titles and URLs only. Shares a provider with web search; it is a differently-scoped tool, not a separate data source |

## Quick start (Docker)

```bash
cp .env.example .env        # set OPENAI_API_KEY and change POSTGRES_PASSWORD
docker compose up --build
```

- UI: http://localhost:8501
- API / Swagger UI: http://localhost:8000/docs

Migrations run automatically on backend start. Data persists in the `pgdata` and `uploads` volumes.

## API

`POST /api/documents/upload` | `GET /api/documents` | `GET /api/documents/{id}` | `DELETE /api/documents/{id}` | `POST /api/chat` | `GET /api/conversations` | `GET /api/conversations/{id}` | `DELETE /api/conversations/{id}` | `GET /api/collections` | `POST /api/collections` | `GET /api/health` | `GET /api/stats`

Authentication: `POST /api/auth/register` | `POST /api/auth/login` | `POST /api/auth/logout` | `GET /api/auth/me`. Send `Authorization: Bearer <token>` on every endpoint except `/api/health` and login/register. In Swagger UI, call login first and paste the token into Authorize.

Additional: `GET /api/documents/{id}/file` (open original), `PATCH /api/documents/{id}/collection`.

## Configuration

See `.env.example`. Key retrieval settings: `TOP_K`, `CANDIDATE_K`, `SIMILARITY_THRESHOLD`, `RERANK_THRESHOLD`. The upload limit shown in the UI is set in `frontend/.streamlit/config.toml` (`maxUploadSize`); keep it equal to `MAX_UPLOAD_SIZE_MB`. `USE_CROSS_ENCODER=true` enables an optional cross-encoder reranker (requires `pip install sentence-transformers`). `ALLOW_REGISTRATION` and `SESSION_DAYS` control accounts.

## Tests

Requires PostgreSQL with pgvector (set `TEST_DATABASE_URL`, default `localhost:5433/knowledgehub_test`).

```bash
cd backend && pip install -r requirements.txt && python -m pytest
```

Real in tests: PostgreSQL + pgvector, migrations, extraction, chunking, retrieval, reranking, citation logic, the LangGraph pipeline, the FastAPI app and the MCP stdio protocol. Test doubles: OpenAI embeddings (deterministic hashed bag-of-words vectors), OpenAI chat output (scripted), and Tavily/Firecrawl HTTP responses. **These tests verify the system's guardrails and plumbing; they do not measure real answer quality.**

## Evaluation

```bash
cd backend && python -m app.services.evaluation_service   # needs OPENAI_API_KEY
```

Runs `evaluations/dataset/questions.json` (available, unavailable, multi-document, numeric, table, page-citation, follow-up and prompt-injection cases) through the real pipeline and writes metrics to `evaluations/results/`: retrieval precision/recall, context relevance, faithfulness (numeric-support proxy), answer relevance, citation correctness, abstention correctness.

## Known limitations

- No OCR: scanned or image-only PDFs are rejected with a clear message.
- Sign-in lasts until the browser tab is refreshed or closed (the token lives in Streamlit session state; keeping it across refreshes would need cookies, which Streamlit cannot set without JavaScript). Server-side sessions otherwise last `SESSION_DAYS`.
- No password reset, email verification or roles. Set `ALLOW_REGISTRATION=false` after creating accounts to close sign-up.
- Documents uploaded before accounts were added have no owner and are not visible to any user.
- Login throttling is in memory and per backend process.
- Answer streaming is not implemented; responses arrive when complete.
- Aggregate detection for spreadsheets is keyword based and needs a column name to appear in the question.
- Faithfulness is a proxy and cannot detect every unsupported paraphrase; the small evaluation set is indicative only.
- Full-text search uses English stemming.

## Screenshots
<img width="959" height="434" alt="Screenshot 2026-12-29 004145" src="https://github.com/user-attachments/assets/b4b2af4c-ad35-4d90-873b-1a4ad9b35470" />

<img width="734" height="428" alt="Screenshot 2026-12-29 004353" src="https://github.com/user-attachments/assets/2be9451b-b698-45d8-85a2-db5045967b31" />


#
