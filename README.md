# AI Grading Platform

Production-oriented assessment grading platform built with FastAPI, PostgreSQL, SQLAlchemy async, Alembic, React/Vite, PaddleOCR, and an LLM provider.

The app does not ship demo questions or fallback sample grading. If OCR or the LLM is unavailable, API calls fail clearly so a teacher can retry after fixing infrastructure.

## Architecture

- `backend/app/api` - async FastAPI routes
- `backend/app/ocr` - PaddleOCR/PDF/DOCX extraction
- `backend/app/llm` - JSON-only LLM client and prompts
- `backend/app/grading` - answer matching and grading helpers
- `backend/app/services` - workflow orchestration
- `backend/app/models` - SQLAlchemy ORM tables
- `backend/alembic` - PostgreSQL migrations
- `frontend/src` - React + TypeScript UI

## Backend Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # create if missing
alembic upgrade head
uvicorn app.main:app --reload
```

Important environment variables:

```bash
DATABASE_URL=postgresql+asyncpg://grader:grader@localhost:5432/ai_grading
LLM_PROVIDER=ollama
OLLAMA_HOST=http://192.168.1.82:11436
OLLAMA_MODEL=qwen2.5:3b
LLM_TIMEOUT_SECONDS=300
OCR_CONFIDENCE_THRESHOLD=0.75
```

For OpenAI-compatible operation:

```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4.1-mini
```

## API

- `POST /assessment/upload`
- `POST /assessment/extract`
- `POST /assessment/generate-rubrics`
- `POST /submission/upload`
- `POST /submission/{id}/extract-answers`
- `POST /submission/grade`
- `GET /assessment/{id}`
- `GET /submission/{id}`
- `GET /analytics`

Teacher review helpers:

- `PUT /assessment/{id}/questions`
- `GET /assessment/{id}/rubrics`
- `PUT /rubric/{id}`
- `PUT /grade/{id}/override`
- `POST /submission/{id}/approve`
- `GET /feedback`

The same routes are also mounted under `/api` for compatibility.

## Frontend Setup

Start the backend first from the `backend` directory:

```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload
```

Then start the frontend from the `frontend` directory:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173/`. Do not open `frontend/index.html` directly; the React app needs the Vite dev server so `/api` requests are proxied to the FastAPI backend on port `8000`.

## Tests

```bash
cd backend
python -m pytest

cd ../frontend
npm run build
```
