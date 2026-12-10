# Night Watch — Real-Time Fraud Rule Engine

**RUET CSE Fest 2K27 AI Hackathon — Mission 01 (Online Preliminary)**

Night Watch is a deterministic, low-latency FastAPI HTTP service that evaluates banking event streams against live spoken-English fraud rulesets, enforcing exact ledger mechanics, out-of-order recovery, idempotency, and per-session isolation.

## Tech Stack

- **Language & Runtime:** Python 3 (Native Python runtime on Render)
- **Web Framework:** FastAPI + Uvicorn (ASGI)
- **Concurrency & State:** In-memory per-`session_id` state protected by `asyncio.Lock`, out-of-order `pending` buffers, `asyncio.Future` waiters, and `gap_timeout_ms` timers
- **Rule Compilation:** 100% deterministic English-to-AST compiler (`compiler.py`) built around the published wording conventions (`Rule Language §1.7`) and closed Keyword Table (`§2`) — compiles rulesets in `<1 ms` with zero external LLM API latency or rate-limit risk

## Architecture

| File | Responsibility |
| --- | --- |
| `main.py` | FastAPI endpoints (`GET /health`, `POST /decide`), raw JSON error handling (`400 MALFORMED_JSON`), `SessionController` for per-session locking, idempotency, out-of-order buffering, `gap_timeout_ms` recovery, and `409 STALE_SEQ` / `PAYLOAD_MISMATCH`. |
| `compiler.py` | Deterministic English rule compiler: literal & parenthetical masking, outcome extraction (`APPROVE`/`HOLD`/`DECLINE`, reason codes, `freeze`, `stop`), recursive-descent AST builder (`all`/`any`/`not`/leaf), and keyword matcher across all 36 event fields, 8 built-in facts, and 49 history features. |
| `engine.py` | Strict schema validation (`400` codes), strict JSON typing & missing-fact semantics (`bool != int`, Unicode NFC case-insensitive `contains_any`), built-in facts & windowed/latest feature computation, 7-step money decision pipeline (money-in, freeze, funds, rule engine, Dhaka-hour hold capacity, permanent freeze, apply & store), and `ANALYST_VERDICT` processing. |
| `tests.py` | Automated test suite verifying exact replay of `Night_Watch_Night_0.json` (including the `[4, 3]` OOO wave and `RULES_UPDATE`) and all 9 scoring dimensions. |

## Local Setup & Testing

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run the full test suite (Night 0 + all 9 scoring dimensions):
python tests.py

# Run locally:
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Render Deployment

- **Service Type:** Web Service (Native Python runtime)
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/health` (returns `200 {"status": "ok"}`)

## Open-Source Libraries & Credits

- **Python 3** — Core runtime and standard library (`asyncio`, `json`, `re`, `unicodedata`, `datetime`, `dataclasses`)
- **FastAPI** — Web framework and ASGI routing (`https://fastapi.tiangolo.com/`)
- **Starlette** — Underlying ASGI toolkit used by FastAPI (`https://www.starlette.io/`)
- **Uvicorn** — Lightning-fast ASGI server (`https://www.uvicorn.org/`)
- **Pydantic** — Data validation dependency bundled with FastAPI (`https://docs.pydantic.dev/`)
- **Render** — Cloud hosting for the live HTTPS web service (`https://render.com/`)
- **cron-job.org** — Scheduled `GET /health` keep-alive monitor (`https://cron-job.org/`)

## AI Tools Used

- **Google Antigravity** (using **Google Gemini** and **Anthropic Claude** models) — Used during the build window for architecture design, deterministic rule compiler and engine implementation, specification auditing, edge-case hardening, and automated test generation.
- **Runtime Note:** No external AI or LLM APIs are called at runtime; all rule compilation and evaluation run locally in deterministic Python.
