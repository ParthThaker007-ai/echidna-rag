# Agentic RAG API

A retrieve -> generate -> validate -> retry agent, built with Groq, ChromaDB,
sentence-transformers, LangGraph, and FastAPI.

## Setup

1. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill in real values:
   ```
   copy .env.example .env
   ```
   At minimum, set `GROQ_API_KEY`, `API_KEYS`, and `REDIS_HOST`/`REDIS_PORT`/`REDIS_PASSWORD`
   (free tier at redis.io/try-free). If Redis fields are left blank, caching is
   automatically disabled and the app still runs normally - it just won't cache.

4. Ingest one or more documents into the vector store (.txt, .md, or .pdf):
   ```
   python ingest.py sample.txt
   python ingest.py sample.txt report.pdf other.pdf
   ```

5. Run the server:
   ```
   uvicorn main:app --reload
   ```

6. Open `http://127.0.0.1:8000/docs`, click the lock icon, paste one of your
   `API_KEYS` values, and try the `/query` endpoint (non-streaming, full
   validation + retry) or `/query/stream` (token-by-token SSE, validated
   once at the end - test this one with curl or a real client, not the
   /docs UI, since /docs doesn't render SSE streams).

   Example curl for streaming:
   ```
   curl -N -X POST http://127.0.0.1:8000/query/stream \
     -H "X-API-Key: your-key" \
     -H "Content-Type: application/json" \
     -d "{\"query\": \"your question\", \"n_results\": 2}"
   ```

## Files

- `config.py` - typed settings loaded from `.env`
- `schemas.py` - request/response validation models, including structured `Citation`
- `auth.py` - API key authentication dependency
- `agent.py` - the LangGraph agent: retrieve -> rerank -> generate -> validate -> retry,
  plus reusable methods (`retrieve_and_rerank`, `generate_stream`, `validate`) shared
  with the streaming endpoint
- `main.py` - the FastAPI app: `/health`, `/query`, `/query/stream`, plus
  `/documents` (upload/list/delete)
- `ingestion.py` - shared chunking/upsert logic used by both `ingest.py` (CLI)
  and the `/documents` upload endpoint
- `index.html` - standalone chat console UI with a live pipeline trace and a
  document upload/list/delete panel
- `config.local.js` (gitignored) / `config.local.example.js` - local-only
  API key pre-fill for the UI
- `cache.py` - Redis-backed cache-aside layer: checks for a cached answer
  before running the full pipeline, stores validated answers after
- `Dockerfile` - production image build (bakes in ML models, non-root user, health check)
- `k8s/` - Kubernetes manifests: ConfigMap, PVC, Deployment, Service, and a secret template (reference only)
- `render.yaml` - Render Blueprint for free-tier deployment
- `kafka_producer.py` - fire-and-forget event publisher (audit log + validation-failed events)
- `consumer.py` - standalone process that consumes those events; run separately alongside the server
- `docker-compose.yml` - single-node local Kafka broker (KRaft mode)
- `ingest.py` - CLI wrapper around `ingestion.py` for bulk/local file ingestion
- `tests/` - unit tests for cache keys, auth, and ingestion (run via `pytest tests/`)
- `.github/workflows/ci.yml` - test-then-build-and-push pipeline

## How retrieval works now

1. Vector search pulls a wide candidate pool (`n_results * retrieval_candidates_multiplier`)
   using fast embedding similarity.
2. A cross-encoder reranker (`rerank_model` in config) rescores that pool directly
   against the query - more accurate than embedding similarity alone, but too slow
   to run over the whole collection, hence the two-stage design.
3. The top `n_results` reranked chunks are what actually go to the LLM.

## Kubernetes deployment (local, via Docker Desktop)

Prerequisite: enable Kubernetes in Docker Desktop settings, confirm with
`kubectl version`.

1. **Build the image** (this also bakes in the ML models, so container
   startup doesn't need network access):
   ```
   docker build -t echidna-rag:latest .
   ```

2. **Create the Secret imperatively** (never commit real secrets to a YAML
   file - see `k8s/secret-template.yaml` for what keys it needs):
   ```
   kubectl create secret generic echidna-secrets ^
     --from-literal=GROQ_API_KEY=your_groq_key ^
     --from-literal=API_KEYS=your_api_key ^
     --from-literal=REDIS_HOST=your_upstash_host ^
     --from-literal=REDIS_PASSWORD=your_upstash_password
   ```
   (Windows cmd/PowerShell line-continuation is `^`; if that gives you
   trouble, just put the whole command on one line.)

3. **Apply the rest of the manifests:**
   ```
   kubectl apply -f k8s/configmap.yaml
   kubectl apply -f k8s/pvc.yaml
   kubectl apply -f k8s/deployment.yaml
   kubectl apply -f k8s/service.yaml
   ```

4. **Check status:**
   ```
   kubectl get pods
   kubectl get pods -w        # watch it move from Pending -> Running
   kubectl logs -f <pod-name> # see the actual app logs (agent loading, etc.)
   ```

5. **Once the pod is `Running` and `1/1 Ready`**, the API is reachable at
   `http://localhost:8000` (Docker Desktop maps the LoadBalancer Service
   straight to localhost). Try `http://localhost:8000/docs`.

6. **Ingest documents into the cluster's ChromaDB** (it's a fresh, empty
   volume - your local `chroma_data` from before isn't automatically
   copied in):
   ```
   kubectl exec -it <pod-name> -- python ingest.py sample.txt
   ```
   (You'll need to `kubectl cp sample.txt <pod-name>:/app/sample.txt`
   first if the file isn't already baked into the image.)

7. **To update the running app after a code change:**
   ```
   docker build -t echidna-rag:latest .
   kubectl rollout restart deployment/echidna-rag
   ```

8. **To tear it all down:**
   ```
   kubectl delete -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/pvc.yaml -f k8s/configmap.yaml
   kubectl delete secret echidna-secrets
   ```

Notes specific to this local setup:
- Kafka is NOT deployed inside this Kubernetes cluster - it's still running
  via `docker-compose` directly on your machine. The `KAFKA_BOOTSTRAP_SERVERS`
  ConfigMap value uses `host.docker.internal`, which is how a pod reaches
  services on your host machine. A real cloud cluster would run Kafka as
  its own set of pods/StatefulSet, or point at a managed Kafka service.
- `replicas: 1` in the Deployment is intentional, not a limitation you need
  to "fix" - see the comment in `k8s/pvc.yaml` for why scaling this further
  needs a shared or external vector store first.

## Document management API

- `POST /documents` - upload a .txt/.md/.pdf file (multipart form, field name `file`), max 10MB
- `GET /documents` - list ingested sources and their chunk counts
- `DELETE /documents/{source}` - remove all chunks for a given filename

All three require the `X-API-Key` header, same as `/query`. The UI (`index.html`)
has a documents panel (upload button + chip list with delete) wired to these
already.

## CI/CD (GitHub Actions)

`.github/workflows/ci.yml` runs on every push/PR:
1. Installs `requirements-dev.txt` and runs `pytest tests/` - unit tests for
   cache key generation, auth, and ingestion logic (no real API keys or
   network calls needed, see `tests/conftest.py`).
2. On pushes to `main` only (not PRs from forks), builds the Docker image and
   pushes it to GitHub Container Registry (`ghcr.io/<owner>/<repo>:latest`),
   using the automatically-provided `GITHUB_TOKEN` - no extra secrets needed
   for a public repo.

**To set this up:**
1. Create a new GitHub repo, push this project to it (make sure `.env` and
   `config.local.js` are NOT committed - check `.gitignore` first).
2. That's it - Actions runs automatically on push. Check the "Actions" tab
   on GitHub to watch it run.
3. After the first successful push to `main`, your image is publicly
   available at `ghcr.io/<your-username>/<repo-name>:latest` (make the
   package public in its GitHub settings if you want to `docker pull` it
   without authenticating).

## Deploying for free (Render.com)

Render's free web service tier requires no credit card, but has two real
constraints worth knowing before you deploy:
- **No persistent disk** on the free tier - `chroma_data` is wiped on every
  restart/spin-down. The app handles this automatically: put your documents
  in a `seed_docs/` folder (create it, copy `sample.txt` in, commit it) and
  the app re-ingests them on startup if the collection comes up empty (see
  the seed-on-startup logic in `main.py`'s `lifespan`).
- **Kafka isn't reachable** from Render (no broker running there). This is
  fine - `kafka_producer.py` already fails soft when it can't connect, so
  the app just runs without audit-log publishing. No crash, no code change
  needed.

**Steps:**
1. Push this repo to GitHub (see CI/CD section above).
2. Go to [render.com](https://render.com), sign up (no card), "New +" ->
   "Blueprint", connect your GitHub repo. Render will detect `render.yaml`
   automatically.
3. Render will prompt you to fill in the `sync: false` env vars
   (`GROQ_API_KEY`, `API_KEYS`, `REDIS_HOST`, `REDIS_PASSWORD`) - paste your
   real values there, directly in Render's dashboard (never in a committed
   file).
4. Deploy. First build takes a while (ML models bake in during the Docker
   build, same as local). Once live, Render gives you a public URL like
   `https://echidna-rag.onrender.com`.
5. Point `index.html`'s "API base" setting (or `config.local.js`) at that
   URL instead of `http://localhost:8000` to use the UI against your
   deployed instance.
6. Remember: free instances spin down after 15 minutes of inactivity and
   take ~30-60s to wake on the next request - expected, not a bug.

## Notes

- Never commit `.env` or `config.local.js` - both are already in `.gitignore`.
- `chroma_data/` is generated locally by ChromaDB and also gitignored.
- Kubernetes and Render are two separate deployment targets documented above -
  use whichever fits what you're doing (local K8s for learning the concepts,
  Render for a shareable public URL).
