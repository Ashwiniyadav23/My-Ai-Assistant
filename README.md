# My AI Assistant

## Run locally

Use Python 3.14 with the current ChromaDB dependencies:

```bash
uv venv --python 3.14 .venv-rag
uv pip install --python .venv-rag/bin/python -r requirements.txt
ollama pull llama3.2
ollama pull nomic-embed-text
ollama pull llama-guard3:1b
.venv-rag/bin/python -m flask --app app run --host 127.0.0.1 --port 5001
```

Open `http://127.0.0.1:5001`. Ollama must be running locally.

## Deploy on Render

The included `render.yaml` configures a Python web service using Gunicorn.
Connect this GitHub repository to Render and create a Blueprint from the
repository, or create a Web Service with build command
`pip install -r requirements.txt` and start command
`gunicorn app:app --bind 0.0.0.0:$PORT`. Render generates `FLASK_SECRET_KEY`
from the Blueprint configuration.

The web service needs a separately running, reachable Ollama server. Render
does not start Ollama or install the models for this app. Configure the
`OLLAMA_HOST` environment variable in Render to point to your secured Ollama
endpoint, and make sure it has `llama3.2`, `nomic-embed-text`, and
`llama-guard3:1b` available. The Ollama endpoint must allow network access from
the Render service; do not expose an unauthenticated Ollama server to the public
internet. Local Chroma and SQLite data are excluded from Git, and Render's
filesystem is temporary unless you add a persistent disk, so the knowledge
index and audit data will not persist across instance replacement by default.

## Chat with your documents

Select **Add knowledge** in AI Chat and upload searchable PDF, TXT, or Markdown
files (up to five files per upload, 2 MB per file). The assistant retrieves
relevant passages and includes the source filenames in its response. Uploaded
documents are indexed in the persistent local Chroma database at
`instance/chroma`; the original files are not retained.

The default embedding model is `nomic-embed-text`. Set `OLLAMA_EMBED_MODEL` to
use a different Ollama embedding model.

## Safety and audit events

AI Chat, Flowchart Evaluator, and Viva check text inputs and generated outputs
with the local `llama-guard3:1b` classifier. Unsafe content is blocked; if the
classifier or audit database is unavailable, the request fails closed. Flowchart
images are evaluated by the existing vision model; the text classifier checks
the accompanying question and generated evaluation.

Safety decisions are recorded in `instance/safety_audit.sqlite3`. Records contain
timestamps, request IDs, feature/stage, classifier model, decision, category
labels, and block status; they do not store prompt or response text.
