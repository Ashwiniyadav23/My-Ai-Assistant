# My AI Assistant

A Flask-based learning assistant for chatting with an AI, asking questions about
uploaded study documents, evaluating programming flowcharts, and practicing a
follow-up viva. It uses Ollama for language, vision, embedding, and safety
models.

## Features

- **AI Chat:** Ask questions and get explanations from the `llama3.2` model.
- **Document Q&A:** Add searchable PDF, TXT, or Markdown files as knowledge.
  Documents are split into passages, embedded, and searched with ChromaDB; chat
  replies can cite the source filenames. Up to five files can be uploaded at
  once, with a 2 MB limit per file.
- **Flowchart Evaluator:** Upload a flowchart image with its programming
  question and available marks. The `gemma3` vision model returns marks,
  criterion feedback, step checks, and a dry run.
- **AI Viva:** Start a five-question oral-style assessment based on the flowchart
  evaluation, submit answers, get feedback, and view a final report.
- **Voice input:** Use the microphone control in chat when the browser supports
  speech recognition.
- **Safety checks and audit log:** Chat, flowchart, and viva inputs and generated
  text are checked with `llama-guard3:1b`. Safety events are stored in SQLite
  without saving prompt or response text. Requests fail closed if the safety
  check or audit logging is unavailable.

## Requirements

- Python 3.14 (used by the current ChromaDB setup)
- [Ollama](https://ollama.com/) running locally or at a secured, reachable host
- The following Ollama models:
  - `llama3.2` for chat and viva
  - `gemma3` for flowchart image evaluation
  - `nomic-embed-text` for document search
  - `llama-guard3:1b` for safety checks

## Run locally

From this project directory, create an environment and install the packages:

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Start Ollama and download the models:

```bash
ollama pull llama3.2
ollama pull gemma3
ollama pull nomic-embed-text
ollama pull llama-guard3:1b
```

Run the Flask app:

```bash
.venv/bin/python -m flask --app app run --host 127.0.0.1 --port 5001
```

Open <http://127.0.0.1:5001> in a browser. Ollama must remain running while you
use AI features.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `FLASK_SECRET_KEY` | Generated locally when missing | Flask session signing key. Set a stable secret in hosted deployments. |
| `OLLAMA_HOST` | Ollama client's local default | Address of the Ollama server. Set this when Ollama is not on the same machine as Flask. |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Ollama model used to embed and search documents. |
| `SAFETY_MODEL` | `llama-guard3:1b` | Ollama model used for safety checks. |

Chat and viva use `llama3.2`; flowchart evaluation uses `gemma3` (currently
selected in the application code).

## Deploy on Render

The repository includes `render.yaml` for a Render Blueprint. To deploy:

1. Push this repository to GitHub and connect your GitHub account to Render.
2. In Render, create a **New Blueprint Instance** and select this repository.
   Render reads the build and start commands from `render.yaml`.
3. In the web service's **Environment** settings, add `OLLAMA_HOST` pointing to
   an Ollama server that Render can securely reach.
4. Ensure that server has `llama3.2`, `gemma3`, `nomic-embed-text`, and
   `llama-guard3:1b` installed, then redeploy.
5. Open the service's `onrender.com` URL after the deploy succeeds.

The Blueprint creates `FLASK_SECRET_KEY` for the service. Render hosts the Flask
app; it does not start Ollama or download these models for you. Do not expose an
unauthenticated Ollama server to the public internet. The app stores its Chroma
index and SQLite databases under `instance/`. Render's local filesystem is
ephemeral, so configure persistent storage if that knowledge and audit data
must survive instance replacement.

## Local data

Uploaded document files are processed in memory and are not retained. Their
extracted text is stored as chunks in `instance/chroma`. Safety events are
stored in `instance/safety_audit.sqlite3`; viva session data is stored in
`instance/viva.sqlite3`. These local files are excluded from Git.
