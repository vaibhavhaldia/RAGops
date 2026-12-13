# Phase 3 · Document chat

Start native Ollama with the configured models, then start PostgreSQL and Qdrant.

```sh
docker compose up -d --wait postgres qdrant
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal, launch Streamlit.

```sh
.venv/bin/python -m streamlit run frontend/streamlit_app.py
```

Open [RAGOps on localhost](http://127.0.0.1:8501). Upload a document in **Knowledge base**, then ask a question in **Chat**. Expand a citation to inspect its passage, page and version. Follow-up questions use the previous question for context and retrieve fresh evidence. **New conversation** starts a separate thread. The conversation link reopens a saved thread on the same local instance.

## Query API

| Method | Route | Behavior |
| --- | --- | --- |
| POST | `/query` | Accepts `question`, optional `conversation_id` and optional `k` from 1 to 20. Returns a typed answer or abstention, cited passages and the conversation ID. |
| GET | `/conversations/{conversation_id}` | Returns the latest turns from the configured tenant. Use `before` and `limit` for older turns. |

The existing LCEL chain retrieves tenant-filtered, currently published evidence and assigns citation identifiers after selecting passages for the prompt. Ollama generates a JSON answer and citation list, which the backend validates before rendering citations. The prompt uses a conservative UTF-8 byte budget based on the model context window, reserved generation space and chat template overhead. This budget can skip long passages. Citations verify that the referenced passages were included in the prompt. Factual grounding evaluation is scheduled for later phases.

The API takes its tenant from server configuration. Phase 3 assumes a trusted local operator. PostgreSQL stores conversation questions and responses locally. When a managed citation's source version becomes unavailable, history shows an abstention in place of the former answer and snippets.

## Verification

```sh
.venv/bin/python -m pytest -q
RAGOPS_RUN_INTEGRATION=1 .venv/bin/python -m pytest -q
```

The integration test uploads and replaces a document, asks an initial question and a follow-up, checks citations and tenant-scoped history, then confirms that deletion hides the cited answers and passages. Streamlit AppTest covers chat submission, citation rendering and navigation to the knowledge base.

[Streamlit chat elements](https://docs.streamlit.io/develop/api-reference/chat) · [FastAPI response models](https://fastapi.tiangolo.com/tutorial/response-model/) · [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)
