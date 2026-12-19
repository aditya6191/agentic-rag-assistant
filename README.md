# Agentic RAG

[![Unit tests](https://github.com/shivacharan123/AGENTIC_RAG/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/shivacharan123/AGENTIC_RAG/actions/workflows/tests.yml)

A question-answering system that chooses between local documents, web search and SQL. LangGraph coordinates retrieval, checks whether the evidence is useful and can request a rewrite before generating an answer.

**[Explore three retrieval examples](https://shivacharan123.github.io/shiva_charan_gaddala.github.io/demos/retrieval.html)** · Fixed sample evidence, no API keys required.

```mermaid
flowchart LR
  A[Question] --> B[Route]
  B --> C[FAISS]
  B --> D[Web]
  B --> E[SQL]
  C & D & E --> F[Merge and grade]
  F -->|Retry| G[Rewrite query]
  G --> B
  F -->|Proceed| H[Generate answer]
  H --> I[Check grounding]
  I -->|Regenerate| H
  I -->|Finish| J[Response]
```

## Why use a graph?

A policy question can use document search alone. A question about order counts can target SQL. A broader question can run all three retrievers in parallel. The [routing functions](agentic_rag/graph/edges.py) make those decisions testable independently of the models.

The graph allows up to three retrieval retries and two regeneration attempts. Those limits bound extra work. At the limit the graph can still return an unsupported answer, so callers should inspect the evidence.

## Try the routing tests first

Use Python 3.11 from the repository root. The tests cover routing, retry limits and how the [document reducer](agentic_rag/graph/state.py) handles a reset. No provider credentials are needed.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install langchain-core langchain-openai langchain-groq
python -m unittest discover -s tests -v
```

In PowerShell, use `.\.venv\Scripts\Activate.ps1` to activate the environment.

## Run the API and Streamlit client

1. In a Python 3.11 environment, run `python -m pip install -r agentic_rag/requirements.txt`.
2. Create `data/raw` and add a sample document you can share with model providers. The [configuration](agentic_rag/prompts/config.yaml) uses FAISS for document retrieval and SQLite for checkpoints. A root-level `config.yaml` overrides the packaged file.
3. Set provider credentials in an untracked `.env` at the repository root. See the table below. Requests to external providers can incur charges.
4. Run `python -m uvicorn agentic_rag.api.main:app --port 8000`. Check [health](http://127.0.0.1:8000/health) and open the [interactive API docs](http://127.0.0.1:8000/docs).
5. From another terminal in the same environment, run `python -m streamlit run app.py`. Use the sidebar to ingest your sample directory, then ask a question about its contents. Restart the API if it loaded before the index existed.

| Component | Configuration |
| --- | --- |
| Chat and grading | `GROQ_API_KEY` |
| Gemini embeddings | `GEMINI_API_KEY` |
| Tavily web search | `TAVILY_API_KEY` |
| Cohere reranking | `COHERE_API_KEY` |
| SQL generation | `HF_TOKEN` for the configured Hugging Face provider and a populated sample database matching `sql.db_uri` |

Keep this development API local. Use a disposable database and non-sensitive documents. The unit tests cover graph decisions only. They do not validate provider access or answer quality.

## Code map

- [FastAPI](agentic_rag/api/main.py) exposes ingestion, single responses, streams and thread history.
- [Graph nodes](agentic_rag/graph/nodes.py) coordinate search, grading, query revision and generation.
- [Retrievers](agentic_rag/retrieval/) implement document, web and SQL lookup and reranking.
- [Streamlit](app.py) displays progress and source information.

## Next improvement

Build a small evaluation set with expected sources and deliberately unanswerable questions. Track source recall, unsupported answers and latency for single-source and parallel retrieval.
