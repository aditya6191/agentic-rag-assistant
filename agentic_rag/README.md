# Agentic RAG package

See the [project overview and setup](../README.md) for the architecture, provider configuration and local commands. Run the API from the repository root so Python can resolve the `agentic_rag` package.

- [Graph](graph/) contains orchestration, routing and shared state.
- [Ingestion](ingestion/) loads, chunks and embeds documents.
- [Retrieval](retrieval/) connects to vector, web and SQL sources.
- [Memory](memory/) handles checkpoints and summaries.
- [API](api/main.py) exposes the graph to the [Streamlit client](../app.py).
