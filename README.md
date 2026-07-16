# LlamaIndex RAG Agent Demo (Python)

Standalone demo split from the Atlas code-scan sample repo. A
[LlamaIndex](https://developers.llamaindex.ai/python/framework/) `FunctionAgent` —
a RAG `knowledge_base` tool over the sample docs in `llamaindex_agent/data/` **plus**
plain `multiply`/`add` math tools. The LLM decides which tool to call (an agent loop),
so it's more than a bare query engine.

Two model backends, same agent shape:

| Agent | File | LLM | Embeddings | API key |
| --- | --- | --- | --- | --- |
| OpenAI | `llamaindex_agent/openai_agent.py` | `gpt-4.1-mini` | `text-embedding-3-small` | `OPENAI_API_KEY` |
| Gemini | `llamaindex_agent/gemini_agent.py` | `gemini-2.5-flash` | `gemini-embedding-001` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |

The RAG tool is built per-agent (`SimpleDirectoryReader` → `VectorStoreIndex` →
`QueryEngineTool`) because it depends on the provider's embedding model; the math tools
(`llamaindex_agent/tools.py`) are provider-agnostic.

## Setup

```bash
uv sync
cp .env.example .env   # then fill in the key(s) for the backend you want
```

## Run

```bash
# Selector menu
uv run python -m llamaindex_agent

# Or a single agent
uv run python -m llamaindex_agent.openai_agent
uv run python -m llamaindex_agent.gemini_agent
```
