# LlamaIndex Agent Examples (Python)

Two minimal **agents** built on [LlamaIndex](https://developers.llamaindex.ai/python/framework/),
mirroring this repo's `openai-agent/` and `strands-agent/` demos but on the
LlamaIndex framework.

Each is a `FunctionAgent` (an agent loop — the LLM decides which tool to call)
wired with two kinds of tools:

- **`knowledge_base`** — a RAG tool over the sample docs in [`data/`](./data).
  Built with the classic load → index → query flow (`SimpleDirectoryReader` →
  `VectorStoreIndex` → query engine), then wrapped as a `QueryEngineTool`.
- **`multiply` / `add`** — plain Python `FunctionTool`s.

Ask a question that needs both ("What is Atlas? Also, what is 7 × 6?") and the
agent routes each part to the right tool.

The only difference between the two files is the model back end:

| Agent | File | LLM | Embeddings | API key |
|---|---|---|---|---|
| OpenAI | `openai_agent.py` | `gpt-4.1-mini` | `text-embedding-3-small` | `OPENAI_API_KEY` |
| Gemini | `gemini_agent.py` | `gemini-2.5-flash` | `gemini-embedding-001` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |

## 🛠 Prerequisites

- Python 3.11+
- An OpenAI API key (OpenAI agent) and/or a Google AI Studio key
  (Gemini agent — get one at <https://aistudio.google.com/apikey>)

## 🚀 Setup

1. **Install dependencies** (added to the repo's `pyproject.toml`):
   ```bash
   uv sync
   ```

2. **Environment** — add the relevant key(s) to the repo's `.env`:
   ```
   OPENAI_API_KEY=your_openai_key_here
   GEMINI_API_KEY=your_google_ai_studio_key_here
   ```

## 📖 Usage

### Selection menu
```bash
python -m llamaindex-agent
```

### Run a single agent
```bash
python -m llamaindex-agent.openai_agent
python -m llamaindex-agent.gemini_agent
```

## 🧩 How it works

1. `SimpleDirectoryReader("data")` loads the sample docs; `VectorStoreIndex`
   embeds them and `as_query_engine()` becomes the `knowledge_base` tool.
2. `FunctionAgent(tools=[...], llm=...)` runs an agent loop: the LLM inspects
   the question, calls `knowledge_base` for factual lookups and `multiply`/`add`
   for arithmetic, then composes the final answer.
3. `await agent.run(user_msg=query)` drives it (the agent API is async).

## 🔍 How it differs from a bare RAG pipeline

A plain query engine only ever retrieves-and-answers. These examples wrap that
query engine as **one tool among several**, so the LLM chooses when to retrieve
versus when to call another tool — that tool-routing loop is what makes it an
agent.
