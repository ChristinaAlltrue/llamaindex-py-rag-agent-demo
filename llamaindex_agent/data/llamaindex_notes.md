# LlamaIndex Notes

LlamaIndex is a data framework for building LLM applications over private or
domain-specific data. A typical "starter" flow has three steps:

1. **Load** documents from a directory with `SimpleDirectoryReader`.
2. **Index** them into a `VectorStoreIndex`, which embeds each chunk.
3. **Query** the index through a query engine that retrieves relevant chunks
   and feeds them to an LLM for a grounded answer.

The global `Settings` object lets you swap the LLM and embedding model without
touching the rest of the pipeline. This repo ships two interchangeable
back ends: OpenAI (`gpt-4.1-mini`) and Google Gemini (`gemini-2.5-flash`).
