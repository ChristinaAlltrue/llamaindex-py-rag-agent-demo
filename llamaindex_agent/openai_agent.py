"""LlamaIndex agent using OpenAI's gpt-4.1-mini.

Unlike a bare query engine, this is a real agent: a ``FunctionAgent`` with two
tools — a RAG ``knowledge_base`` tool over the sample docs and a plain
``multiply`` math tool — and the LLM decides which to call (an agent loop).

Requires OPENAI_API_KEY in the environment (or the repo's .env).
"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import FunctionTool, QueryEngineTool
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from .tools import add, multiply

# Load OPENAI_API_KEY from .env
load_dotenv()

DATA_DIR = Path(__file__).parent / "data"


def build_agent() -> FunctionAgent:
    # ---------------------------------------------------------
    # 1. Models — pin versions so behavior is reproducible
    # ---------------------------------------------------------
    llm = OpenAI(model="gpt-4.1-mini", temperature=0.2)
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

    # ---------------------------------------------------------
    # 2. RAG tool — index the sample docs, expose as a query tool
    # ---------------------------------------------------------
    documents = SimpleDirectoryReader(str(DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    knowledge_base = QueryEngineTool.from_defaults(
        query_engine=index.as_query_engine(similarity_top_k=3, llm=llm),
        name="knowledge_base",
        description=(
            "Answers questions about Atlas and the LlamaIndex starter flow "
            "using the project's documents. Use for any factual lookup."
        ),
    )

    # ---------------------------------------------------------
    # 3. Agent — RAG tool + plain math tools; the LLM routes
    # ---------------------------------------------------------
    return FunctionAgent(
        tools=[
            knowledge_base,
            FunctionTool.from_defaults(fn=multiply),
            FunctionTool.from_defaults(fn=add),
        ],
        llm=llm,
        system_prompt="You are a helpful assistant. Use your tools to answer.",
    )


async def main() -> None:
    agent = build_agent()

    query = (
        "What is Atlas? Also, what is 7 multiplied by 6? "
        "Use your tools for both."
    )
    print(f"User Query: {query}")
    print("=" * 60)

    response = await agent.run(user_msg=query)

    print("\nFinal Answer:")
    print(response)


if __name__ == "__main__":
    asyncio.run(main())
