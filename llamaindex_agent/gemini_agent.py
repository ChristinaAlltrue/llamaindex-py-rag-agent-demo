"""LlamaIndex agent using Google Gemini's gemini-2.5-flash.

Same agent shape as ``openai_agent.py`` (a ``FunctionAgent`` with a RAG
``knowledge_base`` tool plus plain math tools), but every LLM and embedding
call goes through Google's GenAI back end. Swapping providers is just the LLM
and embedding model.

Requires a Google AI Studio key in the environment (or the repo's .env), as
either GEMINI_API_KEY or GOOGLE_API_KEY. Get one from
https://aistudio.google.com/apikey
"""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import FunctionTool, QueryEngineTool
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI

from .tools import add, multiply

# Load GEMINI_API_KEY / GOOGLE_API_KEY from .env
load_dotenv()

DATA_DIR = Path(__file__).parent / "data"


def _google_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment or .env."
        )
    return key


def build_agent() -> FunctionAgent:
    # ---------------------------------------------------------
    # 1. Models — Gemini LLM + Gemini embeddings
    # ---------------------------------------------------------
    api_key = _google_api_key()
    llm = GoogleGenAI(model="gemini-2.5-flash", temperature=0.2, api_key=api_key)
    Settings.embed_model = GoogleGenAIEmbedding(
        model_name="gemini-embedding-001", api_key=api_key
    )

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
