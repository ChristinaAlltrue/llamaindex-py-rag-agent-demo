"""Plain function tools shared by the LlamaIndex agents.

These are provider-agnostic — the RAG knowledge-base tool is built per-agent in
each agent module because it depends on the provider's embedding model.
"""


def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the product."""
    return a * b


def add(a: float, b: float) -> float:
    """Add two numbers and return the sum."""
    return a + b
