"""Provider-independent LLM and embedding protocols and adapters."""

from wikigraph.llm.base import (
    EmbeddingProvider,
    HashEmbeddingProvider,
    HeuristicLLMProvider,
    LLMProvider,
    ScriptedLLMProvider,
)
from wikigraph.llm.ollama import OllamaEmbeddingProvider, OllamaLLMProvider
from wikigraph.llm.openai_compat import (
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)

__all__ = [
    "EmbeddingProvider",
    "HashEmbeddingProvider",
    "HeuristicLLMProvider",
    "LLMProvider",
    "OllamaEmbeddingProvider",
    "OllamaLLMProvider",
    "OpenAICompatEmbeddingProvider",
    "OpenAICompatLLMProvider",
    "ScriptedLLMProvider",
]
