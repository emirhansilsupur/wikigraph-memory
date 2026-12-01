"""WikiGraph — Source-Grounded Temporal Memory Engine."""

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    CandidateClaim,
    CandidateEntity,
    CandidateObservation,
    ExtractionResult,
    FuzzyTimeBound,
    IngestResult,
    QueryResponse,
    RedactionResult,
    ResolutionProposal,
    ResolutionResult,
    WikiExportResult,
)
from wikigraph.llm.base import (
    EmbeddingProvider,
    HashEmbeddingProvider,
    HeuristicLLMProvider,
    LLMProvider,
    ScriptedLLMProvider,
)
from wikigraph.llm.ollama import (
    OllamaEmbeddingProvider,
    OllamaLLMProvider,
)
from wikigraph.llm.openai_compat import (
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)

__version__ = "0.1.0"

__all__ = [
    "CandidateClaim",
    "CandidateEntity",
    "CandidateObservation",
    "EmbeddingProvider",
    "ExtractionResult",
    "FuzzyTimeBound",
    "HashEmbeddingProvider",
    "HeuristicLLMProvider",
    "IngestResult",
    "LLMProvider",
    "MemoryEngine",
    "OllamaEmbeddingProvider",
    "OllamaLLMProvider",
    "OpenAICompatEmbeddingProvider",
    "OpenAICompatLLMProvider",
    "QueryResponse",
    "RedactionResult",
    "ResolutionProposal",
    "ResolutionResult",
    "ScriptedLLMProvider",
    "WikiExportResult",
    "__version__",
]
