"""Pluggable embedding providers. Default is a local sentence-transformers
model (light, no API key, runs on CPU) so the app works fully offline aside
from the one-time model download."""
from abc import ABC, abstractmethod
from app.config import settings


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        ...


class SentenceTransformerEmbedding(EmbeddingProvider):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        ).tolist()

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()


class OpenAIEmbedding(EmbeddingProvider):
    """Optional: swap in OpenAI embeddings via EMBEDDING_PROVIDER=openai."""

    def __init__(self, model_name: str = "text-embedding-3-small"):
        from openai import OpenAI
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for the openai embedding provider")
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model_name = model_name
        self._dim = 1536 if "small" in model_name else 3072

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.model_name, input=texts)
        return [d.embedding for d in resp.data]

    @property
    def dimension(self) -> int:
        return self._dim


_provider_instance: EmbeddingProvider | None = None


def get_embedding_provider() -> EmbeddingProvider:
    """Singleton factory so the model is only loaded once per process."""
    global _provider_instance
    if _provider_instance is None:
        if settings.embedding_provider == "openai":
            _provider_instance = OpenAIEmbedding(settings.embedding_model)
        else:
            _provider_instance = SentenceTransformerEmbedding(settings.embedding_model)
    return _provider_instance
