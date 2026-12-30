import hashlib
import math
import re

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr

from enterprise_knowledge_agent.config import Settings


class HashEmbeddings(Embeddings):
    """Deterministic local embeddings for an API-key-free demo and offline tests."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _tokens(self, text: str) -> list[str]:
        normalized = re.sub(r"\s+", "", text.lower())
        characters = [char for char in normalized if char.isalnum() or "\u4e00" <= char <= "\u9fff"]
        bigrams = ["".join(characters[index : index + 2]) for index in range(len(characters) - 1)]
        words = re.findall(r"[a-z0-9_\-]+", text.lower())
        return characters + bigrams + words

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in self._tokens(text):
            digest = hashlib.sha256(token.encode()).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[index] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "hash":
        return HashEmbeddings(settings.hash_embedding_dimensions)
    if not settings.openai_api_key:
        raise ValueError("EMBEDDING_PROVIDER=openai 时必须配置 OPENAI_API_KEY")
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=SecretStr(settings.openai_api_key),
        base_url=settings.openai_base_url or None,
    )


def build_chat_model(settings: Settings) -> BaseChatModel | None:
    if settings.chat_provider == "demo":
        return None
    if settings.chat_provider == "deepseek":
        if not settings.deepseek_api_key:
            raise ValueError("CHAT_PROVIDER=deepseek 时必须配置 DEEPSEEK_API_KEY")
        return ChatOpenAI(
            model=settings.deepseek_chat_model,
            api_key=SecretStr(settings.deepseek_api_key),
            base_url=settings.deepseek_base_url,
            temperature=0.1,
        )
    if not settings.openai_api_key:
        raise ValueError("CHAT_PROVIDER=openai 时必须配置 OPENAI_API_KEY")
    return ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=SecretStr(settings.openai_api_key),
        base_url=settings.openai_base_url or None,
        temperature=0.1,
    )
