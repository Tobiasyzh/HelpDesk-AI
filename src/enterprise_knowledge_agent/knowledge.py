from dataclasses import dataclass
from threading import RLock

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from enterprise_knowledge_agent.config import Settings
from enterprise_knowledge_agent.database import Database


@dataclass(frozen=True)
class KnowledgeStats:
    document_count: int
    chunk_count: int


class KnowledgeBase:
    def __init__(self, database: Database, embeddings: Embeddings, settings: Settings) -> None:
        self.database = database
        self.embeddings = embeddings
        self.settings = settings
        self._store = InMemoryVectorStore(embedding=embeddings)
        self._lock = RLock()
        self._stats = KnowledgeStats(0, 0)

    @property
    def stats(self) -> KnowledgeStats:
        return self._stats

    def rebuild(self) -> KnowledgeStats:
        records = self.database.list_documents()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", "。", "；", "，", " ", ""],
        )
        documents: list[Document] = []
        for record in records:
            source_document = Document(
                page_content=record["content"],
                metadata={
                    "document_id": record["id"],
                    "title": record["title"],
                    "source": record["source"],
                },
            )
            chunks = splitter.split_documents([source_document])
            for index, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = index
            documents.extend(chunks)

        replacement = InMemoryVectorStore(embedding=self.embeddings)
        if documents:
            replacement.add_documents(documents)
        with self._lock:
            self._store = replacement
            self._stats = KnowledgeStats(len(records), len(documents))
        return self._stats

    def search(self, question: str) -> list[tuple[Document, float]]:
        if self._stats.chunk_count == 0:
            return []
        with self._lock:
            return self._store.similarity_search_with_score(question, k=self.settings.top_k)
