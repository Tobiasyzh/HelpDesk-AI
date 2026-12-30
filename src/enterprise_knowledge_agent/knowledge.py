import math
import re
from collections import Counter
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


def tokens(text: str) -> list[str]:
    """Keep IT identifiers intact and split Chinese runs into adjacent pairs."""
    terms = []
    for word in re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[一-鿿]+", text.lower()):
        if word.isascii() or len(word) == 1:
            terms.append(word)
        else:
            terms.extend(word[i : i + 2] for i in range(len(word) - 1))
    return terms


class BM25:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.counts = [
            Counter(tokens(f"{d.metadata['title']} {d.metadata['source']} {d.page_content}"))
            for d in documents
        ]
        self.df = Counter(term for counts in self.counts for term in counts)
        self.avg = sum(c.total() for c in self.counts) / max(1, len(documents)) or 1

    def search(self, query: str, k: int) -> list[Document]:
        n = len(self.documents)
        weights = {
            term: math.log((n + 1) / (self.df[term] + 0.5))
            for term in dict.fromkeys(tokens(query))
            if term in self.df
        }
        hits = []
        for i, counts in enumerate(self.counts):
            length_penalty = 1.5 * (0.25 + 0.75 * counts.total() / self.avg)
            score = sum(
                weight * 2.5 * counts[t] / (counts[t] + length_penalty)
                for t, weight in weights.items()
                if counts[t]
            )
            if score:
                hits.append((score, i))
        hits.sort(key=lambda hit: -hit[0])
        return [self.documents[i] for _, i in hits[:k]]


class KnowledgeBase:
    def __init__(self, database: Database, embeddings: Embeddings, settings: Settings) -> None:
        self.database = database
        self.embeddings = embeddings
        self.settings = settings
        self._store = InMemoryVectorStore(embedding=embeddings)
        self._lock = RLock()
        self._keywords = BM25([])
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
        keywords = BM25(documents)
        with self._lock:
            self._keywords = keywords
            self._store = replacement
            self._stats = KnowledgeStats(len(records), len(documents))
        return self._stats

    def search(self, question: str, *, hybrid: bool = True) -> list[tuple[Document, float]]:
        with self._lock:
            store, keywords = self._store, self._keywords
        if not keywords.documents or not question.strip():
            return []
        k = self.settings.top_k
        dense = store.similarity_search_with_score(question, k=3 * k)
        if not hybrid:
            return dense[:k]

        # Reciprocal rank fusion. Chunk identity is stable across both indexes.
        docs = {}
        scores = Counter()
        for ranking in (keywords.search(question, 3 * k), [doc for doc, _ in dense]):
            for rank, doc in enumerate(ranking, 1):
                key = (doc.metadata["document_id"], doc.metadata["chunk_index"])
                docs[key] = doc
                scores[key] += 1 / (60 + rank)
        return [(docs[key], score) for key, score in scores.most_common(k)]
