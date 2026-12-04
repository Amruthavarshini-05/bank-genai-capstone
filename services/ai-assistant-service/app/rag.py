"""RAG pipeline.
Ingestion: Azure Blob (bank-policies) -> extract text -> token chunks with overlap + metadata
           -> Azure OpenAI embeddings -> Qdrant. Re-ingestion is incremental: unchanged blobs (same ETag
           and chunk settings) are skipped; changed blobs have their old chunks deleted first; point IDs are
           deterministic (uuid5), so a re-run can never create duplicates.
Query:     embed question -> top-k similarity search -> threshold filter."""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from .common import log_event
from .extract import chunk_pages, extract_pages

logger = logging.getLogger("ai-assistant-service.rag")
EMBED_BATCH = 64


@dataclass
class RetrievedChunk:
    score: float
    document: str
    page: int
    chunk_id: str
    text: str
    blob_path: str

    def source(self) -> dict:
        return {"document": self.document, "page": self.page, "chunk_id": self.chunk_id, "score": round(self.score, 4)}


class VectorStore:
    def __init__(self, url: str):
        self.client = QdrantClient(url=url, timeout=10)

    def ensure_collection(self, name: str, dim: int) -> None:
        if not self.client.collection_exists(name):
            self.client.create_collection(name, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE))
            self.client.create_payload_index(name, "document", qm.PayloadSchemaType.KEYWORD)
            log_event(logger, "collection_created", collection=name, dim=dim)

    def delete_document(self, name: str, document: str) -> None:
        if self.client.collection_exists(name):
            self.client.delete(name, points_selector=qm.FilterSelector(filter=qm.Filter(
                must=[qm.FieldCondition(key="document", match=qm.MatchValue(value=document))])), wait=True)

    def upsert(self, name: str, points: list[qm.PointStruct]) -> None:
        self.client.upsert(name, points=points, wait=True)

    def count(self, name: str) -> int:
        return self.client.count(name, exact=True).count if self.client.collection_exists(name) else 0

    def search(self, name: str, vector: list[float], top_k: int) -> list[RetrievedChunk]:
        if not self.client.collection_exists(name):
            return []
        res = self.client.query_points(name, query=vector, limit=top_k, with_payload=True)
        return [RetrievedChunk(score=p.score, document=p.payload["document"], page=p.payload["page"],
                               chunk_id=p.payload["chunk_id"], text=p.payload["text"], blob_path=p.payload["blob_path"])
                for p in res.points]

    def collections(self) -> list[dict]:
        return [{"name": c.name, "points": self.count(c.name)} for c in self.client.get_collections().collections]

    def healthy(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False


class Ingestor:
    def __init__(self, settings, llm, store: VectorStore, audit):
        self.s, self.llm, self.store, self.audit = settings, llm, store, audit

    def _container(self):
        from azure.storage.blob import BlobServiceClient

        if not self.s.storage_conn:
            raise RuntimeError("AZURE_STORAGE_CONNECTION_STRING is not set")
        return BlobServiceClient.from_connection_string(self.s.storage_conn).get_container_client(self.s.container)

    def run(self, collection: Optional[str] = None, chunk_size: Optional[int] = None,
            chunk_overlap: Optional[int] = None, force: bool = False) -> dict[str, Any]:
        collection = collection or self.s.collection
        size = chunk_size or self.s.chunk_size
        overlap = self.s.chunk_overlap if chunk_overlap is None else chunk_overlap
        started = time.perf_counter()
        container = self._container()
        blobs = list(container.list_blobs(include=["metadata"]))
        state = self.audit.ingest_states(collection)
        report: list[dict] = []
        emb_tokens = 0
        log_event(logger, "ingestion_started", collection=collection, blobs=len(blobs), chunk_size=size, overlap=overlap, force=force)

        for blob in blobs:
            prev = state.get(blob.name)
            if (not force and prev and prev.etag == blob.etag and prev.chunk_size == size
                    and prev.chunk_overlap == overlap):
                report.append({"document": blob.name, "action": "skipped_unchanged", "chunks": prev.chunk_count})
                continue
            try:
                data = container.get_blob_client(blob.name).download_blob().readall()
                pages = extract_pages(blob.name, data)
                chunks = chunk_pages(pages, size, overlap)
                if not chunks:
                    report.append({"document": blob.name, "action": "skipped_empty", "chunks": 0})
                    continue
                vectors: list[list[float]] = []
                for i in range(0, len(chunks), EMBED_BATCH):
                    vecs, toks = self.llm.embed([c.text for c in chunks[i:i + EMBED_BATCH]])
                    vectors.extend(vecs)
                    emb_tokens += toks
                self.store.ensure_collection(collection, len(vectors[0]))
                self.store.delete_document(collection, blob.name)  # changed blob -> remove its old chunks first
                upload_date = (blob.metadata or {}).get("uploaded_at") or blob.last_modified.isoformat()
                points = []
                for c, v in zip(chunks, vectors):
                    chunk_id = f"{blob.name}::p{c.page}::c{c.index}"
                    points.append(qm.PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection}/{chunk_id}")), vector=v,
                        payload={"document": blob.name, "blob_path": f"{self.s.container}/{blob.name}", "page": c.page,
                                 "chunk_id": chunk_id, "chunk_index": c.index, "tokens": c.tokens, "text": c.text,
                                 "upload_date": upload_date, "etag": blob.etag, "chunk_size": size, "chunk_overlap": overlap}))
                self.store.upsert(collection, points)
                self.audit.save_ingest_state(collection, blob.name, etag=blob.etag, chunk_size=size, chunk_overlap=overlap,
                                             chunk_count=len(chunks), pages=len(pages))
                action = "reingested_changed" if prev else "ingested_new"
                report.append({"document": blob.name, "action": action, "pages": len(pages), "chunks": len(chunks)})
                log_event(logger, "document_ingested", document=blob.name, action=action, pages=len(pages), chunks=len(chunks))
            except Exception as exc:
                logger.exception("document_ingest_failed")
                report.append({"document": blob.name, "action": "error", "error": str(exc)[:200]})

        present = {b.name for b in blobs}
        for gone in set(state) - present:  # blob deleted from storage -> remove its chunks
            self.store.delete_document(collection, gone)
            self.audit.delete_ingest_state(collection, gone)
            report.append({"document": gone, "action": "removed_deleted_blob"})

        result = {"collection": collection, "chunk_size": size, "chunk_overlap": overlap, "documents": report,
                  "blobs_in_container": len(blobs), "vector_count": self.store.count(collection),
                  "embedding_tokens": emb_tokens, "estimated_cost_usd": self.s.cost_usd(0, 0, emb_tokens),
                  "duration_s": round(time.perf_counter() - started, 2)}
        log_event(logger, "ingestion_finished", **{k: v for k, v in result.items() if k != "documents"})
        return result
