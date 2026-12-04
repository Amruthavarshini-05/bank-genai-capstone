"""Ingestion pipeline test with the real sample PDFs, an in-memory Qdrant and a fake Blob container:
proves metadata, citations-ready payloads, and re-ingestion without duplicates (unchanged / changed / deleted)."""
import hashlib
import os
from datetime import datetime, timezone
from types import SimpleNamespace

from qdrant_client import QdrantClient

from app.audit import AuditStore
from app.config import Settings
from app.rag import Ingestor, VectorStore

DOCS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "sample-docs")


class FakeBlob:
    def __init__(self, data):
        self.data = data

    def download_blob(self):
        return SimpleNamespace(readall=lambda: self.data)


class FakeContainer:
    def __init__(self, files):
        self.files = dict(files)

    def list_blobs(self, include=None):
        return [SimpleNamespace(name=n, etag=hashlib.md5(d).hexdigest(), last_modified=datetime.now(timezone.utc), metadata={})
                for n, d in self.files.items()]

    def get_blob_client(self, name):
        return FakeBlob(self.files[name])


class FakeEmbedLLM:
    def embed(self, texts):
        vecs = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            vecs.append([b / 255 for b in h[:16]])
        return vecs, sum(len(t.split()) for t in texts)


def test_ingest_and_reingest(tmp_path):
    files = {f: open(os.path.join(DOCS, f), "rb").read() for f in os.listdir(DOCS) if f.endswith(".pdf")}
    assert len(files) >= 5
    s = Settings()
    s.chunk_size, s.chunk_overlap = 120, 20
    store = VectorStore("http://unused")
    store.client = QdrantClient(":memory:")
    audit = AuditStore(f"sqlite:///{tmp_path}/a.db")
    audit.init()
    container = FakeContainer(files)
    ing = Ingestor(s, FakeEmbedLLM(), store, audit)
    ing._container = lambda: container

    r1 = ing.run(collection="t")
    assert all(d["action"] == "ingested_new" for d in r1["documents"])
    n1 = r1["vector_count"]
    assert n1 >= 10
    hit = store.search("t", FakeEmbedLLM().embed(["x"])[0][0], 3)[0]
    assert hit.document.endswith(".pdf") and hit.page in (1, 2) and "::p" in hit.chunk_id and hit.blob_path.startswith("bank-policies/")

    r2 = ing.run(collection="t")  # nothing changed -> no duplicates
    assert all(d["action"] == "skipped_unchanged" for d in r2["documents"]) and r2["vector_count"] == n1

    name = "privacy-policy.pdf"   # changed blob -> old chunks replaced
    container.files[name] = files["card-dispute-procedure.pdf"]
    r3 = ing.run(collection="t")
    assert {d["document"]: d["action"] for d in r3["documents"]}[name] == "reingested_changed"

    del container.files[name]     # deleted blob -> chunks removed
    r4 = ing.run(collection="t")
    assert any(d["action"] == "removed_deleted_blob" for d in r4["documents"])
    assert r4["vector_count"] < r3["vector_count"]
