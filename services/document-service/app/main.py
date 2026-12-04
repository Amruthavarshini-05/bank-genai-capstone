"""document-service: upload, list, fetch and delete bank policy documents in Azure Blob Storage (ADMIN only).
Own store: the Azure Blob container (default: bank-policies)."""
import os
import re
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, File, UploadFile
from fastapi.responses import Response

from .common import ApiError, CurrentUser, install_common, log_event, require_admin, setup_logging

logger = setup_logging()
CONN = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")
CONTAINER = os.getenv("AZURE_STORAGE_CONTAINER", "bank-policies")
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
ALLOWED = {".pdf": "application/pdf", ".txt": "text/plain",
           ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,150}$")

app = FastAPI(title="document-service", version="1.0.0")
install_common(app, logger)
_container = None


def container():
    global _container
    if _container is None:
        if not CONN:
            raise ApiError(503, "storage_not_configured", "AZURE_STORAGE_CONNECTION_STRING is not set")
        from azure.storage.blob import BlobServiceClient

        svc = BlobServiceClient.from_connection_string(CONN)
        c = svc.get_container_client(CONTAINER)
        if not c.exists():
            c.create_container()
            log_event(logger, "container_created", container=CONTAINER)
        _container = c
    return _container


def _check_name(name: str) -> str:
    if not SAFE_NAME.match(name) or os.path.splitext(name)[1].lower() not in ALLOWED:
        raise ApiError(400, "invalid_name", "Use letters, digits, . _ - and a .pdf, .docx or .txt extension")
    return name


@app.on_event("startup")
def startup():
    try:
        container()
    except Exception as exc:
        log_event(logger, "blob_not_ready", error=str(exc)[:200])


@app.get("/health")
def health():
    try:
        container()
        blob = "ok"
    except Exception:
        blob = "down"
    return {"status": "ok" if blob == "ok" else "degraded", "service": "document-service",
            "checks": {"azure_blob": blob, "container": CONTAINER}}


@app.post("/documents", status_code=201)
def upload(file: UploadFile = File(...), admin: CurrentUser = Depends(require_admin)):
    from azure.storage.blob import ContentSettings

    name = _check_name(os.path.basename(file.filename or ""))
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ApiError(413, "file_too_large", f"Max upload size is {MAX_BYTES // (1024 * 1024)} MB")
    if not data:
        raise ApiError(400, "empty_file", "File is empty")
    blob = container().get_blob_client(name)
    props = blob.upload_blob(data, overwrite=True,
                             content_settings=ContentSettings(content_type=ALLOWED[os.path.splitext(name)[1].lower()]),
                             metadata={"uploaded_by": str(admin.user_id), "uploaded_at": datetime.now(timezone.utc).isoformat()})
    log_event(logger, "document_uploaded", name=name, bytes=len(data), by=admin.user_id)
    return {"name": name, "container": CONTAINER, "size_bytes": len(data), "etag": props.get("etag"),
            "last_modified": props.get("last_modified"),
            "next_step": "Run POST /ai/ingest to (re-)index documents into the vector database"}


@app.get("/documents")
def list_documents(_: CurrentUser = Depends(require_admin)):
    return [{"name": b.name, "size_bytes": b.size, "last_modified": b.last_modified, "etag": b.etag,
             "content_type": b.content_settings.content_type if b.content_settings else None,
             "metadata": b.metadata} for b in container().list_blobs(include=["metadata"])]


@app.get("/documents/{name}")
def fetch_document(name: str, _: CurrentUser = Depends(require_admin)):
    from azure.core.exceptions import ResourceNotFoundError

    try:
        data = container().get_blob_client(_check_name(name)).download_blob().readall()
    except ResourceNotFoundError:
        raise ApiError(404, "document_not_found", "Document not found")
    return Response(content=data, media_type=ALLOWED[os.path.splitext(name)[1].lower()],
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.delete("/documents/{name}")
def delete_document(name: str, admin: CurrentUser = Depends(require_admin)):
    from azure.core.exceptions import ResourceNotFoundError

    try:
        container().delete_blob(_check_name(name))
    except ResourceNotFoundError:
        raise ApiError(404, "document_not_found", "Document not found")
    log_event(logger, "document_deleted", name=name, by=admin.user_id)
    return {"deleted": name, "next_step": "Run POST /ai/ingest to remove its chunks from the vector database"}
