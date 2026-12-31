import hashlib
import secrets
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.auth.dependencies import Principal, get_current_principal
from app.config import settings
from app.db import repository
from app.core.refund_application import RefundApplicationService
from app.db.refund_repository import RefundError

router = APIRouter()

_ALLOWED_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
}


def _matches_signature(media_type: str, payload: bytes) -> bool:
    if media_type == "image/jpeg":
        return payload.startswith(b"\xff\xd8\xff")
    if media_type == "image/png":
        return payload.startswith(b"\x89PNG\r\n\x1a\n")
    if media_type == "image/webp":
        return len(payload) >= 12 and payload[:4] == b"RIFF" and payload[8:12] == b"WEBP"
    if media_type in {"video/mp4", "video/quicktime"}:
        return len(payload) >= 12 and payload[4:8] == b"ftyp"
    return False


@router.post("/api/actions/refund-evidence")
async def upload_refund_evidence(
    conversation_id: int = Form(...),
    case_id: str = Form(...),
    authorization: str = Form(...),
    file: UploadFile = File(...),
    principal: Principal = Depends(get_current_principal),
) -> dict:
    """Store an evidence object and return an opaque, server-owned reference."""
    media_type = (file.content_type or "").lower()
    suffix = _ALLOWED_TYPES.get(media_type)
    if suffix is None:
        raise HTTPException(status_code=415, detail="仅支持 JPG、PNG、WEBP、MP4 或 MOV 文件")
    conv = await repository.get_conversation(conversation_id)
    if conv is None or conv.user_id != principal.user_id:
        raise HTTPException(status_code=404, detail="会话不存在")
    try:
        await RefundApplicationService().evidence_access(
            principal.user_id, case_id, authorization, conversation_id)
    except RefundError as exc:
        raise HTTPException(exc.status, detail={"code": exc.code}) from exc

    max_bytes = settings.refund_evidence_max_bytes
    payload = await file.read(max_bytes + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="凭证文件不能为空")
    if len(payload) > max_bytes:
        raise HTTPException(status_code=413, detail="凭证文件不能超过20MB")
    if not _matches_signature(media_type, payload):
        raise HTTPException(status_code=415, detail="文件内容与声明的类型不匹配")
    evidence_id = secrets.token_urlsafe(24)
    root = Path(settings.refund_evidence_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{evidence_id}{suffix}"
    target.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    try:
        await RefundApplicationService().save_evidence(
            principal.user_id, case_id, authorization, conversation_id,
            id=evidence_id, storage_path=str(target), media_type=media_type,
            byte_size=len(payload), sha256=digest)
    except RefundError as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(exc.status, detail={"code": exc.code}) from exc
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return {"evidence_ref": evidence_id, "media_type": media_type, "byte_size": len(payload)}
