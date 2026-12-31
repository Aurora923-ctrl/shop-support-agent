"""Persistent mock platform. No payment credentials or real payment requests."""
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

import app.db.base as db
from app.db.models import MockRefundReceipt
from app.db.refund_repository import RefundError


class MockRefundProvider:
    async def submit(self, key: str, digest: str, *, mode: str = "success") -> str:
        if mode == "timeout_before":
            raise TimeoutError("mock transport timeout before acceptance")
        async with db.async_session() as session:
            async with session.begin():
                receipt = await session.get(MockRefundReceipt, key)
                if receipt is not None:
                    if receipt.payload_hash != digest:
                        raise RefundError("provider_payload_conflict")
                    return receipt.status
                session.add(MockRefundReceipt(
                    idempotency_key=key, payload_hash=digest,
                    status="failure" if mode == "failure" else "success"))
                try:
                    await session.flush()
                except IntegrityError:
                    # A concurrent identical request won. Let the caller query.
                    raise TimeoutError("mock concurrent receipt")
        if mode == "timeout_after":
            raise TimeoutError("mock response lost after acceptance")
        return "failure" if mode == "failure" else "success"

    async def query(self, key: str, digest: str) -> str:
        async with db.async_session() as session:
            receipt = await session.scalar(select(MockRefundReceipt).where(
                MockRefundReceipt.idempotency_key == key))
            if receipt is None:
                # Not found is not proof an in-flight command will never execute.
                return "unknown"
            if receipt.payload_hash != digest:
                raise RefundError("provider_payload_conflict")
            return receipt.status
