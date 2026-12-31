from uuid import uuid4

from sqlalchemy.exc import IntegrityError

from app.auth.security import hash_password
from app.db import base, repository
from app.db.models import User


async def create_demo_user(username: str, password: str, role: str) -> bool:
    if role not in {"customer", "admin", "support"}:
        raise ValueError("role must be customer, admin or support")
    async with base.async_session() as session:
        if await repository.get_user_by_username(username, session=session):
            return False
        session.add(User(
            id=str(uuid4()),
            username=username,
            password_hash=hash_password(password),
            role=role,
            is_active=True,
        ))
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            return False
    return True
