"""Create local demo accounts from environment variables without printing secrets."""
import asyncio
import sys

from app.config import settings
from app.auth.service import create_demo_user
from app.db.base import engine


def _required(name: str, value: str) -> str:
    if not value:
        raise SystemExit(f"missing required environment variable: {name}")
    return value


async def main() -> None:
    accounts = (
        ("AUTH_CUSTOMER_USERNAME", settings.auth_customer_username,
         "AUTH_CUSTOMER_PASSWORD", settings.auth_customer_password, "customer"),
        ("AUTH_ADMIN_USERNAME", settings.auth_admin_username,
         "AUTH_ADMIN_PASSWORD", settings.auth_admin_password, "admin"),
        ("AUTH_SUPPORT_USERNAME", settings.auth_support_username,
         "AUTH_SUPPORT_PASSWORD", settings.auth_support_password, "support"),
    )
    for username_key, username, password_key, password, role in accounts:
        created = await create_demo_user(
            _required(username_key, username), _required(password_key, password), role
        )
        print(f"{role}: {'created' if created else 'already exists; unchanged'}")
    await engine.dispose()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(130)
