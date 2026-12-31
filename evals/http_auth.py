"""Authenticate HTTP-based local evaluations using the seeded demo customer."""
from urllib.parse import urlsplit

from app.config import settings

def _credentials() -> tuple[str, str]:
    username = settings.auth_customer_username
    password = settings.auth_customer_password
    if not username or not password:
        raise RuntimeError(
            "Set AUTH_CUSTOMER_USERNAME and AUTH_CUSTOMER_PASSWORD before running HTTP evals"
        )
    return username, password


def _origin(base_url: str) -> str:
    parts = urlsplit(base_url)
    return f"{parts.scheme}://{parts.netloc}"


async def authenticate_async(client, base_url: str) -> None:
    username, password = _credentials()
    origin = _origin(base_url)
    response = await client.post(
        f"{base_url}/api/auth/login",
        headers={"Origin": origin},
        json={"username": username, "password": password},
    )
    response.raise_for_status()
    client.headers.update({
        "Origin": origin,
        "X-CSRF-Token": response.json()["csrf_token"],
    })


def authenticate_sync(client, base_url: str) -> None:
    username, password = _credentials()
    origin = _origin(base_url)
    response = client.post(
        f"{base_url}/api/auth/login",
        headers={"Origin": origin},
        json={"username": username, "password": password},
    )
    response.raise_for_status()
    client.headers.update({
        "Origin": origin,
        "X-CSRF-Token": response.json()["csrf_token"],
    })
