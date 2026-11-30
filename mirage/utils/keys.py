"""Secret-key management, hashing and authenticated encryption helpers.

The installation secret signs speaker cartridges (HMAC-SHA256) so a cartridge
cannot be re-pointed at another person's consent record, and derives watermark
payloads.  If the optional ``cryptography`` package is present, cartridges
persisted to disk are additionally encrypted (Fernet = AES-128-CBC + HMAC).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
from pathlib import Path


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hmac_hex(key: bytes, data: bytes) -> str:
    return hmac.new(key, data, hashlib.sha256).hexdigest()


def hmac_verify(key: bytes, data: bytes, signature_hex: str) -> bool:
    return hmac.compare_digest(hmac_hex(key, data), signature_hex)


def load_or_create_secret(home: str | os.PathLike) -> bytes:
    """Return the 32-byte installation secret, creating it on first use.

    ``$MIRAGE_SECRET`` (hex or base64) takes precedence over the key file.
    """
    env = os.environ.get("MIRAGE_SECRET")
    if env:
        try:
            return bytes.fromhex(env)
        except ValueError:
            return base64.urlsafe_b64decode(env + "=" * (-len(env) % 4))
    path = Path(home) / "secret.key"
    if path.exists():
        return bytes.fromhex(path.read_text().strip())
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    path.write_text(key.hex())
    try:
        os.chmod(path, 0o600)
    except OSError:  # pragma: no cover - Windows
        pass
    return key


def key_id(key: bytes) -> str:
    return sha256_hex(b"mirage-key-id" + key)[:12]


def have_cryptography() -> bool:
    try:
        import cryptography  # noqa: F401

        return True
    except Exception:
        return False


def _fernet(key: bytes):
    from cryptography.fernet import Fernet

    derived = hashlib.sha256(b"mirage-fernet" + key).digest()
    return Fernet(base64.urlsafe_b64encode(derived))


def encrypt(key: bytes, data: bytes) -> bytes:
    return _fernet(key).encrypt(data)


def decrypt(key: bytes, token: bytes) -> bytes:
    return _fernet(key).decrypt(token)
