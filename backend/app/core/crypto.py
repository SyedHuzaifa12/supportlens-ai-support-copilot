"""Envelope-style encryption of stored integration credentials (docs/18 D-1).

AES-256-GCM with a keyring from ``INTEGRATION_ENCRYPTION_KEYS`` (``kid:base64key,...``): the
first key encrypts, every listed key decrypts, so keys rotate by prepending a new key,
re-encrypting (``python -m app.core.crypto`` documents the steps) and finally dropping the old
one. Each ciphertext records its key id and is bound with associated data to
``<tenant>:<connection>:<field>``, so a ciphertext copied into another row or another tenant fails
authentication instead of decrypting.

Keys are external secrets (environment / secret manager); they are never stored in the database,
logged, or returned by an endpoint. Generate one with ``python -m app.core.crypto generate-key``.
"""

from __future__ import annotations

import base64
import os
import re
import sys

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_KID = re.compile(r"^[A-Za-z0-9_-]{1,16}$")
_VERSION = "v1"


class CryptoError(Exception):
    """Bad configuration, or a ciphertext that does not authenticate (no key material shown)."""


def _b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _b64d(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class Keyring:
    def __init__(self, keys: list[tuple[str, bytes]]) -> None:
        if not keys:
            raise CryptoError("no encryption keys configured")
        for kid, key in keys:
            if not _KID.match(kid) or len(key) != 32:
                raise CryptoError("each key needs an id ([A-Za-z0-9_-]{1,16}) and 32 bytes")
        self._active = keys[0][0]
        self._keys = dict(keys)

    @classmethod
    def parse(cls, value: str) -> Keyring:
        keys: list[tuple[str, bytes]] = []
        for part in (p.strip() for p in value.split(",") if p.strip()):
            kid, sep, encoded = part.partition(":")
            if not sep:
                raise CryptoError("INTEGRATION_ENCRYPTION_KEYS entries must be kid:base64key")
            try:
                keys.append((kid.strip(), _b64d(encoded.strip())))
            except (ValueError, TypeError):
                raise CryptoError(
                    "INTEGRATION_ENCRYPTION_KEYS holds an invalid base64 key"
                ) from None
        return cls(keys)

    @property
    def active_kid(self) -> str:
        return self._active

    def encrypt(self, plaintext: str, aad: str) -> str:
        nonce = os.urandom(12)
        ct = AESGCM(self._keys[self._active]).encrypt(nonce, plaintext.encode(), aad.encode())
        return f"{_VERSION}.{self._active}.{_b64e(nonce)}.{_b64e(ct)}"

    def decrypt(self, token: str, aad: str) -> str:
        try:
            version, kid, nonce, ct = token.split(".")
        except ValueError:
            raise CryptoError("malformed ciphertext") from None
        if version != _VERSION or kid not in self._keys:
            raise CryptoError("ciphertext key is not in the keyring")
        try:
            plain = AESGCM(self._keys[kid]).decrypt(_b64d(nonce), _b64d(ct), aad.encode())
        except (InvalidTag, ValueError):
            raise CryptoError("ciphertext failed authentication") from None
        return plain.decode()

    def needs_rotation(self, token: str) -> bool:
        parts = token.split(".")
        return len(parts) != 4 or parts[1] != self._active


def generate_key(kid: str = "k1") -> str:
    return f"{kid}:{_b64e(os.urandom(32))}"


if __name__ == "__main__":  # pragma: no cover - operator helper
    if sys.argv[1:2] == ["generate-key"]:
        print(generate_key(sys.argv[2] if len(sys.argv) > 2 else "k1"))
    else:
        print(
            "usage: python -m app.core.crypto generate-key [kid]\n"
            "Rotation: prepend the new key to INTEGRATION_ENCRYPTION_KEYS, restart, reconnect\n"
            "or re-save credentials (re-encrypted with the first key), then drop the old key."
        )
