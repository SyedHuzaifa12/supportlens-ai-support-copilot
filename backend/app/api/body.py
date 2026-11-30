"""Bounded raw-body reading for upload endpoints (the limit is enforced while streaming)."""

from __future__ import annotations

from fastapi import Request

from app.core.exceptions import PayloadTooLargeError


async def read_limited_body(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                raise PayloadTooLargeError(f"The request body is larger than {limit} bytes.")
        except ValueError:
            raise PayloadTooLargeError("Invalid Content-Length.") from None
    buffer = bytearray()
    async for chunk in request.stream():
        buffer.extend(chunk)
        if len(buffer) > limit:
            raise PayloadTooLargeError(f"The request body is larger than {limit} bytes.")
    return bytes(buffer)
