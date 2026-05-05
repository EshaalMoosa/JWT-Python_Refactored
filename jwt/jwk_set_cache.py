
"""
jwt/jwk_set_cache.py
--------------------
Simple time-based cache for a :class:`~jwt.PyJWKSet`.

Used by :class:`~jwt.PyJWKClient` to avoid fetching the remote JWKS on
every decode call.
"""

from __future__ import annotations

import time
from typing import Optional

from .api_jwk import PyJWKSet, PyJWTSetWithTimestamp


class JWKSetCache:
    """Time-based cache that holds a single :class:`~jwt.PyJWKSet`.

    :param lifespan: How long (in seconds) a cached key set is considered
                     valid.  Pass ``-1`` to disable expiry.
    """

    def __init__(self, lifespan: float) -> None:
        self.jwk_set_with_timestamp: Optional[PyJWTSetWithTimestamp] = None
        self.lifespan = lifespan

    def put(self, jwk_set: PyJWKSet) -> None:
        """Store *jwk_set* in the cache, recording the current timestamp.

        Passing ``None`` clears the cache.
        """
        if jwk_set is not None:
            self.jwk_set_with_timestamp = PyJWTSetWithTimestamp(jwk_set)
        else:
            self.jwk_set_with_timestamp = None

    def get(self) -> Optional[PyJWKSet]:
        """Return the cached :class:`~jwt.PyJWKSet`, or ``None`` if empty or expired."""
        if self.jwk_set_with_timestamp is None or self.is_expired():
            return None
        return self.jwk_set_with_timestamp.get_jwk_set()

    def is_expired(self) -> bool:
        """Return ``True`` if the cached entry has exceeded its lifespan."""
        return (
            self.jwk_set_with_timestamp is not None
            and self.lifespan > -1
            and time.monotonic()
            > self.jwk_set_with_timestamp.get_timestamp() + self.lifespan
        )