"""Document-level access control.

Three pieces work together:

* :class:`AccessPolicy` maps source files to the groups allowed to read them. Tags are applied
  to chunks in memory every time the index loads, so changing a document's permissions only
  needs a policy edit and a reload, never a re-embedding.
* Signed bearer tokens (HS256 JWTs built with the standard library) carry a user and groups.
* :class:`FilteredRetriever` drops chunks the caller may not read *inside* the retrieval layer,
  before reranking, the refusal gate or the LLM see them. The prompt is never relied on to hide
  anything.
"""

import base64
import fnmatch
import hashlib
import hmac
import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from raglens.ingest.models import Chunk
from raglens.retrieve.base import BaseRetriever, SearchResult

PUBLIC_GROUP = "public"
ACL_KEY = "acl"


class AuthError(ValueError):
    """Raised for malformed, tampered or expired tokens."""


class AccessRule(BaseModel):
    """Files whose name or path matches ``pattern`` (a glob) are readable by ``groups``."""

    pattern: str
    groups: list[str] = Field(..., min_length=1)


class AccessPolicy(BaseModel):
    """Ordered rules (first match wins) plus the groups of files that match no rule.

    ``demo_users`` maps a display name to groups. It only feeds the demo sign-in of the UI and
    the access report; it grants nothing by itself.
    """

    rules: list[AccessRule] = Field(default_factory=list)
    default_groups: list[str] = Field(default_factory=lambda: [PUBLIC_GROUP])
    demo_users: dict[str, list[str]] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "AccessPolicy":
        """Read a policy from a JSON file."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    @property
    def enabled(self) -> bool:
        """True when any document is restricted beyond the public group."""
        return bool(self.rules) or set(self.default_groups) != {PUBLIC_GROUP}

    def groups_for(self, source_path: str) -> list[str]:
        """Groups allowed to read the file at ``source_path``."""
        posix = Path(source_path).as_posix()
        name = Path(source_path).name
        for rule in self.rules:
            if fnmatch.fnmatch(name, rule.pattern) or fnmatch.fnmatch(posix, rule.pattern):
                return sorted(set(rule.groups))
        return sorted(set(self.default_groups))

    def tag(self, chunks: Iterable[Chunk]) -> None:
        """Write the allowed groups into every chunk's ``metadata['acl']``."""
        for chunk in chunks:
            chunk.metadata[ACL_KEY] = self.groups_for(str(chunk.metadata.get("source_path", "")))


class Principal(BaseModel):
    """The caller: a user name and the groups they belong to (``public`` is always included)."""

    user: str = "anonymous"
    groups: frozenset[str] = frozenset({PUBLIC_GROUP})

    @classmethod
    def of(cls, user: str, groups: Iterable[str]) -> "Principal":
        """Build a principal, adding the public group."""
        return cls(user=user, groups=frozenset(groups) | {PUBLIC_GROUP})

    @property
    def cache_key(self) -> str:
        """Stable string of the groups, used to keep cached answers per audience."""
        return ",".join(sorted(self.groups))


ANONYMOUS = Principal()


def can_read(chunk: Chunk, principal: Principal) -> bool:
    """True when the chunk is public or shares a group with ``principal``."""
    acl = chunk.metadata.get(ACL_KEY) or [PUBLIC_GROUP]
    return PUBLIC_GROUP in acl or bool(principal.groups.intersection(acl))


# ---------------------------------------------------------------------------- tokens
def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(message: bytes, secret: str) -> str:
    return _b64encode(hmac.new(secret.encode("utf-8"), message, hashlib.sha256).digest())


def issue_token(
    user: str,
    groups: Iterable[str],
    secret: str,
    ttl_s: int = 3600,
    now: Callable[[], float] = time.time,
) -> str:
    """Return an HS256 JWT with ``sub``, ``groups``, ``iat`` and ``exp`` claims."""
    if not secret:
        raise AuthError("AUTH_SECRET is not set; cannot sign tokens")
    if ttl_s <= 0:
        raise ValueError("ttl_s must be positive")
    issued = int(now())
    header = _b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    claims = {"sub": user, "groups": sorted(set(groups)), "iat": issued, "exp": issued + ttl_s}
    payload = _b64encode(json.dumps(claims, separators=(",", ":")).encode())
    signing_input = f"{header}.{payload}".encode("ascii")
    return f"{header}.{payload}.{_sign(signing_input, secret)}"


def verify_token(token: str, secret: str, now: Callable[[], float] = time.time) -> Principal:
    """Check the signature and expiry of ``token`` and return its principal."""
    if not secret:
        raise AuthError("Token authentication is not configured (AUTH_SECRET is empty)")
    parts = token.split(".")
    if len(parts) != 3:
        raise AuthError("Malformed token")
    header_b64, payload_b64, signature = parts
    expected = _sign(f"{header_b64}.{payload_b64}".encode("ascii"), secret)
    if not hmac.compare_digest(signature, expected):
        raise AuthError("Invalid token signature")
    try:
        header = json.loads(_b64decode(header_b64))
        claims: dict[str, Any] = json.loads(_b64decode(payload_b64))
    except ValueError as exc:
        raise AuthError("Malformed token") from exc
    if header.get("alg") != "HS256":
        raise AuthError("Unsupported token algorithm")
    if not isinstance(claims.get("exp"), int) or claims["exp"] <= now():
        raise AuthError("Token has expired")
    user = claims.get("sub")
    groups = claims.get("groups")
    if not isinstance(user, str) or not isinstance(groups, list):
        raise AuthError("Token is missing the sub or groups claim")
    return Principal.of(user, (str(g) for g in groups))


# ---------------------------------------------------------------------------- retrieval
class FilteredRetriever(BaseRetriever):
    """Wraps a retriever and returns only chunks ``principal`` may read.

    The base retriever is asked for an over-sized pool that grows (x4) until ``top_k`` readable
    chunks are found or the whole corpus has been ranked, so a user with narrow access still gets
    a full result list. Ranks are renumbered after filtering and the number of hidden chunks is
    recorded in each result's metadata (a count only, never their content).
    """

    def __init__(self, base: BaseRetriever, principal: Principal, corpus_size: int) -> None:
        self.base = base
        self.principal = principal
        self.corpus_size = max(corpus_size, 0)

    def retrieve(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Retrieve, drop unreadable chunks, and renumber ranks."""
        if top_k <= 0 or self.corpus_size == 0:
            return []
        pool = min(max(top_k * 4, 20), self.corpus_size)
        while True:
            results = self.base.retrieve(query, top_k=pool)
            allowed = [r for r in results if can_read(r.chunk, self.principal)]
            if len(allowed) >= top_k or pool >= self.corpus_size:
                break
            pool = min(pool * 4, self.corpus_size)
        hidden = len(results) - len(allowed)
        return [
            r.model_copy(
                update={
                    "rank": rank,
                    "metadata": {**r.metadata, "acl_hidden_in_pool": hidden},
                }
            )
            for rank, r in enumerate(allowed[:top_k], start=1)
        ]
