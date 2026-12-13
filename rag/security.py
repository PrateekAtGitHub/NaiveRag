"""API-key authentication with tenant + group (ACL) + role claims.

``api_keys.yaml``::

    keys:
      - key_sha256: "<sha256 of the raw key>"   # never store raw keys
        key_id: hr-portal
        tenant: acme
        groups: [public, hr]
        role: reader            # reader | writer | admin

Generate a key + hash with ``python -m rag.cli keygen``. In SSO deployments,
replace ``authenticate`` with JWT/OIDC validation mapping claims to Principal.
"""
from __future__ import annotations

import hmac
import secrets
from pathlib import Path

import yaml

from rag.models import Principal, sha256


class KeyStore:
    def __init__(self, path: Path | None):
        self._keys: dict[str, Principal] = {}
        if path and path.exists():
            data = yaml.safe_load(path.read_text()) or {}
            for k in data.get("keys", []):
                self._keys[k["key_sha256"]] = Principal(
                    key_id=k["key_id"],
                    tenant_id=k.get("tenant", "default"),
                    groups=k.get("groups", ["public"]),
                    role=k.get("role", "reader"),
                )

    def authenticate(self, raw_key: str | None) -> Principal | None:
        if not raw_key:
            return None
        digest = sha256(raw_key)
        for stored, principal in self._keys.items():
            if hmac.compare_digest(stored, digest):  # constant-time
                return principal
        return None

    def __len__(self) -> int:
        return len(self._keys)


def generate_key() -> tuple[str, str]:
    raw = "rag_" + secrets.token_urlsafe(32)
    return raw, sha256(raw)
