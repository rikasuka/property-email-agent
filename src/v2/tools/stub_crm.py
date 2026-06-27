"""Offline stub CRM: reads data/v2/crm_stub/tenants.json. Always available (default demo backend).

When the real MCP service (CRM_MCP_URL) is unavailable/unconfigured, CRMToolClient falls
back to this — ensuring the tool channel still works for demos + all-green tests under
offline/no-service conditions. Data is synthetic placeholder, not real tenants.
"""
from __future__ import annotations

import json
import os
import pathlib


def _default_path() -> str:
    here = pathlib.Path(__file__).resolve()
    # src/v2/tools/stub_crm.py -> project root/data/v2/crm_stub/tenants.json
    root = here.parents[3]
    return os.getenv("CRM_STUB_PATH") or str(root / "data" / "v2" / "crm_stub" / "tenants.json")


class StubCRM:
    """JSON-backed pseudo CRM. lookup(tenant_id) -> dict | None."""

    name = "stub"

    def __init__(self, path: str | None = None):
        self._path = path or _default_path()
        self._data: list[dict] | None = None

    def _load(self) -> list[dict]:
        if self._data is None:
            with open(self._path, encoding="utf-8") as f:
                self._data = json.load(f)
        return self._data

    @property
    def available(self) -> bool:
        try:
            self._load()
            return True
        except Exception:
            return False

    def lookup(self, tenant_id: str) -> dict | None:
        for r in self._load():
            if r.get("tenant_id") == tenant_id:
                return dict(r)
        return None

    def search(self, **fields) -> list[dict]:
        """Equality-filter on any field (e.g. unit='302')."""
        out = []
        for r in self._load():
            if all(str(r.get(k)) == str(v) for k, v in fields.items()):
                out.append(dict(r))
        return out
