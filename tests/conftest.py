from __future__ import annotations

"""Shared pytest bootstrap for the Vivid test-suite.

The Web layer enforces a Host allowlist (DNS-rebinding guard, SEC-R2-01):
every HTTP request must carry ``Host: 127.0.0.1 | localhost | ::1`` (any port)
or a hostname configured through ``VIVID_WEB_ALLOWED_HOSTS``.  Starlette's
in-process ``TestClient`` always sends ``Host: testserver``; declare that name
for the test process only so the many API-level tests keep exercising the
real app.  The *product default* stays loopback-only: real uvicorn processes
(and every request in production) never see this variable unless the operator
sets it, and tests that exercise the default policy delete it explicitly
(``monkeypatch.delenv("VIVID_WEB_ALLOWED_HOSTS")``).
"""

import os

_existing = os.environ.get("VIVID_WEB_ALLOWED_HOSTS", "").strip()
_entries = [item for item in _existing.replace(";", ",").split(",") if item.strip()]
if "testserver" not in {item.strip().lower() for item in _entries}:
    _entries.append("testserver")
os.environ["VIVID_WEB_ALLOWED_HOSTS"] = ",".join(item.strip() for item in _entries)
