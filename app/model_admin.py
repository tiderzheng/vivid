from __future__ import annotations

"""Alias entry point for the model admin CLI: ``python -m app.model_admin``.

The implementation lives in :mod:`app.model_admin_cli` (W1). This 8-line module
was assigned to W4 so the contract spelling ``python -m app.model_admin`` works.
"""

import sys

from .model_admin_cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
