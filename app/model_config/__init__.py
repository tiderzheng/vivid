from __future__ import annotations

"""Vivid unified model configuration package (``vivid-model-config/2``).

Pure data layer: schema, store, validation, credential resolution, role
resolution, budget planning, legacy migration and the shared admin service.
No network calls, no third-party dependencies.
"""

from .schema import SCHEMA_ID

__all__ = ["SCHEMA_ID"]
