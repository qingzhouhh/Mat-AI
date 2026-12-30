"""Isolated, source-aware Mat-AI Agent Memory service.

The core service remains standalone and uses an explicit SQLite path. The
Worker/Agent integration is opt-in through ``agent.memory.runtime`` and is
disabled unless its environment switch and isolated database are explicitly
configured.
"""

from agent.memory.contracts import (
    CONTEXT_PACK_SCHEMA_VERSION,
    ITEM_SCHEMA_VERSION,
    LIST_SCHEMA_VERSION,
    SCHEMA_VERSION,
    STORE_SCHEMA_VERSION,
    MemoryNotFoundError,
    MemoryServiceError,
    MemorySource,
    MemoryValidationError,
)
from agent.memory.service import MemoryService

__all__ = [
    "CONTEXT_PACK_SCHEMA_VERSION",
    "ITEM_SCHEMA_VERSION",
    "LIST_SCHEMA_VERSION",
    "SCHEMA_VERSION",
    "STORE_SCHEMA_VERSION",
    "MemoryNotFoundError",
    "MemoryService",
    "MemoryServiceError",
    "MemorySource",
    "MemoryValidationError",
]
