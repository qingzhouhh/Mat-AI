"""Isolated Stage 9 external materials data query layer.

The package provides read-only adapters and a single query facade.  It does
not download data, modify raw assets, train models, or expose tools through the
production MCP registry.  Production access remains fail-closed until the
external dataset registry explicitly approves service exposure.
"""

from materials_data_service.contracts import (
    LOCAL_AUDIT_ACCESS_MODE,
    PRODUCTION_ACCESS_MODE,
)
from materials_data_service.service import MaterialsDataService

__all__ = [
    "LOCAL_AUDIT_ACCESS_MODE",
    "PRODUCTION_ACCESS_MODE",
    "MaterialsDataService",
]
