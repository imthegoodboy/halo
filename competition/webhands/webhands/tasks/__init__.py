"""Task templates. Importing this package fills REGISTRY."""

from webhands.tasks import cross, paywise, quickmail  # noqa: F401  (registration side effects)
from webhands.tasks.base import REGISTRY, OracleError, OracleStep, Template

__all__ = ["REGISTRY", "OracleError", "OracleStep", "Template"]
