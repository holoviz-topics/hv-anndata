from __future__ import annotations

try:  # ruff:ignore[non-empty-init-module]
    from ._anndata_014 import A
except ImportError:
    from ._anndata_013 import A as A
