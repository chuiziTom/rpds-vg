"""R0.2 — attention-guided query re-ranking.

New logic for this round only; R0.1's verified modules (``rpds.attention``) are
reused but not modified.
"""
from __future__ import annotations

from pathlib import Path

from ..common import PROJECT_ROOT, load_config

R02_CONFIG = PROJECT_ROOT / "configs" / "r02_reranking.yaml"


def load_r02_config(path=None) -> dict:
    """Load the R0.2 config (``rpds.common.load_config`` defaults to R0.1's)."""
    return load_config(path if path is not None else R02_CONFIG)


__all__ = ["R02_CONFIG", "load_r02_config"]
