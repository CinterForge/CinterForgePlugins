"""Canonical sibling Builds location for independently launched RAG scripts.

RAG entry points run as standalone scripts, so their output-root calculation
must not depend on the Python import path or an already-loaded ``cinter`` module.
This mirrors the strict CinterFileIO.cinterforgeBuildsRootPath contract.
"""
from __future__ import annotations

from pathlib import Path


def builds_root(repo_root: Path) -> Path:
    """Return the single Builds directory beside the CinterForge repository."""
    repository = Path(repo_root).resolve()
    if repository.name != "CinterForge":
        raise ValueError(f"Expected CinterForge source root: {repository}")
    return repository.parent / "Builds"


def registry_output_root(repo_root: Path) -> Path:
    """Registry's canonical generated data, distinct from UCReg source inputs."""
    return builds_root(repo_root) / "Registry" / "Output"
