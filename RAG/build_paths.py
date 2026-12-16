"""Shared sibling Builds paths for independently invoked Plugins RAG producers.

``repo_root`` is the workspace containing sibling source checkouts, or one of
its named source repositories. Never infer Builds from process cwd or generate
content inside a source repository.
"""
from __future__ import annotations

from pathlib import Path


def workspace_root(repo_root: Path) -> Path:
    candidate = Path(repo_root).expanduser().resolve()
    if candidate.name in {'CinterForgePlugins', 'CinterForgeServer', 'CinterForgeWebApp'}:
        candidate = candidate.parent
    if not (candidate / 'CinterForgePlugins').is_dir():
        raise ValueError(f'Expected sibling Plugins checkout under workspace: {candidate}')
    return candidate


def builds_root(repo_root: Path) -> Path:
    return workspace_root(repo_root) / 'Builds'


def registry_output_root(repo_root: Path) -> Path:
    return builds_root(repo_root) / 'Registry' / 'Output'


def logs_root(repo_root: Path) -> Path:
    """Use the same native application-root contract as the other producers."""
    import sys

    server = workspace_root(repo_root) / 'CinterForgeServer'
    if not (server / 'cf/io/CinterIO.py').is_file():
        raise RuntimeError(f'Missing sibling Server I/O: {server}')
    if str(server) not in sys.path:
        sys.path.insert(0, str(server))
    from cf.io.CinterIO import application_root

    return application_root() / 'Logs' / 'CinterForgePlugins' / 'RAG'
