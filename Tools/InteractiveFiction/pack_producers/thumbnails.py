"""Synchronize Pack art from the actual Plugins workspace, not RuntimeEnv."""
from pathlib import Path
import shutil


def _agatha_pack_roots(repo: Path) -> list[Path]:
    """Check only explicit authored Pack locations; never traverse the workspace."""
    plugins = repo / "CinterForgePlugins"
    conventional = (
        plugins / "Assistants" / "Agatha Assistant" / "Packs",
        plugins / "Agatha Assistant" / "Packs",
        plugins.parent / "Agatha Assistant" / "Packs",
    )
    found: list[Path] = []
    seen: set[Path] = set()
    for candidate in conventional:
        resolved = candidate.resolve()
        if resolved.is_dir() and resolved not in seen:
            found.append(resolved)
            seen.add(resolved)
    return found


def sync_authored_thumbnails(repo: Path, project_root: Path) -> list[Path]:
    """Refresh Project launcher thumbnails from the newest Agatha-authored Pack art."""
    assistant_pack_roots = _agatha_pack_roots(repo)
    if not assistant_pack_roots:
        print(f"[ifplayer] No authored Agatha thumbnail source in {repo}; preserving Project thumbnails", flush=True)
        return []

    written: list[Path] = []
    names = ("thumbnail.png", "thumbnail.jpg", "thumbnail.jpeg", "thumbnail.svg")
    for project in sorted(project_root.glob("STORY-*"), key=lambda path: path.name.casefold()):
        authored_candidates = [
            pack_root / project.name / name
            for pack_root in assistant_pack_roots
            for name in names
            if (pack_root / project.name / name).is_file()
        ]
        if not authored_candidates:
            continue
        # If both authored and staged copies exist, the newest actual artwork wins.
        authored = max(authored_candidates, key=lambda path: path.stat().st_mtime_ns)
        for name in names:
            stale = project / name
            if stale.is_file() and stale.name != authored.name:
                stale.unlink()
        destination = project / authored.name
        authored_mtime = authored.stat().st_mtime_ns
        destination_mtime = destination.stat().st_mtime_ns if destination.is_file() else -1
        if not destination.is_file() or authored_mtime > destination_mtime:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(authored, destination)
            written.append(destination)
            print(f"[ifplayer] refreshed thumbnail {project.name}: {authored} -> {destination}", flush=True)
    return written
