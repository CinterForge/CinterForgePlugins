from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys


@dataclass(frozen=True)
class RegistryPaths:
    repo_root: Path
    source_root: Path
    raw_data_root: Path
    raw_images_root: Path
    raw_images_old_root: Path
    database_root: Path
    mosaics_root: Path
    excel_archive_root: Path
    stage_root: Path
    dirty_root: Path
    reports_root: Path
    build_registry_root: Path


def _find_repo_root() -> Path:
    script = Path(__file__).resolve()
    for ancestor in script.parents:
        if ancestor.name == "CinterForge" and (ancestor / "CinterForgeServer").is_dir():
            return ancestor
    raise RuntimeError(f"Unable to locate CinterForge repository from {script}")


def build_paths(source_root: str | Path | None = None, repo_root: str | Path | None = None, test_limit: int = 0) -> RegistryPaths:
    repo = Path(repo_root).expanduser().resolve() if repo_root else _find_repo_root()
    # Registry is invoked independently of the desktop. Resolve both the
    # former CIIData warehouse and generated deliverables in the same Builds
    # workspace; never silently recreate ~/CIIData after its migration.
    server_root = Path(__file__).resolve().parents[3]
    if str(server_root) not in sys.path:
        sys.path.insert(0, str(server_root))
    from cf.io.CinterIO import (
        cinterforgeBuildsRootPath, cinterforgeRegistrySourcePath,
        cinterforgeRegistryOutputPath,
    )

    builds = cinterforgeBuildsRootPath(repo)
    source = (Path(source_root).expanduser().resolve()
              if source_root is not None else cinterforgeRegistrySourcePath(repo))
    intermediates = builds / "Intermediates"
    limit = max(int(test_limit or 0), 0)
    test_root = intermediates / "Stage" / "RegistryTest" / str(limit) if limit else None
    return RegistryPaths(
        repo_root=repo,
        source_root=source,
        raw_data_root=source / "RawData",
        raw_images_root=source / "RawImages",
        raw_images_old_root=source / "RawImagesOld",
        database_root=source / "Database",
        mosaics_root=source / "Mosaics",
        excel_archive_root=(test_root / "Excel" if test_root else source / "Registry" / "Excel"),
        stage_root=(test_root / "Generated" if test_root else intermediates / "Stage" / "Registry"),
        dirty_root=(test_root / "Dirty" if test_root else intermediates / "Dirty" / "Registry"),
        reports_root=(test_root / "Reports" if test_root else intermediates / "Reports" / "Registry"),
        build_registry_root=(test_root / "Builds" / "Registry" if test_root else cinterforgeRegistryOutputPath(repo)),
    )


_PATHS = build_paths()


def configure(source_root: str | Path | None = None, repo_root: str | Path | None = None, test_limit: int = 0) -> RegistryPaths:
    global _PATHS
    _PATHS = build_paths(source_root=source_root, repo_root=repo_root, test_limit=test_limit)
    return _PATHS


def get_paths() -> RegistryPaths:
    return _PATHS


def source_registry_image_path(
    uci_string: str,
    *,
    publisher: str | None = None,
    image_kind: str = "Full",
    filename: str | None = None,
    source_root: str | Path | None = None,
) -> Path:
    """Return the canonical current UCReg source-image path for a registry UCI.

    Current builder layout, shared by SCRY, PTCG, and YGDB::

        <source_root>/RawImages/<publisher>/<Full|Cropped>/<year>/<set>/<UCI>.jpg

    Source-registry UCIs encode ``YYYY`` at the start of the set fragment.
    This helper deliberately performs no legacy lookup and no network fallback.
    """
    from urllib.parse import unquote

    value = unquote(str(uci_string or "").strip())
    if value.lower().endswith((".jpg", ".jpeg", ".png")):
        value = value.rsplit(".", 1)[0]
    if "#" not in value:
        raise ValueError(f"Source registry UCI missing '#': {value!r}")

    head, _tail = value.split("#", 1)
    if len(head) < 14:
        raise ValueError(f"Source registry UCI is too short: {value!r}")

    parsed_publisher = head[:6]
    type_code = head[6:10]
    set_fragment = head[10:]
    if publisher and parsed_publisher.upper() != str(publisher).strip().upper():
        raise ValueError(
            f"Source registry UCI publisher mismatch: expected {publisher!r}, got {parsed_publisher!r}"
        )
    if type_code not in {"SCRY", "PTCG", "YGDB"}:
        raise ValueError(f"Unsupported source registry type in UCI: {value!r}")
    if len(set_fragment) < 5 or not set_fragment[:4].isdigit():
        raise ValueError(f"Source registry UCI does not encode YYYY+set: {value!r}")

    year = set_fragment[:4]
    set_code = set_fragment[4:]
    if not set_code:
        raise ValueError(f"Source registry UCI has no set code after year: {value!r}")

    kind = str(image_kind or "Full").strip().capitalize()
    if kind not in {"Full", "Cropped"}:
        raise ValueError(f"Unsupported registry image kind: {image_kind!r}")

    source = Path(source_root).expanduser().resolve() if source_root else get_paths().source_root
    image_name = Path(unquote(str(filename or "").strip())).name if filename else f"{value}.jpg"
    if not image_name:
        image_name = f"{value}.jpg"
    if Path(image_name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        image_name += ".jpg"

    return source / "RawImages" / parsed_publisher / kind / year / set_code / image_name
