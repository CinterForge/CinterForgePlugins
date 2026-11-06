#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

# Allow this script to be executed directly while importing shared build_cinterforge modules.
_BUILD_CINTERFORGE_ROOT = Path(__file__).resolve().parent.parent
if str(_BUILD_CINTERFORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUILD_CINTERFORGE_ROOT))

import argparse
from pathlib import Path


def _candidate_pack_cards(repo_root: Path) -> list[Path]:
    candidates: list[Path] = []
    models_root = repo_root.parent.parent / "Builds" / "Models"
    if models_root.is_dir():
        candidates.extend(path for path in models_root.glob("*/Cards/*.jpg") if path.is_file())
        candidates.extend(path for path in models_root.glob("*/Cards/*.jpeg") if path.is_file())

    # Older/plain setup downloads may still stage published Pack payload cards
    # under Builds/SteamPipe/Packs.  Accept that producer-neutral location too; the
    # embedded Pack-template extractor ignores cards with no Templates/* assets.
    packs_root = repo_root.parent.parent / "Builds" / "SteamPipe" / "Packs"
    if packs_root.is_dir():
        candidates.extend(path for path in packs_root.rglob("*.jpg") if path.is_file())
        candidates.extend(path for path in packs_root.rglob("*.jpeg") if path.is_file())

    unique: dict[str, Path] = {}
    for path in candidates:
        unique[str(path.resolve())] = path.resolve()
    return sorted(unique.values(), key=lambda path: path.as_posix().casefold())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hydrate Builds/Templates/Output from installed/downloaded Pack payload cards."
    )
    parser.add_argument("--repo-root", type=Path, required=True)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    output_root = repo_root.parent.parent / "Builds" / "Templates" / "Output"
    cards = _candidate_pack_cards(repo_root)
    if not cards:
        print("[template-hydrate] no Pack payload cards found; Templates/Output left unchanged")
        return 0

    from cf.io.CinterFileIO import _cinterforge_extract_pack_templates

    output_root.mkdir(parents=True, exist_ok=True)
    extracted_names: set[str] = set()
    source_cards = 0
    for card in cards:
        names = _cinterforge_extract_pack_templates(card, output_root)
        if names:
            source_cards += 1
            extracted_names.update(str(name) for name in names)

    if not extracted_names:
        raise RuntimeError(
            "Pack payload cards were present, but none contained embedded Templates/*.jpg assets; "
            "cannot hydrate Builds/Templates/Output"
        )

    print(
        f"[template-hydrate] Templates/Output ready: templates={len(extracted_names)} "
        f"pack_payloads={source_cards} scanned_cards={len(cards)} output={output_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
