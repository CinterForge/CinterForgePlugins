"""Discover CinterForge content Packs from named source folders.

Numeric legacy distribution suffixes are metadata, never content identities.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

PACK_PATTERN = re.compile(r"^(?P<mode>[A-Z]+)-(?P<name>[A-Za-z0-9][A-Za-z0-9_-]*?)(?:-(?P<app_id>[0-9]{6,7}))?$")


@dataclass(frozen=True)
class AuthoredPack:
    assistant: str
    mode: str
    name: str
    app_id: int | None
    directory: Path

    @property
    def content_id(self) -> str:
        return f"PACK-{self.mode}-{self.name}"


def discover_packs(plugins_root: Path) -> list[AuthoredPack]:
    """Return named Packs; duplicate content IDs are errors, not shared vendor IDs."""
    plugins_root = plugins_root.resolve()
    svg_root = plugins_root.parent / "Builds/Templates/SVG"
    assistants_root = svg_root if svg_root.is_dir() else plugins_root / "Assistants"
    return discover_pack_folders(assistants_root)


def discover_pack_folders(assistants_root: Path) -> list[AuthoredPack]:
    """Discover Pack identities independent of the source root or distributor."""
    if not assistants_root.is_dir():
        raise FileNotFoundError(f"Assistant source directory not found: {assistants_root}")

    packs: list[AuthoredPack] = []
    identities: dict[str, Path] = {}
    for assistant in sorted(assistants_root.iterdir()):
        if not assistant.is_dir() or assistant.name.startswith("."):
            continue
        pack_containers = sorted(
            folder for folder in assistant.iterdir()
            if folder.is_dir() and (folder.name == "Packs" or folder.name.startswith("Packs ("))
        )
        for container in pack_containers:
            for folder in sorted(container.iterdir()):
                if not folder.is_dir() or folder.name.startswith("."):
                    continue
                match = PACK_PATTERN.fullmatch(folder.name)
                if match is None:
                    raise ValueError(f"Pack folder must be MODE-Name: {folder}")
                app_id = int(match.group("app_id")) if match.group("app_id") else None
                identity = f"PACK-{match.group('mode')}-{match.group('name')}".casefold()
                if identity in identities:
                    raise ValueError(f"Duplicate Pack content ID {identity}: {identities[identity]} and {folder}")
                identities[identity] = folder
                packs.append(AuthoredPack(
                    assistant=assistant.name,
                    mode=match.group("mode"),
                    name=match.group("name"),
                    app_id=app_id,
                    directory=folder,
                ))
    if not packs:
        raise ValueError(f"No authored DLC Packs found in {assistants_root}")
    return packs


def _visible_svg_files(folder: Path) -> list[Path]:
    return sorted(
        (path for path in folder.rglob("*.svg") if path.is_file()
         and not any(part.startswith(".") or part == "__MACOSX"
                     for part in path.relative_to(folder).parts)),
        key=lambda path: path.as_posix().casefold(),
    )


def _words(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", value.casefold()))


def discover_svg_products(svg_root: Path, projects_root: Path) -> list[dict]:
    """Discover faces, named category membership, and Story relationships.

    Card categories in the source tree establish membership. The handful of
    category conventions below describe the existing authoring layout, not a
    list of Pack products or vendor IDs. An unassigned face is recorded as
    unavailable rather than emitted as an empty installable Pack.
    """
    import json

    specs = []
    for pack in discover_pack_folders(svg_root):
        faces = _visible_svg_files(pack.directory / "Pack Card")
        if len(faces) != 1:
            raise ValueError(f"Expected one authored Pack face: {pack.directory}; found {faces}")
        face = faces[0]
        owner = pack.directory.parent.parent
        roots = [folder for folder in owner.iterdir()
                 if folder.is_dir() and (folder.name == "Cards" or folder.name.startswith("Cards ("))]
        cards = [card for folder in roots for card in _visible_svg_files(folder)]
        label = _words(pack.name)
        membership = []
        unavailable = ""
        story = None
        # Explicit children in a Pack directory take precedence over shared
        # Assistant categories. Future products can use this without code changes.
        owned = [card for card in _visible_svg_files(pack.directory) if card != face]
        if owned:
            membership = [card.stem for card in owned]
        elif pack.mode == "STORY":
            story = f"STORY-{pack.name}"
            if story == "STORY-Welcome-To-The-Lobby":
                story = "STORY-Lets-All-Go-to-the-Lobby"
            if not (projects_root / story).is_dir():
                unavailable = f"Story project is not authored: {story}"
            else:
                membership = [story]
        elif owner.name == "Cinter Assistant" and pack.mode == "COLLECTION":
            membership = [card.stem for card in cards if card.stem.startswith("MAKER-")]
        elif pack.mode == "CINTER":
            membership = [card.stem for card in cards if card.stem.startswith("CONV-")]
            if owner.name == "Cinter Assistant":
                membership += [card.stem for card in cards if card.stem.startswith("SOURCE-")]
        elif owner.name == "Identifire" and pack.mode in {"BREWERY", "IDENTIFIRE"}:
            # Registry and Conversation templates explicitly name their publisher.
            publisher = tuple(word for word in label if word != "assistant")
            if publisher == ("magic", "the", "gathering"):
                publisher = ("magic",)
            prefix = "CONV-" if pack.mode == "BREWERY" else "UCREG-"
            membership = [card.stem for card in cards if card.stem.startswith(prefix)
                          and (publisher == ("identifire",)
                               or _words(card.stem.removeprefix(prefix)) == publisher)]
        elif owner.name == "Lagomorph":
            # The authored Games manifest still declares both titles authoring.
            unavailable = "Lagomorph game delivery is not release-ready"
        else:
            # Category name, including the Experience/<category> hierarchy.
            # 'Creative Suite' and 'CraftMaster' own named subgroup folders.
            for card in cards:
                category = _words(card.parent.name)
                if category == label or (label and category[:len(label)] == label):
                    membership.append(card.stem)
                elif len(label) > 1 and label[-2:] == ("experience", "card") and category == label[:-2]:
                    membership.append(card.stem)
            if owner.name == "CraftMaster" and label == ("craftmaster",):
                membership = [card.stem for card in cards]
        # An authored, colocated metadata file can declare exact content for
        # cases the directory categories cannot express. No global catalog.
        metadata = pack.directory / "Pack.json"
        if metadata.is_file():
            declaration = json.loads(metadata.read_text(encoding="utf-8"))
            declared = declaration.get("cards")
            if not isinstance(declared, list) or not all(isinstance(item, str) and item for item in declared):
                raise ValueError(f"Invalid Pack cards declaration: {metadata}")
            membership = declared
            unavailable = "" if membership else "No declared content"
        if not membership and not unavailable:
            unavailable = "No authored content assigned to this Pack face"
        if len({name.casefold() for name in membership}) != len(membership):
            raise ValueError(f"Duplicate content in {pack.content_id}: {membership}")
        specs.append({
            "content_id": pack.content_id, "artifact_name": pack.content_id,
            "name": pack.name.replace("-", " "), "title": pack.name.replace("-", " "),
            "kind": pack.mode, "pack_path": face, "template": face.stem,
            "pack_template_path": face, "source_directory": pack.directory,
            "cards": sorted(membership, key=str.casefold),
            "required_count": len(membership), "expand_variants": False,
            "legacy_steam_app_id": str(pack.app_id) if pack.app_id and pack.app_id >= 1000000 else "",
            "unavailable_reason": unavailable,
        })
    return sorted(specs, key=lambda spec: spec["content_id"].casefold())


def print_pack_report(packs: list[AuthoredPack]) -> None:
    """Print the authored Pack inventory and its Steam DLC identities."""
    print("\nCINTERFORGE CONTENT PACK DISCOVERY")
    print("=" * 100)
    print(f"{'CONTENT ID':<64} ASSISTANT")
    print("-" * 100)
    for pack in sorted(packs, key=lambda item: item.content_id.casefold()):
        print(f"{pack.content_id:<64} {pack.assistant}")
    print("=" * 100)
    print(f"Total Packs: {len(packs)}")
    print(f"Unique content IDs: {len({pack.content_id.casefold() for pack in packs})}")


def main() -> int:
    """Inspect the real authored Pack folders without building or publishing."""
    import argparse

    parser = argparse.ArgumentParser(description="List CinterForge authored content Packs")
    parser.add_argument("plugins_root", type=Path, help="Path to CinterForgePlugins")
    parser.add_argument("--output-json", type=Path, default=None, help="Write full inventory as JSON")
    parser.add_argument("--summary-only", action="store_true", help="Only print Pack IDs")
    parser.add_argument("--expected-count", type=int, default=None, help="Optional expected Pack count")
    args = parser.parse_args()

    try:
        packs = discover_packs(args.plugins_root)
        if args.summary_only:
            print_pack_report(packs)
        else:
            inventory = build_source_inventory(args.plugins_root)
            print_source_inventory(inventory)
            if args.output_json is not None:
                import json
                args.output_json.parent.mkdir(parents=True, exist_ok=True)
                args.output_json.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
                print(f"Full inventory JSON: {args.output_json}")
        if args.expected_count is not None and len(packs) != args.expected_count:
            parser.exit(1, f"FAILED: Expected {args.expected_count} Packs, found {len(packs)}\n")
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"FAILED: {error}\n")
    return 0


def build_source_inventory(plugins_root: Path) -> dict:
    """Inventory authored sources without assuming assistant-wide files belong to a Pack.

    Ownership is explicit: files inside a Pack belong to that Pack; files outside
    Packs are assistant-shared candidates, not automatically assigned to a DLC.
    """
    from collections import Counter

    plugins_root = plugins_root.resolve()
    packs = discover_packs(plugins_root)
    assistants_root = (plugins_root.parent / "Builds/Templates/SVG"
                       if (plugins_root.parent / "Builds/Templates/SVG").is_dir()
                       else plugins_root / "Assistants")
    inventory = {"source_root": str(plugins_root), "packs": [], "assistants": [], "totals": {}}
    totals = Counter()
    for pack in sorted(packs, key=lambda item: (item.assistant, item.mode, item.name)):
        files = sorted(path for path in pack.directory.rglob("*") if path.is_file() and not path.name.startswith("."))
        relative_files = [str(path.relative_to(pack.directory)) for path in files]
        categories = classify_files(relative_files)
        entry = {
            "assistant": pack.assistant, "mode": pack.mode, "name": pack.name,
            "content_id": pack.content_id,
            "steam_dlc_id": pack.app_id,
            "directory": str(pack.directory.relative_to(plugins_root.parent)),
            "files": relative_files, "categories": categories,
        }
        inventory["packs"].append(entry)
        totals["packs"] += 1
        totals["pack_files"] += len(files)
        for category, names in categories.items():
            totals[f"pack_{category}"] += len(names)
    for assistant in sorted(path for path in assistants_root.iterdir() if path.is_dir() and not path.name.startswith(".")):
        pack_dirs = [pack.directory for pack in packs if pack.assistant == assistant.name]
        shared_files = []
        for path in sorted(assistant.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            if any(path.is_relative_to(pack_dir) for pack_dir in pack_dirs):
                continue
            shared_files.append(str(path.relative_to(assistant)))
        categories = classify_files(shared_files)
        inventory["assistants"].append({
            "name": assistant.name, "directory": str(assistant.relative_to(plugins_root.parent)),
            "pack_content_ids": [pack.content_id for pack in packs if pack.assistant == assistant.name],
            "shared_files": shared_files, "categories": categories,
            "ownership_note": "Assistant-level files are not automatically assigned to DLCs.",
        })
        totals["assistants"] += 1
        totals["assistant_shared_files"] += len(shared_files)
        for category, names in categories.items():
            totals[f"shared_{category}"] += len(names)
    # Authored migration inputs are discovered ONLY under CinterForgePlugins.
    # Builds is generated output and must never be treated as source material.
    inventory["migration_inputs"] = {
        "plugins": collect_migration_inputs(plugins_root),
    }
    for kind in ("xlsx", "csv", "psd"):
        totals[f"plugins_{kind}"] = len(inventory["migration_inputs"]["plugins"][kind])
    inventory["totals"] = dict(sorted(totals.items()))
    return inventory


def classify_files(paths: list[str]) -> dict[str, list[str]]:
    """Group every file by source type, retaining original paths."""
    categories = {name: [] for name in (
        "psd", "svg", "json", "cards", "rag_sources", "downloads",
        "spreadsheets", "code", "other",
    )}
    for filename in paths:
        path = Path(filename)
        suffix = path.suffix.lower()
        parts = {part.lower() for part in path.parts}
        if suffix == ".psd":
            category = "psd"
        elif suffix == ".svg":
            category = "svg"
        elif suffix in {".xlsx", ".xls", ".csv", ".tsv"}:
            category = "spreadsheets"
        elif "knowledge" in parts or "rag" in filename.lower():
            category = "rag_sources"
        elif "download" in filename.lower() or "sources" in filename.lower():
            category = "downloads"
        elif suffix in {".js", ".py", ".ts", ".sh"}:
            category = "code"
        elif suffix == ".json":
            category = "json"
        elif "card" in filename.lower():
            category = "cards"
        else:
            category = "other"
        categories[category].append(filename)
    return {category: files for category, files in categories.items() if files}


def print_source_inventory(inventory: dict) -> None:
    """Dump complete source relationships, not only the DLC folder names."""
    print("\nCINTERFORGE AUTHORED SOURCE INVENTORY")
    print("=" * 100)
    for assistant in inventory["assistants"]:
        print(f"\nASSISTANT: {assistant['name']}")
        print(f"  Content IDs: {', '.join(assistant['pack_content_ids']) or '(none)'}")
        print("  ASSISTANT-SHARED SOURCES (not automatically owned by a DLC):")
        for category, files in assistant["categories"].items():
            print(f"    {category.upper()} ({len(files)}):")
            for filename in files:
                print(f"      {filename}")
        for pack in inventory["packs"]:
            if pack["assistant"] != assistant["name"]:
                continue
            print(f"\n  PACK: {pack['content_id']}")
            print(f"    Folder: {pack['directory']}")
            for category, files in pack["categories"].items():
                print(f"    {category.upper()} ({len(files)}):")
                for filename in files:
                    print(f"      {filename}")
    print("\n" + "=" * 100)
    print("XLSX / CSV / PSD SOURCE INVENTORY (READ-ONLY)")
    for location, scan in inventory["migration_inputs"].items():
        print(f"\n  {location.upper()} ROOT: {scan['root']}")
        if not scan["exists"]:
            print("    NOT FOUND (nothing scanned)")
            continue
        for kind in ("xlsx", "csv", "psd"):
            print(f"    {kind.upper()} ({len(scan[kind])}):")
            for entry in scan[kind]:
                owner = entry.get("owner") or "unassigned"
                print(f"      {entry['path']}  [owner: {owner}]")
    print("\n" + "=" * 100)
    print("TOTALS")
    for key, value in inventory["totals"].items():
        print(f"  {key}: {value}")
    print("NOTE: Files outside Pack folders require explicit ownership rules before staging DLCs.")


def collect_migration_inputs(root: Path) -> dict:
    """Inventory XLSX/CSV/PSD sources recursively; never modify files.

    Paths are relative to CinterForgePlugins. Include the owning Pack's
    Steam DLC ID when the file lies within an authored Pack directory.
    """
    root = root.resolve()
    result = {"root": str(root), "exists": root.is_dir(), "xlsx": [], "csv": [], "psd": []}
    if not root.is_dir():
        return result

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        extension = path.suffix.lower().lstrip(".")
        if extension not in ("xlsx", "csv", "psd"):
            continue
        entry = {"path": path.relative_to(root).as_posix()}
        # Only an actual MODE-Name-ID directory establishes DLC ownership.
        for parent in path.parents:
            if parent == root:
                break
            match = PACK_PATTERN.fullmatch(parent.name)
            if match is not None and (parent.parent.name == "Packs" or parent.parent.name.startswith("Packs (")):
                entry["owner"] = f"PACK-{match.group('mode')}-{match.group('name')}"
                break
        result[extension].append(entry)
    return result


if __name__ == "__main__":
    raise SystemExit(main())


