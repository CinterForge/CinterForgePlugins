"""Discover authored DLC packs using their Steam App IDs in directory names.

Source of truth: CinterForgePlugins/Assistants/<Assistant>/Packs*/<MODE>-<Name>-<AppID>.
No static name-to-AppID table is maintained.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

PACK_PATTERN = re.compile(r"^(?P<mode>[A-Z]+)-(?P<name>.+)-(?P<app_id>[0-9]{7})$")


@dataclass(frozen=True)
class AuthoredPack:
    assistant: str
    mode: str
    name: str
    app_id: int
    directory: Path


def discover_packs(plugins_root: Path) -> list[AuthoredPack]:
    """Return DLC packs, failing on malformed folders or duplicate App IDs."""
    assistants_root = plugins_root / "Assistants"
    if not assistants_root.is_dir():
        raise FileNotFoundError(f"Assistant source directory not found: {assistants_root}")

    packs: list[AuthoredPack] = []
    app_ids: dict[int, Path] = {}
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
                    raise ValueError(f"Pack folder must be MODE-Name-7digitSteamAppID: {folder}")
                app_id = int(match.group("app_id"))
                if app_id in app_ids:
                    raise ValueError(
                        f"Duplicate Steam DLC App ID {app_id}: {app_ids[app_id]} and {folder}"
                    )
                app_ids[app_id] = folder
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


def print_pack_report(packs: list[AuthoredPack]) -> None:
    """Print the authored Pack inventory and its Steam DLC identities."""
    print("\nCINTERFORGE STEAM DLC PACK DISCOVERY")
    print("=" * 100)
    print(f"{'DLC APP ID':<12} {'MODE':<13} {'PACK':<48} ASSISTANT")
    print("-" * 100)
    for pack in sorted(packs, key=lambda item: (item.mode, item.name, item.app_id)):
        print(f"{pack.app_id:<12} {pack.mode:<13} {pack.name:<48} {pack.assistant}")
    print("=" * 100)
    print(f"Total Packs: {len(packs)}")
    print(f"Unique DLC IDs: {len({pack.app_id for pack in packs})}")
    print("SUCCESS: All discovered Packs have unique, valid Steam DLC IDs.\n")


def main() -> int:
    """Inspect the real authored Pack folders without building or publishing."""
    import argparse

    parser = argparse.ArgumentParser(description="List CinterForge authored Packs and Steam DLC IDs")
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
    assistants_root = plugins_root / "Assistants"
    inventory = {"source_root": str(plugins_root), "packs": [], "assistants": [], "totals": {}}
    totals = Counter()
    for pack in sorted(packs, key=lambda item: (item.assistant, item.mode, item.name)):
        files = sorted(path for path in pack.directory.rglob("*") if path.is_file() and not path.name.startswith("."))
        relative_files = [str(path.relative_to(pack.directory)) for path in files]
        categories = classify_files(relative_files)
        entry = {
            "assistant": pack.assistant, "mode": pack.mode, "name": pack.name,
            "steam_dlc_id": pack.app_id,
            "directory": str(pack.directory.relative_to(plugins_root)),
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
            "name": assistant.name, "directory": str(assistant.relative_to(plugins_root)),
            "pack_dlc_ids": [pack.app_id for pack in packs if pack.assistant == assistant.name],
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
        print(f"  DLC IDs: {', '.join(map(str, assistant['pack_dlc_ids'])) or '(none)'}")
        print("  ASSISTANT-SHARED SOURCES (not automatically owned by a DLC):")
        for category, files in assistant["categories"].items():
            print(f"    {category.upper()} ({len(files)}):")
            for filename in files:
                print(f"      {filename}")
        for pack in inventory["packs"]:
            if pack["assistant"] != assistant["name"]:
                continue
            print(f"\n  PACK: {pack['mode']}-{pack['name']} | STEAM DLC: {pack['steam_dlc_id']}")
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
            if match is not None:
                entry["owner"] = int(match.group("app_id"))
                break
        result[extension].append(entry)
    return result


if __name__ == "__main__":
    raise SystemExit(main())


