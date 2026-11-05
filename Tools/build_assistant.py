#!/usr/bin/env python3
"""Validate, stage, and catalog CinterForge Assistant projects.

This builder is intentionally read-only with respect to runtime state. It stages
Assistant projects under the sibling Builds/Assistants and, when processing all
Assistants, generates one aggregate assistant_catalog.json. CinterSteam remains
authoritative for Included, Installed, Available, ownership, and platform state.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

BUILD_TOOLS_DIR = Path(__file__).resolve().parents[2] / "CinterForgeServer" / "cinter" / "build_cinterforge" / "common"
if str(BUILD_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_TOOLS_DIR))
from unicode_paths import assistant_project_entries, resolve_existing_path

REQUIRED = ("AssistantManifest.json", "Assistant.json", "Templates.json")
CATALOG_SCHEMA = "cinterforge.assistant-catalog.v2"
CATALOG_FILENAME = "assistant_catalog.json"
TEMPLATE_GROUPS = {
    "assistant-card": "assistant_cards",
    "card": "cards",
    "card-family": "cards",
    "experience-card-family": "cards",
    "pack-card": "pack_cards",
    "feature-card": "pack_cards",
    "installer": "installers",
    "source-card-family": "source_cards",
    "registry-card": "registry_cards",
}


def load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    return value


def plugin_inventory(plugin_root: Path) -> tuple[list[str], list[str]]:
    """Derive plugin IDs from owned JavaScript files and list companion assets."""
    if not plugin_root.is_dir():
        return [], []

    plugin_ids: list[str] = []
    assets: list[str] = []
    for path in sorted(plugin_root.rglob("*"), key=lambda item: str(item).casefold()):
        if not path.is_file() or path.name == "README.md":
            continue
        relative = path.relative_to(plugin_root).as_posix()
        if path.suffix.lower() == ".js":
            plugin_ids.append(path.stem)
        else:
            assets.append(relative)
    return sorted(set(plugin_ids), key=str.casefold), assets


def validate_dependencies(value: Any, errors: list[str]) -> list[dict[str, str]]:
    if not isinstance(value, list):
        errors.append("Assistant.json dependencies must be a list")
        return []

    dependencies: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, entry in enumerate(value):
        if not isinstance(entry, dict):
            errors.append(f"dependency entry {index} must be an object")
            continue
        dep_id = entry.get("id")
        name = entry.get("name")
        if not isinstance(dep_id, str) or not dep_id.strip():
            errors.append(f"dependency entry {index} has no valid id")
            continue
        if not isinstance(name, str) or not name.strip():
            errors.append(f"dependency {dep_id} has no valid name")
            continue
        if dep_id in seen:
            errors.append(f"duplicate dependency id {dep_id}")
            continue
        seen.add(dep_id)
        dependencies.append({"id": dep_id, "name": name})
    return dependencies


def validate_template_sources(
    project_root: Path,
    templates: dict[str, Any],
    errors: list[str],
) -> None:
    """Validate source files only when the Assistant owns them locally.

    Normal Assistants use Builds-managed PSD sources. Lagomorph uses its external
    authoring source. Cinter is the explicit assistant_local exception and keeps
    its PSD inside the Assistant project.
    """
    source = templates.get("template_source", {})
    if not isinstance(source, dict):
        errors.append("Templates.json template_source must be an object")
        return

    kind = source.get("kind")
    if kind != "assistant_local":
        return

    root_value = source.get("root", ".")
    if not isinstance(root_value, str) or not root_value.strip():
        errors.append("assistant_local template_source.root must be a non-empty string")
        return

    source_base = resolve_existing_path(project_root / root_value)
    try:
        source_base.relative_to(project_root.resolve())
    except ValueError:
        errors.append("assistant_local template_source.root must remain inside the Assistant project")
        return

    for index, entry in enumerate(templates.get("templates", [])):
        if not isinstance(entry, dict):
            continue
        template_id = entry.get("template_id", f"entry {index}")
        source_root = entry.get("source_root", ".")
        source_files = entry.get("source_files", [])
        if not isinstance(source_root, str) or not source_root.strip():
            errors.append(f"template {template_id} has no valid source_root")
            continue
        if not isinstance(source_files, list) or not all(
            isinstance(name, str) and name.strip() for name in source_files
        ):
            errors.append(f"template {template_id} source_files must be a list of non-empty strings")
            continue
        entry_root = resolve_existing_path(source_base / source_root)
        try:
            entry_root.relative_to(project_root.resolve())
        except ValueError:
            errors.append(f"template {template_id} source_root escapes the Assistant project")
            continue
        for filename in source_files:
            candidate = resolve_existing_path(entry_root / filename)
            if not candidate.is_file():
                errors.append(
                    f"template {template_id} missing assistant-local source file: "
                    f"{candidate.relative_to(project_root)}"
                )


def validate_project(root: Path) -> tuple[dict[str, Any], list[str]]:
    """Discover authored Assistant directories; never require retired manifests.

    Packs and Cards are owned by their Assistant directories. Builds is output.
    """
    errors: list[str] = []
    if not root.is_dir():
        return {}, [f"not an Assistant project directory: {root}"]
    # The directory itself defines an Assistant project; the historical
    # " Assistant" suffix is optional, not a validation requirement.
    assistant_id = root.name.removesuffix(" Assistant").casefold().replace(" ", "-")
    pack_groups = sorted((p for p in root.iterdir() if p.is_dir() and
                          (p.name == "Packs" or p.name.startswith("Packs ("))), key=lambda p: p.name)
    card_groups = sorted((p for p in root.iterdir() if p.is_dir() and
                          (p.name == "Cards" or p.name.startswith("Cards ("))), key=lambda p: p.name)
    packs: list[dict[str, Any]] = []
    seen_packs: set[str] = set()
    for group in pack_groups:
        for directory in sorted(group.iterdir()):
            if not directory.is_dir():
                continue
            if directory.name in seen_packs:
                errors.append(f"duplicate Pack directory: {directory.name}")
                continue
            seen_packs.add(directory.name)
            packs.append({"pack_id": directory.name, "source": str(directory.relative_to(root))})
    templates: list[dict[str, Any]] = []
    for group in card_groups:
        for directory in sorted(group.iterdir()):
            if not directory.is_dir():
                continue
            # Only Assistant-owned SVGs belong in this inventory. The global
            # canonical SVG catalog is not implicitly owned by every Assistant.
            for file in sorted(directory.rglob("*.svg")):
                templates.append({"template_id": file.stem, "kind": "card",
                                  "source": str(file.relative_to(root))})
    ids, assets = plugin_inventory(root / "PluginCode")
    assistant = {"assistant_id": assistant_id, "name": root.name,
                 "packs": [p["pack_id"] for p in packs], "dependencies": [],
                 "runtime": {}}
    manifest = {"assistant_id": assistant_id, "packs": assistant["packs"],
                "outputs": {"builds_root": f"Builds/Assistants/{assistant_id}"}}
    return {"root": root, "manifest": manifest, "assistant": assistant,
            "templates": {"templates": templates, "template_source": {"kind": "assistant-owned"}},
            "packs": packs, "dependencies": [], "plugin_ids": ids,
            "plugin_assets": assets}, errors


def canonical_stage_root(repo_root: Path, assistant_id: str) -> Path:
    assistant_id = str(assistant_id or "").strip()
    if not assistant_id:
        raise RuntimeError("Assistant id is required to resolve its canonical stage root")
    cinterforge_root = repo_root if repo_root.name.casefold() == "cinterforge" else repo_root / "CinterForge"
    if cinterforge_root.parent.name != "Cinter":
        raise RuntimeError(f"Expected Cinter/CinterForge source root: {cinterforge_root}")
    return cinterforge_root.parent.parent / "Builds" / "Assistants" / assistant_id

def stage(root: Path, repo_root: Path, clean: bool) -> tuple[Path, dict[str, Any]]:
    data, errors = validate_project(root)
    if errors:
        raise RuntimeError("\n".join(errors))

    output = canonical_stage_root(repo_root, data["assistant"]["assistant_id"])
    if clean and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    # Stage authored directories only; no synthesized or retired manifest inputs.
    for source in sorted(root.iterdir()):
        if not source.is_dir() or source.name.startswith(".") or source.name == "__pycache__":
            continue
        destination = output / source.name
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))

    report = {
        "assistant_id": data["assistant"]["assistant_id"],
        "source": str(root),
        "output": str(output),
        "packs": data["assistant"].get("packs", []),
        "templates": len(data["templates"].get("templates", [])),
        "plugin_ids": data["plugin_ids"],
        "plugin_assets": data["plugin_assets"],
        "status": "staged",
    }
    (output / "build-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return output, data


def assistant_projects(root: Path, repo_root: Path) -> list[Path]:
    """Load all available authoritative Assistant projects.

    Missing projects are allowed only when the same project is declared optional
    in ExternalAssistantProjects.json. Required projects still fail loudly.
    """
    projects: list[Path] = []
    seen_resolved: dict[Path, str] = {}
    cinterforge_root = root.parent.parent
    if cinterforge_root.name != "CinterForge" or root != cinterforge_root / "CinterForgePlugins" / "Assistants":
        raise ValueError(f"Expected CinterForgePlugins/Assistants under Cinter/CinterForge: {root}")
    for entry in assistant_project_entries(cinterforge_root):
        relative = str(entry["relative"])
        if not bool(entry["available"]):
            print(f"SKIPPED optional unavailable Assistant project: {relative}")
            continue
        project = Path(entry["path"])
        prior = seen_resolved.get(project)
        if prior is not None:
            raise ValueError(f"{relative} resolves to the same project as {prior}")
        seen_resolved[project] = relative
        projects.append(project)
    return projects


def validate_aggregate(projects: list[tuple[Path, dict[str, Any]]]) -> list[str]:
    errors: list[str] = []
    assistant_owners: dict[str, Path] = {}
    pack_owners: dict[str, str] = {}
    plugin_owners: dict[str, str] = {}
    output_owners: dict[str, str] = {}

    for root, data in projects:
        assistant_id = data["assistant"].get("assistant_id", "")
        prior_assistant = assistant_owners.get(assistant_id)
        if prior_assistant is not None:
            errors.append(f"duplicate assistant_id {assistant_id}: {prior_assistant} and {root}")
        else:
            assistant_owners[assistant_id] = root

        builds_root = data["manifest"].get("outputs", {}).get("builds_root", "")
        prior_output = output_owners.get(builds_root)
        if prior_output is not None:
            errors.append(f"duplicate outputs.builds_root {builds_root}: {prior_output} and {assistant_id}")
        else:
            output_owners[builds_root] = assistant_id

        for pack_id in data["assistant"].get("packs", []):
            prior_owner = pack_owners.get(pack_id)
            if prior_owner is not None:
                errors.append(f"Pack {pack_id} is owned by both {prior_owner} and {assistant_id}")
            else:
                pack_owners[pack_id] = assistant_id

        for plugin_id in data["plugin_ids"]:
            prior_owner = plugin_owners.get(plugin_id)
            if prior_owner is not None:
                errors.append(f"plugin {plugin_id} is owned by both {prior_owner} and {assistant_id}")
            else:
                plugin_owners[plugin_id] = assistant_id

    return errors


def grouped_template_ids(entries: list[Any]) -> dict[str, list[str]]:
    groups = {
        "assistant_cards": [], "cards": [], "pack_cards": [], "installers": [],
        "source_cards": [], "registry_cards": [], "other": [],
    }
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("template_id"):
            continue
        group = TEMPLATE_GROUPS.get(entry.get("kind"), "other")
        groups[group].append(entry["template_id"])
    return {key: value for key, value in groups.items() if value}


def catalog_entry(data: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    assistant = data["assistant"]
    manifest = data["manifest"]
    templates = data["templates"].get("templates", [])
    output = canonical_stage_root(repo_root, assistant["assistant_id"])

    return {
        "assistant_id": assistant["assistant_id"],
        "name": assistant.get("name", assistant["assistant_id"]),
        "version": assistant.get("version"),
        "category": assistant.get("category"),
        "platforms": assistant.get("platforms", []),
        "capabilities": assistant.get("capabilities", []),
        "dependencies": data["dependencies"],
        "owned_pack_ids": assistant.get("packs", []),
        "template_source": data["templates"].get("template_source", {}),
        "template_ids_by_kind": grouped_template_ids(templates),
        "template_count": len(templates),
        "plugin_ids": data["plugin_ids"],
        "plugin_assets": data["plugin_assets"],
        "staged_path": str(output),
        "cloudflare_root": manifest.get("outputs", {}).get("cloudflare_root"),
        "runtime_projection": manifest.get("outputs", {}).get("runtime_projection"),
        "runtime": assistant.get("runtime", {}),
        "validation_status": "valid",
    }


def write_catalog(projects: list[tuple[Path, dict[str, Any]]], repo_root: Path) -> Path:
    cinterforge_root = repo_root if repo_root.name.casefold() == "cinterforge" else repo_root / "CinterForge"
    builds_root = canonical_stage_root(cinterforge_root, "_catalog").parent
    builds_root.mkdir(parents=True, exist_ok=True)
    catalog_path = builds_root / CATALOG_FILENAME
    entries = sorted(
        (catalog_entry(data, repo_root) for _, data in projects),
        key=lambda entry: entry["assistant_id"].casefold(),
    )
    catalog = {
        "schema": CATALOG_SCHEMA,
        "assistant_count": len(entries),
        "pack_count": sum(len(entry["owned_pack_ids"]) for entry in entries),
        "template_count": sum(entry["template_count"] for entry in entries),
        "plugin_count": sum(len(entry["plugin_ids"]) for entry in entries),
        "assistants": entries,
    }
    catalog_path.write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return catalog_path


def process_one(root: Path, repo_root: Path, validate_only: bool, clean: bool) -> tuple[bool, dict[str, Any] | None]:
    data, errors = validate_project(root)
    if errors:
        print(f"VALIDATION FAILED: {root}", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return False, None
    print(
        f"VALID {data['assistant']['assistant_id']}: "
        f"packs={len(data['assistant'].get('packs', []))} "
        f"templates={len(data['templates'].get('templates', []))} "
        f"plugins={len(data['plugin_ids'])}"
    )
    if not validate_only:
        output, staged_data = stage(root, repo_root, clean)
        print(f"STAGED {output}")
        data = staged_data
    return True, data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("assistant_root", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--all", action="store_true", help="Process every authored Assistant project under Assistants.")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    assistant_root = args.assistant_root.resolve()
    if args.all:
        try:
            projects = assistant_projects(assistant_root, repo_root)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if not projects:
            print(f"No Assistant projects found under {assistant_root}", file=sys.stderr)
            return 1
        successful = True
        validated: list[tuple[Path, dict[str, Any]]] = []
        for project in projects:
            ok, data = process_one(project, repo_root, args.validate_only, args.clean)
            successful = ok and successful
            if ok and data is not None:
                validated.append((project, data))
        if not successful:
            return 1
        if len(validated) != len(projects):
            validated_paths = {project.resolve() for project, _ in validated}
            missing_projects = [
                project for project in projects if project.resolve() not in validated_paths
            ]
            print("PROJECT MANIFEST VALIDATION FAILED", file=sys.stderr)
            print(
                f"- Assistant discovery found {len(projects)} projects, "
                f"but only {len(validated)} validated",
                file=sys.stderr,
            )
            for project in missing_projects:
                print(f"- missing validated project: {project}", file=sys.stderr)
            return 1
        aggregate_errors = validate_aggregate(validated)
        if aggregate_errors:
            print("AGGREGATE VALIDATION FAILED", file=sys.stderr)
            for error in aggregate_errors:
                print(f"- {error}", file=sys.stderr)
            return 1
        print(
            "VALID AGGREGATE: "
            f"assistants={len(validated)} "
            f"packs={sum(len(data['assistant'].get('packs', [])) for _, data in validated)} "
            f"templates={sum(len(data['templates'].get('templates', [])) for _, data in validated)}"
        )
        if not args.validate_only:
            print(f"CATALOG {write_catalog(validated, repo_root)}")
        return 0

    ok, _ = process_one(assistant_root, repo_root, args.validate_only, args.clean)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
