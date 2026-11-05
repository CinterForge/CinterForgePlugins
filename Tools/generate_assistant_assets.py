#!/usr/bin/env python3
"""Resolve Assistant template sources, run the existing asset generator, and reconcile outputs.

Run from the Cinter root.

This tool does not render PSDs itself. It owns the Assistant-layout adapter and
reconciliation report around the existing CinterForge asset generator:

    CinterForge/CinterForgeServer/cinter/build_cinterforge/generate_build_assets.py

It writes:

    ../Builds/Manifest/assistant_template_sources.json
    ../Builds/Manifest/assistant_templates_report.json

The report fails loudly for missing projects, missing PSDs, duplicate output
identities, undeclared source PSDs, missing generated outputs, or undeclared
outputs. Cinter's assistant-local PSD remains in CinterPlugins; it is never copied
into the generic Builds template input tree by this tool.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

BUILD_TOOLS_DIR = Path(__file__).resolve().parents[3] / "CinterForgeServer" / "cinter" / "build_cinterforge"
if str(BUILD_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_TOOLS_DIR))
from unicode_paths import assistant_project_entries, normalized_text, resolve_existing_path

CINTER_SERVER_ROOT = BUILD_TOOLS_DIR.parent.parent
if str(CINTER_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(CINTER_SERVER_ROOT))
from cinter.io.CinterFileIO import cinterforgeBuildsRootPath

PROJECTS_SCHEMA = "cinterforge.assistant-projects.v1"
TEMPLATES_SCHEMA = "cinterforge.assistant.templates.v1"
SOURCES_SCHEMA = "cinterforge.assistant-template-sources.v1"
REPORT_SCHEMA = "cinterforge.assistant-template-report.v1"
DEFAULT_PROJECTS = Path("CinterForge/CinterForgePlugins/Assistants/AssistantProjects.json")
DEFAULT_OUTPUT = None
DEFAULT_MANIFEST_DIR = None
DEFAULT_GENERATOR = Path(
    "CinterForge/CinterForgeServer/cinter/build_cinterforge/generate_build_assets.py"
)
DEFAULT_PRODUCTION_PSDS = Path("CinterForge/CinterForgePlugins/production_psds.csv")
OUTPUT_EXTENSIONS = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class SourceRecord:
    assistant_id: str
    project_path: str
    template_id: str
    kind: str
    pack_id: str | None
    source_kind: str
    source_path: str
    source_filename: str
    output_stem: str


def load_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    return value


def cinter_relative(path: Path, cinter_root: Path) -> str:
    try:
        value = path.resolve().relative_to(cinter_root.resolve()).as_posix()
    except ValueError:
        value = str(path.resolve())
    return normalized_text(value)


def resolve_declared_path(base: Path, relative: str, *, label: str) -> Path:
    requested = base / normalized_text(relative)
    try:
        return resolve_existing_path(requested, require_exists=True)
    except FileNotFoundError as exc:
        raise ValueError(f"{label}: requested={requested}") from exc


def load_projects(projects_file: Path, cinter_root: Path) -> list[Path]:
    """Load available Assistant projects using the shared optional-project policy.

    Required project paths still fail loudly. Optional external mirrors, such as
    Lagomorph on a machine without its Google Drive, are skipped because their
    published templates were already restored into Builds before this resolver
    runs.
    """
    config = load_object(projects_file)
    if config.get("schema") != PROJECTS_SCHEMA:
        raise ValueError(f"{projects_file}: unsupported schema {config.get('schema')!r}")
    values = config.get("projects")
    if not isinstance(values, list) or not values:
        raise ValueError(f"{projects_file}: projects must be a non-empty list")

    cinterforge_root = cinter_root / "CinterForge"
    projects: list[Path] = []
    seen: set[Path] = set()
    try:
        entries = assistant_project_entries(cinterforge_root)
    except Exception as exc:
        raise ValueError(f"{projects_file}: {exc}") from exc

    for entry in entries:
        relative = str(entry["relative"])
        if not bool(entry["available"]):
            print(
                "SKIPPED optional unavailable Assistant template project: "
                f"{relative}"
            )
            continue
        project = Path(entry["path"])
        if project in seen:
            raise ValueError(f"{projects_file}: duplicate project: {relative}")
        seen.add(project)
        if not project.is_dir():
            raise ValueError(f"{projects_file}: missing project directory: {relative}")
        projects.append(project)
    return projects


def resolve_source_base(
    source: dict[str, Any], project: Path, cinter_root: Path
) -> tuple[str, Path]:
    kind = source.get("kind")
    root_value = source.get("root", ".")
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"{project}/Templates.json: template_source.kind is required")
    if not isinstance(root_value, str) or not root_value.strip():
        raise ValueError(f"{project}/Templates.json: template_source.root is required")

    if kind == "assistant_local":
        base = resolve_declared_path(project, root_value, label=f"{project}/Templates.json: missing local template root")
        try:
            base.relative_to(project.resolve())
        except ValueError as exc:
            raise ValueError(f"{project}/Templates.json: local template root escapes project") from exc
        return kind, base

    if kind == "builds":
        # Builds paths are CinterForge-repo-relative by contract.
        base = resolve_declared_path(cinter_root / "CinterForge", root_value, label=f"{project}/Templates.json: missing Builds template root")
        return kind, base

    if kind in {"external", "google_drive"}:
        mirror = source.get("build_mirror") or source.get("mirror")
        if not isinstance(mirror, str) or not mirror.strip():
            raise ValueError(
                f"{project}/Templates.json: external source requires build_mirror"
            )
        return kind, resolve_declared_path(cinter_root / "CinterForge", mirror, label=f"{project}/Templates.json: missing external template mirror")

    raise ValueError(f"{project}/Templates.json: unsupported template source kind {kind!r}")


def _recover_missing_declared_psds(projects: list[Path], cinter_root: Path) -> list[str]:
    """Duplicate a same-kind PSD when a declared authoring PSD is missing.

    This is intentionally byte-for-byte copy-and-rename only. It exists for the
    one-time template-folder migration and never edits PSD contents.
    """
    declared=[]
    for project in projects:
        data=load_object(project / "Templates.json")
        source_kind, source_base = resolve_source_base(data.get("template_source", {}), project, cinter_root)
        for entry in data.get("templates", []):
            if not isinstance(entry, dict): continue
            kind=str(entry.get("kind") or "")
            root=source_base / str(entry.get("source_root") or ".")
            for filename in entry.get("source_files", []):
                declared.append((kind, root / str(filename), project.name))
    recovered=[]
    existing_by_kind={}
    for kind,path,_owner in declared:
        if path.is_file(): existing_by_kind.setdefault(kind,[]).append(path)
    for kind,path,owner in declared:
        if path.is_file(): continue
        candidates=existing_by_kind.get(kind,[])
        if not candidates and kind == "pack-card":
            candidates=existing_by_kind.get("feature-card",[])
        if not candidates:
            continue
        source=sorted(candidates,key=lambda x:x.name.casefold())[0]
        path.parent.mkdir(parents=True,exist_ok=True)
        import shutil
        shutil.copy2(source,path)
        recovered.append(f"{path.relative_to(cinter_root)} <- {source.relative_to(cinter_root)} ({kind}, {owner})")
    return recovered




def unavailable_external_assistants(cinter_root: Path) -> dict[str, dict[str, Any]]:
    status_path = cinterforgeBuildsRootPath(cinter_root / "CinterForge") / "Manifest" / "external_template_sources_status.json"
    if not status_path.is_file():
        return {}
    payload = load_object(status_path)
    rows = payload.get("sources")
    if not isinstance(rows, list):
        raise ValueError(f"{status_path}: sources must be a list")
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        assistant_id = str(row.get("assistant_id") or "").strip()
        if assistant_id and not bool(row.get("available")):
            result[assistant_id.casefold()] = row
    return result


def collect_sources(projects: list[Path], cinter_root: Path) -> tuple[list[SourceRecord], list[str], list[dict[str, Any]]]:
    records: list[SourceRecord] = []
    errors: list[str] = []
    output_owners: dict[str, str] = {}
    skipped_external: list[dict[str, Any]] = []
    unavailable = unavailable_external_assistants(cinter_root)

    for project in projects:
        templates_path = project / "Templates.json"
        if not templates_path.is_file():
            errors.append(f"missing {cinter_relative(templates_path, cinter_root)}")
            continue
        try:
            data = load_object(templates_path)
            if data.get("schema") != TEMPLATES_SCHEMA:
                raise ValueError(f"unsupported schema {data.get('schema')!r}")
            assistant_id = data.get("assistant_id")
            if not isinstance(assistant_id, str) or not assistant_id:
                raise ValueError("assistant_id is required")
            unavailable_status = unavailable.get(assistant_id.casefold())
            if unavailable_status is not None:
                skipped_external.append(dict(unavailable_status))
                print(
                    f"ASSISTANT TEMPLATE SKIP: assistant={assistant_id} reason=external-source-unavailable",
                    flush=True,
                )
                continue
            source_kind, source_base = resolve_source_base(
                data.get("template_source", {}), project, cinter_root
            )
        except ValueError as exc:
            errors.append(f"{templates_path}: {exc}")
            continue

        entries = data.get("templates")
        if not isinstance(entries, list):
            errors.append(f"{templates_path}: templates must be a list")
            continue

        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                errors.append(f"{templates_path}: template entry {index} must be an object")
                continue
            template_id = entry.get("template_id")
            kind = entry.get("kind")
            source_root = entry.get("source_root", ".")
            source_files = entry.get("source_files")
            if not isinstance(template_id, str) or not template_id:
                errors.append(f"{templates_path}: template entry {index} has no template_id")
                continue
            if not isinstance(kind, str) or not kind:
                errors.append(f"{templates_path}: template {template_id} has no kind")
                continue
            if not isinstance(source_root, str) or not source_root.strip():
                errors.append(f"{templates_path}: template {template_id} has no source_root")
                continue
            if not isinstance(source_files, list) or not all(
                isinstance(name, str) and name.strip() for name in source_files
            ):
                errors.append(
                    f"{templates_path}: template {template_id} source_files must be strings"
                )
                continue

            entry_root = resolve_declared_path(source_base, source_root, label=f"{templates_path}: template {template_id} missing source_root")
            if source_kind == "assistant_local":
                try:
                    entry_root.relative_to(project.resolve())
                except ValueError:
                    errors.append(
                        f"{templates_path}: template {template_id} source_root escapes project"
                    )
                    continue

            for filename in source_files:
                source_path = resolve_declared_path(entry_root, filename, label=f"{templates_path}: template {template_id} missing source PSD")
                stem = Path(filename).stem
                owner = f"{assistant_id}:{template_id}:{filename}"
                prior = output_owners.get(stem.casefold())
                if prior is not None:
                    errors.append(
                        f"duplicate generated output identity {stem}: {prior} and {owner}"
                    )
                else:
                    output_owners[stem.casefold()] = owner
                if not source_path.is_file():
                    errors.append(
                        f"missing source PSD: {cinter_relative(source_path, cinter_root)} "
                        f"({assistant_id}/{template_id})"
                    )
                records.append(
                    SourceRecord(
                        assistant_id=assistant_id,
                        project_path=cinter_relative(project, cinter_root),
                        template_id=template_id,
                        kind=kind,
                        pack_id=entry.get("pack_id") if isinstance(entry.get("pack_id"), str) else None,
                        source_kind=source_kind,
                        source_path=cinter_relative(source_path, cinter_root),
                        source_filename=filename,
                        output_stem=stem,
                    )
                )
    return records, errors, skipped_external


def production_inventory(path: Path) -> tuple[set[str], list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return set(), [f"missing production PSD inventory: {path}"]
    names: list[str] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if "psd" not in (reader.fieldnames or []):
            return set(), [f"{path}: missing psd column"]
        for row_index, row in enumerate(reader, start=2):
            name = (row.get("psd") or "").strip()
            if not name:
                errors.append(f"{path}:{row_index}: empty psd value")
                continue
            names.append(name)
    duplicates = sorted({name for name in names if names.count(name) > 1}, key=str.casefold)
    for name in duplicates:
        errors.append(f"{path}: duplicate PSD row {name}")
    return set(names), errors


def output_inventory(output_root: Path) -> dict[str, list[str]]:
    outputs: dict[str, list[str]] = {}
    if not output_root.is_dir():
        return outputs
    for path in sorted(output_root.rglob("*"), key=lambda item: str(item).casefold()):
        if not path.is_file() or path.suffix.lower() not in OUTPUT_EXTENSIONS:
            continue
        outputs.setdefault(path.stem.casefold(), []).append(path.as_posix())
    return outputs


def build_report(
    records: list[SourceRecord],
    source_errors: list[str],
    production_psds: set[str],
    production_errors: list[str],
    output_root: Path,
    cinter_root: Path,
    generator_result: dict[str, Any] | None,
) -> dict[str, Any]:
    declared_names = {record.source_filename for record in records}
    expected_stems = {record.output_stem.casefold(): record for record in records}
    outputs = output_inventory(output_root)

    missing_outputs = [
        record.output_stem
        for stem, record in sorted(expected_stems.items())
        if stem not in outputs
    ]
    duplicate_outputs = {
        stem: paths for stem, paths in outputs.items() if len(paths) > 1
    }
    undeclared_outputs = sorted(
        [paths[0] for stem, paths in outputs.items() if stem not in expected_stems],
        key=str.casefold,
    )

    production_missing = sorted(declared_names - production_psds, key=str.casefold)
    production_extra = sorted(production_psds - declared_names, key=str.casefold)
    errors = list(source_errors) + list(production_errors)
    if production_missing:
        errors.append(
            "production_psds.csv is missing declared PSDs: " + ", ".join(production_missing)
        )
    if production_extra:
        errors.append(
            "production_psds.csv contains undeclared PSDs: " + ", ".join(production_extra)
        )
    if missing_outputs:
        errors.append("missing generated outputs: " + ", ".join(missing_outputs))
    if duplicate_outputs:
        errors.append(
            "duplicate generated output stems: " + ", ".join(sorted(duplicate_outputs))
        )
    if undeclared_outputs:
        errors.append(
            "generated outputs not declared by an Assistant: "
            + ", ".join(undeclared_outputs)
        )

    return {
        "schema": REPORT_SCHEMA,
        "status": "valid" if not errors else "invalid",
        "assistant_count": len({record.assistant_id for record in records}),
        "declared_template_group_count": len(
            {(record.assistant_id, record.template_id) for record in records}
        ),
        "declared_psd_count": len(records),
        "declared_unique_psd_count": len(declared_names),
        "source_kind_counts": {
            kind: sum(1 for record in records if record.source_kind == kind)
            for kind in sorted({record.source_kind for record in records})
        },
        "production_psd_count": len(production_psds),
        "generated_output_count": sum(len(paths) for paths in outputs.values()),
        "generated_unique_stem_count": len(outputs),
        "output_root": cinter_relative(output_root, cinter_root),
        "missing_sources": [error for error in source_errors if error.startswith("missing source PSD")],
        "missing_outputs": missing_outputs,
        "duplicate_outputs": duplicate_outputs,
        "undeclared_outputs": undeclared_outputs,
        "production_inventory_missing": production_missing,
        "production_inventory_extra": production_extra,
        "generator": generator_result,
        "errors": errors,
        "sources": [asdict(record) for record in records],
    }


def run_assistant_builder(cinter_root: Path) -> dict[str, Any]:
    builder = cinter_root / "CinterForge" / "CinterForgePlugins" / "Assistants" / "tools" / "build_assistant.py"
    assistants_root = cinter_root / "CinterForge" / "CinterForgePlugins" / "Assistants"
    if not builder.is_file():
        raise FileNotFoundError(f"Assistant builder not found: {builder}")
    command = [sys.executable, str(builder), str(assistants_root), "--all", "--clean"]
    completed = subprocess.run(command, cwd=cinter_root, check=False)
    return {"command": command, "returncode": completed.returncode}


def write_production_inventory(path: Path, records: list[SourceRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(
        {(record.source_filename, record.kind, f"Assistant template owned by {record.assistant_id}/{record.template_id}.") for record in records},
        key=lambda row: row[0].casefold(),
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["psd", "template_type", "description"])
        writer.writerows(rows)


def run_generator(generator: Path, cinter_root: Path, repo_root: Path, sources_manifest: Path, generator_args: list[str]) -> dict[str, Any]:
    if not generator.is_file():
        raise FileNotFoundError(f"existing asset generator not found: {generator}")
    command = [
        sys.executable,
        str(generator),
        "--repo-root",
        str(repo_root),
        "--cinter-root",
        str(cinter_root),
        "--skip-examples",
        "--skip-dlc-update",
        "--skip-rags",
        "--mode",
        "setup",
        "--write-pack-archives",
        "--skip-pack-payload-cards",
    ] + list(generator_args)
    env = os.environ.copy()
    env["CINTERFORGE_ASSISTANT_TEMPLATE_SOURCES"] = str(sources_manifest)
    completed = subprocess.run(command, cwd=cinter_root, env=env, check=False)
    return {"command": command, "returncode": completed.returncode}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cinter-root", type=Path, default=Path.cwd())
    parser.add_argument("--projects", type=Path, default=DEFAULT_PROJECTS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--production-psds", type=Path, default=DEFAULT_PRODUCTION_PSDS)
    parser.add_argument("--generator", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--recover-missing-psds", action="store_true", help="Copy and rename a same-kind PSD for any missing declared PSD source.")
    parser.add_argument("--generator-arg", action="append", default=[], help="Argument passed through to generate_build_assets.py; may be repeated.")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Write the report but return success even when reconciliation fails.",
    )
    args = parser.parse_args()

    cinter_root = args.cinter_root.resolve()
    repo_root = cinter_root / "CinterForge"
    projects_file = (cinter_root / args.projects).resolve() if not args.projects.is_absolute() else args.projects.resolve()
    canonical_builds = cinterforgeBuildsRootPath(repo_root).resolve()
    output_option = args.output_root if args.output_root is not None else canonical_builds / "Templates" / "Output"
    manifest_option = args.manifest_dir if args.manifest_dir is not None else canonical_builds / "Manifest"
    output_root = (cinter_root / output_option).resolve()
    manifest_dir = (cinter_root / manifest_option).resolve()
    production_path = (cinter_root / args.production_psds).resolve() if not args.production_psds.is_absolute() else args.production_psds.resolve()
    generator = (cinter_root / args.generator).resolve() if not args.generator.is_absolute() else args.generator.resolve()

    # Generated output is exclusively the sibling of Cinter, never inside the checkout.
    canonical_builds = cinterforgeBuildsRootPath(repo_root).resolve()
    for label, target in (("output root", output_root), ("manifest directory", manifest_dir)):
        if not target.is_relative_to(canonical_builds):
            raise ValueError(f"{label} must be inside {canonical_builds}: {target}")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    try:
        builder_result = run_assistant_builder(cinter_root)
        if builder_result["returncode"] != 0:
            print(f"ASSISTANT BUILD FAILED: exit code {builder_result['returncode']}", file=sys.stderr)
            return 1
        projects = load_projects(projects_file, cinter_root)
        if args.recover_missing_psds:
            raise ValueError(
                "--recover-missing-psds is no longer supported; automatic PSD substitution can destroy authored template identity"
            )
        records, source_errors, skipped_external = collect_sources(projects, cinter_root)
    except ValueError as exc:
        print(f"ASSISTANT TEMPLATE RESOLUTION FAILED\n- {exc}", file=sys.stderr)
        return 1

    sources_manifest = manifest_dir / "assistant_template_sources.json"
    sources_manifest.write_text(
        json.dumps(
            {
                "schema": SOURCES_SCHEMA,
                "source_count": len(records),
                "skipped_external_assistants": skipped_external,
                "sources": [asdict(record) for record in records],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    write_production_inventory(production_path, records)

    generator_result: dict[str, Any] | None = None
    if source_errors:
        generator_result = {"command": None, "returncode": None, "skipped": "missing source PSDs"}
    elif not args.report_only:
        try:
            generator_result = run_generator(generator, cinter_root, repo_root, sources_manifest, args.generator_arg)
        except FileNotFoundError as exc:
            source_errors.append(str(exc))
        else:
            if generator_result["returncode"] != 0:
                source_errors.append(
                    f"existing asset generator failed with exit code {generator_result['returncode']}"
                )

    production_psds, production_errors = production_inventory(production_path)
    report = build_report(
        records,
        source_errors,
        production_psds,
        production_errors,
        output_root,
        cinter_root,
        generator_result,
    )
    report["skipped_external_assistants"] = skipped_external
    report["skipped_external_assistant_count"] = len(skipped_external)
    report_path = manifest_dir / "assistant_templates_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        "ASSISTANT TEMPLATE REPORT: "
        f"assistants={report['assistant_count']} "
        f"groups={report['declared_template_group_count']} "
        f"psds={report['declared_psd_count']} "
        f"outputs={report['generated_output_count']} "
        f"status={report['status']}"
    )
    print(f"SOURCES {sources_manifest}")
    print(f"REPORT {report_path}")
    if report["errors"]:
        for error in report["errors"]:
            print(f"- {error}", file=sys.stderr)
        return 0 if args.allow_incomplete else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
