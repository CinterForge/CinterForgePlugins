#!/usr/bin/env python3
"""Verify generated asset products before advancing the applied-input checkpoint.

Only reads generated outputs. Never repairs, downloads, or alters installed DLC.
"""

import argparse
import hashlib
import re
import struct
import xml.etree.ElementTree as ET
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile



def verify_staged_products(builds_root: Path, repo_root: Path) -> dict:
    """Fast release handoff: check the discovered Pack catalog and staged cards.

    Update Assets owns this contract. Do not traverse models, Registry images,
    source repositories, or the entire Builds tree to verify generated Design
    products. The Pack stager has already checksum-verified its copies.
    """
    errors: list[str] = []

    def read_json(path: Path) -> dict:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("expected a JSON object")
            return value
        except (OSError, ValueError) as exc:
            errors.append(f"Missing/invalid canonical Pack JSON: {path}: {exc}")
            return {}

    canonical_path = builds_root / "Intermediates/Packs/manifest.json"
    canonical = read_json(canonical_path)
    catalog_files = (
        repo_root / "CinterForgeWebApp/static/Code/Workspaces/Collection/cinterforge_packs.json",
        repo_root / "CinterForgeWebApp/data/cinterforge_packs.json",
    )
    # Both WebApp catalogs are generated from the same discovered records. An
    # old checked-in list must not silently supersede the freshly built list.
    for path in catalog_files:
        catalog = read_json(path)
        if catalog and canonical and catalog != canonical:
            errors.append(f"Stale Collection Pack catalog; regenerate with --update-assets: {path}")

    dlc = read_json(builds_root / "Packs/Manifest/pack_dlc_manifest.json")
    packs = canonical.get("packs")
    dlc_packs = dlc.get("packs")
    if not isinstance(packs, list) or not packs:
        errors.append(f"No discovered Packs in canonical manifest: {canonical_path}")
        packs = []
    if not isinstance(dlc_packs, list) or not dlc_packs:
        errors.append("Pack distribution manifest has no entries")
        dlc_packs = []

    def identities(entries: list, label: str) -> set[str]:
        seen = set()
        for entry in entries:
            if not isinstance(entry, dict):
                errors.append(f"{label} has a non-object Pack entry")
                continue
            identity = str(entry.get("content_id") or "")
            if not re.fullmatch(r"PACK-[A-Za-z0-9][A-Za-z0-9_-]*", identity):
                errors.append(f"{label} has invalid content ID: {identity!r}")
                continue
            key = identity.casefold()
            if key in seen:
                errors.append(f"{label} has duplicate content ID: {identity}")
            seen.add(key)
        return seen

    discovered_ids = identities(packs, "Collection")
    distribution_ids = identities(dlc_packs, "Distribution")
    if discovered_ids != distribution_ids:
        errors.append(
            f"Collection/Distribution Pack discovery differs: "
            f"missing_from_distribution={sorted(discovered_ids - distribution_ids)} "
            f"missing_from_collection={sorted(distribution_ids - discovered_ids)}"
        )
    if dlc and dlc.get("schema") != "cinterforge.pack_dlc_manifest.v1":
        errors.append("Unexpected Pack distribution manifest schema")
    if canonical and canonical.get("count") != len(packs):
        errors.append("Canonical Pack manifest count differs from discovered entries")

    def payload_index(entries: list) -> dict[str, list[str]]:
        return {
            str(row["content_id"]).casefold(): sorted(str(card) for card in (row.get("payload_cards") or []))
            for row in entries if isinstance(row, dict) and row.get("content_id")
        }

    source_payloads = payload_index(packs)
    for identity, payloads in payload_index(dlc_packs).items():
        if identity in source_payloads and payloads != source_payloads[identity]:
            errors.append(f"Stale Pack payload mapping between Collection and Distribution: {identity}")

    unavailable = canonical.get("unavailable_packs", [])
    if unavailable != dlc.get("unavailable_packs", []):
        errors.append("Unavailable Pack inventory differs between Collection and distribution")
    unavailable_ids = {str(row.get("content_id", "")).casefold() for row in unavailable}
    if (discovered_ids & unavailable_ids or
            canonical.get("discovered_count") != len(discovered_ids) + len(unavailable_ids)):
        errors.append("Pack discovery count or availability status is inconsistent")

    staged = builds_root / "Packs/Staged"
    expected_names: set[str] = set()
    for entry in dlc_packs:
        if not isinstance(entry, dict):
            continue
        payloads = entry.get("payload_cards")
        if not isinstance(payloads, list) or not payloads:
            errors.append(f"Pack has no staged payload cards: {entry.get('pack_name')}")
            continue
        for source in payloads:
            name = Path(str(source)).name
            if name != f"{entry.get('content_id')}.jpg":
                errors.append(f"Payload filename does not match Pack content ID: {name}")
            if not name.lower().endswith(".jpg") or not name:
                errors.append(f"Invalid Pack payload filename: {source!r}")
                continue
            if name in expected_names:
                errors.append(f"Duplicate flat Pack payload filename: {name}")
            expected_names.add(name)
            path = staged / name
            if not path.is_file():
                errors.append(f"Staged Pack card missing: {path}")
            elif path.stat().st_size < 4 or path.open("rb").read(3) != b"\xff\xd8\xff":
                errors.append(f"Staged Pack card is not a JPEG: {path}")
            else:
                original = Path(str(source).removeprefix("repo:"))
                if not original.is_absolute():
                    original = builds_root / str(original).removeprefix("Builds/")
                if not original.is_file():
                    errors.append(f"Original Pack payload is missing: {original}")
                else:
                    with original.open("rb") as a, path.open("rb") as b:
                        if hashlib.file_digest(a, "sha256").digest() != hashlib.file_digest(b, "sha256").digest():
                            errors.append(f"Staged Pack payload differs from Build output: {path}")
    if staged.is_dir():
        actual_names = {path.name for path in staged.glob("*.jpg") if path.is_file()}
        if extra := actual_names - expected_names:
            errors.append(f"Obsolete staged Pack cards: {sorted(extra)}")
    elif expected_names:
        errors.append(f"Staged Pack destination is missing: {staged}")

    return {
        "schema": "cinterforge.update-assets-staged-verification.v1",
        "ok": not errors,
        "packs_checked": len(discovered_ids),
        "cards_checked": len(expected_names),
        "unavailable_packs": unavailable,
        "errors": errors,
    }


def _authored_svg_paths(svg_root: Path):
    """Use the same authored-file boundary as canonical SVG generation."""
    for path in sorted(svg_root.rglob("*.svg")):
        if path.is_file() and not any(
            part.startswith(".") or part == "__MACOSX"
            for part in path.relative_to(svg_root).parts
        ):
            yield path


def verify_template_selection(builds_root: Path, templates: list, *, full_build: bool) -> list[str]:
    """Verify the selection contract belonging to this invocation.

    A full Plugins Build owns every current SVG and never consumes a legacy
    Update Artwork selection. An explicitly selective run retains the strict
    requirement to account for each requested template.
    """
    errors: list[str] = []
    if full_build:
        svg_root = builds_root / "Templates/SVG"
        output_root = builds_root / "Templates/Output"
        expected: dict[str, Path] = {}
        for source in _authored_svg_paths(svg_root):
            key = source.stem.casefold()
            if key in expected:
                errors.append(f"Duplicate canonical SVG identity: {expected[key]} and {source}")
            expected[key] = source
        if not expected:
            errors.append(f"No canonical SVG templates found: {svg_root}")
        seen: set[str] = set()
        for item in templates:
            if not isinstance(item, dict):
                errors.append("Malformed template generation record")
                continue
            name = str(item.get("template", ""))
            key = name.casefold()
            if key in seen:
                errors.append(f"Duplicate template generation record: {name}")
            seen.add(key)
            source = expected.get(key)
            if source is None:
                errors.append(f"Generation report contains noncanonical template: {name}")
                continue
            if Path(item.get("source") or "").resolve() != source.resolve():
                errors.append(f"Template {name}: generation report source does not match canonical SVG {source}")
            output = output_root / f"{source.stem}.jpg"
            if Path(item.get("output") or "").resolve() != output.resolve():
                errors.append(f"Template {name}: generation report output does not match {output}")
        missing = sorted(expected[key].stem for key in expected.keys() - seen)
        if missing:
            errors.append(f"Canonical templates absent from full generation report: {missing}")
        return errors

    dirty_file = builds_root / "Intermediates/Dirty/Assets/dirty_targets.json"
    if not dirty_file.is_file():
        return errors
    try:
        dirty = json.loads(dirty_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"Cannot parse {dirty_file}: {error}"]
    requested = dirty.get("dirty_templates") if isinstance(dirty, dict) else None
    if not isinstance(requested, list) or not all(isinstance(name, str) for name in requested):
        return [f"Dirty target report has invalid dirty_templates: {dirty_file}"]
    selected = {str(item.get("template", "")).casefold() for item in templates if isinstance(item, dict)}
    missing = sorted(name for name in requested if name.casefold() not in selected)
    if missing:
        errors.append(f"Dirty templates absent from generation report: {missing}")
    return errors


def verify(builds_root: Path, *, full_build: bool = False) -> dict:
    plugins_root = Path(__file__).resolve().parents[3]
    if str(plugins_root) not in sys.path:
        sys.path.insert(0, str(plugins_root))
    from pipeline.payloads import template_payload_reference, template_reference_member, converter_sources

    reference_cache = {}
    errors = []
    warnings = []
    templates = []
    packs = []
    inspections = {"directories": [], "svg": [], "cards": [], "archives": [], "model_ownership": {}, "card_content": []}
    template_report = builds_root / "Templates/Manifest/template_generation_report.json"
    validation_report = builds_root / "Templates/Manifest/template_validation_report.json"
    def load(path: Path):
        if not path.is_file():
            errors.append(f"Required report missing: {path}")
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            errors.append(f"Cannot parse {path}: {error}")
            return None

    generation = load(template_report)
    validation = load(validation_report)
    if isinstance(generation, dict):
        templates = generation.get("templates", [])
        if not isinstance(templates, list):
            errors.append("Template generation report has no valid templates list")
            templates = []
        for item in templates:
            if not isinstance(item, dict):
                errors.append("Malformed template generation record")
                continue
            name = item.get("template", "<unknown>")
            output = Path(item.get("output") or "")
            if item.get("status") not in ("unchanged", "generated"):
                errors.append(f"Template {name}: unexpected generation status {item.get('status')}")
            if not output.is_file() or output.stat().st_size == 0:
                errors.append(f"Template {name}: missing or empty output: {output}")
            else:
                with output.open("rb") as stream:
                    if stream.read(3) != b"\xff\xd8\xff":
                        errors.append(f"Template {name}: output is not JPEG: {output}")
    if isinstance(validation, dict):
        if validation.get("status") != "valid" or validation.get("missing_outputs"):
            errors.append("Canonical SVG validation did not pass")
        for item in validation.get("templates", []):
            if item.get("status") != "present":
                errors.append(f"Canonical SVG output missing: {item.get('template')}")
        # The validation report is produced only when assets are generated.
        # On clean runs it may still list JPEGs that have since been deleted.
        # Inspect the current output directory instead of repeating stale data.
        svg_root = builds_root / "Templates/SVG"
        output_root = builds_root / "Templates/Output"
        if not svg_root.is_dir() or not output_root.is_dir():
            errors.append("Canonical SVG or JPEG output directory is missing")
        else:
            svg_names = {
                path.stem.casefold()
                for path in _authored_svg_paths(svg_root)
            }
            output_files = {
                path.stem.casefold(): path
                for path in output_root.glob("*.jpg")
                if path.is_file() and not path.name.startswith(".")
            }
            unmatched = sorted(
                str(path)
                for name, path in output_files.items()
                if name not in svg_names
            )
            missing = sorted(name for name in svg_names if name not in output_files)
            if missing:
                errors.append(f"Canonical SVGs missing generated JPEGs: {missing}")
            if unmatched:
                warnings.append(
                    f"{len(unmatched)} historical JPEG outputs have no canonical SVG: "
                    + ", ".join(unmatched)
                )

    if isinstance(generation, dict):
        errors.extend(verify_template_selection(builds_root, templates, full_build=full_build))

    # Pack metadata is produced beside each Pack ZIP. Validate every declared
    # intermediate, including unchanged archives reused by this incremental run.
    pack_root = builds_root / "Intermediates/Packs"
    if not pack_root.is_dir():
        errors.append(f"Pack intermediates directory missing: {pack_root}")
    else:
        manifests = sorted(pack_root.glob("*.json"))
        if not manifests:
            errors.append(f"No Pack manifests found: {pack_root}")
        for manifest_path in manifests:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                errors.append(f"Cannot parse Pack manifest {manifest_path}: {error}")
                continue
            if not isinstance(manifest, dict) or "cards" not in manifest:
                continue  # Other generated JSON files are not Pack manifests.
            archive_path = manifest_path.with_suffix(".zip")
            record = {"pack": manifest_path.stem, "archive": str(archive_path)}
            packs.append(record)
            if not archive_path.is_file():
                errors.append(f"Pack archive missing: {archive_path}")
                continue
            try:
                with zipfile.ZipFile(archive_path) as archive:
                    bad_entry = archive.testzip()
                    if bad_entry:
                        errors.append(f"Pack {manifest_path.stem}: corrupt ZIP entry {bad_entry}")
                    record["entries"] = len(archive.namelist())
                    if not record["entries"]:
                        errors.append(f"Pack {manifest_path.stem}: empty archive")
            except (OSError, zipfile.BadZipFile) as error:
                errors.append(f"Pack {manifest_path.stem}: unreadable archive: {error}")
        if not packs:
            errors.append("No Pack manifests with card lists found")

    # Scan generated products independently of dirty selection. Never read
    # multi-gigabyte models or include card binaries in diagnostics.
    for relative in ("Templates/SVG", "Templates/Output", "Templates", "MODS", "Packs", "Intermediates/Packs", "Intermediates/Packs/PackMasters", "Packs/Manifest", "Packs/Built/Catalog"):
        directory = builds_root / relative
        record = {"path": relative, "exists": directory.is_dir(), "files": 0, "bytes": 0, "extensions": {}}
        if directory.is_dir():
            counts = Counter()
            for file in directory.rglob("*"):
                if not file.is_file() or file.is_symlink() or any(
                    part.startswith(".") or part == "__MACOSX"
                    for part in file.relative_to(directory).parts
                ):
                    continue
                record["files"] += 1
                record["bytes"] += file.stat().st_size
                counts[file.suffix.lower() or "<none>"] += 1
            record["extensions"] = dict(sorted(counts.items()))
        inspections["directories"].append(record)

    svg_root = builds_root / "Templates/SVG"
    if not svg_root.is_dir():
        errors.append(f"Canonical SVG directory missing: {svg_root}")
    else:
        for path in _authored_svg_paths(svg_root):
            item = {"path": str(path.relative_to(builds_root)), "bytes": path.stat().st_size}
            try:
                document = ET.parse(path)
                element = document.getroot()
                item["root"] = element.tag
                item["viewBox"] = element.get("viewBox")
                item["width"] = element.get("width")
                item["height"] = element.get("height")
                item["elements"] = sum(1 for _ in element.iter())
                item["images"] = sum(1 for e in element.iter() if e.tag.rsplit("}", 1)[-1] == "image")
                item["ids"] = [e.get("id") for e in element.iter() if e.get("id")][:150]
                if element.tag.rsplit("}", 1)[-1] != "svg":
                    errors.append(f"Invalid SVG root: {path}")
            except (ET.ParseError, OSError) as error:
                item["error"] = str(error)
                errors.append(f"SVG parse failure {path}: {error}")
            inspections["svg"].append(item)

    # JPEG structure, EXIF offset, and payload header inspection. We inspect
    # the actual trailing bytes, not merely a declared asset manifest.
    card_roots = [builds_root / name for name in ("Templates/Output", "Templates", "MODS", "Packs")]
    seen = set()
    for directory in card_roots:
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.jpg")):
            if path in seen or path.is_symlink() or any(
                part.startswith(".") or part == "__MACOSX"
                for part in path.relative_to(directory).parts
            ):
                continue
            seen.add(path)
            item = {"path": str(path.relative_to(builds_root)), "bytes": path.stat().st_size}
            try:
                with path.open("rb") as stream:
                    head = stream.read(min(path.stat().st_size, 1024 * 1024))
                    if not head.startswith(b"\xff\xd8"):
                        raise ValueError("missing JPEG SOI")
                    marker = re.search(rb"AI Control Data: (\d{16})", head)
                    item["offset_declared"] = int(marker.group(1)) if marker else None
                    if marker:
                        offset = item["offset_declared"]
                        item["payload_bytes"] = path.stat().st_size - offset
                        if offset <= 0 or offset >= path.stat().st_size:
                            raise ValueError("EXIF payload offset outside file")
                        stream.seek(offset)
                        item["payload_header_hex"] = stream.read(64).hex()
                        item["payload_header_ascii"] = bytes.fromhex(item["payload_header_hex"]).decode("ascii", "replace")
                        stream.seek(offset)
                        header = stream.read(28)
                        if len(header) != 28:
                            raise ValueError("truncated CinterForge payload header")
                        if header[:8] != b"04200420":
                            raise ValueError("invalid CinterForge payload magic")
                        header_size, version, width, height, table_size = struct.unpack("<IIIII", header[8:])
                        item["payload_version"] = version
                        item["artwork_dimensions"] = [width, height]
                        if table_size % 8 or table_size < 16 or table_size > 8 * 100000:
                            raise ValueError("invalid payload offset table size")
                        offsets = struct.unpack("<" + "Q" * (table_size // 8), stream.read(table_size))
                        if offsets[0] < 28 + table_size or offsets[-1] != item["payload_bytes"]:
                            raise ValueError("payload offset table boundaries invalid")
                        if any(a >= b for a, b in zip(offsets, offsets[1:])):
                            raise ValueError("payload offsets not strictly increasing")
                        item["block_sizes"] = [b - a for a, b in zip(offsets, offsets[1:])]
                        item["payload_offsets"] = list(offsets)
                        if version == 3 and len(offsets) > 2:
                            stream.seek(offset + offsets[1])
                            manifest_size = offsets[2] - offsets[1]
                            if manifest_size > 16 * 1024 * 1024:
                                raise ValueError("embedded asset manifest unexpectedly large")
                            manifest = json.loads(stream.read(manifest_size).decode("utf-8"))
                            if manifest.get("format") != "cinterforge.payload.assets":
                                raise ValueError("embedded payload asset manifest format mismatch")
                            assets = manifest.get("assets")
                            if not isinstance(assets, list):
                                raise ValueError("embedded payload asset list missing")
                            item["embedded_assets"] = []
                            for asset in assets:
                                if not isinstance(asset, dict):
                                    errors.append(f"Card {path}: malformed embedded asset entry")
                                    continue
                                block = asset.get("block")
                                record = {key: asset.get(key) for key in ("path", "type", "role", "mime", "block")}
                                if not isinstance(block, int) or not 0 <= block < len(item["block_sizes"]):
                                    errors.append(f"Card {path}: asset {record.get('path')} references invalid block {block}")
                                else:
                                    record["block_bytes"] = item["block_sizes"][block]
                                item["embedded_assets"].append(record)
                    else:
                        item["payload_bytes"] = 0
            except (OSError, ValueError, struct.error) as error:
                item["error"] = str(error)
                errors.append(f"Card inspection failure {path}: {error}")
            inspections["cards"].append(item)

    # Archive central-directory inventories and integrity checks without
    # putting large archives into the diagnostic bundle.
    archive_roots = [builds_root / name for name in ("Intermediates/Packs", "Intermediates/Packs/PackMasters", "Packs")]
    visited = set()
    for directory in archive_roots:
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.zip")):
            if path in visited or path.is_symlink():
                continue
            visited.add(path)
            item = {"path": str(path.relative_to(builds_root)), "bytes": path.stat().st_size}
            try:
                with zipfile.ZipFile(path) as archive:
                    members = archive.infolist()
                    item["entries"] = len(members)
                    item["uncompressed_bytes"] = sum(m.file_size for m in members)
                    item["member_names"] = [m.filename for m in members[:1000]]
                    item["member_names_truncated"] = len(members) > 1000
                    # Check ZIP structure, and verify CRC of smaller archives.
                    if path.stat().st_size <= 128 * 1024 * 1024:
                        bad = archive.testzip()
                        if bad:
                            raise ValueError(f"CRC failure: {bad}")
                    else:
                        item["crc_check"] = "skipped-large-archive"
            except (OSError, zipfile.BadZipFile, ValueError) as error:
                item["error"] = str(error)
                errors.append(f"Archive inspection failure {path}: {error}")
            inspections["archives"].append(item)

    # Compare the actual embedded canonical SVG bytes with the generated source.
    # This checks real payload contents rather than trusting manifest filenames.
    for card in inspections["cards"]:
        relative_path = Path(card["path"])
        if relative_path.parent not in (Path("Templates/Output"), Path("Templates/Installers")):
            continue
        matches = [p for p in _authored_svg_paths(svg_root) if p.stem == relative_path.stem]
        if len(matches) != 1:
            # Historical output handling is already covered by the canonical
            # template validation report.
            continue
        expected_svg = matches[0]
        # Preserve every ordinary native Card asset, including binary
        # thumbnails, scripts, artwork and experience content. Only declared
        # JSON blocks are decoded as JSON, not the whole asset inventory.
        assets = card.get("embedded_assets", [])
        offsets = card.get("payload_offsets", [])
        try:
            def read_json_block(stream, block):
                if not isinstance(block, int) or not 0 <= block < len(offsets) - 1:
                    raise ValueError(f"invalid JSON block {block}")
                size = offsets[block + 1] - offsets[block]
                stream.seek(card["offset_declared"] + offsets[block])
                return json.loads(stream.read(size).decode("utf-8"))

            with (builds_root / relative_path).open("rb") as stream:
                metadata = read_json_block(stream, 0)
                if (not isinstance(metadata, dict)
                        or metadata.get("template_id") != expected_svg.stem
                        or not isinstance(metadata.get("uci"), str) or not metadata["uci"].strip()
                        or not isinstance(metadata.get("templatePlugin"), dict)
                        or not metadata["templatePlugin"]
                        or any(key not in metadata for key in ("pluginType", "cardType", "workspaceRoles"))):
                    raise ValueError("missing or inconsistent template identity and plugin metadata")
                for asset in assets:
                    if (asset.get("mime") == "application/json"
                            or asset.get("type") in ("json", "json_blob", "properties_json", "metadata")
                            or str(asset.get("path") or "").lower().endswith(".json")):
                        try:
                            read_json_block(stream, asset.get("block"))
                        except (UnicodeError, ValueError) as exc:
                            raise ValueError(f"invalid declared JSON asset {asset.get('path')}: {exc}") from exc
                expected = template_payload_reference(plugins_root, builds_root, expected_svg.stem,
                                                      cache=reference_cache)
                if expected is not None:
                    member = template_reference_member(expected_svg.stem, expected)
                    matches = [asset for asset in assets if asset.get("path") == member]
                    if metadata.get("payload_reference") != expected:
                        raise ValueError(f"missing or stale model/database payload reference: {member}")
                    if relative_path.parent == Path("Templates/Output") and (
                            len(matches) != 1 or read_json_block(stream, matches[0].get("block")) != expected):
                        raise ValueError(f"missing or stale embedded payload reference: {member}")
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            errors.append(f"Card {card['path']}: {exc}")
        if relative_path.parent == Path("Templates/Installers"):
            output = builds_root / "Templates/Output" / relative_path.name
            with output.open("rb") as left, (builds_root / relative_path).open("rb") as right:
                if hashlib.file_digest(left, "sha256").hexdigest() != hashlib.file_digest(right, "sha256").hexdigest():
                    errors.append(f"Card {card['path']}: catalog alias differs from complete Output Card")
            continue
        embedded = [asset for asset in assets
                    if asset.get("path") == expected_svg.name]
        check = {"card": card["path"], "expected_svg": expected_svg.name,
                 "svg_match": False, "asset_count": len(card.get("embedded_assets", []))}
        if len(embedded) != 1:
            errors.append(f"Card {card['path']}: expected exactly one embedded {expected_svg.name}, found {len(embedded)}")
        else:
            asset = embedded[0]
            block = asset.get("block")
            offsets = card.get("payload_offsets", [])
            if not isinstance(block, int) or block < 0 or block + 1 >= len(offsets):
                errors.append(f"Card {card['path']}: invalid canonical SVG block")
            else:
                actual_size = offsets[block + 1] - offsets[block]
                expected_size = expected_svg.stat().st_size
                if actual_size != expected_size:
                    errors.append(f"Card {card['path']}: embedded SVG size {actual_size} != canonical {expected_size}")
                else:
                    with (builds_root / relative_path).open("rb") as stream:
                        stream.seek(card["offset_declared"] + offsets[block])
                        actual_hash = hashlib.sha256(stream.read(actual_size)).hexdigest()
                    expected_hash = hashlib.sha256(expected_svg.read_bytes()).hexdigest()
                    check["svg_match"] = actual_hash == expected_hash
                    check["sha256"] = actual_hash
                    if not check["svg_match"]:
                        errors.append(f"Card {card['path']}: embedded SVG differs from canonical source")
        inspections["card_content"].append(check)

    # A Pack or Assistant may be named after a model while carrying ordinary
    # card artwork and its canonical SVG. Model ownership concerns model files,
    # not names appearing in SVGs, JPEGs, or other presentation assets.
    model_tokens = ("pleias", "mitsua", "realesrgan", "depth-anything", "rembg")
    model_extensions = (
        ".gguf", ".safetensors", ".onnx", ".ort", ".ckpt",
        ".pt", ".pth", ".pb", ".tflite", ".mlmodel", ".mlpackage",
    )
    presentation_extensions = (
        ".svg", ".jpg", ".jpeg", ".png", ".webp", ".gif",
        ".bmp", ".json", ".txt", ".md",
    )

    # The native Card schema uses the generic role "model" for spatial
    # geometry as well as inference weights. Geometry is ordinary content;
    # explicit weight roles still take precedence over its file extension.
    geometry_extensions = (".gltf", ".glb", ".usd", ".usda", ".usdc", ".usdz")
    weight_roles = ("model-weights", "weights", "inference-model")

    def is_model_asset(asset: dict) -> bool:
        path = str(asset.get("path") or "").lower()
        asset_type = str(asset.get("type") or "").lower()
        role = str(asset.get("role") or "").lower()
        suffix = Path(path).suffix
        if suffix in presentation_extensions:
            return False
        if (suffix in model_extensions or asset_type in weight_roles or role in weight_roles
                or (suffix == ".bin" and path.startswith("models/"))):
            return True
        if suffix in geometry_extensions:
            return False
        return asset_type == "model" or role == "model"

    found = []
    for card in inspections["cards"]:
        if card.get("payload_bytes", 0) <= 0:
            continue
        token = card["path"].lower()
        if any(model in token for model in model_tokens):
            found.append(card["path"])

    embedded_model_assets = []
    for card in inspections["cards"]:
        if Path(card["path"]).parent == Path("Templates/Installers"):
            continue  # Verified byte-identical alias above, not a second payload.
        for asset in card.get("embedded_assets", []):
            if is_model_asset(asset):
                embedded_model_assets.append({"card": card["path"], "asset": asset})

    from pipeline.build.models import model_pipeline
    builtin = next(row for row in model_pipeline.entries() if row["BuiltIn Owner"] == "Cinter")
    builtin_path = "Models/" + builtin["File Name"]
    builtin_cards = [entry for entry in embedded_model_assets
                     if entry["card"] == "Templates/Output/CONV-CINTER.jpg"
                     and entry["asset"].get("path") == builtin_path]
    if any(card["path"] == "Templates/Output/CONV-CINTER.jpg" for card in inspections["cards"]):
        if len(builtin_cards) != 1:
            errors.append("CONV-CINTER must contain its prepared Pleias Q4 model")
        else:
            try:
                source = model_pipeline.catalog_model_files(builds_root, builtin)[builtin["File Name"]]
                card = next(card for card in inspections["cards"] if card["path"] == builtin_cards[0]["card"])
                block = builtin_cards[0]["asset"]["block"]
                offsets = card["payload_offsets"]
                remaining = offsets[block + 1] - offsets[block]
                if remaining != source.stat().st_size:
                    raise ValueError("embedded Pleias Q4 size differs from prepared model")
                checksum = hashlib.sha256()
                with (builds_root / card["path"]).open("rb") as stream:
                    stream.seek(card["offset_declared"] + offsets[block])
                    while remaining:
                        data = stream.read(min(remaining, 4 * 1024 * 1024))
                        if not data:
                            raise ValueError("truncated embedded Pleias Q4")
                        checksum.update(data)
                        remaining -= len(data)
                with source.open("rb") as stream:
                    expected = hashlib.file_digest(stream, "sha256").hexdigest()
                if checksum.hexdigest() != expected:
                    raise ValueError("embedded Pleias Q4 checksum differs from prepared model")
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                errors.append(f"CONV-CINTER: {exc}")
    forbidden = []
    for entry in embedded_model_assets:
        if entry in builtin_cards:
            continue
        asset = entry["asset"]
        identity = " ".join(str(asset.get(key) or "") for key in ("path", "type", "role")).lower()
        if any(name in identity for name in ("mitsua", "realesrgan", "depth-anything", "rembg")):
            forbidden.append(entry)
        elif "pleias" in identity and any(name in identity for name in ("q8", "f16", "fp16")):
            forbidden.append(entry)
    if forbidden:
        for entry in forbidden:
            asset = entry["asset"]
            errors.append(
                "Disallowed embedded model: "
                f"card={entry['card']} "
                f"asset={asset.get('path')!r} "
                f"type={asset.get('type')!r} "
                f"role={asset.get('role')!r} "
                f"block={asset.get('block')!r} "
                f"bytes={asset.get('block_bytes')!r}"
            )
    # Only the designated built-in Cinter model may be embedded.
    for entry in embedded_model_assets:
        if entry not in forbidden and entry not in builtin_cards:
            errors.append(f"Unexpected embedded model: card={entry['card']} asset={entry['asset'].get('path')!r}")

    database_names = {Path(name).name.casefold() for name in converter_sources(plugins_root).values()}
    embedded_database_assets = []
    for card in inspections["cards"]:
        for asset in card.get("embedded_assets", []):
            path = Path(str(asset.get("path") or ""))
            roles = {str(asset.get(key) or "").casefold() for key in ("type", "role")}
            if path.suffix.casefold() == ".json":
                continue
            if path.name.casefold() in database_names or roles & {"database", "database-payload", "provider-index"}:
                embedded_database_assets.append({"card": card["path"], "asset": asset})
                errors.append(f"Unexpected embedded database: card={card['path']} asset={asset.get('path')!r}")

    inspections["model_ownership"] = {
        "model_named_cards": found,
        "embedded_model_assets": embedded_model_assets,
        "forbidden_embedded_model_assets": [entry for entry in embedded_model_assets if entry not in builtin_cards],
        "embedded_database_assets": embedded_database_assets,
    }
    return {
        "schema": "cinterforge.update-assets-verification.v1",
        "ok": not errors,
        "verification_scope": "full-build" if full_build else "selected-artwork",
        "templates_checked": len(templates),
        "packs_checked": len(packs),
        "packs": packs,
        "errors": errors,
        "warnings": warnings,
        "inspections": inspections,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--builds-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, help="CinterForge source checkout (required for --staged-only)")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--staged-only", action="store_true", help="Verify the staged Collection Pack handoff only")
    scope.add_argument("--full-build", action="store_true", help="Verify every canonical SVG from a full Plugins Build; independent of artwork selections")
    args = parser.parse_args()
    if args.staged_only:
        if args.repo_root is None:
            parser.error("--staged-only requires --repo-root")
        result = verify_staged_products(args.builds_root.resolve(), args.repo_root.resolve())
    else:
        result = verify(args.builds_root.resolve(), full_build=args.full_build)
        if args.repo_root is not None:
            staged = verify_staged_products(args.builds_root.resolve(), args.repo_root.resolve())
            result["staged_products"] = staged
            result["errors"].extend(staged["errors"])
            result["ok"] = result["ok"] and staged["ok"]
            for item in staged.get("unavailable_packs", []):
                result["warnings"].append(f"Unavailable Pack: {item['content_id']}: {item['reason']}")
    destination = args.builds_root / "Intermediates/UpdateAssets/asset_verification_report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    template_summary = f"templates={result['templates_checked']} " if "templates_checked" in result else ""
    print(f"[update-assets verify] {'PASS' if result['ok'] else 'FAIL'} "
          f"{template_summary}packs={result['packs_checked']} report={destination}")
    for warning in result.get("warnings", []):
        print(f"[update-assets verify] WARNING: {warning}")
    for error in result["errors"]:
        print(f"[update-assets verify] ERROR: {error}", file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
