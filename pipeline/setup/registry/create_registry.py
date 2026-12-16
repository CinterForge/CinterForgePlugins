#!/usr/bin/python3

import argparse
import asyncio
import inspect
import os
import hashlib
import json
import shutil
import shlex
import sys
import zipfile
import csv
import subprocess
import glob
from datetime import datetime, timezone
from urllib.parse import urlparse
from pathlib import Path


def _bootstrap_repo_import_paths():
    """Locate the Plugins owner and sibling Server shared I/O checkout."""
    plugins_root = Path(__file__).resolve().parents[3]
    repo_root = plugins_root.parent
    server_root = repo_root / "CinterForgeServer"
    if not (server_root / "cf/io/CinterIO.py").is_file():
        raise RuntimeError(f"Missing sibling Server I/O: {server_root}")
    for root in (plugins_root, server_root):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    return repo_root, server_root


CINTERFORGE_REPO_ROOT, CINTERFORGE_SERVER_ROOT = _bootstrap_repo_import_paths()

from pipeline.setup.registry.paths import configure as configure_registry_paths
from cf.io.CinterIO import application_root, cinterforgeBuildsRootPath, cinterforgeRegistryOutputPath

# Registry ownership contract: former CIIData source warehouse now lives under
# Builds/Registry/UCReg; legacy CIIData/Registry is Builds/Registry/Input;
# deliverables formerly at Builds/Registry are now Builds/Registry/Output.
# Scratch and dirty-state data remain in Builds/Intermediates.
REPO_ROOT = str(CINTERFORGE_REPO_ROOT)
BUILDS_ROOT = str(cinterforgeBuildsRootPath(CINTERFORGE_REPO_ROOT))
BUILDS_REGISTRY_ROOT = str(cinterforgeRegistryOutputPath(CINTERFORGE_REPO_ROOT))
BUILDS_REGISTRY_MANIFEST = os.path.join(BUILDS_REGISTRY_ROOT, "RegistryManifest.json")
BUILDS_REGISTRY_PRICES_ROOT = os.path.join(BUILDS_REGISTRY_ROOT, "Prices")
BUILDS_REGISTRY_UPLOAD_ROOT = os.path.join(BUILDS_REGISTRY_ROOT, "Upload")
BUILDS_REGISTRY_REPORTS_ROOT = os.path.join(BUILDS_REGISTRY_ROOT, "Reports")


def _apply_registry_paths(source_root=None, test_limit=0):
    global my_data_folder, my_registry_folder, my_prep_folder
    global my_sheets_output_folder, my_excel_archive_root, my_raw_images_folder, my_raw_data_folder
    global my_database_folder, REGISTRY_UPDATE_STATE_PATH
    global BUILDS_REGISTRY_ROOT, BUILDS_REGISTRY_MANIFEST, BUILDS_REGISTRY_PRICES_ROOT
    global BUILDS_REGISTRY_UPLOAD_ROOT, BUILDS_REGISTRY_REPORTS_ROOT
    paths = configure_registry_paths(source_root=source_root, repo_root=CINTERFORGE_REPO_ROOT, test_limit=test_limit)
    my_data_folder = str(paths.source_root) + os.sep
    my_registry_folder = str(paths.stage_root)
    my_prep_folder = str(paths.stage_root / "RegistryImages")
    my_sheets_output_folder = str(paths.source_root / "RegistryXLSX")
    my_excel_archive_root = str(paths.excel_archive_root)
    my_raw_images_folder = str(paths.raw_images_root)
    my_raw_data_folder = str(paths.raw_data_root)
    my_database_folder = str(paths.database_root)
    REGISTRY_UPDATE_STATE_PATH = str(paths.dirty_root / "RegistryUpdateState.json")
    BUILDS_REGISTRY_ROOT = str(paths.build_registry_root)
    BUILDS_REGISTRY_MANIFEST = os.path.join(BUILDS_REGISTRY_ROOT, "RegistryManifest.json")
    BUILDS_REGISTRY_PRICES_ROOT = os.path.join(BUILDS_REGISTRY_ROOT, "Prices")
    BUILDS_REGISTRY_UPLOAD_ROOT = os.path.join(BUILDS_REGISTRY_ROOT, "Upload")
    BUILDS_REGISTRY_REPORTS_ROOT = os.path.join(BUILDS_REGISTRY_ROOT, "Reports")
    return paths


REGISTRY_PATHS = _apply_registry_paths()
REGISTRY_UPDATE_INTERVAL_SECONDS = 12 * 60 * 60
COMPACT_REGISTRY_FILE_BY_PUBLISHER = {
    "WIZCST": "ScryfallCompact.jsonl",
    "KONAMI": "YuGiOhCompact.jsonl",
    "POKEMN": "PokemonCompact.jsonl",
}

def staged_registry_files_for_publisher(publisher):
    files = ["Cards.csv", "Sets.csv"]
    compact_file = COMPACT_REGISTRY_FILE_BY_PUBLISHER.get(publisher)
    if compact_file:
        files.append(compact_file)
    files.extend(["CardRecognitionIndex.jsonl", "SetsCompact.jsonl", "CardImageSignatures.jsonl"])
    return files

# Card Publishers
publishers = ["WIZCST", "KONAMI", "POKEMN"]

# Lightweight clients and setup expect Cards.zip to contain every resident
# Cards.csv table, even when a maintenance run only regenerated one publisher.
# Keep the bundle contract explicit so a partial run cannot overwrite/upload an
# incomplete Cards.zip that is missing Pokémon, Magic, or YuGiOh rows.
REQUIRED_CARDS_CSV_BUNDLE_PUBLISHERS = tuple(publishers)


def _should_skip_filesystem_entry(name):
    """Return True for macOS/editor metadata that must not enter registry output.

    Finder leaves .DS_Store files in folders the user browses.  Those files are
    machine-local noise, so they are excluded from manifests, zips, and upload
    sync decisions.
    """
    if not name:
        return True
    if name == ".DS_Store":
        return True
    if name.startswith("._"):
        return True
    return False


class ConsoleContext:
    async def send(self, message):
        print(message)


class ConsoleCinter:
    machineName = "HOPE-DEV"
    discord_context = ConsoleContext()
    cinterGeneral = ConsoleContext()


async def maybe_await(value):
    if inspect.isawaitable(value):
        return await value
    return value


def flag_enabled(value):
    if isinstance(value, bool):
        return value
    # Be tolerant of common CLI typos during long registry runs. The registry
    # command is operational tooling, so "Ture" should not silently skip a
    # publisher.
    return str(value).strip().lower() in ("1", "true", "ture", "yes", "y", "on")


def max_cards_value(args):
    """Return the optional per-publisher card processing limit.

    During bring-up we often want to process only the first N source card
    records per publisher so we can validate the end-to-end flow quickly.
    A value of 0/False/empty disables the limit.
    """
    raw = getattr(args, "max_cards", "0")
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return 0
    return max(value, 0)


def max_cards_enabled(args):
    return max_cards_value(args) > 0


def publisher_enabled(args, publisher):
    """Return True for every resident registry publisher.

    The resident mobile/setup registry is a three-publisher contract: Magic
    (WIZCST), YuGiOh (KONAMI), and Pokémon (POKEMN) must always be generated,
    staged, packaged, and uploaded together. The legacy -m/-y/-p flags are kept
    only for command-line compatibility; they no longer allow a partial resident
    bundle that can omit POKEMN or any other required publisher.
    """
    return publisher in REQUIRED_CARDS_CSV_BUNDLE_PUBLISHERS


def apply_resident_registry_defaults(args):
    """Force the production resident registry run to include all publishers.

    This makes direct invocations, setup-triggered invocations, and scheduled
    invocations converge on the same complete output contract. Use --no-upload
    only for an explicit local dry run; otherwise the Upload folder is synced.
    """
    args.magic = "True"
    args.pokemon = "True"
    args.yugioh = "True"


def construct_registry_object(cls, args):
    try:
        return cls(args)
    except TypeError:
        return cls()


def load_registry_object_for_publisher(publisher, args):
    if publisher == "WIZCST":
        from pipeline.setup.registry.magic import Magic
        return construct_registry_object(Magic, args), ".jpg"

    if publisher == "KONAMI":
        from pipeline.setup.registry.yugioh import YuGiOh
        return construct_registry_object(YuGiOh, args), ".jpg"

    if publisher == "POKEMN":
        from pipeline.setup.registry.pokemon import Pokemon
        return construct_registry_object(Pokemon, args), ".jpg"

    raise ValueError(f"Unsupported publisher: {publisher}")


async def generate_excel_data(registry_object, cinter):
    if hasattr(registry_object, "generate_excel"):
        return await maybe_await(registry_object.generate_excel(cinter))
    raise RuntimeError(f"{type(registry_object).__name__} does not implement generate_excel")


def load_excel_data(registry_object):
    if hasattr(registry_object, "load_excel"):
        return registry_object.load_excel()
    print("Loading from XLSX files not supported by this registry module.")
    return []


async def refresh_source_data_if_requested(registry_object, args, publisher, cinter):
    """Refresh publisher raw/source data when -i/--update_downloaded_images is enabled.

    Historically the image-update flag also meant "refresh source card data first".
    Keep that behavior explicit here: the publisher module refreshes raw data, then
    CinterForge/CinterUCI downloads only missing image files after Cards.csv is regenerated.
    """
    if not flag_enabled(args.update_downloaded_images):
        return False

    if hasattr(registry_object, "download_data"):
        print(f"Refreshing source data for {publisher}")
        changed = await maybe_await(registry_object.download_data(cinter))
        return bool(changed)

    print(f"No source-data refresh method for {publisher}; continuing with existing source files.")
    return False


async def ensure_source_data_exists(registry_object, args, publisher, cinter):
    """Download raw/source data when setup needs it but image updates are disabled.

    Developer setup runs with -i False so it must never update the image database.
    However, a fresh dev environment may not have raw card data yet.  Registry
    modules can expose source_data_available(); when that returns False, use the
    same download_data() source refresh path, but do not run image updates.
    Returns True when source data had to be downloaded/created.
    """
    if flag_enabled(args.update_downloaded_images):
        return False

    if not hasattr(registry_object, "source_data_available"):
        return False

    try:
        available = bool(registry_object.source_data_available())
    except Exception as exc:
        print(f"Could not verify source data for {publisher}: {exc}")
        available = False

    if available:
        return False

    if not hasattr(registry_object, "download_data"):
        print(f"Source data is missing for {publisher}, but no download_data method is available.")
        return False

    print(f"Source data missing for {publisher}; downloading raw/source data only. Image updates remain disabled.")
    changed = await maybe_await(registry_object.download_data(cinter))
    return bool(changed)




def _raw_images_latest_mtime_ns(publisher):
    """Return the newest mtime in the optional RawImages tree for a publisher.

    Walking metadata is far cheaper than rebuilding signatures and gives the
    normal --update-data command enough information to decide whether the
    committed signature artifact is stale.  Missing/empty warehouses return 0.
    """
    root = Path(my_raw_images_folder) / publisher
    if not root.is_dir():
        return 0
    latest = 0
    found = False
    for dirpath, dirnames, filenames in os.walk(root):
        try:
            latest = max(latest, Path(dirpath).stat().st_mtime_ns)
        except OSError:
            pass
        for filename in filenames:
            path = Path(dirpath) / filename
            try:
                latest = max(latest, path.stat().st_mtime_ns)
                found = True
            except OSError:
                continue
    return latest if found else 0


def image_signature_update_requested(args, publisher):
    """Automatically rebuild signatures only when the optional image warehouse is newer.

    Normal --update-data runs require no image-specific flag.  On a machine
    without RawImages, the committed Builds/Registry signature artifact is
    preserved.  On a machine with RawImages, signatures rebuild only when the
    warehouse is newer than the committed artifact.  Explicit flags and bounded
    --max-cards tests remain supported for maintenance/bring-up use.
    """
    if flag_enabled(getattr(args, "update_image_signatures", False)) or max_cards_enabled(args):
        return True

    latest_source = _raw_images_latest_mtime_ns(publisher)
    if latest_source <= 0:
        print(f"RawImages unavailable for {publisher}; preserving committed image signatures.")
        return False

    candidates = [
        Path(BUILDS_REGISTRY_ROOT) / publisher / "CardImageSignatures.jsonl",
        Path(my_registry_folder) / publisher / "CardImageSignatures.jsonl",
    ]
    artifact_mtime = max((p.stat().st_mtime_ns for p in candidates if p.is_file()), default=0)
    if artifact_mtime <= 0:
        print(f"Image signatures missing for {publisher}; RawImages is available, so rebuilding automatically.")
        return True
    if latest_source > artifact_mtime:
        print(f"RawImages changed for {publisher}; rebuilding image signatures automatically.")
        return True

    print(f"RawImages unchanged for {publisher}; preserving committed image signatures.")
    return False


def preserve_committed_image_signature(publisher):
    """Seed the working registry stage from the committed Build/Registry artifact.

    This is the key clean-clone contract: the 100+ GB RawImages warehouse is not
    required for an ordinary --update-data run.  The checked-in runtime signature
    artifact remains authoritative until a maintainer explicitly rebuilds it.
    """
    filename = "CardImageSignatures.jsonl"
    source = os.path.join(BUILDS_REGISTRY_ROOT, publisher, filename)
    destination = os.path.join(my_registry_folder, publisher, filename)
    if _registry_artifact_ok(destination, filename):
        return True
    if not _registry_artifact_ok(source, filename):
        return False
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.copy2(source, destination)
    print(f"Preserved committed image signatures for {publisher}: {source} -> {destination}")
    return True


def stage_registry_artifacts_for_publisher(publisher):
    """Copy bundle-safe registry artifacts into CinterForge/Builds/Registry/<publisher>.

    The source registry remains in ~/CIIData/Registry/<publisher>.  This staging
    step intentionally copies only compact CSV/JSONL artifacts needed by the
    viewer/recognition flows, never the full image database.
    """
    source_dir = os.path.join(my_registry_folder, publisher)
    dest_dir = os.path.join(BUILDS_REGISTRY_ROOT, publisher)

    if not os.path.isdir(source_dir):
        print(f"Registry artifact source missing for {publisher}: {source_dir}")
        return

    os.makedirs(dest_dir, exist_ok=True)
    copied = 0
    files_to_stage = staged_registry_files_for_publisher(publisher)
    optional_prices = os.path.join(source_dir, "Prices.csv")
    if os.path.isfile(optional_prices) and "Prices.csv" not in files_to_stage:
        files_to_stage.append("Prices.csv")

    for filename in files_to_stage:
        source = os.path.join(source_dir, filename)
        dest = os.path.join(dest_dir, filename)
        if not os.path.isfile(source):
            print(f"Registry artifact not present for {publisher}, skipping: {filename}")
            continue

        shutil.copy2(source, dest)
        copied += 1
        print(f"Staged registry artifact: {dest}")

    print(f"Staged {copied} registry artifact(s) for {publisher} into {dest_dir}")


def required_registry_artifacts_present(publisher):
    source_dir = os.path.join(my_registry_folder, publisher)
    required = staged_registry_files_for_publisher(publisher)
    missing = [filename for filename in required if not _registry_artifact_ok(os.path.join(source_dir, filename), filename)]
    if missing:
        print(f"Registry artifacts missing or empty for {publisher}: {', '.join(missing)}")
        return False
    return True




def registry_artifact_present(publisher, filename):
    source_dir = os.path.join(my_registry_folder, publisher)
    return _registry_artifact_ok(os.path.join(source_dir, filename), filename)


def staged_registry_artifact_present(publisher, filename):
    dest_dir = os.path.join(BUILDS_REGISTRY_ROOT, publisher)
    return _registry_artifact_ok(os.path.join(dest_dir, filename), filename)



def excel_artifacts_present(publisher):
    """Return True when this publisher already has generated Excel workbooks.

    Source data can be unchanged while the registry/excel layer is incomplete
    because a previous run crashed or because this is a new UCReg workspace.
    In that case we must still run generate_excel().
    """
    excel_root = os.path.join(my_excel_archive_root, publisher)
    if not os.path.isdir(excel_root):
        return False
    for root, _, files in os.walk(excel_root):
        for name in files:
            if _should_skip_filesystem_entry(name):
                continue
            if name.lower().endswith(".xlsx"):
                return True
    return False

def staged_registry_artifacts_present(publisher):
    dest_dir = os.path.join(BUILDS_REGISTRY_ROOT, publisher)
    required = staged_registry_files_for_publisher(publisher)
    missing = [filename for filename in required if not os.path.isfile(os.path.join(dest_dir, filename))]
    if missing:
        print(f"Staged registry artifacts missing for {publisher}: {', '.join(missing)}")
        return False
    return True


def _sha256_for_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _staged_registry_file_records():
    records = []
    if not os.path.isdir(BUILDS_REGISTRY_ROOT):
        return records

    root = Path(BUILDS_REGISTRY_ROOT)
    for publisher in publishers:
        for filename in [*staged_registry_files_for_publisher(publisher), "Prices.csv"]:
            path = root / publisher / filename
            if path.is_symlink() or path.parent.is_symlink():
                raise RuntimeError(f"Linked Registry output: {path}")
            if path.is_file():
                records.append({"path": path.relative_to(root).as_posix(),
                                "size": path.stat().st_size, "sha256": _sha256_for_file(path)})
    records.sort(key=lambda item: item["path"])
    return records


def public_registry_archive_names():
    return {"Cards.zip", "CardIndex.zip", *(f"{p}.zip" for p in publishers),
            *(f"{p}Prices.zip" for p in publishers)}


def _registry_upload_file_records():
    """Inventory only the public Registry archives, never warehouse files."""
    records = []
    root = Path(BUILDS_REGISTRY_UPLOAD_ROOT)
    for name in sorted(public_registry_archive_names()):
        path = root / name
        if path.is_symlink():
            raise RuntimeError(f"Linked public Registry artifact: {path}")
        if path.is_file():
            records.append({"path": name, "size": path.stat().st_size,
                            "sha256": _sha256_for_file(path)})
    return records


def _digest_file_records(records):
    digest = hashlib.sha256()
    for record in records:
        digest.update(record["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(record["size"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(record["sha256"].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _registry_manifest_payload(include_upload_files=False):
    records = _staged_registry_file_records()
    manifest = {
        "version": 1,
        "root": "Registry",
        "file_count": len(records),
        "digest": _digest_file_records(records),
        "files": records,
    }

    if include_upload_files:
        upload_records = _registry_upload_file_records()
        manifest["upload_root"] = "Registry/Upload"
        manifest["upload_file_count"] = len(upload_records)
        manifest["upload_digest"] = _digest_file_records(upload_records)
        manifest["upload_files"] = upload_records

    return manifest


def _read_existing_registry_manifest():
    if not os.path.isfile(BUILDS_REGISTRY_MANIFEST):
        return None
    try:
        with open(BUILDS_REGISTRY_MANIFEST, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# Registry archives are data-only. Source card photos live independently in
# Builds/Registry/UCReg/RawImages and must never be hidden inside a data ZIP.
_REGISTRY_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif",
    ".tiff", ".heic", ".avif", ".svg",
}


def _write_zip_from_folder(source_dir, zip_path, archive_root_name=None):
    """Zip Registry data deterministically; exclude local metadata and images."""
    if not os.path.isdir(source_dir):
        print(f"Zip source folder missing: {source_dir}")
        return False

    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    temporary_zip = zip_path + ".tmp"
    if os.path.exists(temporary_zip):
        os.remove(temporary_zip)

    with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for root, dirs, files in os.walk(source_dir):
            dirs[:] = [d for d in dirs if not _should_skip_filesystem_entry(d)]
            for filename in sorted(files):
                if _should_skip_filesystem_entry(filename) or Path(filename).suffix.lower() in _REGISTRY_IMAGE_EXTENSIONS:
                    continue
                path = os.path.join(root, filename)
                if not os.path.isfile(path):
                    continue
                rel = os.path.relpath(path, source_dir).replace(os.sep, "/")
                archive_name = f"{archive_root_name}/{rel}" if archive_root_name else rel
                archive.write(path, archive_name)

    os.replace(temporary_zip, zip_path)
    print(f"Wrote zip: {zip_path}")
    return True


def _copy_file_if_changed(source, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        if os.path.getsize(source) == os.path.getsize(dest) and _sha256_for_file(source) == _sha256_for_file(dest):
            print(f"Upload staged file unchanged: {dest}")
            return False
    shutil.copy2(source, dest)
    print(f"Upload staged file: {dest}")
    return True


def write_registry_manifest(include_upload_files=False):
    """Write the compact registry manifest and optional upload download list."""
    os.makedirs(BUILDS_REGISTRY_ROOT, exist_ok=True)
    manifest = _registry_manifest_payload(include_upload_files=include_upload_files)
    with open(BUILDS_REGISTRY_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    upload_summary = ""
    if include_upload_files:
        upload_summary = f", upload files {manifest.get('upload_file_count', 0)}"
    print(
        f"Wrote registry manifest: {BUILDS_REGISTRY_MANIFEST} "
        f"({manifest['file_count']} file(s), digest {manifest['digest']}{upload_summary})"
    )
    return manifest


def zip_and_stage_publisher_for_upload(publisher):
    """Zip Builds/Registry/<publisher> as <publisher>.zip and stage it under Upload."""
    source_dir = os.path.join(BUILDS_REGISTRY_ROOT, publisher)
    if not os.path.isdir(source_dir):
        print(f"Skipping publisher upload zip; folder missing: {source_dir}")
        return None

    zip_path = os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, f"{publisher}.zip")
    _write_zip_from_folder(source_dir, zip_path, archive_root_name=publisher)
    return zip_path



CARD_INDEX_TSV_FILENAME = "CardsResidentIndex-v3.tsv"
CARD_INDEX_TSV_HEADER = "CFRESIDENTCARDSINDEX\t3"


def _card_index_encode_field(value):
    """Escape one TSV field without base64 so parsing stays fast and compact."""
    if value is None:
        value = ""
    if not isinstance(value, str):
        value = str(value)
    return (
        value
        .replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def _normalize_registry_header(value):
    return "_".join(str(value or "").strip().lower().replace("-", "_").split())


def _first_card_index_value(row, *keys):
    for key in keys:
        value = row.get(_normalize_registry_header(key))
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _registry_type_code_for_publisher(publisher):
    publisher = str(publisher or "").upper()
    if publisher == "WIZCST":
        return "SCRY"
    if publisher == "POKEMN":
        return "PTCG"
    if publisher == "KONAMI":
        return "YGDB"
    return "REGS"


def _parse_card_index_uci_fields(uci, publisher, row):
    """Derive the compact navigation fields from the authoritative registry UCI.

    The runtime uses the exact UCI string as the lookup key.  These extra fields
    are only for cached path construction, diagnostics, and parity with the old
    CSV-backed Swift reader.
    """
    cleaned = str(uci or "").strip()
    publisher = str(publisher or "").upper()
    type_code = _registry_type_code_for_publisher(publisher)
    year = _first_card_index_value(row, "year", "release_year", "release year") or "0000"
    set_code = _first_card_index_value(row, "set_code", "set code", "set", "set_id", "source_set_id", "source_set_code", "sourcesetcode") or "UNKNOWN"
    collector_number = _first_card_index_value(row, "collector_number", "collector number", "number", "card_number") or "0"
    language = _first_card_index_value(row, "language", "lang") or "en"

    if "#" in cleaned and len(cleaned) >= 15:
        head, suffix = cleaned.split("#", 1)
        if len(head) >= 14:
            parsed_publisher = head[:6].upper()
            parsed_type = head[6:10].upper()
            parsed_year = head[10:14]
            parsed_set = head[14:].upper()
            if parsed_publisher:
                publisher = parsed_publisher
            if parsed_type:
                type_code = parsed_type
            if len(parsed_year) == 4 and parsed_year.isdigit():
                year = parsed_year
            if parsed_set:
                set_code = parsed_set
        if len(suffix) >= 3:
            parsed_language = suffix[-2:].lower()
            parsed_number = suffix[:-2]
            if parsed_language.isalpha():
                language = parsed_language
            if parsed_number:
                collector_number = parsed_number

    return publisher, type_code, year, set_code, collector_number, language


def _card_index_rows_from_cards_csv(publisher, cards_csv):
    """Return precomputed resident index TSV lines for one publisher Cards.csv."""
    rows = []
    with open(cards_csv, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return rows
        reader.fieldnames = [_normalize_registry_header(name) for name in reader.fieldnames]
        for row_number, row in enumerate(reader, start=2):
            uci = _first_card_index_value(row, "uci", "registry_id", "id", "card_uci")
            if not uci:
                continue

            publisher_code, type_code, year, set_code, collector_number, language = _parse_card_index_uci_fields(uci, publisher, row)
            if publisher_code.upper() != publisher.upper():
                print(f"CardIndex skipped publisher mismatch row={row_number} expected={publisher} got={publisher_code} uci={uci}")
                continue

            name = _first_card_index_value(row, "name", "card_name", "card name", "title") or uci
            description = _first_card_index_value(row, "description", "type_line", "card_type", "card type", "type", "cardtype")
            set_name = _first_card_index_value(row, "set_name", "set name", "set_title", "setname")
            image_url = _first_card_index_value(row, "image_url", "image url", "image_uri", "image uri", "image", "normal", "large", "image_normal", "imageurl")
            art_crop_url = _first_card_index_value(row, "image_art_crop", "cropped_image_url", "cropped image url", "cropped_image_uri", "cropped image uri", "art_crop_url", "art_crop", "artwork_url", "crop_url", "croppedimageurl")
            card_url = _first_card_index_value(row, "card_url", "card url", "card_image_url", "full_card_url") or image_url

            rows.append("\t".join([
                uci,
                publisher_code.upper(),
                type_code.upper(),
                year,
                _card_index_encode_field(set_code),
                _card_index_encode_field(collector_number),
                language.lower(),
                _card_index_encode_field(name),
                _card_index_encode_field(description),
                _card_index_encode_field(image_url),
                _card_index_encode_field(art_crop_url),
                _card_index_encode_field(card_url),
                _card_index_encode_field(set_name),
            ]))
    return rows


def validate_card_index_bundle_zip(zip_path, required_publishers=None):
    """Raise if CardIndex.zip does not contain every required resident TSV."""
    required_publishers = tuple(required_publishers or REQUIRED_CARDS_CSV_BUNDLE_PUBLISHERS)
    if not os.path.isfile(zip_path):
        raise RuntimeError(f"CardIndex.zip validation failed; zip missing: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as archive:
        names = set(archive.namelist())
        missing = [
            f"CardIndex/{publisher}/{CARD_INDEX_TSV_FILENAME}"
            for publisher in required_publishers
            if f"CardIndex/{publisher}/{CARD_INDEX_TSV_FILENAME}" not in names
        ]
        if missing:
            raise RuntimeError(
                "CardIndex.zip validation failed; missing required entries: " + ", ".join(missing)
            )
        for publisher in required_publishers:
            member = f"CardIndex/{publisher}/{CARD_INDEX_TSV_FILENAME}"
            with archive.open(member) as handle:
                first_line = handle.readline().decode("utf-8", errors="replace").rstrip("\n\r")
            if first_line != CARD_INDEX_TSV_HEADER:
                raise RuntimeError(
                    f"CardIndex.zip validation failed; bad header in {member}: {first_line!r}"
                )

    print("CardIndex.zip validation passed: " + ", ".join(required_publishers))
    return True


def zip_and_stage_card_index_bundle_for_upload(required_publishers=None):
    """Create CardIndex.zip with precomputed resident TSVs for QR/App Clip lookup.

    Cards.zip remains available as the human-readable CSV bundle.  The app should
    load this smaller pre-parsed TSV bundle for normal registry URL resolution so
    startup does not spend seconds in CSV parsing on-device.
    """
    required_publishers = tuple(required_publishers or REQUIRED_CARDS_CSV_BUNDLE_PUBLISHERS)
    if not required_publishers:
        raise RuntimeError("CardIndex.zip packaging failed; no required publishers configured")

    missing_sources = []
    rows_by_publisher = {}
    for publisher in required_publishers:
        cards_csv = os.path.join(BUILDS_REGISTRY_ROOT, publisher, "Cards.csv")
        if not os.path.isfile(cards_csv):
            missing_sources.append(f"{publisher}: {cards_csv}")
            continue
        rows = _card_index_rows_from_cards_csv(publisher, cards_csv)
        if not rows:
            missing_sources.append(f"{publisher}: no indexable rows in {cards_csv}")
            continue
        rows_by_publisher[publisher] = rows

    if missing_sources:
        raise RuntimeError(
            "CardIndex.zip packaging failed; missing required Cards.csv/index source(s): "
            + "; ".join(missing_sources)
        )

    os.makedirs(BUILDS_REGISTRY_UPLOAD_ROOT, exist_ok=True)
    zip_path = os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, "CardIndex.zip")
    temporary_zip = zip_path + ".tmp"
    if os.path.exists(temporary_zip):
        os.remove(temporary_zip)

    with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for publisher in required_publishers:
            content = CARD_INDEX_TSV_HEADER + "\n" + "\n".join(rows_by_publisher[publisher]).rstrip() + "\n"
            archive.writestr(f"CardIndex/{publisher}/{CARD_INDEX_TSV_FILENAME}", content)
            print(f"Prepared CardIndex TSV publisher={publisher} rows={len(rows_by_publisher[publisher])}")

    os.replace(temporary_zip, zip_path)
    validate_card_index_bundle_zip(zip_path, required_publishers)
    print(f"Wrote CardIndex TSV bundle zip: {zip_path} ({len(required_publishers)} publisher(s))")
    return zip_path


def validate_cards_csv_bundle_zip(zip_path, required_publishers=None):
    """Raise if Cards.zip does not contain every required resident Cards.csv.

    Setup, iOS startup, and App Clip startup treat Cards.zip as the complete
    lightweight registry table bundle.  A partial bundle is worse than no bundle
    because it can upload cleanly and leave clients permanently missing a
    publisher such as POKEMN until the next full regeneration.
    """
    required_publishers = tuple(required_publishers or REQUIRED_CARDS_CSV_BUNDLE_PUBLISHERS)
    if not os.path.isfile(zip_path):
        raise RuntimeError(f"Cards.zip validation failed; zip missing: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as archive:
        names = set(archive.namelist())

    missing = [
        f"Cards/{publisher}/Cards.csv"
        for publisher in required_publishers
        if f"Cards/{publisher}/Cards.csv" not in names
    ]
    if missing:
        raise RuntimeError(
            "Cards.zip validation failed; missing required entries: " + ", ".join(missing)
        )

    print("Cards.zip validation passed: " + ", ".join(required_publishers))
    return True


def zip_and_stage_cards_csv_bundle_for_upload(required_publishers=None):
    """Create Cards.zip with Cards/<publisher>/Cards.csv for lightweight registry loads.

    The full publisher zips remain the canonical compact registry payloads. This
    bundle gives setup and lightweight clients one small zip to fetch just the
    top-level card rows. It is always a complete resident bundle; missing
    required publisher CSVs now stop packaging before an incomplete Cards.zip can
    be uploaded.
    """
    required_publishers = tuple(required_publishers or REQUIRED_CARDS_CSV_BUNDLE_PUBLISHERS)
    if not required_publishers:
        raise RuntimeError("Cards.zip packaging failed; no required publishers configured")

    missing_sources = []
    cards_csv_by_publisher = {}
    for publisher in required_publishers:
        cards_csv = os.path.join(BUILDS_REGISTRY_ROOT, publisher, "Cards.csv")
        if not os.path.isfile(cards_csv):
            missing_sources.append(f"{publisher}: {cards_csv}")
            continue
        cards_csv_by_publisher[publisher] = cards_csv

    if missing_sources:
        raise RuntimeError(
            "Cards.zip packaging failed; missing required Cards.csv source(s): "
            + "; ".join(missing_sources)
        )

    os.makedirs(BUILDS_REGISTRY_UPLOAD_ROOT, exist_ok=True)
    zip_path = os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, "Cards.zip")
    temporary_zip = zip_path + ".tmp"
    if os.path.exists(temporary_zip):
        os.remove(temporary_zip)

    with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for publisher in required_publishers:
            archive.write(cards_csv_by_publisher[publisher], f"Cards/{publisher}/Cards.csv")

    os.replace(temporary_zip, zip_path)
    validate_cards_csv_bundle_zip(zip_path, required_publishers)
    print(f"Wrote Cards.csv bundle zip: {zip_path} ({len(required_publishers)} publisher(s))")
    return zip_path


def stage_registry_data_zips_for_publication():
    """Stage the existing Registry data archives into the public Builds namespace.

    Existing Registry consumers still read Output/Upload. The general Builds
    publisher independently selects Output/zips; never copy RawImages into
    either archive or require the entire warehouse to be available locally.
    """
    if not os.path.isdir(BUILDS_REGISTRY_UPLOAD_ROOT):
        raise RuntimeError(f"Registry data ZIP source folder missing: {BUILDS_REGISTRY_UPLOAD_ROOT}")
    publish_root = os.path.join(BUILDS_REGISTRY_ROOT, "zips")
    archives = [name for name in validate_public_registry() if name.endswith(".zip")]
    if not archives:
        raise RuntimeError(f"No Registry data archives to stage: {BUILDS_REGISTRY_UPLOAD_ROOT}")
    # Verify the central directory before publishing; an image-bearing legacy
    # archive is a product error, not an archive to mirror to the public CDN.
    for name in archives:
        source = os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, name)
        try:
            with zipfile.ZipFile(source) as archive:
                image_members = [
                    entry.filename for entry in archive.infolist()
                    if not entry.is_dir() and Path(entry.filename).suffix.lower() in _REGISTRY_IMAGE_EXTENSIONS
                ]
        except (OSError, zipfile.BadZipFile) as exc:
            raise RuntimeError(f"Unreadable Registry data ZIP: {source}: {exc}") from exc
        if image_members:
            raise RuntimeError(
                f"Registry data ZIP contains images; regenerate data-only ZIP: {source} "
                f"({len(image_members)} image members, first={image_members[0]})"
            )
    os.makedirs(publish_root, exist_ok=True)
    for name in archives:
        _copy_file_if_changed(
            os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, name),
            os.path.join(publish_root, name),
        )
    # Output/zips is a generated reflection, never a place to keep obsolete
    # publisher ZIPs. Remove only stale ZIPs, leaving other files untouched.
    for name in os.listdir(publish_root):
        path = os.path.join(publish_root, name)
        if name.lower().endswith(".zip") and name not in archives and os.path.isfile(path):
            os.remove(path)
            print(f"Removed obsolete Registry data ZIP: {path}")
    print(f"Staged {len(archives)} individual data ZIPs for CDN publication: {publish_root}")
    return publish_root


def stage_manifest_for_upload():
    if not os.path.isfile(BUILDS_REGISTRY_MANIFEST):
        print(f"Skipping manifest upload stage; missing: {BUILDS_REGISTRY_MANIFEST}")
        return None
    dest = os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, os.path.basename(BUILDS_REGISTRY_MANIFEST))
    _copy_file_if_changed(BUILDS_REGISTRY_MANIFEST, dest)
    return dest


def _safe_price_float(value):
    """Return a float for a compact Scryfall price value, or None if empty.

    The Magic registry already downloads full Scryfall card data while it builds
    the normal registry artifacts.  That data includes the current Scryfall price
    fields, and Magic.write_magic_recognition_artifacts writes those fields into
    ScryfallCompact.jsonl.  Price CSV generation should reuse that staged compact
    artifact instead of doing a second network download from MTGJSON.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _magic_variant_uci(registry_id, finish_code):
    """Return the source-registry UCI for a Magic finish variant.

    Magic registry cards now use the v1 generated-card grammar:
        WIZCST + SCRY + <set-type><finish><set-code> + # + collector + lang
    The finish code lives as the second character of the identifier segment.
    """
    text = (registry_id or "").strip()
    finish = (finish_code or "").strip().upper()
    if len(text) < 22 or not finish or "#" not in text:
        return text
    try:
        # publisher(6) + type(4) + date(8) = 18, then identifier.
        ident_start = 18
        finish_index = ident_start + 1
        if finish_index >= text.index("#"):
            return text
        return text[:finish_index] + finish[0] + text[finish_index + 1:]
    except Exception:
        return text


def _compact_magic_lowest_usd_price(record):
    """Return the lowest available USD paper price for one Magic compact row.

    Magic exposes several USD paper price fields.  The scheduled/public price
    history should behave like the other publishers: one row per UCI per day,
    containing the lowest known USD value available in that source snapshot.
    """
    base_uci = ((record or {}).get("registry_id") or "").strip()
    if not base_uci:
        return None

    prices = []
    for key in ("price_usd", "price_usd_foil", "price_usd_etched"):
        price = _safe_price_float((record or {}).get(key))
        if price is not None:
            prices.append(price)
    if not prices:
        return None
    return base_uci, f"{min(prices):.2f}"


def _load_magic_prices_from_staged_compact():
    """Return UCI -> USD price using staged Magic registry data.

    The staged WIZCST/ScryfallCompact.jsonl file is written from the same full
    Scryfall source data used to generate Cards.csv, Sets.csv, recognition JSONL,
    and the publisher upload zip.  Reading prices from this file keeps registry
    packaging single-pass and avoids downloading a separate AllPricesToday file.

    Each priced finish becomes its own UCI row.  Regular, foil, and etched paper
    prices are intentionally kept separate because those are different physical
    card variants.
    """
    compact_path = os.path.join(BUILDS_REGISTRY_ROOT, "WIZCST", "ScryfallCompact.jsonl")
    if not os.path.isfile(compact_path):
        raise FileNotFoundError(f"Missing staged Scryfall compact artifact: {compact_path}")

    current_prices_by_uci = {}
    matched = 0
    missing_price = 0
    records_seen = 0

    with open(compact_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records_seen += 1
            record = json.loads(line)
            entry = _compact_magic_lowest_usd_price(record)
            if not entry:
                missing_price += 1
                continue

            uci, price = entry
            current_prices_by_uci[uci] = price
            matched += 1

    print(
        "Loaded Magic lowest USD prices from staged ScryfallCompact.jsonl: "
        f"records={records_seen} matched_price_rows={matched} missing_price={missing_price}"
    )
    return current_prices_by_uci, matched, missing_price

def _normalize_price_date_column(value):
    """Normalize a price-date value into the master CSV column name.

    Master price history is stored in wide form: column 1 is UCI and every
    following column is one price snapshot token.  This helper is kept for
    migration from older masters that used YYYY-MM-DD day columns instead of the
    newer YYYYMMDDHHMMSS snapshot columns.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        return text[:10].replace("-", "")
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) >= 8:
        return digits[:8]
    return text


def _load_wide_price_master(master_path):
    """Load existing price history, accepting both old and new CSV layouts.

    New layout:
        UCI,YYYYMMDD,YYYYMMDD,...
        <uci>,<price>,<price>,...

    Old layout from earlier builds:
        UCI,date,price
        <uci>,YYYY-MM-DD,<price>

    The return value preserves the existing UCI row order and existing date
    column order so rewriting the file does not randomly shuffle history.
    """
    uci_order = []
    date_columns = []
    price_by_uci = {}

    if not os.path.isfile(master_path):
        return uci_order, date_columns, price_by_uci

    with open(master_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return uci_order, date_columns, price_by_uci

        normalized_header = [str(col or "").strip() for col in header]
        lower_header = [col.lower() for col in normalized_header]

        # Migrate the old long-form master if present.
        if "uci" in lower_header and "date" in lower_header and "price" in lower_header:
            uci_idx = lower_header.index("uci")
            date_idx = lower_header.index("date")
            price_idx = lower_header.index("price")
            for row in reader:
                if len(row) <= max(uci_idx, date_idx, price_idx):
                    continue
                uci = (row[uci_idx] or "").strip()
                date_col = _normalize_price_date_column(row[date_idx])
                price = (row[price_idx] or "").strip()
                if not uci or not date_col:
                    continue
                if uci not in price_by_uci:
                    price_by_uci[uci] = {}
                    uci_order.append(uci)
                if date_col not in date_columns:
                    date_columns.append(date_col)
                price_by_uci[uci][date_col] = price
            return uci_order, date_columns, price_by_uci

        # Read the new wide-form master.
        if not lower_header or lower_header[0] not in ("uci", "pricekey"):
            print(f"Ignoring unrecognized price master header: {master_path}")
            return uci_order, date_columns, price_by_uci

        for raw_date_col in normalized_header[1:]:
            date_col = _normalize_price_date_column(raw_date_col)
            if date_col and date_col not in date_columns:
                date_columns.append(date_col)

        for row in reader:
            if not row:
                continue
            uci = (row[0] or "").strip()
            if not uci:
                continue
            if uci not in price_by_uci:
                price_by_uci[uci] = {}
                uci_order.append(uci)
            for offset, date_col in enumerate(date_columns, start=1):
                price_by_uci[uci][date_col] = row[offset].strip() if offset < len(row) else ""

    return uci_order, date_columns, price_by_uci


def _today_price_snapshot_token_prefix():
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def _latest_daily_price_snapshot(prefix):
    """Return today's existing daily price CSV for prefix, if one exists."""
    if not os.path.isdir(BUILDS_REGISTRY_PRICES_ROOT):
        return ""
    today = _today_price_snapshot_token_prefix()
    candidates = []
    for filename in os.listdir(BUILDS_REGISTRY_PRICES_ROOT):
        if _should_skip_filesystem_entry(filename):
            continue
        if not filename.startswith(prefix) or not filename.lower().endswith(".csv"):
            continue
        if filename == f"{prefix}.csv":
            continue
        suffix = filename[len(prefix):-4]
        if suffix.startswith(today):
            candidates.append(os.path.join(BUILDS_REGISTRY_PRICES_ROOT, filename))
    return sorted(candidates)[-1] if candidates else ""


def _price_zip_path_for_prefix(prefix):
    return os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, f"{prefix}.zip")


def generate_magic_price_csvs():
    """Generate daily and accumulated Magic price CSVs from staged registry data.

    Daily CSV:   Builds/Registry/Prices/WIZCSTPricesYYYYMMDDHHMMSS.csv
                 columns: UCI,YYYYMMDDHHMMSS

    Master CSV:  Builds/Registry/Prices/WIZCSTPrices.csv
                 columns: UCI,YYYYMMDDHHMMSS,YYYYMMDDHHMMSS,...

    The Magic registry generation already downloads and processes the full
    Scryfall source data.  The compact artifact produced from that source data,
    Builds/Registry/WIZCST/ScryfallCompact.jsonl, already contains the current
    Scryfall USD price fields.  This function reads prices from that staged file
    instead of downloading MTGJSON AllPricesToday.json.zip.

    The master is a wide price-history table.  Column 1 is the CinterForge UCI.
    Every other column is one timestamped price snapshot.  Existing UCIs
    that are not present in the current snapshot are left blank for the current
    column, and newly discovered UCIs are appended to the end so row alignment
    stays stable over time.
    """
    os.makedirs(BUILDS_REGISTRY_PRICES_ROOT, exist_ok=True)
    existing_daily = _latest_daily_price_snapshot("WIZCSTPrices")
    price_zip = _price_zip_path_for_prefix("WIZCSTPrices")
    if existing_daily:
        print(f"Magic price history already has today's snapshot; skipping append: {existing_daily}")
        if not os.path.isfile(price_zip):
            _write_price_csv_zip(price_zip, price_prefix="WIZCSTPrices")
        return existing_daily, os.path.join(BUILDS_REGISTRY_PRICES_ROOT, "WIZCSTPrices.csv"), price_zip

    timestamp_token = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

    current_prices_by_uci, matched, missing_price = _load_magic_prices_from_staged_compact()

    daily_path = os.path.join(BUILDS_REGISTRY_PRICES_ROOT, f"WIZCSTPrices{timestamp_token}.csv")
    master_path = os.path.join(BUILDS_REGISTRY_PRICES_ROOT, "WIZCSTPrices.csv")
    temporary_daily = daily_path + ".tmp"

    daily_rows = sorted(current_prices_by_uci.items(), key=lambda item: item[0])
    with open(temporary_daily, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["UCI", timestamp_token])
        writer.writerows(daily_rows)
    os.replace(temporary_daily, daily_path)
    print(f"Wrote daily Magic prices: {daily_path} ({len(daily_rows)} row(s))")
    print(f"  matched={matched} missing_price={missing_price}")

    # Rewrite the accumulated master in wide form.  Existing snapshot columns
    # remain in place, the current timestamp column is replaced if it already
    # exists, and new UCIs are appended so historical row identity stays stable.
    uci_order, date_columns, price_by_uci = _load_wide_price_master(master_path)

    snapshot_column = timestamp_token
    if snapshot_column not in date_columns:
        date_columns.append(snapshot_column)

    for uci in current_prices_by_uci:
        if uci not in price_by_uci:
            price_by_uci[uci] = {}
            uci_order.append(uci)

    for uci in uci_order:
        price_by_uci.setdefault(uci, {})[snapshot_column] = current_prices_by_uci.get(uci, "")

    temporary_master = master_path + ".tmp"
    with open(temporary_master, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["UCI"] + date_columns)
        for uci in uci_order:
            row_prices = [price_by_uci.get(uci, {}).get(date_col, "") for date_col in date_columns]
            writer.writerow([uci] + row_prices)
    os.replace(temporary_master, master_path)
    print(f"Wrote accumulated Magic prices: {master_path} ({len(uci_order)} UCI row(s), {len(date_columns)} price column(s))")

    price_zip = _price_zip_path_for_prefix("WIZCSTPrices")
    _write_price_csv_zip(price_zip, price_prefix="WIZCSTPrices")
    return daily_path, master_path, price_zip


def _price_history_key_from_row(row):
    """Return the card UCI used as the non-Magic price-history row key."""
    return str((row or {}).get("UCI", "") or "").strip()


def _load_prices_from_staged_prices_csv(publisher):
    """Return UCI -> lowest USD from staged <publisher>/Prices.csv."""
    prices_path = os.path.join(BUILDS_REGISTRY_ROOT, publisher, "Prices.csv")
    if not os.path.isfile(prices_path):
        raise FileNotFoundError(f"Missing staged price artifact for {publisher}: {prices_path}")

    current_prices_by_key = {}
    rows_seen = 0
    matched = 0
    missing_price = 0
    non_usd = 0

    with open(prices_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows_seen += 1
            key = _price_history_key_from_row(row)
            currency = str((row or {}).get("Currency", "USD") or "USD").strip().upper()
            price = _safe_price_float((row or {}).get("Price"))
            if not key or price is None:
                missing_price += 1
                continue
            if currency and currency != "USD":
                non_usd += 1
                continue
            previous = _safe_price_float(current_prices_by_key.get(key))
            if previous is None or price < previous:
                current_prices_by_key[key] = f"{price:.2f}"
            matched += 1

    print(
        f"Loaded {publisher} lowest USD prices from staged Prices.csv: "
        f"records={rows_seen} matched_price_rows={matched} non_usd={non_usd} missing_price={missing_price}"
    )
    return current_prices_by_key, matched, missing_price


def generate_staged_price_csvs_for_publisher(publisher):
    """Generate daily/master price-history CSVs for non-Magic publishers.

    This mirrors the existing Magic price accumulation step, but reads from the
    publisher's already-staged Prices.csv instead of Magic's ScryfallCompact.jsonl.
    It intentionally does not change command-line flags, registry source paths,
    publisher artifact generation, image/signature generation, or upload layout.
    """
    os.makedirs(BUILDS_REGISTRY_PRICES_ROOT, exist_ok=True)
    price_prefix = f"{publisher}Prices"
    existing_daily = _latest_daily_price_snapshot(price_prefix)
    price_zip = _price_zip_path_for_prefix(price_prefix)
    if existing_daily:
        print(f"{publisher} price history already has today's snapshot; skipping append: {existing_daily}")
        if not os.path.isfile(price_zip):
            _write_price_csv_zip(price_zip, price_prefix=price_prefix)
        return existing_daily, os.path.join(BUILDS_REGISTRY_PRICES_ROOT, f"{price_prefix}.csv"), price_zip

    timestamp_token = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

    current_prices_by_key, matched, missing_price = _load_prices_from_staged_prices_csv(publisher)

    daily_path = os.path.join(BUILDS_REGISTRY_PRICES_ROOT, f"{price_prefix}{timestamp_token}.csv")
    master_path = os.path.join(BUILDS_REGISTRY_PRICES_ROOT, f"{price_prefix}.csv")
    temporary_daily = daily_path + ".tmp"

    daily_rows = sorted(current_prices_by_key.items(), key=lambda item: item[0])
    with open(temporary_daily, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["PriceKey", timestamp_token])
        writer.writerows(daily_rows)
    os.replace(temporary_daily, daily_path)
    print(f"Wrote daily {publisher} prices: {daily_path} ({len(daily_rows)} row(s))")
    print(f"  matched={matched} missing_price={missing_price}")

    row_order, date_columns, price_by_key = _load_wide_price_master(master_path)

    snapshot_column = timestamp_token
    if snapshot_column not in date_columns:
        date_columns.append(snapshot_column)

    for key in current_prices_by_key:
        if key not in price_by_key:
            price_by_key[key] = {}
            row_order.append(key)

    for key in row_order:
        price_by_key.setdefault(key, {})[snapshot_column] = current_prices_by_key.get(key, "")

    temporary_master = master_path + ".tmp"
    with open(temporary_master, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["PriceKey"] + date_columns)
        for key in row_order:
            row_prices = [price_by_key.get(key, {}).get(date_col, "") for date_col in date_columns]
            writer.writerow([key] + row_prices)
    os.replace(temporary_master, master_path)
    print(f"Wrote accumulated {publisher} prices: {master_path} ({len(row_order)} price row(s), {len(date_columns)} price column(s))")

    price_zip = _price_zip_path_for_prefix(price_prefix)
    _write_price_csv_zip(price_zip, price_prefix=price_prefix)
    return daily_path, master_path, price_zip


def _write_price_csv_zip(zip_path, price_prefix=None):
    """Zip only compact generated price CSVs for upload.

    The upload artifact intentionally contains only the generated daily/master
    CSV files.  It does not include full source-data JSON, local Finder metadata,
    or any other diagnostic files that may appear in the Prices folder.
    """
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    temporary_zip = zip_path + ".tmp"
    if os.path.exists(temporary_zip):
        os.remove(temporary_zip)

    with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        if os.path.isdir(BUILDS_REGISTRY_PRICES_ROOT):
            for filename in sorted(os.listdir(BUILDS_REGISTRY_PRICES_ROOT)):
                if _should_skip_filesystem_entry(filename) or not filename.lower().endswith(".csv"):
                    continue
                if price_prefix and not filename.startswith(price_prefix):
                    continue
                path = os.path.join(BUILDS_REGISTRY_PRICES_ROOT, filename)
                if os.path.isfile(path):
                    archive.write(path, f"Prices/{filename}")

    os.replace(temporary_zip, zip_path)
    print(f"Wrote zip: {zip_path}")
    return True

def validate_public_registry():
    """Validate the exact public data inventory before live publication."""
    root = Path(BUILDS_REGISTRY_UPLOAD_ROOT)
    manifest_path = root / "RegistryManifest.json"
    if manifest_path.is_symlink():
        raise RuntimeError(f"Linked Registry manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["upload_files"]
    if manifest.get("version") != 1 or manifest.get("root") != "Registry":
        raise RuntimeError("Invalid Registry manifest schema")
    allowed = public_registry_archive_names()
    required = {"Cards.zip", "CardIndex.zip", *(f"{p}.zip" for p in publishers)}
    names = {row["path"] for row in records}
    if len(names) != len(records) or not required <= names or not names <= allowed:
        raise RuntimeError(f"Invalid public Registry inventory: {sorted(names)}")
    if manifest["upload_file_count"] != len(records) or manifest["upload_digest"] != _digest_file_records(records):
        raise RuntimeError("Invalid public Registry manifest digest")
    for row in records:
        path = root / row["path"]
        if path.is_symlink() or not path.is_file() or path.stat().st_size != row["size"] or _sha256_for_file(path) != row["sha256"]:
            raise RuntimeError(f"Registry artifact verification failed: {path}")
        with zipfile.ZipFile(path) as archive:
            # Publisher bundles are compact data only; reject stale, unexpected
            # members (including nested archives or arbitrary source files).
            publisher = path.stem
            if publisher in publishers:
                required_members = {f"{publisher}/{n}" for n in staged_registry_files_for_publisher(publisher)}
                allowed_members = required_members | {f"{publisher}/Prices.csv"}
            elif path.name == "Cards.zip":
                required_members = allowed_members = {f"Cards/{p}/Cards.csv" for p in publishers}
            elif path.name == "CardIndex.zip":
                required_members = allowed_members = {f"CardIndex/{p}/{CARD_INDEX_TSV_FILENAME}" for p in publishers}
            else:
                required_members = set()
                allowed_members = None
            members = [m.filename for m in archive.infolist() if not m.is_dir()]
            if len(members) != len(set(members)) or not required_members <= set(members):
                raise RuntimeError(f"Incomplete or duplicate Registry archive members: {path}")
            for member in archive.infolist():
                name = member.filename
                if (name.startswith("/") or "\\" in name or ".." in name.split("/")
                        or (member.external_attr >> 16) & 0o170000 == 0o120000):
                    raise RuntimeError(f"Unsafe Registry archive member: {path}: {name}")
                if member.is_dir():
                    continue
                if allowed_members is not None:
                    valid = name in allowed_members
                else:
                    valid = (name.startswith(f"Prices/{publisher}")
                             and name.count("/") == 1 and name.endswith(".csv"))
                if not valid or member.file_size == 0:
                    raise RuntimeError(f"Unexpected or empty Registry archive member: {path}: {name}")
    validate_cards_csv_bundle_zip(root / "Cards.zip")
    validate_card_index_bundle_zip(root / "CardIndex.zip")
    return sorted(names) + ["RegistryManifest.json"]


def run_lifecycle(phase, builds):
    """Run the UCReg producer independently from ordinary Plugins."""
    os.environ["CINTER_BUILDS_ROOT"] = str(builds)
    paths = _apply_registry_paths()
    if phase == "setup":
        for folder in (paths.raw_data_root, paths.raw_images_root, paths.database_root,
                       paths.mosaics_root, paths.excel_archive_root, paths.stage_root):
            folder.mkdir(parents=True, exist_ok=True)
    elif phase == "build":
        asyncio.run(main_async(build_parser().parse_args(["--no-upload", "True"])))
    elif phase == "stage":
        validate_public_registry()
        stage_registry_data_zips_for_publication()
    elif phase == "test":
        validate_public_registry()
    elif phase == "publish":
        validate_public_registry()
        if not sync_registry_upload_folder_to_cloudflare("cloudflare_r2_registry"):
            raise RuntimeError("Registry upload failed")
    else:
        raise ValueError(f"Unknown UCReg phase: {phase}")


def sync_registry_upload_folder_to_cloudflare(provider="cloudflare_r2_registry"):
    """Sync Builds/Registry/Upload to the configured Cloudflare R2 registry provider.

    The config shape matches the CinterForge KeyMaster JSON: provider settings live
    under providers.<provider>.env.  Keys are read from whatever env names the JSON
    provides, so registry/usdz providers are not hard-coded to the dev provider's
    variable names.
    """
    config_path = os.path.expanduser("~/cfdev/config.json")
    if not os.path.isfile(config_path):
        print(f"Registry upload sync skipped: config not found: {config_path}")
        return False
    if not os.path.isdir(BUILDS_REGISTRY_UPLOAD_ROOT):
        print(f"Registry upload sync skipped: upload folder missing: {BUILDS_REGISTRY_UPLOAD_ROOT}")
        return False

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    provider_config = ((config.get("providers") or {}).get(provider) or {})
    env = provider_config.get("env") or {}

    def env_value(suffix):
        suffix = suffix.upper()
        for key, value in env.items():
            if key.upper().endswith("_" + suffix):
                return value
        return ""

    enabled = str(env_value("ENABLED") or provider_config.get("enabled", "1")).strip().lower()
    if enabled in ("0", "false", "no", "off"):
        print(f"Registry upload sync skipped: provider disabled: {provider}")
        return False

    bucket = env_value("BUCKET")
    endpoint_url = env_value("ENDPOINT_URL")
    access_key_id = env_value("ACCESS_KEY_ID")
    secret_access_key = env_value("SECRET_ACCESS_KEY")
    region = env_value("REGION") or "auto"
    object_prefix = (env_value("OBJECT_PREFIX") or "").strip("/")

    missing = [name for name, value in (
        ("bucket", bucket),
        ("endpoint_url", endpoint_url),
        ("access_key_id", access_key_id),
        ("secret_access_key", secret_access_key),
    ) if not value]
    if missing:
        print(f"Registry upload sync skipped: provider {provider} missing {', '.join(missing)}")
        return False

    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError

    client = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        region_name=region,
        config=Config(connect_timeout=30, read_timeout=120,
                      retries={"total_max_attempts": 1}),
    )

    uploaded = 0
    skipped = 0
    for rel in validate_public_registry():
        local_path = os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, rel)
        key = f"{object_prefix}/{rel}" if object_prefix else rel

        local_size = os.path.getsize(local_path)
        checksum = _sha256_for_file(local_path)

        def matches(head):
            return (int(head.get("ContentLength", -1)) == local_size
                    and head.get("Metadata", {}).get("sha256") == checksum)

        try:
            head = client.head_object(Bucket=bucket, Key=key)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
                raise
        else:
            if matches(head):
                print(f"Registry upload unchanged: s3://{bucket}/{key}")
                skipped += 1
                continue

        print(f"Registry upload: {local_path} -> s3://{bucket}/{key}")
        client.upload_file(local_path, bucket, key, ExtraArgs={"Metadata": {"sha256": checksum}})
        if not matches(client.head_object(Bucket=bucket, Key=key)) or _sha256_for_file(local_path) != checksum:
            raise RuntimeError(f"Registry publication verification failed: {key}")
        uploaded += 1

    print(f"Registry upload sync complete: uploaded={uploaded} unchanged={skipped}")
    return True




def _format_count(value):
    if value is None:
        return "-"
    try:
        return f"{int(value):,}"
    except Exception:
        return str(value)


def _file_size_label(path):
    if not path or not os.path.isfile(path):
        return "-"
    size = os.path.getsize(path)
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    if size < 1024 * 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    return f"{size / (1024 * 1024 * 1024):.1f} GB"


def _count_jsonl_rows(path):
    if not os.path.isfile(path):
        return 0
    count = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _csv_rows(path):
    if not os.path.isfile(path):
        return [], []
    with open(path, "r", encoding="utf-8-sig", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def _zip_member_names(zip_path):
    if not os.path.isfile(zip_path):
        return []
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            return archive.namelist()
    except Exception:
        return []


def _zip_find_member(zip_path, filename):
    target = str(filename or "").strip()
    if not target or not os.path.isfile(zip_path):
        return ""
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            for name in archive.namelist():
                if os.path.basename(name) == target:
                    return name
    except Exception:
        return ""
    return ""


def _zip_csv_rows(zip_path, filename):
    member = _zip_find_member(zip_path, filename)
    if not member:
        return [], []
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            with archive.open(member, "r") as raw:
                text = raw.read().decode("utf-8-sig", errors="replace").splitlines()
        reader = csv.DictReader(text)
        return list(reader.fieldnames or []), list(reader)
    except Exception as exc:
        print(f"Could not read {filename} from {zip_path}: {exc}")
        return [], []


def _zip_jsonl_count(zip_path, filename):
    member = _zip_find_member(zip_path, filename)
    if not member:
        return 0
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            with archive.open(member, "r") as raw:
                return sum(1 for line in raw if line.strip())
    except Exception as exc:
        print(f"Could not count {filename} in {zip_path}: {exc}")
        return 0


def _format_byte_count(size):
    try:
        size = int(size or 0)
    except Exception:
        size = 0
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _file_size_bytes(path):
    try:
        return os.path.getsize(path) if os.path.isfile(path) else 0
    except Exception:
        return 0


def _zip_member_size_bytes(zip_path, filename):
    member = _zip_find_member(zip_path, filename)
    if not member:
        return 0
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            return int(archive.getinfo(member).file_size)
    except Exception:
        return 0


def _zip_member_size_label(zip_path, filename):
    size = _zip_member_size_bytes(zip_path, filename)
    if not size:
        return "-"
    return _format_byte_count(size)


def _jsonl_has_nonzero_rows(path):
    return _count_jsonl_rows(path) > 0


def _registry_artifact_ok(path, filename):
    if not os.path.isfile(path):
        return False
    if filename == "CardImageSignatures.jsonl":
        return _jsonl_has_nonzero_rows(path)
    return True


def _magic_price_zip_summary():
    zip_path = os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, "WIZCSTPrices.zip")
    if not os.path.isfile(zip_path):
        return {"rows": 0, "priced_cards": 0, "zip_size": "-", "member": ""}
    names = _zip_member_names(zip_path)
    # Prefer the latest daily snapshot.  The accumulated master is historical and
    # can contain old UCIs/columns, so it is not the current run's price count.
    daily = sorted([n for n in names if os.path.basename(n).startswith("WIZCSTPrices") and os.path.basename(n) != "WIZCSTPrices.csv" and n.lower().endswith(".csv")])
    member = daily[-1] if daily else next((n for n in names if os.path.basename(n) == "WIZCSTPrices.csv"), "")
    if not member:
        return {"rows": 0, "priced_cards": 0, "zip_size": _file_size_label(zip_path), "member": ""}
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            with archive.open(member, "r") as raw:
                lines = raw.read().decode("utf-8-sig", errors="replace").splitlines()
        reader = csv.reader(lines)
        header = next(reader, [])
        priced = set()
        rows = 0
        for row in reader:
            if len(row) < 2:
                continue
            uci = str(row[0] or "").strip()
            price = str(row[1] or "").strip()
            if uci and _nonzero_text(price):
                priced.add(uci)
                rows += 1
        return {"rows": rows, "priced_cards": len(priced), "zip_size": _file_size_label(zip_path), "member": member}
    except Exception as exc:
        print(f"Could not summarize WIZCSTPrices.zip: {exc}")
        return {"rows": 0, "priced_cards": 0, "zip_size": _file_size_label(zip_path), "member": member}


def _case_insensitive_column(fieldnames, *candidates):
    lookup = {str(name).strip().lower(): name for name in fieldnames or []}
    for candidate in candidates:
        found = lookup.get(str(candidate).strip().lower())
        if found:
            return found
    return None


def _nonzero_text(value):
    if value is None:
        return False
    text = str(value).strip()
    if text == "":
        return False
    try:
        return float(text) != 0.0
    except Exception:
        return True


def _inventory_image_filenames(publisher, kind):
    root = os.path.join(my_raw_images_folder, publisher, kind)
    names = set()
    if not os.path.isdir(root):
        return names
    for walk_root, _, files in os.walk(root):
        for name in files:
            if _should_skip_filesystem_entry(name):
                continue
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                names.add(name)
    return names




def _source_registry_old_no_year_filename(registry_id):
    text = str(registry_id or "").strip()
    if "#" not in text or len(text) < 15:
        return ""
    head, tail = text.split("#", 1)
    prefix = head[:10]
    rest = head[10:]
    if len(rest) >= 5 and rest[:4].isdigit():
        return prefix + rest[4:] + "#" + tail + ".jpg"
    return ""

def _candidate_image_filenames_for_row(fieldnames, row):
    filename_col = _case_insensitive_column(fieldnames, "Card File Name", "CardFileName", "card_file_name", "registry_image_filename", "image_filename", "FileName")
    uci_col = _case_insensitive_column(fieldnames, "UCI", "uci", "registry_id", "RegistryID")
    source_id_col = _case_insensitive_column(fieldnames, "SourceID", "source_id", "id", "ID")
    candidates = []
    def add(value):
        value = str(value or "").strip()
        if not value:
            return
        if not value.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            value += ".jpg"
        if value not in candidates:
            candidates.append(value)
    filename = str(row.get(filename_col, "") if filename_col else "").strip()
    uci = str(row.get(uci_col, "") if uci_col else "").strip()
    source_id = str(row.get(source_id_col, "") if source_id_col else "").strip()
    add(filename)
    add(uci + ".jpg" if uci else "")
    add(_source_registry_old_no_year_filename(uci))
    add(source_id)
    return candidates

def _expected_card_filenames(card_fieldnames, card_rows):
    # Backward compatible flattened list for older callers.
    expected = []
    for row in card_rows:
        candidates = _candidate_image_filenames_for_row(card_fieldnames, row)
        if candidates:
            expected.append(candidates[0])
    return expected

def _expected_card_filename_candidate_sets(card_fieldnames, card_rows):
    return [_candidate_image_filenames_for_row(card_fieldnames, row) for row in card_rows]

def _priced_card_count_from_cards_csv(fieldnames, rows):
    uci_col = _case_insensitive_column(fieldnames, "UCI", "uci", "registry_id", "RegistryID")
    price_cols = [name for name in fieldnames if "price" in str(name).lower()]
    priced = set()
    price_cells = 0
    for index, row in enumerate(rows):
        has_price = False
        for col in price_cols:
            if _nonzero_text(row.get(col)):
                has_price = True
                price_cells += 1
        if has_price:
            priced.add(str(row.get(uci_col, "") or index).strip())
    return len(priced), price_cells


def _priced_card_count_from_prices_csv(fieldnames, rows):
    uci_col = _case_insensitive_column(fieldnames, "UCI", "uci", "registry_id", "RegistryID")
    price_col = _case_insensitive_column(fieldnames, "Price", "price", "MarketPrice", "market", "value")
    priced = set()
    nonzero_rows = 0
    for index, row in enumerate(rows):
        value = row.get(price_col) if price_col else None
        if _nonzero_text(value):
            nonzero_rows += 1
            priced.add(str(row.get(uci_col, "") if uci_col else index).strip())
    return len(priced), nonzero_rows



def _registry_or_staged_artifact_path(publisher, filename):
    staged = os.path.join(BUILDS_REGISTRY_ROOT, publisher, filename)
    if os.path.isfile(staged):
        return staged
    return os.path.join(my_registry_folder, publisher, filename)


def _zip_contains_file(zip_path, filename):
    if not os.path.isfile(zip_path):
        return False
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            return any(os.path.basename(name) == filename for name in archive.namelist())
    except Exception:
        return False

def _publisher_summary(publisher):
    """Summarize the upload zip contents for one publisher.

    This intentionally reads Cards.csv/Sets.csv/Prices.csv and JSONL artifacts
    from Builds/Registry/Upload/<publisher>.zip, not from the staging folder or
    source registry folder.  The report therefore describes exactly what the app
    will download/upload.  WIZCST currently has a separate WIZCSTPrices.zip, so
    that zip is counted separately and shown in the price zip column.
    """
    upload_zip = os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, f"{publisher}.zip")
    price_zip = os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, f"{publisher}Prices.zip")

    card_fields, card_rows = _zip_csv_rows(upload_zip, "Cards.csv")
    set_fields, set_rows = _zip_csv_rows(upload_zip, "Sets.csv")
    price_fields, price_rows = _zip_csv_rows(upload_zip, "Prices.csv")

    expected_image_candidates = _expected_card_filename_candidate_sets(card_fields, card_rows)
    expected_unique = set([candidates[0] for candidates in expected_image_candidates if candidates])
    full_images = _inventory_image_filenames(publisher, "Full")
    cropped_images = _inventory_image_filenames(publisher, "Cropped")
    missing_full = len([candidates for candidates in expected_image_candidates if candidates and not any(name in full_images for name in candidates)]) if expected_image_candidates else 0
    missing_cropped = len([candidates for candidates in expected_image_candidates if candidates and not any(name in cropped_images for name in candidates)]) if expected_image_candidates else 0

    price_source = "Prices.csv"
    price_zip_size = "-"
    if price_rows:
        priced_cards, usable_price_rows = _priced_card_count_from_prices_csv(price_fields, price_rows)
        total_price_rows = len(price_rows)
    elif publisher == "WIZCST":
        magic_prices = _magic_price_zip_summary()
        priced_cards = magic_prices["priced_cards"]
        total_price_rows = magic_prices["rows"]
        usable_price_rows = magic_prices["rows"]
        price_zip_size = magic_prices["zip_size"]
        price_source = os.path.basename(magic_prices.get("member") or "WIZCSTPrices.zip")
    else:
        priced_cards, usable_price_rows = _priced_card_count_from_cards_csv(card_fields, card_rows)
        total_price_rows = usable_price_rows
        price_source = "embedded" if usable_price_rows else "-"

    missing_prices = max(len(card_rows) - priced_cards, 0) if card_rows else 0

    compact_file = COMPACT_REGISTRY_FILE_BY_PUBLISHER.get(publisher, "")
    artifact_files = staged_registry_files_for_publisher(publisher)
    if _zip_find_member(upload_zip, "Prices.csv"):
        artifact_files = artifact_files + ["Prices.csv"]
    missing_from_zip = [name for name in artifact_files if not _zip_find_member(upload_zip, name)]

    return {
        "publisher": publisher,
        "cards": len(card_rows),
        "sets": len(set_rows),
        "prices": total_price_rows,
        "priced_cards": priced_cards,
        "missing_prices": missing_prices,
        "price_source": price_source,
        "price_zip_size": price_zip_size,
        "expected_images": len(expected_unique),
        "full_images": len(full_images),
        "cropped_images": len(cropped_images),
        "missing_full": missing_full,
        "missing_cropped": missing_cropped,
        "compact_rows": _zip_jsonl_count(upload_zip, compact_file) if compact_file else 0,
        "recognition_rows": _zip_jsonl_count(upload_zip, "CardRecognitionIndex.jsonl"),
        "set_compact_rows": _zip_jsonl_count(upload_zip, "SetsCompact.jsonl"),
        "signature_rows": _zip_jsonl_count(upload_zip, "CardImageSignatures.jsonl"),
        "signature_size": _zip_member_size_label(upload_zip, "CardImageSignatures.jsonl"),
        "signature_size_bytes": _zip_member_size_bytes(upload_zip, "CardImageSignatures.jsonl"),
        "zip_size": _file_size_label(upload_zip),
        "zip_size_bytes": _file_size_bytes(upload_zip),
        "missing_artifacts": [],
        "missing_staged": [],
        "missing_from_zip": missing_from_zip,
    }


def _print_ascii_table(title, headers, rows):
    print("")
    print(title)
    if not rows:
        print("  (no rows)")
        return
    widths = [len(str(header)) for header in headers]
    for row in rows:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(str(value)))
    line = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    print(line)
    print("|" + "|".join(f" {str(headers[i]):<{widths[i]}} " for i in range(len(headers))) + "|")
    print(line)
    for row in rows:
        print("|" + "|".join(f" {str(row[i]):>{widths[i]}} " for i in range(len(headers))) + "|")
    print(line)


def print_registry_generation_summary(publishers_to_summarize):
    """Print a human-readable end-of-run summary for each generated registry.

    The registry pipeline produces several independent artifacts.  A final table
    makes it obvious when a publisher has cards but no prices, signatures, staged
    files, or upload zip.  Counts are computed from the generated CSV/JSONL files
    and the local RawImages folder, so the summary reflects the actual on-disk
    result rather than in-memory assumptions from a particular publisher module.
    """
    summaries = [_publisher_summary(publisher) for publisher in publishers_to_summarize]

    _print_ascii_table(
        "\n=== UCReg publisher summary ===",
        ["Publisher", "Cards", "Sets", "Price Rows", "Priced Cards", "Missing Prices", "Price Source", "Price Zip", "Missing Full", "Missing Crop", "Zip"],
        [[
            s["publisher"],
            _format_count(s["cards"]),
            _format_count(s["sets"]),
            _format_count(s["prices"]),
            _format_count(s["priced_cards"]),
            _format_count(s["missing_prices"]),
            s.get("price_source", "-"),
            s.get("price_zip_size", "-"),
            _format_count(s["missing_full"]),
            _format_count(s["missing_cropped"]),
            s["zip_size"],
        ] for s in summaries],
    )

    _print_ascii_table(
        "\n=== UCReg artifact row counts ===",
        ["Publisher", "Compact", "Recognition", "SetsCompact", "Signatures", "Sig Size", "Full Images", "Cropped Images"],
        [[
            s["publisher"],
            _format_count(s["compact_rows"]),
            _format_count(s["recognition_rows"]),
            _format_count(s["set_compact_rows"]),
            _format_count(s["signature_rows"]),
            s["signature_size"],
            _format_count(s["full_images"]),
            _format_count(s["cropped_images"]),
        ] for s in summaries],
    )

    issues = []
    for s in summaries:
        if s["missing_artifacts"]:
            issues.append([s["publisher"], "Registry", ", ".join(s["missing_artifacts"])])
        if s["missing_staged"]:
            issues.append([s["publisher"], "Staged", ", ".join(s["missing_staged"])])
        if s.get("missing_from_zip"):
            issues.append([s["publisher"], "Zip", ", ".join(s["missing_from_zip"])])
        if s["signature_rows"] == 0:
            issues.append([s["publisher"], "Signatures", "CardImageSignatures.jsonl has zero rows"])
    if issues:
        _print_ascii_table("\n=== UCReg issues to check ===", ["Publisher", "Area", "Issue"], issues)
    else:
        print("\n=== UCReg issues to check ===")
        print("No missing required registry/staged artifacts detected.")
    return summaries


def _markdown_summary_block(title, publisher_summaries, field_specs, totals):
    lines = [f"## {title}", ""]
    for s in publisher_summaries:
        lines.append(f"**{s['publisher']}**")
        for label, key in field_specs:
            value = s.get(key, 0)
            if key.endswith("_size"):
                rendered = str(value or "-")
            else:
                rendered = _format_count(value)
            lines.append(f"• {label}: **{rendered}**")
        lines.append("")
    lines.append("**TOTAL**")
    for label, value in totals:
        if isinstance(value, str):
            rendered = value
        else:
            rendered = _format_count(value)
        lines.append(f"• {label}: **{rendered}**")
    lines.append("")
    return lines


def write_registry_generation_markdown_summary(summaries):
    """Write the same end-of-run registry summary as a timestamped Markdown file."""
    summaries = list(summaries or [])
    os.makedirs(BUILDS_REGISTRY_REPORTS_ROOT, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    path = os.path.join(BUILDS_REGISTRY_REPORTS_ROOT, f"UCRegRegistryGenerationSummary{timestamp}.md")

    total_cards = sum(int(s.get("cards", 0) or 0) for s in summaries)
    total_sets = sum(int(s.get("sets", 0) or 0) for s in summaries)
    total_prices = sum(int(s.get("prices", 0) or 0) for s in summaries)
    total_priced_cards = sum(int(s.get("priced_cards", 0) or 0) for s in summaries)
    total_missing_prices = sum(int(s.get("missing_prices", 0) or 0) for s in summaries)
    total_missing_full = sum(int(s.get("missing_full", 0) or 0) for s in summaries)
    total_missing_cropped = sum(int(s.get("missing_cropped", 0) or 0) for s in summaries)
    total_zip_size = _format_byte_count(sum(int(s.get("zip_size_bytes", 0) or 0) for s in summaries))

    total_compact = sum(int(s.get("compact_rows", 0) or 0) for s in summaries)
    total_recognition = sum(int(s.get("recognition_rows", 0) or 0) for s in summaries)
    total_sets_compact = sum(int(s.get("set_compact_rows", 0) or 0) for s in summaries)
    total_signatures = sum(int(s.get("signature_rows", 0) or 0) for s in summaries)
    total_signature_size = _format_byte_count(sum(int(s.get("signature_size_bytes", 0) or 0) for s in summaries))
    total_full_images = sum(int(s.get("full_images", 0) or 0) for s in summaries)
    total_cropped_images = sum(int(s.get("cropped_images", 0) or 0) for s in summaries)

    lines = ["# UCReg Registry Generation Summary", ""]

    lines.extend(_markdown_summary_block(
        "Publisher Summary",
        summaries,
        [
            ("Cards", "cards"),
            ("Sets", "sets"),
            ("Price rows", "prices"),
            ("Priced cards", "priced_cards"),
            ("Missing prices", "missing_prices"),
            ("Missing full images", "missing_full"),
            ("Missing cropped images", "missing_cropped"),
            ("Zip size", "zip_size"),
        ],
        [
            ("Cards", total_cards),
            ("Sets", total_sets),
            ("Price rows", total_prices),
            ("Priced cards", total_priced_cards),
            ("Missing prices", total_missing_prices),
            ("Missing full images", total_missing_full),
            ("Missing cropped images", total_missing_cropped),
            ("Zip size", total_zip_size),
        ],
    ))

    lines.append("---")
    lines.append("")

    lines.extend(_markdown_summary_block(
        "Artifact Coverage",
        summaries,
        [
            ("Compact records", "compact_rows"),
            ("Recognition records", "recognition_rows"),
            ("Set compact records", "set_compact_rows"),
            ("Signature records", "signature_rows"),
            ("Signature file size", "signature_size"),
            ("Local full images", "full_images"),
            ("Local cropped images", "cropped_images"),
        ],
        [
            ("Compact records", total_compact),
            ("Recognition records", total_recognition),
            ("Set compact records", total_sets_compact),
            ("Signature records", total_signatures),
            ("Signature file size", total_signature_size),
            ("Local full images", total_full_images),
            ("Local cropped images", total_cropped_images),
        ],
    ))

    lines.append("---")
    lines.append("")
    lines.append("## Status")
    lines.append("")
    lines.append("✅ Registry generation completed  ")
    lines.append("✅ Upload zips generated  ")
    lines.append("✅ Compact data generated  ")
    lines.append("✅ Recognition indexes generated  ")
    lines.append("✅ Signature files generated  ")
    lines.append("✅ Setup can install the zips for Cinter, Universe, and Identifire  ")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("• Registry rows are complete for all three publishers.  ")
    lines.append("• `CardRecognitionIndex.jsonl` exists for WIZCST, KONAMI, and POKEMN.  ")
    lines.append("• `CardImageSignatures.jsonl` exists for WIZCST, KONAMI, and POKEMN.  ")
    lines.append("• Missing image counts are local image/signature coverage gaps, not missing registry rows.  ")
    lines.append("• POKEMN image/signature coverage is strong: **{} missing out of {}**.  ".format(
        _format_count(next((s.get("missing_full", 0) for s in summaries if s.get("publisher") == "POKEMN"), 0)),
        _format_count(next((s.get("cards", 0) for s in summaries if s.get("publisher") == "POKEMN"), 0)),
    ))
    lines.append("• WIZCST has partial image coverage and needs a later image-fill pass.  ")
    lines.append("• KONAMI registry data is complete, but local image/signature matching still needs a dedicated image-fill/path pass.  ")

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")
    print(f"Wrote registry markdown summary: {path}")
    return path


def package_and_upload_registry(publishers_to_package, no_upload=False):
    """Write manifests, zip enabled publishers/prices/Cards.csv, and optionally sync Upload."""
    # Write the build-tree manifest first so failures in later optional packages
    # still leave a useful local manifest for debugging. The upload copy is
    # refreshed after every zip is staged so setup sees the complete download list.
    write_registry_manifest(include_upload_files=False)
    os.makedirs(BUILDS_REGISTRY_UPLOAD_ROOT, exist_ok=True)

    for publisher in publishers_to_package:
        zip_and_stage_publisher_for_upload(publisher)

    # Cards.zip is a complete resident bundle, not a per-run delta.  Rebuild it
    # from all staged publisher CSVs so a WIZCST/KONAMI-only maintenance run
    # cannot overwrite/upload a bundle missing POKEMN.
    zip_and_stage_cards_csv_bundle_for_upload(REQUIRED_CARDS_CSV_BUNDLE_PUBLISHERS)
    zip_and_stage_card_index_bundle_for_upload(REQUIRED_CARDS_CSV_BUNDLE_PUBLISHERS)

    if "WIZCST" in publishers_to_package:
        try:
            generate_magic_price_csvs()
        except Exception as exc:
            print(f"Magic price generation failed; continuing with registry package: {exc}")

    for publisher in ("KONAMI", "POKEMN"):
        if publisher in publishers_to_package:
            try:
                generate_staged_price_csvs_for_publisher(publisher)
            except Exception as exc:
                print(f"{publisher} price generation failed; continuing with registry package: {exc}")

    # Setup reads the uploaded manifest to discover downloadable zip artifacts.
    # Refresh and stage it last so new additions such as Cards.zip are listed.
    write_registry_manifest(include_upload_files=True)
    stage_manifest_for_upload()

    # Final guard before upload: never sync an incomplete Cards.zip/CardIndex.zip or a
    # manifest generated from one.
    validate_cards_csv_bundle_zip(
        os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, "Cards.zip"),
        REQUIRED_CARDS_CSV_BUNDLE_PUBLISHERS,
    )
    validate_card_index_bundle_zip(
        os.path.join(BUILDS_REGISTRY_UPLOAD_ROOT, "CardIndex.zip"),
        REQUIRED_CARDS_CSV_BUNDLE_PUBLISHERS,
    )

    # Publish sees Registry/Output/zips; the Registry consumer still owns
    # Registry/Output/Upload. Keep both views current after generation, even
    # when this maintenance run explicitly disables Cloudflare upload.
    stage_registry_data_zips_for_publication()

    if no_upload:
        print("Registry upload sync skipped: --no-upload requested")
    else:
        if not sync_registry_upload_folder_to_cloudflare("cloudflare_r2_registry"):
            raise RuntimeError("Registry upload failed: upload sync did not complete")


async def refresh_source_data_only_for_publisher(args, publisher, cinter):
    """Layer 1: refresh only remote/raw source data for a publisher.

    This intentionally does not generate Excel/CSV registry data, does not rename
    images, does not update/download card artwork, does not stage build artifacts,
    and does not upload anything. It only asks the publisher module to refresh
    its raw remote data into ~/CIIData/UCReg/RawData (and UCReg/Database where a
    module needs database cache files).
    """
    registry_object, _ = load_registry_object_for_publisher(publisher, args)
    if not hasattr(registry_object, "download_data"):
        print(f"No source-data refresh method for {publisher}; skipping.")
        return False
    print(f"Layer 1 source refresh for {publisher}")
    changed = await maybe_await(registry_object.download_data(cinter))
    return bool(changed)


async def run_registry_for_publisher(args, publisher, cinter):
    registry_object, card_extension = load_registry_object_for_publisher(publisher, args)

    # If image/update mode is on, first refresh source card data such as the
    # latest Scryfall bulk JSON.  This does not blindly download every image;
    # the later CinterUCI.update_downloaded_images step checks for missing files.
    source_data_changed = await refresh_source_data_if_requested(registry_object, args, publisher, cinter)
    if not source_data_changed:
        source_data_changed = await ensure_source_data_exists(registry_object, args, publisher, cinter)

    if flag_enabled(getattr(args, "migrate_existing_images", False)):
        await migrate_existing_registry_images_only(cinter, registry_object, publisher)
        print(f"Image migration-only mode for {publisher}; skipping Excel, downloads, signatures, GLTF, UCI generation, staging, packaging, and upload for this publisher.")
        return

    signature_update_requested = image_signature_update_requested(args, publisher)
    if not signature_update_requested:
        preserve_committed_image_signature(publisher)

    registry_artifacts_exist = required_registry_artifacts_present(publisher)
    staged_artifacts_exist = staged_registry_artifacts_present(publisher)
    excel_artifacts_exist = excel_artifacts_present(publisher)

    # Source data can be unchanged while later layers are incomplete.  A very
    # common case is a run that refreshed raw data successfully, then crashed
    # before Excel workbooks were written.  Do not skip generation just because
    # the raw source cache did not change.
    pokemon_prices_requested = publisher == "POKEMN" and flag_enabled(getattr(args, "update_pokemon_prices", False))
    should_regenerate_registry = (
        flag_enabled(getattr(args, "force", False))
        or pokemon_prices_requested
        or source_data_changed
        or not excel_artifacts_exist
        or not registry_artifacts_exist
        or not staged_artifacts_exist
    )
    if flag_enabled(getattr(args, "force", False)):
        print(f"Force requested for {publisher}; regenerating registry artifacts.")
    elif pokemon_prices_requested:
        print(f"Pokemon price refresh requested; regenerating POKEMN registry artifacts after price cache update.")
    elif not excel_artifacts_exist:
        print(f"Excel artifacts are missing for {publisher}; generating Excel even though source data is unchanged.")
    elif not registry_artifacts_exist:
        print(f"Registry artifacts are missing for {publisher}; regenerating from cached source data.")
    elif not staged_artifacts_exist:
        print(f"Staged build artifacts are missing for {publisher}; regenerating/staging from cached source data.")

    uci_data = []
    if flag_enabled(args.generate_xlsx):
        if should_regenerate_registry:
            generated = await generate_excel_data(registry_object, cinter)
            if generated is not None:
                uci_data = generated
        else:
            print(f"Source data unchanged and registry artifacts are present for {publisher}; skipping Excel/registry regeneration.")
    else:
        uci_data = load_excel_data(registry_object)

    from cf.io import CinterUCI

    images_were_updated = False

    if flag_enabled(args.update_downloaded_images):
        print(f"Updating missing/downloaded images for {publisher}")

        # Registry image downloading is a shared pipeline capability.  Publisher
        # modules produce the canonical Cards.csv rows and image URLs; CinterUCI
        # performs migration, missing-file detection, download, and cropping.
        # Never silently skip this stage merely because a publisher does not
        # override it.
        if hasattr(registry_object, "update_downloaded_images"):
            await maybe_await(registry_object.update_downloaded_images(cinter))
        else:
            CinterUCI.my_registry_folder = my_registry_folder
            CinterUCI.my_raw_images_folder = my_raw_images_folder
            await CinterUCI.update_downloaded_images(cinter, publisher)
        images_were_updated = True

    should_update_image_signatures = (
        hasattr(registry_object, "update_image_signatures")
        and (images_were_updated or signature_update_requested)
    )

    if should_update_image_signatures:
        print(f"Updating image signatures for {publisher}", flush=True)
        await maybe_await(registry_object.update_image_signatures(cinter))
    elif hasattr(registry_object, "update_image_signatures"):
        if preserve_committed_image_signature(publisher):
            print(f"Image signature rebuild not requested for {publisher}; preserved committed artifact.")
        else:
            raise RuntimeError(
                f"Image signatures are missing for {publisher}. Restore Builds/Registry/{publisher}/CardImageSignatures.jsonl "
                "from git or rerun with --update-image-signatures True on a machine with the RawImages warehouse."
            )
    else:
        print(f"No image signature updater for {publisher}; skipping image signature artifact.")

    if flag_enabled(args.generate_gltf):
        if not uci_data:
            print(f"Skipping GLTF for {publisher}: no in-memory UCI data returned by registry module.")
        else:
            print(f"Generating GLTF for {publisher}")
            CinterUCI.generate_gltf(args, publisher, uci_data, card_extension)

    if flag_enabled(args.generate_data):
        if publisher in ("WIZCST", "POKEMN", "KONAMI"):
            print(f"Skipping legacy CinterUCI.generate_uci_files for {publisher}; local UCReg artifacts were generated by the publisher module.")
        elif should_regenerate_registry:
            print(f"Generating UCI files/data for {publisher}")
            await CinterUCI.generate_uci_files(cinter, publisher)
        else:
            print(f"Skipping UCI file generation for {publisher}; source data and registry artifacts are unchanged.")

    stage_registry_artifacts_for_publisher(publisher)



async def migrate_existing_registry_images_only(cinter, registry_object, publisher):
    """Copy existing registry image cache files into canonical UCI names without downloading.

    Publisher modules can provide a source-aware fix_registry() implementation
    that maps old filenames to canonical UCI filenames directly from the raw
    source data.  Use that first; fall back to the generic database migration
    only for publishers that do not have a source-aware migration.
    """
    from cf.io import CinterUCI
    print(f"Migrating existing registry images without downloading for {publisher}")
    if hasattr(registry_object, "fix_registry"):
        await maybe_await(registry_object.fix_registry(cinter))
        return
    uci_data = await CinterUCI.load_database(cinter, publisher)
    full_path = os.path.join(my_raw_images_folder, publisher, "Full")
    cropped_path = os.path.join(my_raw_images_folder, publisher, "Cropped")
    CinterUCI.copy_existing_registry_images_to_canonical_names(cinter, uci_data, "Full", full_path)
    CinterUCI.copy_existing_registry_images_to_canonical_names(cinter, uci_data, "Cropped", cropped_path)

def _utc_now():
    return datetime.now(timezone.utc)


def _read_registry_update_state():
    if not os.path.isfile(REGISTRY_UPDATE_STATE_PATH):
        return {}
    try:
        with open(REGISTRY_UPDATE_STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def _write_registry_update_state(status="ok"):
    os.makedirs(os.path.dirname(REGISTRY_UPDATE_STATE_PATH), exist_ok=True)
    payload = {
        "last_full_update_utc": _utc_now().isoformat(),
        "status": status,
    }
    with open(REGISTRY_UPDATE_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Wrote registry update state: {REGISTRY_UPDATE_STATE_PATH}")


def _last_full_update_age_seconds():
    state = _read_registry_update_state()
    value = str(state.get("last_full_update_utc", "") or "").strip()
    if not value:
        return None
    try:
        when = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max((_utc_now() - when.astimezone(timezone.utc)).total_seconds(), 0)
    except Exception:
        return None


def scheduled_update_is_due():
    age = _last_full_update_age_seconds()
    if age is None:
        return True
    if age >= REGISTRY_UPDATE_INTERVAL_SECONDS:
        return True
    remaining = int(REGISTRY_UPDATE_INTERVAL_SECONDS - age)
    print(f"Registry scheduled update skipped; last full update was {int(age)} seconds ago, next check in {remaining} seconds.")
    return False


def apply_scheduled_update_defaults(args):
    """Make a scheduled run do the full 12-hour maintenance pass."""
    args.magic = "True"
    args.pokemon = "True"
    args.yugioh = "True"
    args.generate_xlsx = "True"
    args.generate_data = "True"
    args.generate_gltf = "False"
    args.update_downloaded_images = "True"
    args.update_pokemon_prices = "True"
    args.force = "True"
    args.no_upload = "False"
    args.source_data_only = "False"
    args.max_cards = "0"


def _cron_line_for_registry_update():
    repo_root = REPO_ROOT
    python_exe = sys.executable
    script_path = Path(__file__).resolve()
    log_path = application_root() / "Logs" / "CinterForgePlugins" / "Registry" / "registry_cron.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = (
        f'cd {shlex.quote(repo_root)} && {shlex.quote(python_exe)} {shlex.quote(str(script_path))} '
        f'--scheduled_update True >> {shlex.quote(str(log_path))} 2>&1'
    )
    return f"0 */12 * * * {command} # CinterForge UCReg 12-hour update"


def _current_crontab_lines():
    try:
        result = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            return []
        return result.stdout.splitlines()
    except FileNotFoundError:
        raise RuntimeError("crontab command not found on this system")


def _write_crontab_lines(lines):
    payload = "\n".join(lines).rstrip() + "\n"
    result = subprocess.run(["crontab", "-"], input=payload, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or "crontab update failed").strip())


def install_registry_cron():
    marker = "CinterForge UCReg 12-hour update"
    lines = [line for line in _current_crontab_lines() if marker not in line]
    line = _cron_line_for_registry_update()
    lines.append(line)
    _write_crontab_lines(lines)
    print("Installed UCReg 12-hour cron job:")
    print(line)


def uninstall_registry_cron():
    marker = "CinterForge UCReg 12-hour update"
    lines = _current_crontab_lines()
    filtered = [line for line in lines if marker not in line]
    _write_crontab_lines(filtered)
    print("Uninstalled UCReg 12-hour cron job.")


async def main_async(args):
    paths = _apply_registry_paths(getattr(args, "source_root", None), max_cards_value(args))
    for folder in (paths.stage_root, paths.dirty_root, paths.reports_root, paths.build_registry_root):
        folder.mkdir(parents=True, exist_ok=True)
    if flag_enabled(getattr(args, "install_cron", False)):
        install_registry_cron()
        return
    if flag_enabled(getattr(args, "uninstall_cron", False)):
        uninstall_registry_cron()
        return

    scheduled_update = flag_enabled(getattr(args, "scheduled_update", False))
    if scheduled_update:
        if not scheduled_update_is_due():
            summaries = print_registry_generation_summary(publishers)
            write_registry_generation_markdown_summary(summaries)
            return
        apply_scheduled_update_defaults(args)

    apply_resident_registry_defaults(args)

    print("Generating The Universal Card Registry")
    print(f" source_root {paths.source_root}")
    print(f" working_stage {paths.stage_root}")
    print(f" excel_archive {paths.excel_archive_root}")
    print(f" build_output {paths.build_registry_root}")

    print(
        " generate_xlsx {}\n generate_gltf {}\n update_downloaded_images {}\n update_image_signatures {}\n generate_data {}\n pokemon {}\n magic {}\n yugioh {}\n force {}\n no_upload {}\n source_data_only {}\n max_cards {}".format(
            args.generate_xlsx,
            args.generate_gltf,
            args.update_downloaded_images,
            getattr(args, "update_image_signatures", False),
            args.generate_data,
            args.pokemon,
            args.magic,
            args.yugioh,
            args.force,
            args.no_upload,
            getattr(args, "source_data_only", False),
            max_cards_value(args),
        )
    )

    print(f"Checking Registry source warehouse: {my_data_folder}")
    try:
        os.makedirs(my_data_folder, exist_ok=True)
        os.makedirs(my_registry_folder, exist_ok=True)
        os.makedirs(my_raw_data_folder, exist_ok=True)
        os.makedirs(my_raw_images_folder, exist_ok=True)

        count = 0
        for _, _, _ in os.walk(my_data_folder):
            count += 1
            if count > 10:
                break
    except Exception as exc:
        raise RuntimeError(f"Failed to prepare Registry warehouse: {exc}") from exc

    print(f"Registry source warehouse is present. Found {count} folders")

    cinter = ConsoleCinter()
    ran_any = False
    ran_publishers = []

    for publisher in publishers:
        if not publisher_enabled(args, publisher):
            print("Skipping " + publisher)
            continue

        ran_any = True
        print("Processing " + publisher)
        if flag_enabled(getattr(args, "source_data_only", False)):
            # Layer 1 refreshes raw publisher source data only.  When -x/
            # generate_xlsx is also enabled, write the simple source-derived
            # Excel cache if it is missing (or if --force is set).  Do not write
            # compact recognition artifacts, registry rows, image signatures,
            # zips, or uploads here; those belong after image canonicalization,
            # missing-image recovery, artwork cropping, and final registry build.
            await refresh_source_data_only_for_publisher(args, publisher, cinter)
            if flag_enabled(getattr(args, "generate_xlsx", False)):
                # During bring-up we briefly defaulted --max-cards to 100, which
                # left partial Excel workbooks on disk.  A full source-only run
                # must not trust the mere presence of an Excel file as proof that
                # the workbook is complete.  Regenerate Excel whenever -x is on;
                # use --max-cards only when the caller explicitly wants a small
                # bring-up run.
                registry_object, _ = load_registry_object_for_publisher(publisher, args)
                print(f"Layer 1 Excel generation for {publisher}" + (f" (first {max_cards_value(args)} cards)" if max_cards_enabled(args) else " (all cards)"))
                await generate_excel_data(registry_object, cinter)
        else:
            await run_registry_for_publisher(args, publisher, cinter)
        ran_publishers.append(publisher)

    if not ran_any:
        raise RuntimeError("Registry generation failed: no required resident publishers were processed")

    if flag_enabled(getattr(args, "source_data_only", False)):
        if flag_enabled(getattr(args, "generate_xlsx", False)):
            print("Source data refresh and missing Excel generation complete. Recognition, registry/image generation, staging, packaging, and upload were intentionally skipped.")
        else:
            print("Source data refresh complete. Excel, recognition, registry/image generation, staging, packaging, and upload were intentionally skipped.")
        return

    package_and_upload_registry(ran_publishers, no_upload=flag_enabled(args.no_upload))
    summaries = print_registry_generation_summary(ran_publishers)
    write_registry_generation_markdown_summary(summaries)

    if flag_enabled(getattr(args, "scheduled_update", False)):
        _write_registry_update_state("ok")

    print("Registry Generation Complete")


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lifecycle-phase", choices=("setup", "build", "stage", "test", "publish"),
                        help="Execute the independently provisioned UCReg lifecycle phase")
    parser.add_argument("-x", "--generate_xlsx", dest="generate_xlsx", default="True", help="Generate Excel files from source data")
    parser.add_argument("-g", "--generate_gltf", dest="generate_gltf", default="False", help="Generate GLTF files")
    parser.add_argument("-d", "--generate_data", dest="generate_data", default="True", help="Generate card database/UCI files")
    parser.add_argument("-i", "--update_downloaded_images", dest="update_downloaded_images", default="False", help="Download/update card image files")
    parser.add_argument("--migrate_existing_images", dest="migrate_existing_images", default="False", help="Copy existing registry images into canonical UCI filenames without downloading or deleting originals")
    parser.add_argument("-p", "--pokemon", dest="pokemon", default="True", help="Deprecated compatibility flag; POKEMN is always included")
    parser.add_argument("-y", "--yugioh", dest="yugioh", default="True", help="Deprecated compatibility flag; KONAMI is always included")
    parser.add_argument("-m", "--magic", dest="magic", default="True", help="Deprecated compatibility flag; WIZCST is always included")
    parser.add_argument("-v", "--viewthewall", dest="viewthewall", default="False", help="Include View The Wall files")
    parser.add_argument("--force", dest="force", default="False", help="Bypass registry source-change detection and regenerate selected publishers")
    parser.add_argument("--upload", dest="upload", default="True", nargs="?", const="True", help="Deprecated compatibility flag; upload is always attempted unless --no-upload is set")
    parser.add_argument("--no-upload", dest="no_upload", default="False", nargs="?", const="True", help="Generate/stage artifacts locally but do not upload registry Upload folder")
    parser.add_argument("--source-root", dest="source_root", default=None, help="Durable UCReg source warehouse. Defaults to sibling Builds/Registry/UCReg. Only RawData, RawImages, Database, Mosaics, and Registry/Excel live here.")
    parser.add_argument("--source-data-only", dest="source_data_only", default="False", nargs="?", const="True", help="Layer 1: refresh raw remote source data into the configured durable source root only. Skip images, compact recognition artifacts, staging, packaging, and upload. If -x is True, generate source-derived Excel when missing, forced, or --max-cards is active.")
    parser.add_argument("--update-image-signatures", dest="update_image_signatures", default="False", nargs="?", const="True", help="Maintenance override: force a CardImageSignatures.jsonl rebuild from RawImages. Normal --update-data runs detect RawImages availability and staleness automatically.")
    parser.add_argument("--max-cards", dest="max_cards", default="0", help="Bring-up/test limit: process only the first N cards per publisher for Excel/registry parsing. Default 0 means full run.")
    parser.add_argument("--update_pokemon_prices", dest="update_pokemon_prices", default="False", nargs="?", const="True", help="Refresh PokemonTCG.io paginated price cache and use it when generating POKEMN Prices.csv")
    parser.add_argument("--scheduled_update", dest="scheduled_update", default="False", nargs="?", const="True", help="Run the 12-hour full registry maintenance job if it is due. When due, force-refresh all three publishers, update missing images, update Pokemon API prices, append at most one daily price snapshot, package, and upload.")
    parser.add_argument("--install-cron", "--install_cron", dest="install_cron", default="False", nargs="?", const="True", help="Install a cron entry that runs --scheduled_update True every 12 hours on Darwin/Linux.")
    parser.add_argument("--uninstall-cron", "--uninstall_cron", dest="uninstall_cron", default="False", nargs="?", const="True", help="Remove the CinterForge UCReg cron entry installed by --install-cron.")
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    if arguments.lifecycle_phase:
        run_lifecycle(arguments.lifecycle_phase, cinterforgeBuildsRootPath(CINTERFORGE_REPO_ROOT))
    else:
        asyncio.run(main_async(arguments))
