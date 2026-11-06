#!/usr/bin/python3

import os
import os.path
from os.path import dirname, abspath
import time
import argparse

# URLs and paths     
# pip install requests-file
import requests
import urllib.request
import pathlib
import shutil
import json
import re
import unicodedata
import hashlib
from urllib.parse import unquote

#Excel
#pip install openpyxl 
from openpyxl import load_workbook
from openpyxl import Workbook
import csv

from cf.io.CinterUCI import UCI
from cf.io.CinterUCI import CardInfo
from cf.io.CinterUCI import write_excel_files
from cf.io.CinterUCI import write_all_values


import requests
import pandas as pd
import time
from cf.build_cinterforge.registry.image_signatures import write_image_signatures_for_publisher



async def _send_status(cinter, message):
    """Send a status line to Discord when a Discord context is available.

Registry scripts also run from setup, shell, and local batch workflows where
`cinter.discord_context` may be absent or intentionally unset.  Status messages
should never crash those workflows.
    """
    try:
        context = getattr(cinter, "discord_context", None) if cinter is not None else None
        send = getattr(context, "send", None) if context is not None else None
        if callable(send):
            result = send(message)
            if hasattr(result, "__await__"):
                await result
            return
    except Exception as exc:
        print(f"[registry][discord] status send skipped: {exc}")
    print(message)


def _max_cards_from_args(args):
    """Return first-N card limit for bring-up runs. 0 means full run."""
    raw = getattr(args, "max_cards", "0")
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return 0
    return max(value, 0)

# Registry path ownership: durable source warehouse stays in CIIData;
# generated working artifacts stay in Builds/Intermediates.
from cf.build_cinterforge.registry.paths import get_paths
_registry_paths = get_paths()
my_data_folder = str(_registry_paths.source_root) + os.sep
my_registry_folder = str(_registry_paths.stage_root)
my_prep_folder = str(_registry_paths.stage_root / "RegistryImages")
my_sheets_output_folder = str(_registry_paths.source_root / "RegistryXLSX")
my_raw_images_folder_old = str(_registry_paths.raw_images_old_root)
my_raw_images_folder = str(_registry_paths.raw_images_root)
my_raw_data_folder = str(_registry_paths.raw_data_root)
my_database_folder = str(_registry_paths.database_root)
my_mosaics_folder = str(_registry_paths.mosaics_root)
my_excel_archive_root = str(_registry_paths.excel_archive_root)

# Magic

my_scryfall_url="https://api.scryfall.com/bulk-data"
my_scryfall_path= os.path.join(my_raw_data_folder, "WIZCST", "scryfall.json")
my_scryfall_rulings_url = "https://data.scryfall.io/rulings/rulings-20250905210031.json"
my_scryfall_rulings_path= os.path.join(my_raw_data_folder, "WIZCST", "scryfall_rulings.json")
my_scryfall_symbology_url="https://api.scryfall.com/symbology"
my_scryfall_symbology_path= os.path.join(my_raw_data_folder, "WIZCST", "scryfall_symbology.json")

SCRYFALL_HEADERS = {
    "User-Agent": "CinterForge/1.0 (https://ucreg.io; contact: vendors+scryfall@collectibleintelligence.com)",
    "Accept": "application/json;q=0.9,*/*;q=0.8",
}


def _seed_wizcst_raw_data_from_legacy_magic_folder():
    """Copy old UCReg/RawData/Magic files into canonical UCReg/RawData/WIZCST.

    This is a non-destructive bridge for machines that already completed a source
    refresh before the folder name was corrected.  The old Magic folder is never
    deleted here; Layer 1 only creates/updates canonical publisher-id folders.

    Important: copy the manifest sidecars as well as the large JSON files.  The
    daily cache gate uses those manifests, so missing sidecars are the reason the
    545 MB Scryfall file kept re-downloading after the folder rename.
    """
    legacy_folder = os.path.join(my_raw_data_folder, "Magic")
    canonical_folder = os.path.join(my_raw_data_folder, "WIZCST")
    if not os.path.isdir(legacy_folder):
        return
    os.makedirs(canonical_folder, exist_ok=True)
    for filename in (
        "scryfall.json",
        "scryfall.json.source_manifest.json",
        "scryfall_rulings.json",
        "scryfall_rulings.json.source_manifest.json",
        "scryfall_symbology.json",
        "scryfall_symbology.json.source_manifest.json",
    ):
        source_path = os.path.join(legacy_folder, filename)
        dest_path = os.path.join(canonical_folder, filename)
        if not os.path.exists(source_path):
            continue
        if os.path.exists(dest_path):
            continue
        shutil.copy2(source_path, dest_path)
        print(f"Seeded canonical WIZCST raw data from legacy Magic folder: {dest_path}")


def _ensure_wizcst_manifest_sidecars():
    """Create missing source manifests from valid local WIZCST JSON files.

    This makes the cache self-healing.  If a prior run downloaded scryfall.json
    but crashed during Excel generation, the next run validates the local file,
    writes the manifest, and skips the network download.
    """
    for path, label, validator in (
        (my_scryfall_path, "Scryfall default_cards JSON", _validate_scryfall_cards),
        (my_scryfall_rulings_path, "Scryfall rulings JSON", _validate_scryfall_rulings),
        (my_scryfall_symbology_path, "Scryfall symbology JSON", _validate_scryfall_symbology),
    ):
        manifest_path = path + ".source_manifest.json"
        if os.path.exists(path) and not os.path.exists(manifest_path):
            try:
                stats = validator(path)
                _write_source_manifest(path, {
                    **stats,
                    "download_uri": "local-existing-file",
                    "validated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "manifest_created_from_existing_file": True,
                })
                print(f"{label} cached file validates; created missing manifest: {manifest_path}")
            except Exception as exc:
                print(f"{label} cached file could not seed a manifest and will refresh later: {exc}")


def _flag_enabled(value):
    """Parse argparse-style bools safely.

    argparse in this registry script uses string values such as "True" and
    "False" for legacy compatibility.  bool("False") is True in Python,
    which made every normal run behave like --force True and re-download large
    source files.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    return text in ("1", "true", "yes", "y", "on")

# Set Logos
#"set_uri": "https://api.scryfall.com/sets/c1d109bc-ffd8-428f-8d7d-3f8d7e648046",
#https://api.scryfall.com/sets/c1d109bc-ffd8-428f-8d7d-3f8d7e648046
#https://svgs.scryfall.io/sets/tsp.svg?1754280000



def _safe_registry_segment(value, max_len=64):
    text = str(value or "").strip().upper()
    out = "".join(ch for ch in text if ch.isalnum() or ch in ("-", "_"))
    if not out:
        out = "UNK"
    return out[:max_len]

def _safe_ucrg_number(value, max_len=64):
    """Return a UCI-safe collector number while preserving odd suffixes.

    Scryfall collector numbers can contain non-ASCII glyphs such as Greek phi
    (example: 681Φ).  Python considers those characters alphanumeric, but the
    CinterForge UCI parser intentionally accepts only ASCII-safe segments.  Keep
    ASCII letters/digits/dash/underscore directly and encode every other glyph as
    a deterministic ASCII token such as U03A6.
    """
    text = str(value or "").strip().upper()
    parts = []
    for ch in text:
        if ch.isascii() and (ch.isalnum() or ch in ("-", "_")):
            parts.append(ch)
        elif not ch.isspace():
            parts.append(f"U{ord(ch):04X}")
    out = "".join(parts)
    if not out:
        out = "0"
    return out[:max_len]

def _date_token(value, fallback_year="1900"):
    text = str(value or "").strip()
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) >= 8:
        return digits[:8]
    if len(digits) >= 4:
        return digits[:4] + "0101"
    return str(fallback_year or "1900")[:4] + "0101"
class Magic:
  # The __init__ method is the constructor. It's called automatically
  # when a new object (instance) of the class is created.
  # 'self' refers to the instance of the class being created.
  def __init__(self, params):
    print("Magic registry module initialized")
    self.args = params

  def source_data_available(self):
    _seed_wizcst_raw_data_from_legacy_magic_folder()
    return os.path.exists(my_scryfall_path)
        
  async def download_data(self, cinter):
    print("Downloading Magic Data...")
    await _send_status(cinter, f"{cinter.machineName}: Downloading Magic Data...")

    _seed_wizcst_raw_data_from_legacy_magic_folder()

    os.makedirs(os.path.dirname(my_scryfall_path), exist_ok=True)
    os.makedirs(os.path.dirname(my_scryfall_rulings_path), exist_ok=True)
    os.makedirs(os.path.dirname(my_scryfall_symbology_path), exist_ok=True)

    force = _flag_enabled(getattr(self.args, "force", False))

    # Layer 1 rule: source refresh is raw-source only.  It must not re-download
    # the 500+ MB Scryfall bulk file on every run just because Scryfall published
    # a newer bulk URI or because a sidecar manifest was missing.  If the local
    # canonical WIZCST source files validate, we are done.  No Scryfall request,
    # no recognition artifacts, no Excel, no image work.
    if not force and _all_wizcst_sources_validate_locally():
      _ensure_wizcst_manifest_sidecars()
      print("Magic source data already validates locally; skipping all Scryfall requests.")
      print(f"  default_cards: {my_scryfall_path}")
      print(f"  rulings:       {my_scryfall_rulings_path}")
      print(f"  symbology:     {my_scryfall_symbology_path}")
      await _send_status(cinter, f"{cinter.machineName}: Magic Data Update Complete - source data cached")
      return False

    # If the required card bulk file validates but optional sidecars do not exist
    # yet, do not punish every normal run by re-downloading default_cards.  Fill
    # only what is missing.  fetch_scryfall_json() also has local-file guards,
    # but this early exit is the hard stop that prevents repeat bulk downloads.
    if not force and os.path.exists(my_scryfall_path):
      try:
        _validate_scryfall_cards(my_scryfall_path)
        have_rulings = os.path.exists(my_scryfall_rulings_path)
        have_symbols = os.path.exists(my_scryfall_symbology_path)
        if have_rulings:
          _validate_scryfall_rulings(my_scryfall_rulings_path)
        if have_symbols:
          _validate_scryfall_symbology(my_scryfall_symbology_path)
        if have_rulings and have_symbols:
          _ensure_wizcst_manifest_sidecars()
          print("Magic default_cards/rulings/symbology validate locally; skipping all Scryfall requests.")
          await _send_status(cinter, f"{cinter.machineName}: Magic Data Update Complete - source data cached")
          return False
      except Exception as exc:
        print(f"Cached Magic source validation failed; refreshing from Scryfall: {exc}")

    # Refresh raw Scryfall source data without blindly replacing it.
    print("Fetching Magic card data...")
    changed = fetch_scryfall_json(my_scryfall_url, my_scryfall_path, force=force)

    if changed:
      await _send_status(cinter, f"{cinter.machineName}: Magic Data Update Complete - source data changed")
    else:
      await _send_status(cinter, f"{cinter.machineName}: Magic Data Update Complete - source data unchanged")
    return changed
  
  async def generate_excel(self, cinter):
    print("Converting scryfall data to Excel files...")
    await _send_status(cinter, f"{cinter.machineName}: Loading Magic from source files...")
    limit = _max_cards_from_args(self.args)
    if limit:
      print(f"Magic Excel bring-up limit active: first {limit} cards")
    uci_data = self.parse_scryfall(max_cards=limit)
    print("Converting Magic data to Excel files...")
    _write_magic_excel_files(uci_data)
    try:
      with open(my_scryfall_path, "r", encoding="utf-8") as f:
        magic_data = json.load(f)
      write_magic_recognition_artifacts(magic_data, max_cards=limit)
    except Exception as exc:
      raise RuntimeError(f"Magic runtime registry artifact generation failed: {exc}") from exc
    await _send_status(cinter, f"{cinter.machineName}: Magic Excel/registry artifacts generated")
    return uci_data

  async def update_image_signatures(self, cinter):
    print("Updating Magic image signature artifact...", flush=True)
    await _send_status(cinter, f"{cinter.machineName}: Updating Magic image signatures...")
    count = write_image_signatures_for_publisher("WIZCST", "Magic")
    await _send_status(cinter, f"{cinter.machineName}: Magic image signatures updated: {count}")
    return count
  
  def load_excel(self):
    print("Loading Magic Excel files....")
    uci_data = []
    return uci_data

  async def fix_registry(self, cinter):
    print("Fixing Magic image filenames from existing local files...")
    await _send_status(cinter, f"{cinter.machineName}: Fixing Magic Images...")

    copied_full = 0
    copied_cropped = 0
    missing_full = 0
    missing_cropped = 0

    legacy_base_roots = [
      str(_registry_paths.source_root.parent),
      my_data_folder,
    ]
    legacy_publishers = ["WIZCST", "WIZC"]
    kinds = [("Full", "Full"), ("Cropped", "Cropped")]

    def _strip_leading_year_from_set_fragment(value):
      """Return only the set code portion for UCReg set folders.

      Older image caches were created in two slightly different filename
      styles:

        WIZCSTSCRYCN2ED#001en.jpg
        WIZCSTSCRY1993CN2ED#001en.jpg

      The year is already represented by the parent folder
      RawImages/WIZCST/<kind>/<year>/, so the set folder must be CN2ED,
      not 1993CN2ED.  This helper also lets a second migration pass repair
      the bad first-pass folders that were created with the year folded into
      the set directory name.
      """
      if len(value) >= 4 and value[:4].isdigit() and 1900 <= int(value[:4]) <= 2100:
        return value[4:] or value
      return value

    def canonical_magic_filename(filename):
      base = os.path.basename(filename)
      name, ext = os.path.splitext(base)
      upper = name.upper()
      marker = "WIZCSTSCRY"
      if upper.startswith(marker):
        rest = name[len(marker):]
        return marker + _strip_leading_year_from_set_fragment(rest) + ext
      if upper.startswith("WIZCST"):
        rest = name[6:]
        return marker + _strip_leading_year_from_set_fragment(rest) + ext
      if upper.startswith("WIZC"):
        rest = name[4:]
        return marker + _strip_leading_year_from_set_fragment(rest) + ext
      return None

    def set_folder_from_canonical(filename):
      base = os.path.basename(filename)
      stem = os.path.splitext(base)[0]
      marker = "WIZCSTSCRY"
      upper = stem.upper()
      if not upper.startswith(marker):
        return None
      rest = stem[len(marker):]
      if "#" not in rest:
        return None
      set_code = _strip_leading_year_from_set_fragment(rest.split("#", 1)[0])
      return set_code or "UNKNOWN"

    def move_flat_year_images_into_set_folders():
      moved = 0
      removed_duplicates = 0
      collisions = 0
      for year in range(1993, 2027):
        for _kind_folder, dest_kind in kinds:
          year_dir = os.path.join(my_raw_images_folder, "WIZCST", dest_kind, str(year))
          if not os.path.isdir(year_dir):
            continue
          for filename in list(os.listdir(year_dir)):
            src_path = os.path.join(year_dir, filename)
            if filename.startswith('.') or not os.path.isfile(src_path):
              continue
            canonical = canonical_magic_filename(filename)
            if not canonical:
              continue
            set_folder = set_folder_from_canonical(canonical)
            if not set_folder:
              continue
            dest_dir = os.path.join(year_dir, set_folder)
            os.makedirs(dest_dir, exist_ok=True)
            dst_path = os.path.join(dest_dir, canonical)
            if os.path.abspath(src_path) == os.path.abspath(dst_path):
              continue
            if os.path.exists(dst_path):
              try:
                if os.path.getsize(src_path) == os.path.getsize(dst_path):
                  os.remove(src_path)
                  removed_duplicates += 1
                else:
                  collisions += 1
              except OSError:
                collisions += 1
              continue
            os.replace(src_path, dst_path)
            moved += 1

          # Repair first-pass set folders such as 1993CN2ED by moving their
          # contents into CN2ED and canonicalizing any filenames that also
          # carried the year after WIZCSTSCRY.
          for folder_name in list(os.listdir(year_dir)):
            old_dir = os.path.join(year_dir, folder_name)
            if folder_name.startswith('.') or not os.path.isdir(old_dir):
              continue
            normalized_folder = _strip_leading_year_from_set_fragment(folder_name)
            if not normalized_folder:
              continue
            # Walk recursively so bad first-pass folders are repaired even if
            # Finder created .DS_Store files or a previous interrupted run left
            # nested debris behind.  The bad directory itself is removed after
            # every real image is moved into the year/<set-code>/ folder.
            for walk_root, _walk_dirs, walk_files in os.walk(old_dir, topdown=False):
              for nested_name in list(walk_files):
                nested_src = os.path.join(walk_root, nested_name)
                if nested_name == ".DS_Store":
                  try:
                    os.remove(nested_src)
                  except OSError:
                    pass
                  continue
                if nested_name.startswith('.') or not os.path.isfile(nested_src):
                  continue
                canonical = canonical_magic_filename(nested_name) or nested_name
                canonical_set = set_folder_from_canonical(canonical) or normalized_folder
                canonical_set = _strip_leading_year_from_set_fragment(canonical_set)
                dest_dir = os.path.join(year_dir, canonical_set)
                os.makedirs(dest_dir, exist_ok=True)
                nested_dst = os.path.join(dest_dir, canonical)
                if os.path.abspath(nested_src) == os.path.abspath(nested_dst):
                  continue
                if os.path.exists(nested_dst):
                  try:
                    if os.path.getsize(nested_src) == os.path.getsize(nested_dst):
                      os.remove(nested_src)
                      removed_duplicates += 1
                    else:
                      collisions += 1
                  except OSError:
                    collisions += 1
                  continue
                os.replace(nested_src, nested_dst)
                moved += 1
              try:
                if walk_root != year_dir:
                  os.rmdir(walk_root)
              except OSError:
                pass
            try:
              if folder_name != normalized_folder and os.path.isdir(old_dir):
                shutil.rmtree(old_dir)
            except OSError:
              pass
      return moved, removed_duplicates, collisions

    moved_flat, removed_flat_duplicates, flat_collisions = move_flat_year_images_into_set_folders()

    for year in range(1993, 2027):
      for kind_folder, dest_kind in kinds:
        flat_dest_year_dir = os.path.join(my_raw_images_folder, "WIZCST", dest_kind, str(year))
        os.makedirs(flat_dest_year_dir, exist_ok=True)
        found_any_for_year_kind = False
        for base_root in legacy_base_roots:
          for legacy_folder in ("RawImagesOld", "RegistryImages", "RawImages"):
            for legacy_pub in legacy_publishers:
              src_dir = os.path.join(base_root, legacy_folder, legacy_pub, kind_folder, str(year))
              if not os.path.isdir(src_dir):
                continue
              for filename in os.listdir(src_dir):
                if filename.startswith('.'):
                  continue
                canonical = canonical_magic_filename(filename)
                if not canonical:
                  continue
                src_path = os.path.join(src_dir, filename)
                set_folder = set_folder_from_canonical(canonical)
                if not set_folder:
                  continue
                dest_dir = os.path.join(flat_dest_year_dir, set_folder)
                os.makedirs(dest_dir, exist_ok=True)
                dst_path = os.path.join(dest_dir, canonical)
                if not os.path.isfile(src_path):
                  continue
                found_any_for_year_kind = True
                if not os.path.exists(dst_path):
                  shutil.copy2(src_path, dst_path)
                  if dest_kind == "Full":
                    copied_full += 1
                  else:
                    copied_cropped += 1
        if not found_any_for_year_kind:
          if dest_kind == "Full":
            missing_full += 1
          else:
            missing_cropped += 1

    print(f"Magic image migration complete: full_copied={copied_full} cropped_copied={copied_cropped} flat_moved={moved_flat} flat_duplicates_removed={removed_flat_duplicates} flat_collisions={flat_collisions} missing_full_years={missing_full} missing_cropped_years={missing_cropped}")
    await _send_status(cinter, f"{cinter.machineName}: Magic image migration complete: full_copied={copied_full} cropped_copied={copied_cropped} flat_moved={moved_flat}")
    return





  def parse_scryfall(self, max_cards=0):
    # Open and read the JSON file.  create_registry.py refreshes this file first
    # when -i/--update_downloaded_images is enabled.  If it is missing in
    # no-update mode, fail with an actionable message instead of silently doing
    # the wrong thing.
    if not os.path.exists(my_scryfall_path):
      raise FileNotFoundError(
        f"Missing Scryfall bulk card data at {my_scryfall_path}. "
        "Run create_registry.py with -i True to refresh raw Scryfall data, "
        "or restore/copy scryfall.json into ~/CIIData/UCReg/RawData/WIZCST/."
      )

    with open(my_scryfall_path, 'r', encoding="utf-8") as file:
        print("Loading scryfall data:" +  my_scryfall_path)
        magic_data = json.load(file)

        my_prop_folder=os.path.join(my_registry_folder,"WIZCST", "Schema")
        os.makedirs(my_prop_folder,exist_ok=True)
        write_all_values(magic_data, my_prop_folder)

        # Do not write recognition/compact runtime artifacts here.  Those belong
        # at the end of the full registry pipeline, after image canonicalization,
        # missing-image recovery, artwork cropping, and image signatures.
        print("Loaded")
        uci_data = []
        skipped_without_images = []
        for entry in magic_data:
          object = entry['object']
          if object == 'card':
            language = f"{entry['lang']}"
            if language == "en":
              release_date = entry['released_at']
              set_code = entry['set'].upper()
              set_name = entry['set_name']
              card_name = entry['name']
              card_number = _safe_ucrg_number(entry.get('collector_number'))

              if 'type_line' in entry:
                card_type = entry['type_line']
              else:
                card_type = 'Unknown'
                
              # Scryfall stores image_uris either on the card or, for many
              # multi-faced layouts, on card_faces. Resolve each row explicitly
              # so a face card never inherits the previous row's URL.
              image_uri = (
                _image_uri(entry, "large")
                or _image_uri(entry, "normal")
                or _image_uri(entry, "png")
                or _image_uri(entry, "small")
              )
              if not image_uri:
                # Scryfall legitimately publishes a small number of catalog rows
                # with no downloadable image (for example reversible Art Series
                # signature variants whose image_status is "missing").  Such a row
                # cannot become a Registry image artifact, but it must not abort the
                # complete WIZCST rebuild.  Exclude it explicitly and report it; do
                # not invent an image, inherit another row's URL, or silently emit a
                # broken workbook record.
                skipped_without_images.append({
                  "id": _safe_string(entry.get("id")),
                  "name": card_name,
                  "set": _safe_string(entry.get("set")),
                  "collector": _safe_string(entry.get("collector_number")),
                  "image_status": _safe_string(entry.get("image_status"), "unspecified"),
                })
                continue
              image_uri_cropped = _image_uri(entry, "art_crop") or "NOT AVAILABLE"

              release_date = entry['released_at']
              is_foil = entry['foil']
              if is_foil:
                set_code = "F" + set_code 
              else:
                set_code = "N" + set_code

              year = release_date.split("-")[0]
              publisher = "WIZCST"
              set_code = entry['set_type'][0].upper() + set_code 
              

              # Source-registry UCIs include the release year between the registry
              # type and set code.  The shared CinterUCI.initialize_from_source_registry
              # path still emits the older no-year form, so build the canonical
              # Layer-1 id here and use it for every exported artifact/path.
              canonical_uci = f"{publisher}SCRY{year}{set_code}#{card_number}{language}"
              uci = UCI("")
              uci.initialize_from_source_registry(publisher, "SCRY", set_code, card_number, language, year)

              card_file_name = canonical_uci + ".jpg"


              card_info = CardInfo(uci, card_name, card_type, set_name, image_uri, card_file_name, image_uri_cropped)
              # Attach explicit export metadata for the Layer 1 Excel writer.
              # The shared legacy CinterUCI writer still writes into ~/CIIData and can
              # crash when a workbook ends up with no visible sheets.  Keep this
              # publisher-specific writer self-contained and deterministic.
              card_info.ucreg_year = year
              card_info.ucreg_set_code = set_code
              card_info.ucreg_card_number = card_number
              card_info.ucreg_language = language
              card_info.ucreg_card_name = card_name
              card_info.ucreg_card_type = card_type
              card_info.ucreg_set_name = set_name
              card_info.ucreg_image_uri = image_uri
              card_info.ucreg_image_uri_cropped = image_uri_cropped
              card_info.ucreg_card_file_name = card_file_name
              card_info.ucreg_uci = canonical_uci

              uci_data.append(card_info)
              if max_cards and len(uci_data) >= max_cards:
                print(f"Magic parse limit reached: {len(uci_data)} cards")
                return uci_data
              
          else:
            print(object + ':' + entry['object'])
            
        if skipped_without_images:
          print(
            f"Magic: skipped {len(skipped_without_images)} English Scryfall "
            "records with no downloadable image URI."
          )
          for skipped in skipped_without_images[:20]:
            print(
              "  skipped image-less Scryfall record: "
              f"id={skipped['id']!r} name={skipped['name']!r} "
              f"set={skipped['set']!r} collector={skipped['collector']!r} "
              f"image_status={skipped['image_status']!r}"
            )
          if len(skipped_without_images) > 20:
            print(f"  ... and {len(skipped_without_images) - 20} more")

        if not uci_data:
          raise ValueError(
            "Scryfall source contained no English cards with downloadable image URIs."
          )
        return uci_data

def _all_wizcst_sources_validate_locally():
    """Validate all canonical WIZCST raw source files without any network call."""
    required = (
        (my_scryfall_path, "Scryfall default_cards JSON", _validate_scryfall_cards),
        (my_scryfall_rulings_path, "Scryfall rulings JSON", _validate_scryfall_rulings),
        (my_scryfall_symbology_path, "Scryfall symbology JSON", _validate_scryfall_symbology),
    )
    for path, label, validator in required:
        if not os.path.exists(path):
            print(f"{label} cache missing: {path}")
            return False
        try:
            stats = validator(path)
            manifest = _read_source_manifest(path)
            if not manifest:
                _write_source_manifest(path, {
                    **stats,
                    "download_uri": "local-existing-file",
                    "validated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "manifest_created_from_existing_file": True,
                })
        except Exception as exc:
            print(f"{label} cache failed validation: {exc}")
            return False
    print("All WIZCST Scryfall source files validate locally; skipping Scryfall network refresh.")
    return True


def _card_value(card, name, default=""):
    value = getattr(card, name, default)
    if value is None:
        return default
    return value


def _write_magic_excel_files(uci_data):
    """Write Magic Excel files directly under the UCReg workspace.

    This bypasses the old shared CinterUCI Excel writer, which still targets
    ~/CIIData/Registry and can save a workbook after every intermediate set.
    That legacy behavior produced openpyxl's "At least one sheet must be
    visible" crash.  Layer 1 wants simple, trustworthy source-derived Excel
    output in ~/CIIData/UCReg/Registry/WIZCST/Excel.
    """
    by_year = {}
    for card in uci_data:
        year = str(_card_value(card, "ucreg_year", "Unknown")) or "Unknown"
        by_year.setdefault(year, []).append(card)

    output_root = os.path.join(my_excel_archive_root, "WIZCST")
    os.makedirs(output_root, exist_ok=True)
    headers = [
        "UCI",
        "Card Name",
        "Card Type",
        "Set Code",
        "Set Name",
        "Collector Number",
        "Language",
        "Year",
        "Image URI",
        "Cropped Image URI",
        "Card File Name",
    ]

    for year in sorted(by_year.keys()):
        rows = by_year[year]
        if not rows:
            continue
        year_folder = os.path.join(output_root, year)
        os.makedirs(year_folder, exist_ok=True)
        path = os.path.join(year_folder, f"WIZCST{year}.xlsx")
        wb = Workbook()
        ws = wb.active
        ws.title = "Cards"
        ws.append(headers)
        for card in rows:
            ws.append([
                _card_value(card, "ucreg_uci"),
                _card_value(card, "ucreg_card_name"),
                _card_value(card, "ucreg_card_type"),
                _card_value(card, "ucreg_set_code"),
                _card_value(card, "ucreg_set_name"),
                _card_value(card, "ucreg_card_number"),
                _card_value(card, "ucreg_language"),
                _card_value(card, "ucreg_year"),
                _card_value(card, "ucreg_image_uri"),
                _card_value(card, "ucreg_image_uri_cropped"),
                _card_value(card, "ucreg_card_file_name"),
            ])
        ws.freeze_panes = "A2"
        for column_cells in ws.columns:
            column_letter = column_cells[0].column_letter
            max_len = max(len(str(cell.value or "")) for cell in column_cells[:200])
            ws.column_dimensions[column_letter].width = min(max(max_len + 2, 10), 60)
        wb.save(path)
        print(f"Wrote Magic Excel workbook: {path} rows={len(rows)}")


def _bulk_download_uri(bulk_data, bulk_type):
    for item in bulk_data.get('data', []):
      if item.get('type') == bulk_type and item.get('download_uri'):
        return item['download_uri']
    raise RuntimeError(f"Could not find Scryfall bulk-data download_uri for type {bulk_type}")


def _manifest_path_for(path):
    return path + ".source_manifest.json"


def _read_source_manifest(path):
    manifest_path = _manifest_path_for(path)
    if not os.path.exists(manifest_path):
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        print(f"Could not read source manifest {manifest_path}: {exc}")
        return {}


def _write_source_manifest(path, manifest):
    manifest_path = _manifest_path_for(path)
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    payload = dict(manifest or {})
    payload["manifest_written_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    print(f"Wrote source manifest: {manifest_path}")


def _local_day_for_path(path):
    return time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(path)))


def _today_local_day():
    return time.strftime("%Y-%m-%d", time.localtime())


def _source_cache_fresh_today(path):
    """Return True when the source file and its manifest were already written today.

    The source refresh layer is intentionally once-per-day unless --force True is
    supplied.  We use the manifest mtime as the cheap daily gate so repeated runs
    on the same day do not re-download huge source files or even re-validate them.
    """
    manifest_path = _manifest_path_for(path)
    if not os.path.exists(path) or not os.path.exists(manifest_path):
        return False
    return _local_day_for_path(manifest_path) == _today_local_day()


def _load_json_file(path, label):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fetch_scryfall_json(base_url, json_path, force=False):
    print("Starting to fetch Magic cards...")
    _seed_wizcst_raw_data_from_legacy_magic_folder()

    if not force and _all_wizcst_sources_validate_locally():
        _ensure_wizcst_manifest_sidecars()
        print("Magic source files validate locally; skipping all Scryfall requests.")
        print(f"  default_cards: {json_path}")
        print(f"  rulings:       {my_scryfall_rulings_path}")
        print(f"  symbology:     {my_scryfall_symbology_path}")
        return False

    _ensure_wizcst_manifest_sidecars()

    if not force and all(_source_cache_fresh_today(path) for path in (json_path, my_scryfall_rulings_path, my_scryfall_symbology_path)):
        print("Magic source manifests were written today; skipping all Scryfall requests.")
        print(f"  default_cards: {json_path}")
        print(f"  rulings:       {my_scryfall_rulings_path}")
        print(f"  symbology:     {my_scryfall_symbology_path}")
        return False

    print(f"Sending Scryfall bulk-data API request: {base_url}")
    try:
        response = requests.get(
            base_url,
            headers=SCRYFALL_HEADERS,
            timeout=60,
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        body = exc.response.text[:500] if exc.response is not None else ""
        raise RuntimeError(f"Scryfall bulk-data request failed: status={status} url={base_url} body={body}") from exc

    bulk_data = response.json()

    cards_json_uri = _bulk_download_uri(bulk_data, "default_cards")
    cards_changed = _download_text_to_file_if_changed(
        cards_json_uri,
        json_path,
        "Scryfall default_cards JSON",
        validator=_validate_scryfall_cards,
        force=force,
    )

    # Rulings and symbology are refreshed opportunistically, but they do not drive
    # the expensive card-sheet/UCI regeneration decision.
    rulings_json_uri = _bulk_download_uri(bulk_data, "rulings")
    _download_text_to_file_if_changed(
        rulings_json_uri,
        my_scryfall_rulings_path,
        "Scryfall rulings JSON",
        validator=_validate_scryfall_rulings,
        force=force,
    )

    _download_text_to_file_if_changed(
        my_scryfall_symbology_url,
        my_scryfall_symbology_path,
        "Scryfall symbology JSON",
        validator=_validate_scryfall_symbology,
        force=force,
    )

    return cards_changed


def _validate_scryfall_cards(path):
    data = _load_json_file(path, "Scryfall default_cards JSON")
    if not isinstance(data, list):
        raise ValueError("Scryfall default_cards JSON is not a list")
    total = len(data)
    english = 0
    sets = set()
    years = []
    images = 0
    for entry in data:
        if not isinstance(entry, dict):
            continue
        if entry.get("lang") == "en":
            english += 1
        if entry.get("set"):
            sets.add(str(entry.get("set")).upper())
        released_at = str(entry.get("released_at") or "")
        if len(released_at) >= 4 and released_at[:4].isdigit():
            years.append(int(released_at[:4]))
        image_uris = entry.get("image_uris") or {}
        if image_uris.get("normal") or image_uris.get("large") or image_uris.get("png"):
            images += 1
    if total < 100000 or english < 50000:
        raise ValueError(f"Scryfall default_cards JSON looks too small: total={total} english={english}")
    stats = {
        "total_cards": total,
        "english_cards": english,
        "sets": len(sets),
        "cards_with_image_uris": images,
        "min_year": min(years) if years else None,
        "max_year": max(years) if years else None,
        "size_bytes": os.path.getsize(path),
        "sha256": _file_sha256(path),
    }
    print("Scryfall default_cards validation OK:")
    print(f"  total_cards={stats['total_cards']} english_cards={stats['english_cards']} sets={stats['sets']}")
    print(f"  years={stats['min_year']}..{stats['max_year']} cards_with_image_uris={stats['cards_with_image_uris']}")
    print(f"  size_bytes={stats['size_bytes']} sha256={stats['sha256'][:16]}...")
    return stats


def _validate_scryfall_rulings(path):
    data = _load_json_file(path, "Scryfall rulings JSON")
    if not isinstance(data, list):
        raise ValueError("Scryfall rulings JSON is not a list")
    if len(data) < 10000:
        raise ValueError(f"Scryfall rulings JSON looks too small: rulings={len(data)}")
    stats = {"total_rulings": len(data), "size_bytes": os.path.getsize(path), "sha256": _file_sha256(path)}
    print(f"Scryfall rulings validation OK: total_rulings={stats['total_rulings']} size_bytes={stats['size_bytes']} sha256={stats['sha256'][:16]}...")
    return stats


def _validate_scryfall_symbology(path):
    data = _load_json_file(path, "Scryfall symbology JSON")
    symbols = data.get("data") if isinstance(data, dict) else None
    if not isinstance(symbols, list) or len(symbols) < 50:
        raise ValueError("Scryfall symbology JSON looks invalid")
    stats = {"symbols": len(symbols), "size_bytes": os.path.getsize(path), "sha256": _file_sha256(path)}
    print(f"Scryfall symbology validation OK: symbols={stats['symbols']} size_bytes={stats['size_bytes']} sha256={stats['sha256'][:16]}...")
    return stats


def _download_text_to_file(url, path, label):
    print(f"Sending request for {label} {url}...")
    response = requests.get(url, stream=True, headers=SCRYFALL_HEADERS, timeout=(30, 300))
    response.raise_for_status()
    total = int(response.headers.get("Content-Length") or 0)
    total_mb = total / (1024 * 1024) if total else 0
    received = 0
    next_log = 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            file.write(chunk)
            received += len(chunk)
            if received >= next_log:
                if total:
                    print(f"{label} download: {received / (1024 * 1024):.1f} MB / {total_mb:.1f} MB")
                else:
                    print(f"{label} download: {received / (1024 * 1024):.1f} MB")
                next_log = received + (32 * 1024 * 1024)
    print(f"Wrote {label}: {path} ({received} bytes)")

def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_text_to_file_if_changed(url, path, label, validator=None, force=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    manifest = _read_source_manifest(path)

    if not force and _source_cache_fresh_today(path):
        print(f"{label} source manifest was written today; skipping download: {path}")
        return False

    # If a valid local file already exists, keep it.  This is especially important
    # for the tiny Scryfall symbology endpoint, which can return transient 400s,
    # and for repeated source-refresh runs where the large card/ruling files were
    # already downloaded successfully earlier today.  Layer 1 must be resilient and
    # must not block YuGiOh/Pokemon because an optional Magic sidecar refresh failed.
    if os.path.exists(path) and not force:
        try:
            stats = validator(path) if validator else {"size_bytes": os.path.getsize(path), "sha256": _file_sha256(path)}
            if not manifest or manifest.get("download_uri") in (None, url) or manifest.get("sha256") in (None, stats.get("sha256")):
                print(f"{label} cached file validates; skipping download: {path}")
                _write_source_manifest(path, {**manifest, **stats, "download_uri": url, "validated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                return False
        except Exception as exc:
            print(f"Cached {label} failed validation and will be refreshed: {exc}")

    temporary_path = path + ".download." + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    if os.path.exists(temporary_path):
        os.remove(temporary_path)

    try:
        _download_text_to_file(url, temporary_path, label)
    except requests.RequestException as exc:
        if os.path.exists(path):
            try:
                stats = validator(path) if validator else {"size_bytes": os.path.getsize(path), "sha256": _file_sha256(path)}
                print(f"{label} refresh failed ({exc}); using existing valid cached file: {path}")
                _write_source_manifest(path, {**manifest, **stats, "download_uri": url, "validated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "last_refresh_error": str(exc)[:500]})
                return False
            except Exception as validation_exc:
                raise RuntimeError(f"{label} refresh failed and cached file is invalid: refresh_error={exc}; validation_error={validation_exc}") from exc
        raise

    stats = validator(temporary_path) if validator else {"size_bytes": os.path.getsize(temporary_path), "sha256": _file_sha256(temporary_path)}

    if os.path.exists(path):
        old_size = os.path.getsize(path)
        new_size = os.path.getsize(temporary_path)
        old_hash = _file_sha256(path)
        new_hash = stats.get("sha256") or _file_sha256(temporary_path)
        if old_size == new_size and old_hash == new_hash:
            os.remove(temporary_path)
            print(f"{label} unchanged after download; keeping existing file: {path}")
            _write_source_manifest(path, {**stats, "download_uri": url, "validated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            return False

        backup_path = path + ".previous"
        if os.path.exists(backup_path):
            os.remove(backup_path)
        os.replace(path, backup_path)
        os.replace(temporary_path, path)
        print(f"{label} changed; replaced {path} and saved previous copy to {backup_path}")
        _write_source_manifest(path, {**stats, "download_uri": url, "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        return True

    os.replace(temporary_path, path)
    print(f"{label} downloaded: {path}")
    _write_source_manifest(path, {**stats, "download_uri": url, "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return True


    local_image_index = _index_local_image_files(full_images_root)
    print(f"Found {len(local_image_index)} local Magic image file(s)")

    existing_records = _load_existing_signature_records(signatures_path)
    rows = _read_cards_csv_rows(cards_csv_path)
    print(f"Generating Magic image signatures for {len(rows)} registry row(s)")

    written = 0
    missing = 0
    errors = 0
    with open(temporary_path, "w", encoding="utf-8") as out:
        for index, row in enumerate(rows, start=1):
            try:
                record = _signature_record_for_row(row, local_image_index, existing_records)
                if record.get("status") == "missing":
                    missing += 1
                out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                written += 1
            except Exception as exc:
                errors += 1
                registry_id = unquote(row[0].strip()) if row else "unknown"
                error_record = {
                    "registry_id": registry_id,
                    "status": "error",
                    "error": str(exc),
                }
                out.write(json.dumps(error_record, ensure_ascii=False, separators=(",", ":")) + "\n")
                written += 1

            if index % 5000 == 0:
                print(f"  image signatures: {index}/{len(rows)}")

    os.replace(temporary_path, signatures_path)
    print(f"Wrote Magic image signatures: {signatures_path}")
    print(f"  records={written} missing_images={missing} errors={errors}")
    return written


def save_to_excel(cards, filename):
    print(f"Saving {len(cards)} cards to Excel...")
    df = pd.DataFrame(cards)
    df.to_excel(filename, index=False)
    print(f"Card data saved to {filename}")

def download_scryfall_excel(url, path, replaceIfExists):
    print(f"download_uri {url} to {path}")
    if os.path.exists(path) == True and replaceIfExists:
       os.remove(path)
       
    print("Fetching Magic card data...")
    cards = fetch_scryfall_json(url, path)
    print("Script finished.")

# Magic 
# {
#   "object": "card",
#   "id": "0000579f-7b35-4ed3-b44c-db2a538066fe",
#   "oracle_id": "44623693-51d6-49ad-8cd7-140505caf02f",
#   "multiverse_ids": [
#       109722
#   ],
#   "mtgo_id": 25527,
#   "mtgo_foil_id": 25528,
#   "tcgplayer_id": 14240,
#   "cardmarket_id": 13850,
#   "name": "Fury Sliver",
#   "lang": "en",
#   "released_at": "2006-10-06",
#   "uri": "https://api.scryfall.com/cards/0000579f-7b35-4ed3-b44c-db2a538066fe",
#   "scryfall_uri": "https://scryfall.com/card/tsp/157/fury-sliver?utm_source=api",
#   "layout": "normal",
#   "highres_image": true,
#   "image_status": "highres_scan",
#   "image_uris": {
#       "small": "https://cards.scryfall.io/small/front/0/0/0000579f-7b35-4ed3-b44c-db2a538066fe.jpg?1562894979",
#       "normal": "https://cards.scryfall.io/normal/front/0/0/0000579f-7b35-4ed3-b44c-db2a538066fe.jpg?1562894979",
#       "large": "https://cards.scryfall.io/large/front/0/0/0000579f-7b35-4ed3-b44c-db2a538066fe.jpg?1562894979",
#       "png": "https://cards.scryfall.io/png/front/0/0/0000579f-7b35-4ed3-b44c-db2a538066fe.png?1562894979",
#       "art_crop": "https://cards.scryfall.io/art_crop/front/0/0/0000579f-7b35-4ed3-b44c-db2a538066fe.jpg?1562894979",
#       "border_crop": "https://cards.scryfall.io/border_crop/front/0/0/0000579f-7b35-4ed3-b44c-db2a538066fe.jpg?1562894979"
#   },
#   "mana_cost": "{5}{R}",
#   "cmc": 6.0,
#   "type_line": "Creature — Sliver",
#   "oracle_text": "All Sliver creatures have double strike.",
#   "power": "3",
#   "toughness": "3",
#   "colors": [
#       "R"
#   ],
#   "color_identity": [
#       "R"
#   ],
#   "keywords": [],
#   "legalities": {
#       "standard": "not_legal",
#       "future": "not_legal",
#       "historic": "not_legal",
#       "timeless": "not_legal",
#       "gladiator": "not_legal",
#       "pioneer": "not_legal",
#       "explorer": "not_legal",
#       "modern": "legal",
#       "legacy": "legal",
#       "pauper": "not_legal",
#       "vintage": "legal",
#       "penny": "not_legal",
#       "commander": "legal",
#       "oathbreaker": "legal",
#       "standardbrawl": "not_legal",
#       "brawl": "not_legal",
#       "alchemy": "not_legal",
#       "paupercommander": "not_legal",
#       "duel": "legal",
#       "oldschool": "not_legal",
#       "premodern": "not_legal",
#       "predh": "legal"
#   },
#   "games": [
#       "paper",
#       "mtgo"
#   ],
#   "reserved": false,
#   "game_changer": false,
#   "foil": true,
#   "nonfoil": true,
#   "finishes": [
#       "nonfoil",
#       "foil"
#   ],
#   "oversized": false,
#   "promo": false,
#   "reprint": false,
#   "variation": false,
#   "set_id": "c1d109bc-ffd8-428f-8d7d-3f8d7e648046",
#   "set": "tsp",
#   "set_name": "Time Spiral",
#   "set_type": "expansion",
#   "set_uri": "https://api.scryfall.com/sets/c1d109bc-ffd8-428f-8d7d-3f8d7e648046",
#   "set_search_uri": "https://api.scryfall.com/cards/search?order=set&q=e%3Atsp&unique=prints",
#   "scryfall_set_uri": "https://scryfall.com/sets/tsp?utm_source=api",
#   "rulings_uri": "https://api.scryfall.com/cards/0000579f-7b35-4ed3-b44c-db2a538066fe/rulings",
#   "prints_search_uri": "https://api.scryfall.com/cards/search?order=released&q=oracleid%3A44623693-51d6-49ad-8cd7-140505caf02f&unique=prints",
#   "collector_number": "157",
#   "digital": false,
#   "rarity": "uncommon",
#   "flavor_text": "\"A rift opened, and our arrows were abruptly stilled. To move was to push the world. But the sliver's claw still twitched, red wounds appeared in Thed's chest, and ribbons of blood hung in the air.\"\n—Adom Capashen, Benalish hero",
#   "card_back_id": "0aeebaf5-8c7d-4636-9e82-8c27447861f7",
#   "artist": "Paolo Parente",
#   "artist_ids": [
#       "d48dd097-720d-476a-8722-6a02854ae28b"
#   ],
#   "illustration_id": "2fcca987-364c-4738-a75b-099d8a26d614",
#   "border_color": "black",
#   "frame": "2003",
#   "full_art": false,
#   "textless": false,
#   "booster": true,
#   "story_spotlight": false,
#   "edhrec_rank": 9195,
#   "penny_rank": 11152,
#   "prices": {
#       "usd": "0.33",
#       "usd_foil": "3.89",
#       "usd_etched": null,
#       "eur": "0.29",
#       "eur_foil": "1.28",
#       "tix": "0.03"
#   },
#   "related_uris": {
#       "gatherer": "https://gatherer.wizards.com/Pages/Card/Details.aspx?multiverseid=109722&printed=false",
#       "tcgplayer_infinite_articles": "https://partner.tcgplayer.com/c/4931599/1830156/21018?subId1=api&trafcat=tcgplayer.com%2Fsearch%2Farticles&u=https%3A%2F%2Fwww.tcgplayer.com%2Fsearch%2Farticles%3FproductLineName%3Dmagic%26q%3DFury%2BSliver",
#       "tcgplayer_infinite_decks": "https://partner.tcgplayer.com/c/4931599/1830156/21018?subId1=api&trafcat=tcgplayer.com%2Fsearch%2Fdecks&u=https%3A%2F%2Fwww.tcgplayer.com%2Fsearch%2Fdecks%3FproductLineName%3Dmagic%26q%3DFury%2BSliver",
#       "edhrec": "https://edhrec.com/route/?cc=Fury+Sliver"
#   },
#   "purchase_uris": {
#       "tcgplayer": "https://partner.tcgplayer.com/c/4931599/1830156/21018?subId1=api&u=https%3A%2F%2Fwww.tcgplayer.com%2Fproduct%2F14240%3Fpage%3D1",
#       "cardmarket": "https://www.cardmarket.com/en/Magic/Products/Singles/Time-Spiral/Fury-Sliver?referrer=scryfall&utm_campaign=card_prices&utm_medium=text&utm_source=scryfall",
#       "cardhoarder": "https://www.cardhoarder.com/cards/25527?affiliate_id=scryfall&ref=card-profile&utm_campaign=affiliate&utm_medium=card&utm_source=scryfall"
#   }
# }



def _safe_string(value, default=""):
    if value is None:
        return default
    return str(value)


def _image_uri(entry, key):
    image_uris = entry.get("image_uris") or {}
    if key in image_uris:
        return image_uris.get(key) or ""
    # Some double-faced cards store image_uris on card_faces.
    faces = entry.get("card_faces") or []
    for face in faces:
        face_uris = face.get("image_uris") or {}
        if key in face_uris:
            return face_uris.get(key) or ""
    return ""


def _oracle_text(entry):
    if "oracle_text" in entry:
        return _safe_string(entry.get("oracle_text"))
    faces = entry.get("card_faces") or []
    return "\n".join(_safe_string(face.get("oracle_text")) for face in faces if face.get("oracle_text"))


def _type_line(entry):
    if "type_line" in entry:
        return _safe_string(entry.get("type_line"))
    faces = entry.get("card_faces") or []
    return " // ".join(_safe_string(face.get("type_line")) for face in faces if face.get("type_line"))


def _registry_set_code(entry):
    set_code = _safe_string(entry.get("set")).upper()
    if not set_code:
        return ""
    # Match the existing UCI convention used by parse_scryfall:
    # set_type initial + foil/nonfoil marker + Scryfall set code.
    set_type = _safe_string(entry.get("set_type"))
    prefix = set_type[0].upper() if set_type else "C"
    finish = "F" if bool(entry.get("foil")) else "N"
    return f"{prefix}{finish}{set_code}"


def _registry_id(entry):
    release_date = _safe_string(entry.get("released_at"))
    year = release_date.split("-")[0] if release_date else "0000"
    collector = _safe_ucrg_number(entry.get("collector_number"))
    lang = _safe_string(entry.get("lang"), "en")
    registry_set = _registry_set_code(entry)
    if not registry_set:
        return ""
    return f"WIZCSTSCRY{year}{registry_set}#{collector}{lang}"


def _compact_card_record(entry):
    prices = entry.get("prices") or {}
    registry_set = _registry_set_code(entry)
    registry_id = _registry_id(entry)
    return {
        "id": _safe_string(entry.get("id")),
        "oracle_id": _safe_string(entry.get("oracle_id")),
        "name": _safe_string(entry.get("name")),
        "printed_name": _safe_string(entry.get("printed_name")),
        "lang": _safe_string(entry.get("lang")),
        "released_at": _safe_string(entry.get("released_at")),
        "set": registry_set,
        "source_set": _safe_string(entry.get("set")),
        "set_name": _safe_string(entry.get("set_name")),
        "set_type": _safe_string(entry.get("set_type")),
        "collector_number": _safe_string(entry.get("collector_number")),
        "rarity": _safe_string(entry.get("rarity")),
        "layout": _safe_string(entry.get("layout")),
        "type_line": _type_line(entry),
        "oracle_text": _oracle_text(entry),
        "mana_cost": _safe_string(entry.get("mana_cost")),
        "power": _safe_string(entry.get("power")),
        "toughness": _safe_string(entry.get("toughness")),
        "artist": _safe_string(entry.get("artist")),
        "image_large": _image_uri(entry, "large"),
        "image_normal": _image_uri(entry, "normal"),
        "image_art_crop": _image_uri(entry, "art_crop"),
        "image_border_crop": _image_uri(entry, "border_crop"),
        "price_usd": _safe_string(prices.get("usd")),
        "price_usd_foil": _safe_string(prices.get("usd_foil")),
        "price_usd_etched": _safe_string(prices.get("usd_etched")),
        "price_eur": _safe_string(prices.get("eur")),
        "price_tix": _safe_string(prices.get("tix")),
        "registry_id": registry_id,
        "registry_image_filename": f"{registry_id}.jpg" if registry_id else ""
    }


def _normalize_for_recognition(value):
    text = _safe_string(value)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _recognition_tokens(*values):
    stop_words = {
        "the", "and", "or", "a", "an", "of", "to", "for", "with",
        "this", "that", "card", "cards", "creature", "spell", "you", "your"
    }
    tokens = []
    seen = set()
    for value in values:
        for token in _normalize_for_recognition(value).split():
            if len(token) < 3 or token in stop_words or token in seen:
                continue
            seen.add(token)
            tokens.append(token)
    return tokens


def _recognition_card_record(entry, compact):
    """Smaller/search-oriented record for mobile validation.

    ScryfallCompact.jsonl keeps display/value fields.  CardRecognitionIndex.jsonl
    keeps those fields plus normalized searchable text/tokens so it is not just a
    duplicate of the compact artifact.
    """
    name = compact["name"]
    printed_name = compact["printed_name"]
    type_line = compact["type_line"]
    oracle_text = compact["oracle_text"]
    set_name = compact["set_name"]
    collector = compact["collector_number"]
    search_tokens = _recognition_tokens(
        name, printed_name, type_line, oracle_text, set_name, compact["set"], collector
    )

    return {
        "id": compact["id"],
        "oracle_id": compact["oracle_id"],
        "name": name,
        "printed_name": printed_name,
        "normalized_name": _normalize_for_recognition(name),
        "normalized_printed_name": _normalize_for_recognition(printed_name),
        "lang": compact["lang"],
        "set": compact["set"],
        "source_set": compact.get("source_set", ""),
        "set_name": set_name,
        "set_type": compact["set_type"],
        "collector_number": collector,
        "rarity": compact["rarity"],
        "layout": compact["layout"],
        "type_line": type_line,
        "normalized_type_line": _normalize_for_recognition(type_line),
        "oracle_text": oracle_text,
        "normalized_oracle_text": _normalize_for_recognition(oracle_text),
        "mana_cost": compact["mana_cost"],
        "power": compact["power"],
        "toughness": compact["toughness"],
        "price_usd": compact["price_usd"],
        "price_usd_foil": compact["price_usd_foil"],
        "image_large": compact["image_large"],
        "image_art_crop": compact["image_art_crop"],
        "registry_id": compact["registry_id"],
        "registry_image_filename": compact["registry_image_filename"],
        "search_text": " ".join(search_tokens),
        "search_tokens": search_tokens
    }



def _write_csv_file(path, headers, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in headers})
    print(f"Wrote CSV: {path} rows={len(rows)}")


def _magic_lowest_known_usd_price_rows(compact_record):
    """Return normalized Scryfall USD lowest-known price rows for one card.

    Scryfall's USD, foil, and etched fields represent separate paper finishes.
    We keep those physical variants separate and intentionally skip EUR/TIX so
    UCReg's normalized Prices.csv is USD-only.
    """
    rows = []
    registry_id = compact_record.get("registry_id") or ""
    if not registry_id:
        return rows
    for field, variant in (("price_usd", "normal"), ("price_usd_foil", "foil"), ("price_usd_etched", "etched")):
        value = _safe_string(compact_record.get(field))
        if not value:
            continue
        try:
            parsed = float(value)
            if parsed <= 0:
                continue
        except (TypeError, ValueError):
            continue
        rows.append({
            "UCI": registry_id,
            "Provider": "scryfall",
            "Currency": "USD",
            "Variant": variant,
            "PriceType": "lowest_known",
            "Price": f"{parsed:.2f}",
            "UpdatedAt": "",
            "SourceURL": "",
            "SourcePath": f"prices.{field.replace('price_', '')}",
        })
    return rows

def write_magic_recognition_artifacts(magic_data, max_cards=0):
    """Generate compact local artifacts used by CinterForge mobile/card validation.

    This does not modify the Scryfall downloader. It consumes the downloaded bulk
    Scryfall JSON already used by parse_scryfall and writes small, bundleable
    JSONL files next to Cards.csv/Sets.csv under ~/CIIData/UCReg/Registry/WIZCST.
    """
    output_dir = os.path.join(my_registry_folder, "WIZCST")
    os.makedirs(output_dir, exist_ok=True)

    compact_path = os.path.join(output_dir, "ScryfallCompact.jsonl")
    recognition_path = os.path.join(output_dir, "CardRecognitionIndex.jsonl")
    sets_path = os.path.join(output_dir, "SetsCompact.jsonl")
    prices_path = os.path.join(output_dir, "Prices.csv")

    set_records = {}
    cards_rows = []
    price_rows = []
    card_count = 0

    print("Writing Magic recognition artifacts...", flush=True)
    if max_cards:
        print(f"Magic recognition bring-up limit active: first {max_cards} cards", flush=True)
    with open(compact_path, "w", encoding="utf-8") as compact_file, \
         open(recognition_path, "w", encoding="utf-8") as recognition_file:
        for entry in magic_data:
            if entry.get("object") != "card":
                continue

            compact_record = _compact_card_record(entry)
            recognition_record = _recognition_card_record(entry, compact_record)
            compact_file.write(json.dumps(compact_record, ensure_ascii=False, separators=(",", ":")) + "\n")
            recognition_file.write(json.dumps(recognition_record, ensure_ascii=False, separators=(",", ":")) + "\n")
            cards_rows.append({
                "UCI": compact_record["registry_id"],
                "Card Name": compact_record["name"],
                "Card Type": compact_record["type_line"],
                "Set Name": compact_record["set_name"],
                "Image URI": compact_record["image_large"] or compact_record["image_normal"] or compact_record["image_border_crop"],
                "Card File Name": compact_record["registry_image_filename"],
                "Cropped Image URI": compact_record["image_art_crop"],
                "Registry Avg RGB": "",
                "Set Code": compact_record["set"],
                "Collector Number": compact_record["collector_number"],
                "Language": compact_record["lang"],
                "Year": (compact_record["released_at"] or "0000")[:4],
                "SourceID": compact_record["id"],
                "SourceSetCode": compact_record.get("source_set", ""),
            })
            price_rows.extend(_magic_lowest_known_usd_price_rows(compact_record))
            card_count += 1
            if max_cards and card_count >= max_cards:
                print(f"Magic recognition bring-up limit reached: {card_count} cards", flush=True)
                break

            set_code = compact_record["set"]
            source_set_code = compact_record.get("source_set", "")
            if set_code and set_code not in set_records:
                set_prefix = (compact_record["set_type"][:1].upper() if compact_record["set_type"] else "C")
                source_set_upper = source_set_code.upper()
                set_records[set_code] = {
                    "set": set_code,
                    "source_set": source_set_code,
                    "set_name": compact_record["set_name"],
                    "set_type": compact_record["set_type"],
                    "released_at": compact_record["released_at"],
                    "registry_set_code_nonfoil": set_prefix + "N" + source_set_upper,
                    "registry_set_code_foil": set_prefix + "F" + source_set_upper
                }

    with open(sets_path, "w", encoding="utf-8") as sets_file:
        for record in sorted(set_records.values(), key=lambda item: (item.get("released_at", ""), item.get("set", ""))):
            sets_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    _write_csv_file(os.path.join(output_dir, "Cards.csv"), [
        "UCI", "Card Name", "Card Type", "Set Name", "Image URI", "Card File Name",
        "Cropped Image URI", "Registry Avg RGB", "Set Code", "Collector Number",
        "Language", "Year", "SourceID", "SourceSetCode",
    ], cards_rows)
    _write_csv_file(os.path.join(output_dir, "Sets.csv"), [
        "Set Code", "Set Name", "Set Type", "Released At", "Year", "Registry Type",
        "Registry Set Code Nonfoil", "Registry Set Code Foil",
    ], [{
        "Set Code": rec.get("set", ""),
        "Set Name": rec.get("set_name", ""),
        "Set Type": rec.get("set_type", ""),
        "Released At": rec.get("released_at", ""),
        "Year": (rec.get("released_at", "") or "0000")[:4],
        "Registry Type": "SCRY",
        "Registry Set Code Nonfoil": rec.get("registry_set_code_nonfoil", ""),
        "Registry Set Code Foil": rec.get("registry_set_code_foil", ""),
    } for rec in sorted(set_records.values(), key=lambda item: (item.get("released_at", ""), item.get("set", "")))])

    _write_csv_file(prices_path, [
        "UCI", "Provider", "Currency", "Variant", "PriceType", "Price", "UpdatedAt", "SourceURL", "SourcePath",
    ], price_rows)

    print(f"Wrote {card_count} Magic compact records")
    print(f"  {compact_path}")
    print(f"  {recognition_path}")
    print(f"  {sets_path}")
    print(f"  {prices_path}")
