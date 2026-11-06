import os
import os.path
from os.path import dirname, abspath
import array
import argparse
import json
import re
import unicodedata


# URLs and paths     
# pip install requests-file
import requests
import urllib.request
import pathlib
import shutil
import json

#Excel
#pip install openpyxl 
from openpyxl import load_workbook
from openpyxl import Workbook
import csv

from cf.build_cinterforge.registry.yugioh_api.YuGiOhDatabase import update_yugioh_database 
from cf.build_cinterforge.registry.yugioh_api.YuGiOhDatabase import addAttributes 
from cf.build_cinterforge.registry.yugioh_api.YuGiOhDatabase import generate_ygo_json 

from cf.io.CinterUCI import UCI
from cf.io.CinterUCI import CardInfo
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

my_yugio_master_duel_url="https://db.ygoprodeck.com/api/v7/cardinfo.php"
my_yugio_master_duel_json_path = os.path.join(my_raw_data_folder, "KONAMI", "yugiohmaster-duel.json")



def _safe_registry_segment(value, max_len=64):
    text = str(value or "").strip().upper()
    out = "".join(ch for ch in text if ch.isalnum() or ch in ("-", "_"))
    if not out:
        out = "UNK"
    return out[:max_len]

def _safe_ucrg_number(value, max_len=64):
    text = str(value or "").strip().upper()
    out = "".join(ch for ch in text if ch.isalnum() or ch in ("-", "_"))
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


def _safe_string(value, fallback=""):
    if value is None:
        return fallback
    return str(value)

def _safe_set_code(value):
    code = _safe_registry_segment(value)
    if code and code[0].isdigit():
        code = "X" + code
    return code

def _yugioh_dates(entry):
    misc = (entry.get("misc_info") or [{}])[0] or {}
    date = misc.get("ocg_date") or misc.get("tcg_date") or "0000-01-01"
    year = str(date).split("-")[0] if date else "0000"
    return str(date), year

def _yugioh_set_and_number(card_set, entry):
    printed_set_code = _safe_string(card_set.get("set_code"))
    if "-" in printed_set_code:
        raw_set, raw_number = printed_set_code.split("-", 1)
    else:
        raw_set, raw_number = printed_set_code or "NOSET", entry.get("id")
    return _safe_set_code(raw_set), _safe_ucrg_number(raw_number), printed_set_code

def _yugioh_registry_id(entry, card_set, language="en"):
    _, year = _yugioh_dates(entry)
    set_code, number, _ = _yugioh_set_and_number(card_set, entry)
    return f"KONAMIYGDB{year}{set_code}#{number}{language}"

def _normalize_for_recognition(value):
    text = unicodedata.normalize("NFKD", _safe_string(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def _recognition_tokens(*values):
    stop_words = {"the", "and", "or", "a", "an", "of", "to", "for", "with", "this", "that", "card", "cards", "monster", "spell", "trap", "you", "your"}
    tokens = []
    seen = set()
    for value in values:
        for token in _normalize_for_recognition(value).split():
            if len(token) < 2 or token in stop_words or token in seen:
                continue
            seen.add(token)
            tokens.append(token)
    return tokens

def _yugioh_compact_card_record(entry, card_set, language="en"):
    registry_id = _yugioh_registry_id(entry, card_set, language)
    date, year = _yugioh_dates(entry)
    set_code, number, printed_set_code = _yugioh_set_and_number(card_set, entry)
    image = (entry.get("card_images") or [{}])[0] or {}
    return {
        "id": _safe_string(entry.get("id")),
        "name": _safe_string(entry.get("name")),
        "lang": language,
        "type": _safe_string(entry.get("type")),
        "frameType": _safe_string(entry.get("frameType")),
        "race": _safe_string(entry.get("race")),
        "attribute": _safe_string(entry.get("attribute")),
        "level": _safe_string(entry.get("level")),
        "atk": _safe_string(entry.get("atk")),
        "def": _safe_string(entry.get("def")),
        "desc": _safe_string(entry.get("desc")),
        "archetype": _safe_string(entry.get("archetype")),
        "set": set_code,
        "set_name": _safe_string(card_set.get("set_name")),
        "printed_set_code": printed_set_code,
        "number": number,
        "rarity": _safe_string(card_set.get("set_rarity")),
        "release_date": date,
        "year": year,
        "image_url": _safe_string(image.get("image_url")),
        "image_url_small": _safe_string(image.get("image_url_small")),
        "image_url_cropped": _safe_string(image.get("image_url_cropped")),
        "registry_id": registry_id,
        "registry_image_filename": f"{registry_id}.jpg"
    }

def _yugioh_recognition_card_record(compact):
    tokens = _recognition_tokens(
        compact["name"], compact["type"], compact["race"], compact["attribute"],
        compact["desc"], compact["set_name"], compact["printed_set_code"], compact["rarity"], compact["archetype"]
    )
    return {
        "id": compact["id"],
        "name": compact["name"],
        "normalized_name": _normalize_for_recognition(compact["name"]),
        "lang": compact["lang"],
        "type": compact["type"],
        "frameType": compact["frameType"],
        "race": compact["race"],
        "attribute": compact["attribute"],
        "desc": compact["desc"],
        "set": compact["set"],
        "set_name": compact["set_name"],
        "printed_set_code": compact["printed_set_code"],
        "number": compact["number"],
        "rarity": compact["rarity"],
        "image_url": compact["image_url"],
        "image_url_cropped": compact["image_url_cropped"],
        "registry_id": compact["registry_id"],
        "registry_image_filename": compact["registry_image_filename"],
        "search_text": " ".join(tokens),
        "search_tokens": tokens
    }

def write_yugioh_recognition_artifacts(yugioh_data):
    output_dir = os.path.join(my_registry_folder, "KONAMI")
    os.makedirs(output_dir, exist_ok=True)
    compact_path = os.path.join(output_dir, "YuGiOhCompact.jsonl")
    recognition_path = os.path.join(output_dir, "CardRecognitionIndex.jsonl")
    sets_path = os.path.join(output_dir, "SetsCompact.jsonl")
    signatures_path = os.path.join(output_dir, "CardImageSignatures.jsonl")
    set_records = {}
    count = 0
    with open(compact_path, "w", encoding="utf-8") as compact_file, \
         open(recognition_path, "w", encoding="utf-8") as recognition_file, \
         open(signatures_path, "w", encoding="utf-8") as signatures_file:
        for entry in yugioh_data:
            for card_set in entry.get("card_sets") or []:
                compact = _yugioh_compact_card_record(entry, card_set)
                recognition = _yugioh_recognition_card_record(compact)
                compact_file.write(json.dumps(compact, ensure_ascii=False, separators=(",", ":")) + "\n")
                recognition_file.write(json.dumps(recognition, ensure_ascii=False, separators=(",", ":")) + "\n")
                signatures_file.write(json.dumps({
                    "registry_id": compact["registry_id"],
                    "registry_image_filename": compact["registry_image_filename"],
                    "status": "remote",
                    "image_url": compact["image_url"],
                    "image_url_cropped": compact["image_url_cropped"]
                }, ensure_ascii=False, separators=(",", ":")) + "\n")
                if compact["set"] not in set_records:
                    set_records[compact["set"]] = {
                        "set": compact["set"],
                        "set_name": compact["set_name"],
                        "released_at": compact["release_date"],
                        "year": compact["year"],
                        "registry_type": "YGDB"
                    }
                count += 1
    with open(sets_path, "w", encoding="utf-8") as sets_file:
        for record in sorted(set_records.values(), key=lambda item: (item.get("released_at", ""), item.get("set", ""))):
            sets_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"Wrote {count} YuGiOh compact records")
    return count




def _write_csv_file(path, headers, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in headers})
    print(f"Wrote CSV: {path} rows={len(rows)}")


def _price_float(value):
    try:
        if value in (None, ""):
            return None
        parsed = float(value)
        if parsed <= 0:
            return None
        return parsed
    except (TypeError, ValueError):
        return None


def _yugioh_price_rows(registry_id, entry, card_set):
    """Return one USD lowest-known row for a YuGiOh printing.

    YGOPRODeck exposes several vendor reference prices for the same physical
    printing.  To match Scryfall-style behavior we keep only one USD
    lowest_known value per UCI and skip non-USD/cardmarket values.
    """
    candidates = []
    set_price = _price_float(card_set.get("set_price"))
    if set_price is not None:
        candidates.append((set_price, "ygoprodeck", "card_sets.set_price"))
    for price_block in entry.get("card_prices") or []:
        if not isinstance(price_block, dict):
            continue
        for key in ("tcgplayer_price", "ebay_price", "amazon_price", "coolstuffinc_price"):
            parsed = _price_float(price_block.get(key))
            if parsed is None:
                continue
            provider = key[:-6] if key.endswith("_price") else key
            candidates.append((parsed, provider, f"card_prices.{key}"))
    if not candidates:
        return []
    price, provider, source_path = min(candidates, key=lambda item: item[0])
    return [{
        "UCI": registry_id,
        "Provider": provider,
        "Currency": "USD",
        "Variant": _safe_string(card_set.get("set_rarity")),
        "PriceType": "lowest_known",
        "Price": f"{price:.2f}",
        "UpdatedAt": "",
        "SourceURL": _safe_string(entry.get("ygoprodeck_url")),
        "SourcePath": source_path,
    }]


def write_yugioh_complete_registry_artifacts(json_path, max_cards=0):
    """Write the full UCReg runtime artifact set for YuGiOh/KONAMI."""
    output_dir = os.path.join(my_registry_folder, "KONAMI")
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.normpath(json_path), "r", encoding="utf-8") as f:
        data = json.load(f).get("data", [])

    cards_rows = []
    sets_rows_by_code = {}
    price_rows = []
    count = 0
    compact_path = os.path.join(output_dir, "YuGiOhCompact.jsonl")
    recognition_path = os.path.join(output_dir, "CardRecognitionIndex.jsonl")
    sets_compact_path = os.path.join(output_dir, "SetsCompact.jsonl")

    with open(compact_path, "w", encoding="utf-8") as compact_file, \
         open(recognition_path, "w", encoding="utf-8") as recognition_file:
        for entry in data:
            for card_set in entry.get("card_sets") or []:
                compact = _yugioh_compact_card_record(entry, card_set)
                recognition = _yugioh_recognition_card_record(compact)
                compact_file.write(json.dumps(compact, ensure_ascii=False, separators=(",", ":")) + "\n")
                recognition_file.write(json.dumps(recognition, ensure_ascii=False, separators=(",", ":")) + "\n")
                cards_rows.append({
                    "UCI": compact["registry_id"],
                    "Name": compact["name"],
                    "CardType": compact["type"],
                    "FrameType": compact["frameType"],
                    "Race": compact["race"],
                    "Attribute": compact["attribute"],
                    "Level": compact["level"],
                    "ATK": compact["atk"],
                    "DEF": compact["def"],
                    "Description": compact["desc"],
                    "Archetype": compact["archetype"],
                    "SetCode": compact["set"],
                    "SetName": compact["set_name"],
                    "PrintedSetCode": compact["printed_set_code"],
                    "CollectorNumber": compact["number"],
                    "Language": compact["lang"],
                    "Year": compact["year"],
                    "ReleaseDate": compact["release_date"],
                    "SourceID": compact["id"],
                    "Rarity": compact["rarity"],
                    "ImageURL": compact["image_url"],
                    "SmallImageURL": compact["image_url_small"],
                    "CroppedImageURL": compact["image_url_cropped"],
                    "CardFileName": compact["registry_image_filename"],
                })
                if compact["set"] not in sets_rows_by_code:
                    sets_rows_by_code[compact["set"]] = {
                        "SetCode": compact["set"],
                        "Name": compact["set_name"],
                        "ReleaseDate": compact["release_date"],
                        "Year": compact["year"],
                        "RegistryType": "YGDB",
                    }
                price_rows.extend(_yugioh_price_rows(compact["registry_id"], entry, card_set))
                count += 1
                if max_cards and count >= max_cards:
                    break
            if max_cards and count >= max_cards:
                break

    set_records = []
    with open(sets_compact_path, "w", encoding="utf-8") as sets_file:
        for row in sorted(sets_rows_by_code.values(), key=lambda item: (item.get("ReleaseDate", ""), item.get("SetCode", ""))):
            set_records.append(row)
            sets_file.write(json.dumps({
                "set": row["SetCode"],
                "set_name": row["Name"],
                "released_at": row["ReleaseDate"],
                "year": row["Year"],
                "registry_type": "YGDB",
            }, ensure_ascii=False, separators=(",", ":")) + "\n")

    _write_csv_file(os.path.join(output_dir, "Cards.csv"), [
        "UCI", "Name", "CardType", "FrameType", "Race", "Attribute", "Level", "ATK", "DEF",
        "Description", "Archetype", "SetCode", "SetName", "PrintedSetCode", "CollectorNumber",
        "Language", "Year", "ReleaseDate", "SourceID", "Rarity", "ImageURL", "SmallImageURL",
        "CroppedImageURL", "CardFileName",
    ], cards_rows)
    _write_csv_file(os.path.join(output_dir, "Sets.csv"), [
        "SetCode", "Name", "ReleaseDate", "Year", "RegistryType",
    ], set_records)
    _write_csv_file(os.path.join(output_dir, "Prices.csv"), [
        "UCI", "Provider", "Currency", "Variant", "PriceType", "Price", "UpdatedAt", "SourceURL", "SourcePath",
    ], price_rows)
    if price_rows:
        print(f"YuGiOh price extraction complete: {len(price_rows)} price rows written")
    else:
        print("YuGiOh price extraction: no per-card price fields found in current source data.")
    print(f"YuGiOh complete registry artifacts written: cards={len(cards_rows)} sets={len(set_records)}")
    return {"cards": len(cards_rows), "sets": len(set_records), "prices": len(price_rows)}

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

class YuGiOh:
  # The __init__ method is the constructor. It's called automatically
  # when a new object (instance) of the class is created.
  # 'self' refers to the instance of the class being created.
  def __init__(self, params):
    print("YuGiOh! registry module initialized")
    self.args = params
    if isinstance(params, str):
      self.params = params.split(" ")
      self.mosaic_name = self.params[1] if len(self.params) > 1 else "YuGiOh"
    else:
      self.params = []
      self.mosaic_name = "YuGiOh"
    return

  def source_data_available(self):
    try:
      validate_yugioh_source(my_yugio_master_duel_json_path)
      return True
    except Exception:
      return False
  
  async def download_data(self, cinter):
    print("Downloading YuGiOh! Data...")
    await _send_status(cinter, f"{cinter.machineName}: Downloading YuGiOh! Data...")
    force = _flag_enabled(getattr(self.args, "force", False))
    changed = download_master_duel_excel(my_yugio_master_duel_url, my_yugio_master_duel_json_path, force)
    status = "source data refreshed" if changed else "source data unchanged"
    await _send_status(cinter, f"{cinter.machineName}: YuGiOh! Data Update Complete - {status}")
    return changed
  

  async def update_image_signatures(self, cinter):
    print("Updating YuGiOh image signature artifact...")
    await _send_status(cinter, f"{cinter.machineName}: Updating YuGiOh image signatures...")
    count = write_image_signatures_for_publisher("KONAMI", "YuGiOh")
    await _send_status(cinter, f"{cinter.machineName}: YuGiOh image signatures updated: {count}")
    return count

  async def fix_registry(self, cinter):
    print("Fixing YuGiOh image filenames from existing local files...")
    await _send_status(cinter, f"{cinter.machineName}: Fixing YuGiOh Images...")

    copied_full = 0
    copied_cropped = 0
    missing_full = 0
    missing_cropped = 0

    legacy_base_roots = [
      str(_registry_paths.source_root.parent),
      my_data_folder,
    ]
    legacy_publishers = ["KONAMI", "KNMI", "YUGIOH"]
    kinds = [("Full", "Full"), ("Cropped", "Cropped")]

    def _strip_leading_year_from_set_fragment(value):
      """Return only the set code portion for UCReg set folders.

      The year is already represented by the parent folder
      RawImages/KONAMI/<kind>/<year>/, so a set directory should be the
      printed/product set code, not 2002LOB or 2024QCDB.
      """
      if len(value) >= 4 and value[:4].isdigit() and 1900 <= int(value[:4]) <= 2100:
        return value[4:] or value
      return value

    def canonical_yugioh_filename(filename):
      base = os.path.basename(filename)
      name, ext = os.path.splitext(base)
      upper = name.upper()
      marker = "KONAMIYGDB"
      if upper.startswith(marker):
        rest = name[len(marker):]
        return marker + _strip_leading_year_from_set_fragment(rest) + ext
      if upper.startswith("KONAMI"):
        rest = name[6:]
        return "KONAMI" + _strip_leading_year_from_set_fragment(rest) + ext
      if upper.startswith("KNMI"):
        rest = name[4:]
        return "KONAMI" + _strip_leading_year_from_set_fragment(rest) + ext
      if upper.startswith("YUGIOH"):
        rest = name[6:]
        return "KONAMI" + _strip_leading_year_from_set_fragment(rest) + ext
      return None

    def set_folder_from_canonical(filename):
      base = os.path.basename(filename)
      stem = os.path.splitext(base)[0]
      marker = "KONAMIYGDB"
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
      for year in range(1999, 2027):
        for _kind_folder, dest_kind in kinds:
          year_dir = os.path.join(my_raw_images_folder, "KONAMI", dest_kind, str(year))
          if not os.path.isdir(year_dir):
            continue
          for filename in list(os.listdir(year_dir)):
            src_path = os.path.join(year_dir, filename)
            if filename.startswith('.') or not os.path.isfile(src_path):
              continue
            canonical = canonical_yugioh_filename(filename)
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

          # Repair first-pass set folders such as 2002LOB by moving their
          # contents into LOB and canonicalizing filenames that carried the
          # year inside the set token.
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
                canonical = canonical_yugioh_filename(nested_name) or nested_name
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

    for year in range(1999, 2027):
      for kind_folder, dest_kind in kinds:
        flat_dest_year_dir = os.path.join(my_raw_images_folder, "KONAMI", dest_kind, str(year))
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
                canonical = canonical_yugioh_filename(filename)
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

    print(f"YuGiOh image migration complete: full_copied={copied_full} cropped_copied={copied_cropped} flat_moved={moved_flat} flat_duplicates_removed={removed_flat_duplicates} flat_collisions={flat_collisions} missing_full_years={missing_full} missing_cropped_years={missing_cropped}")
    await _send_status(cinter, f"{cinter.machineName}: YuGiOh image migration complete: full_copied={copied_full} cropped_copied={copied_cropped} flat_moved={moved_flat}")
    return


  async def generate_excel(self,cinter):
    print("Loading YuGiOh! from source files...")
    await _send_status(cinter, f"{cinter.machineName}: Loading YuGiOh! from source files...")
    limit = _max_cards_from_args(self.args)
    if limit:
      print(f"YuGiOh Excel bring-up limit active: first {limit} cards")
    uci_data = self.load_uci_data_from_master_duel(my_yugio_master_duel_json_path, max_cards=limit)
    print("Converting YuGiOh! data to Excel files...")
    _write_yugioh_excel_files(uci_data)
    write_yugioh_complete_registry_artifacts(my_yugio_master_duel_json_path, max_cards=limit)
    await _send_status(cinter, f"{cinter.machineName}: YuGiOh! Excel/registry artifacts generated")
    return uci_data


# YuGiOh
# {
#     "id": 34541863,
#     "name": "\"A\" Cell Breeding Device",
#     "type": "Spell Card",
#     "humanReadableCardType": "Continuous Spell",
#     "frameType": "spell",
#     "desc": "During each of your Standby Phases, put 1 A-Counter on 1 face-up monster your opponent controls.",
#     "race": "Continuous",
#     "archetype": "Alien",
#     "ygoprodeck_url": "https://ygoprodeck.com/card/a-cell-breeding-device-9766",
#     "card_sets": [
#         {
#             "set_name": "Force of the Breaker",
#             "set_code": "FOTB-EN043",
#             "set_rarity": "Common",
#             "set_rarity_code": "(C)",
#             "set_price": "0"
#         }
#     ],
#     "card_images": [
#         {
#             "id": 34541863,
#             "image_url": "https://images.ygoprodeck.com/images/cards/34541863.jpg",
#             "image_url_small": "https://images.ygoprodeck.com/images/cards_small/34541863.jpg",
#             "image_url_cropped": "https://images.ygoprodeck.com/images/cards_cropped/34541863.jpg"
#         }
#     ],
#     "card_prices": [
#         {
#             "cardmarket_price": "0.11",
#             "tcgplayer_price": "0.20",
#             "ebay_price": "0.99",
#             "amazon_price": "24.45",
#             "coolstuffinc_price": "0.25"
#         }
#     ],
#     "misc_info": [
#         {
#             "beta_name": "A Cell Breeding Device",
#             "views": 321847,
#             "viewsweek": 101,
#             "upvotes": 118,
#             "downvotes": 110,
#             "formats": [
#                 "Duel Links",
#                 "Common Charity",
#                 "Edison",
#                 "TCG",
#                 "OCG",
#                 "Master Duel"
#             ],
#             "tcg_date": "2007-05-16",
#             "ocg_date": "2007-02-15",
#             "konami_id": 7128,
#             "has_effect": 1,
#             "md_rarity": "Rare"
#         }
#     ]
# },
  def load_uci_data_from_master_duel(self, json_path, max_cards=0):
    with open(os.path.normpath(json_path), 'r') as file:
        print("Loading YuGiOh! data:" +  json_path)
        yugioh_data = json.load(file)["data"]
        my_prop_folder=os.path.normpath(os.path.join(my_registry_folder,"KONAMI", "Schema"))
        os.makedirs(my_prop_folder,exist_ok=True)
        write_all_values(yugioh_data, my_prop_folder)
        # Do not write recognition/compact runtime artifacts here. Those belong
        # at the end of the full registry pipeline, after image canonicalization,
        # missing-image recovery, artwork cropping, and image signatures.
        uci_data = []
        missing_i = []
        found_i = []
        publisher = "KONAMI"
        for entry in yugioh_data:
          # print("entry " + json.dumps(entry))
          if "card_sets" not in entry:
            entry["card_sets"] = []

          for card_set in entry["card_sets"]:
            # print("card_set " + json.dumps(card_set))
            language = "en"
            # release_date = entry['released_at']
            if "set_name" in card_set:
              printed_set_code = str(card_set['set_code'])
              set_code = printed_set_code.split("-")[0]
              set_name = card_set['set_name']
              if "Deck:" in set_name:
                set_name = set_name.split("Deck:")[1].strip()
            else:
              set_name = entry['name']
              set_code = "NOSET"
              print(f"Missing set: {json.dumps(info)}")
              continue

            if "ocg_date" in entry["misc_info"][0]:
              date = entry["misc_info"][0]["ocg_date"]
              year = date.split("-")[0]
            elif "tcg_date" in entry["misc_info"][0]:
              date = entry["misc_info"][0]["tcg_date"]
              year = date.split("-")[0]
            else:
              year = "UNKN"
              info = entry["misc_info"][0]
              print(f"Missing date: {json.dumps(info)}")
              continue


#  {"views": 55322, "viewsweek": 0, "upvotes": 5, "downvotes": 4, "formats": ["Duel Links", "Common Charity", "TCG", "OCG", "Master Duel"], "tcg_date": "2012-01-14", "ocg_date": "2011-11-19", "konami_id": 9879, "has_effect": 1, "md_rarity": "Common"}
            card_name = entry["name"]
            card_number = _safe_ucrg_number(printed_set_code.split("-", 1)[1] if "-" in printed_set_code else entry.get("id"))


            # Source-registry UCIs include the release year between the registry
            # type and set code.  The shared CinterUCI initializer still emits the
            # older no-year form, so build the canonical Layer-1 id here and use
            # it for every exported artifact/path.
            canonical_uci = f"{publisher}YGDB{year}{set_code}#{card_number}{language}"
            uci = UCI("")
            uci.initialize_from_source_registry(publisher, "YGDB", set_code, card_number, language, year)
            card_file_name = canonical_uci + ".jpg"
            card_type = entry["type"]

            # KONAMI images are canonicalized by release year only.  The set
            # identifier is already part of the UCI filename; unlike WIZCST and
            # POKEMN there is no set directory beneath the year.
            image_path = os.path.join(
              my_raw_images_folder,
              "KONAMI",
              "Full",
              str(year),
              card_file_name,
            )
            image_uri = entry["card_images"][0]["image_url"]


            image_uri_cropped = entry["card_images"][0]["image_url_cropped"]
            if os.path.exists(image_path) == False:
              # print(f"Missing image: {image_path}")
              missing_i.append(image_path)
            else:
              found_i.append(image_path)
              
            card_info = CardInfo(uci, card_name, card_type, set_name, image_uri, card_file_name, image_uri_cropped)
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
              print(f"YuGiOh parse limit reached: {len(uci_data)} cards")
              print("Missing images: " + str(len(missing_i)))
              print("Found images: " + str(len(found_i)))
              return uci_data

        missing = len(missing_i)
        found = len(found_i)
        print("Missing images: " + str(missing))
        print("Found images: " + str(found))
        return uci_data



def _card_value(card, name, default=""):
    value = getattr(card, name, default)
    if value is None:
        return default
    return value


def _write_yugioh_excel_files(uci_data):
    """Write YuGiOh Excel files directly under the UCReg workspace.

    This bypasses the legacy shared CinterUCI Excel writer, which targets
    ~/CIIData/Registry and can save an openpyxl workbook with no visible sheets.
    Layer 1 writes simple source-derived workbooks under:
      ~/CIIData/UCReg/Registry/KONAMI/Excel/<year>/KONAMI<year>.xlsx
    """
    by_year = {}
    for card in uci_data:
        year = str(_card_value(card, "ucreg_year", "Unknown")) or "Unknown"
        by_year.setdefault(year, []).append(card)

    output_root = os.path.join(my_excel_archive_root, "KONAMI")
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
        path = os.path.join(year_folder, f"KONAMI{year}.xlsx")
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
            sample = list(column_cells[:200])
            max_len = max(len(str(cell.value or "")) for cell in sample)
            ws.column_dimensions[column_letter].width = min(max(max_len + 2, 10), 60)
        wb.save(path)
        print(f"Wrote YuGiOh Excel workbook: {path} rows={len(rows)}")

def _file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()




def _source_manifest_path(path):
    return path + ".source_manifest.json"


def _today_local_day():
    return time.strftime("%Y-%m-%d", time.localtime())


def _local_day_for_path(path):
    return time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(path)))


def _source_cache_fresh_today(path):
    manifest_path = _source_manifest_path(path)
    if not os.path.exists(path) or not os.path.exists(manifest_path):
        return False
    return _local_day_for_path(manifest_path) == _today_local_day()


def _write_source_manifest(path, payload):
    manifest_path = _source_manifest_path(path)
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    data = dict(payload or {})
    data["manifest_written_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    print(f"Wrote source manifest: {manifest_path}")

def _load_json_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_yugioh_source(path):
    data = _load_json_file(path)
    cards = data.get("data") if isinstance(data, dict) else None
    if not isinstance(cards, list):
        raise ValueError("YuGiOh source JSON does not contain a data list")
    if len(cards) < 10000:
        raise ValueError(f"YuGiOh source JSON looks too small: cards={len(cards)}")
    set_rows = 0
    images = 0
    years = []
    for entry in cards:
        if not isinstance(entry, dict):
            continue
        set_rows += len(entry.get("card_sets") or [])
        images += len(entry.get("card_images") or [])
        misc = (entry.get("misc_info") or [{}])[0] or {}
        for key in ("ocg_date", "tcg_date"):
            value = str(misc.get(key) or "")
            if len(value) >= 4 and value[:4].isdigit():
                years.append(int(value[:4]))
    stats = {
        "total_cards": len(cards),
        "set_rows": set_rows,
        "image_rows": images,
        "min_year": min(years) if years else None,
        "max_year": max(years) if years else None,
        "size_bytes": os.path.getsize(path),
        "sha256": _file_sha256(path),
    }
    print("YuGiOh source validation OK:")
    print(f"  total_cards={stats['total_cards']} set_rows={stats['set_rows']} image_rows={stats['image_rows']}")
    print(f"  years={stats['min_year']}..{stats['max_year']} size_bytes={stats['size_bytes']} sha256={stats['sha256'][:16]}...")
    return stats


def _legacy_yugioh_source_candidates():
    legacy_root = str(_registry_paths.source_root.parent)
    return [
        os.path.join(legacy_root, "UCReg", "RawData", "KONAMI", "yugiohmaster-duel.json"),
        os.path.join(legacy_root, "UCReg", "RawData", "YuGiOh", "yugiohmaster-duel.json"),
        os.path.join(legacy_root, "RawData", "YuGiOh!", "yugiohmaster-duel.json"),
        os.path.join(legacy_root, "RawData", "YuGiOh", "yugiohmaster-duel.json"),
    ]


def _seed_yugioh_source_from_legacy(path):
    if os.path.exists(path):
        return False
    for candidate in _legacy_yugioh_source_candidates():
        if os.path.abspath(candidate) == os.path.abspath(path):
            continue
        if not os.path.exists(candidate):
            continue
        try:
            stats = _validate_yugioh_source(candidate)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            shutil.copy2(candidate, path)
            _write_source_manifest(path, {**stats, "seeded_from": candidate, "seeded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            print(f"Seeded YuGiOh source from existing legacy file: {candidate} -> {path}")
            return True
        except Exception as exc:
            print(f"Ignoring invalid YuGiOh legacy source {candidate}: {exc}")
    return False


def _download_json_with_progress(url, path, label, params=None):
    print(f"Sending request for {label}: {url}")
    response = requests.get(url, params=params, stream=True, timeout=300)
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
                next_log = received + (16 * 1024 * 1024)
    print(f"Wrote {label}: {path} ({received} bytes)")

def fetch_master_duel_cards(base_url, json_path):
    params = {
        "misc": "yes"
    }
    print("Fetching Master Duel card data...")
    temporary_path = json_path + ".download." + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    _download_json_with_progress(base_url, temporary_path, "YuGiOh cardinfo JSON", params=params)
    stats = validate_yugioh_source(temporary_path)
    return temporary_path, stats


def download_master_duel_excel(url, path, force=False):
    print(f"download_uri {url} to {path}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and not force:
        if _source_cache_fresh_today(path):
            print(f"YuGiOh source manifest was written today; skipping download: {path}")
            return False
        try:
            stats = validate_yugioh_source(path)
            print(f"YuGiOh source cache is valid but has not been refreshed today; refreshing once-daily: {path}")
        except Exception as exc:
            print(f"YuGiOh cached source failed validation and will be refreshed: {exc}")

    print("Script started.")
    temporary_path, stats = fetch_master_duel_cards(url, path)
    if os.path.exists(path):
        old_hash = _file_sha256(path)
        if old_hash == stats.get("sha256"):
            os.remove(temporary_path)
            print(f"YuGiOh source unchanged after download; keeping existing file: {path}")
            _write_source_manifest(path, {**stats, "source_url": url, "status": "unchanged_after_download"})
            return False
        backup_path = path + ".previous"
        if os.path.exists(backup_path):
            os.remove(backup_path)
        os.replace(path, backup_path)
        print(f"Saved previous YuGiOh source: {backup_path}")
    os.replace(temporary_path, path)
    print(f"YuGiOh source refreshed: {path}")
    _write_source_manifest(path, {**stats, "source_url": url, "status": "downloaded"})
    print("Script finished.")
    return True
