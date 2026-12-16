#!/usr/bin/python3

import os
import os.path
from os.path import dirname, abspath
import copy
import argparse

# URLs and paths     
# pip install requests-file
import requests
import urllib.request
import urllib.parse
import pathlib
import shutil
import json
import re
import unicodedata

#Excel
#pip install openpyxl 
from openpyxl import load_workbook
from openpyxl import Workbook
import csv

from cf.io.CinterUCI import UCI
from cf.io.CinterUCI import CardInfo
from cf.io.CinterUCI import write_all_values

import requests
import pandas as pd
import time
import dload 
from pipeline.setup.registry.image_signatures import write_image_signatures_for_publisher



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
from pipeline.setup.registry.paths import get_paths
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

# Pokemon
# Layer 1 uses the bulk PokemonTCG GitHub snapshot only.  Do not use the
# live api.pokemontcg.io per-set endpoints here; the GitHub archive already
# contains sets/en.json, cards/en/<set>.json, and each card's hosted image URLs.
my_pokemon_path= my_raw_data_folder + "/POKEMN"
my_pokemon_zip_url="https://github.com/PokemonTCG/pokemon-tcg-data/archive/refs/heads/master.zip"
my_pokemon_data_path=my_pokemon_path + "/pokemon-tcg-data-master"

POKEMONTCG_API_CARDS_URL = "https://api.pokemontcg.io/v2/cards"
POKEMON_PRICE_CACHE_JSONL = os.path.join(my_raw_data_folder, "POKEMN", "pokemontcg_api_price_cache.jsonl")
POKEMON_PRICE_CACHE_META = os.path.join(my_raw_data_folder, "POKEMN", "pokemontcg_api_price_cache_manifest.json")


def _today_utc_token():
    return time.strftime("%Y-%m-%d", time.gmtime())


def _pokemon_price_cache_meta():
    try:
        with open(POKEMON_PRICE_CACHE_META, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _pokemon_price_cache_is_current():
    """Return True only when today's PokemonTCG.io price cache completed.

    A partial same-day cache is useful, but it is not "current"; the refresh code
    should resume it instead of skipping or restarting from page 1.
    """
    if not os.path.isfile(POKEMON_PRICE_CACHE_JSONL):
        return False
    meta = _pokemon_price_cache_meta()
    return (
        str(meta.get("date_utc", "")) == _today_utc_token()
        and bool(meta.get("completed", False))
        and int(meta.get("records", 0) or 0) > 0
    )


def _count_jsonl_records(path):
    if not os.path.isfile(path):
        return 0
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _load_pokemon_cached_price_ids(path=POKEMON_PRICE_CACHE_JSONL):
    ids = set()
    if not os.path.isfile(path):
        return ids
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            card_id = str(record.get("id", "")).strip()
            if card_id:
                ids.add(card_id)
    return ids


def _recover_pokemon_price_tmp_cache(page_size):
    """Recover the old temp cache left behind by a crashed refresh.

    Earlier builds wrote all fetched pages to *.tmp and only replaced the real
    cache at the end. If the API crashed on page 27, the useful page 1-26 data
    was left in that temp file. Preserve it and resume from a conservative page.
    """
    tmp_path = POKEMON_PRICE_CACHE_JSONL + ".tmp"
    if os.path.isfile(POKEMON_PRICE_CACHE_JSONL) or not os.path.isfile(tmp_path):
        return None
    os.replace(tmp_path, POKEMON_PRICE_CACHE_JSONL)
    records = _count_jsonl_records(POKEMON_PRICE_CACHE_JSONL)
    inferred_last_page = max(0, int((records + max(page_size, 1) - 1) / max(page_size, 1)))
    meta = {
        "date_utc": _today_utc_token(),
        "source": POKEMONTCG_API_CARDS_URL,
        "page_size": page_size,
        "records": records,
        "completed": False,
        "last_completed_page": inferred_last_page,
        "recovered_from_tmp": True,
    }
    with open(POKEMON_PRICE_CACHE_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Recovered PokemonTCG.io partial price cache from temp file: records={records}, inferred_last_page={inferred_last_page}")
    return meta

def _load_pokemon_price_cache():
    """Load cached PokemonTCG.io price records keyed by API card id."""
    records = {}
    if not os.path.isfile(POKEMON_PRICE_CACHE_JSONL):
        return records
    with open(POKEMON_PRICE_CACHE_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            card_id = str(record.get("id", "")).strip()
            if card_id:
                records[card_id] = record
    print(f"Loaded PokemonTCG.io price cache: {len(records)} card record(s)")
    return records


def _env_flag_enabled(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    return text in ("1", "true", "yes", "y", "on", "enabled")


def _find_provider_config(node, provider_name):
    """Find a provider block anywhere inside the CinterForge config JSON.

    Dev configs commonly store providers under providers.<name>, but keeping this
    recursive makes the registry script tolerant of small KeyMaster/config layout
    moves without hard-coding the full path.
    """
    if isinstance(node, dict):
        if provider_name in node and isinstance(node.get(provider_name), dict):
            return node.get(provider_name)
        for value in node.values():
            found = _find_provider_config(value, provider_name)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_provider_config(value, provider_name)
            if found:
                return found
    return None


def _pokemon_tcg_config_values():
    """Read ~/cfdev/config.json for the Pokemon TCG provider key.

    Expected provider shape:
      "pokemon_tcg": {
        "enabled": true,
        "kind": "X-Api-Key",
        "env": {
          "CINTERFORGE_POKEMON_TCG_ENABLED": "1",
          "CINTERFORGE_POKEMON_TCG_API_KEY": "..."
        }
      }

    The key is never logged; callers only get the source label and enabled bit.
    """
    config_path = os.path.expanduser("~/cfdev/config.json")
    if not os.path.isfile(config_path):
        return "", "", False
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except Exception as exc:
        print(f"PokemonTCG.io config key skipped: could not read ~/cfdev/config.json: {exc}")
        return "", "", False

    provider = _find_provider_config(config, "pokemon_tcg") or {}
    env = provider.get("env") if isinstance(provider.get("env"), dict) else {}
    enabled = _env_flag_enabled(provider.get("enabled")) or _env_flag_enabled(env.get("CINTERFORGE_POKEMON_TCG_ENABLED"))
    key = str(env.get("CINTERFORGE_POKEMON_TCG_API_KEY") or "").strip()
    if key:
        return key, "~/cfdev/config.json:providers.pokemon_tcg.env.CINTERFORGE_POKEMON_TCG_API_KEY", enabled
    return "", "", enabled


def _pokemon_tcg_api_key():
    """Return the PokemonTCG.io API key from env first, then ~/cfdev/config.json."""
    for name in (
        "CINTERFORGE_POKEMON_TCG_API_KEY",
        "POKEMONTCG_API_KEY",
        "POKEMON_TCG_API_KEY",
    ):
        value = os.environ.get(name)
        if value and str(value).strip():
            return str(value).strip(), name, _env_flag_enabled(os.environ.get("CINTERFORGE_POKEMON_TCG_ENABLED"))

    key, source, enabled = _pokemon_tcg_config_values()
    if key:
        return key, source, enabled
    return "", "", enabled


def _pokemon_api_headers():
    headers = {"User-Agent": "CinterForge-UCReg/1.0"}
    api_key, api_key_source, enabled = _pokemon_tcg_api_key()
    if api_key:
        headers["X-Api-Key"] = api_key
        headers["_api_key_source"] = api_key_source
        headers["_provider_enabled"] = "1" if enabled else "0"
    return headers


def update_pokemon_price_cache_from_api(force=False, page_size=250):
    """Fetch paginated PokemonTCG.io card price fields into a resumable JSONL cache.

    The no-key API limit is 1000 requests/day and 30/minute, so unauthenticated
    runs keep a conservative 2.1s delay.  Authenticated provider runs use the same
    largest documented page size with a much shorter delay because the default
    authenticated daily limit is far higher.  Successful pages append directly to
    the real cache and record last_completed_page after every page, so a 5xx/API
    crash can resume instead of starting over.
    """
    os.makedirs(os.path.dirname(POKEMON_PRICE_CACHE_JSONL), exist_ok=True)
    headers = _pokemon_api_headers()
    api_key_source = headers.pop("_api_key_source", "")
    provider_enabled = headers.pop("_provider_enabled", "0")
    page_size = max(1, min(int(page_size or 250), 250))

    if force:
        for path in (POKEMON_PRICE_CACHE_JSONL, POKEMON_PRICE_CACHE_JSONL + ".tmp", POKEMON_PRICE_CACHE_META):
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except Exception:
                pass
    else:
        _recover_pokemon_price_tmp_cache(page_size)
        if _pokemon_price_cache_is_current():
            print(f"PokemonTCG.io price cache already complete for {_today_utc_token()}; skipping API refresh.")
            return False

    meta = _pokemon_price_cache_meta()
    same_day_partial = str(meta.get("date_utc", "")) == _today_utc_token() and os.path.isfile(POKEMON_PRICE_CACHE_JSONL)
    last_completed_page = int(meta.get("last_completed_page", meta.get("last_page_completed", 0)) or 0) if same_day_partial else 0
    start_page = max(1, last_completed_page + 1)
    cached_ids = _load_pokemon_cached_price_ids() if same_day_partial else set()
    if not same_day_partial and os.path.isfile(POKEMON_PRICE_CACHE_JSONL):
        # Stale cache from another day: keep no stale price data in today's refresh.
        try:
            os.remove(POKEMON_PRICE_CACHE_JSONL)
        except Exception:
            pass
        cached_ids = set()

    records = len(cached_ids)
    total_count = meta.get("total_count") if same_day_partial else None
    completed = False
    error = ""
    started = time.time()
    mode = "resuming" if start_page > 1 else "starting"
    key_label = "no"
    authenticated = "X-Api-Key" in headers
    request_delay_seconds = 0.35 if authenticated else 2.1
    if authenticated:
        key_label = f"yes ({api_key_source or 'env'}, provider_enabled={provider_enabled}, delay={request_delay_seconds}s)"
    else:
        key_label = f"no (delay={request_delay_seconds}s)"
    print(f"PokemonTCG.io price refresh {mode}: pageSize={page_size}, api_key={key_label}, start_page={start_page}, cached_price_records={records}")

    page = start_page
    with open(POKEMON_PRICE_CACHE_JSONL, "a", encoding="utf-8") as out:
        while True:
            query = urllib.parse.urlencode({
                "page": page,
                "pageSize": page_size,
                "select": "id,tcgplayer,cardmarket",
            })
            url = f"{POKEMONTCG_API_CARDS_URL}?{query}"
            response = None
            for attempt in range(1, 11):
                try:
                    response = requests.get(url, headers=headers, timeout=90)
                    if response.status_code == 429:
                        wait = min(300, 60 * attempt)
                        print(f"PokemonTCG.io rate limit on page {page}; sleeping {wait}s before retry {attempt}/10")
                        time.sleep(wait)
                        continue
                    if 500 <= response.status_code < 600:
                        wait = min(180, 10 * attempt)
                        print(f"PokemonTCG.io server error {response.status_code} on page {page}; sleeping {wait}s before retry {attempt}/10")
                        time.sleep(wait)
                        continue
                    response.raise_for_status()
                    break
                except requests.RequestException as exc:
                    error = str(exc)
                    wait = min(180, 10 * attempt)
                    print(f"PokemonTCG.io request failed on page {page}: {exc}; sleeping {wait}s before retry {attempt}/10")
                    time.sleep(wait)
            else:
                print(f"PokemonTCG.io price refresh paused at page {page} after repeated failures. Partial cache preserved; rerun will resume at this page.")
                break
            try:
                payload = response.json()
            except Exception as exc:
                error = f"JSON decode failed on page {page}: {exc}"
                print(f"PokemonTCG.io {error}. Partial cache preserved; rerun will resume at this page.")
                break
            data = payload.get("data") or []
            total_count = payload.get("totalCount", total_count)
            new_records = 0
            for card in data:
                card_id = str(card.get("id", "")).strip()
                if not card_id or card_id in cached_ids:
                    continue
                if card.get("tcgplayer") or card.get("cardmarket"):
                    out.write(json.dumps(card, ensure_ascii=False, separators=(",", ":")) + "\n")
                    cached_ids.add(card_id)
                    records += 1
                    new_records += 1
            out.flush()
            fetched_through = page * page_size
            total_display = total_count if total_count is not None else "unknown"
            elapsed = time.time() - started
            completed = bool((not data) or (total_count is not None and fetched_through >= int(total_count)))
            with open(POKEMON_PRICE_CACHE_META, "w", encoding="utf-8") as f:
                json.dump({
                    "date_utc": _today_utc_token(),
                    "source": POKEMONTCG_API_CARDS_URL,
                    "page_size": page_size,
                    "records": records,
                    "total_count": total_count,
                    "api_key_used": authenticated,
                    "request_delay_seconds": request_delay_seconds,
                    "completed": completed,
                    "last_completed_page": page,
                    "next_page": None if completed else page + 1,
                    "error": error,
                    "elapsed_seconds": round(elapsed, 3),
                }, f, indent=2)
            print(f"PokemonTCG.io price page {page}: cards={len(data)} new_price_records={new_records} cached_price_records={records} fetched_through={fetched_through}/{total_display} elapsed={elapsed:.1f}s")
            if completed:
                break
            page += 1
            time.sleep(request_delay_seconds)
    status = "complete" if completed else "partial"
    print(f"PokemonTCG.io price refresh {status}: cached {records} priced card record(s) in {time.time() - started:.1f}s")
    return completed


# Set Logos/symbols - in set data
#https://images.pokemontcg.io/swsh9tg/logo.png
#https://images.pokemontcg.io/swsh9tg/symbol.png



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


def _pokemon_year(set_data):
    release_date = str(set_data.get("releaseDate") or "")
    if "/" in release_date:
        return release_date.split("/")[0]
    digits = "".join(ch for ch in release_date if ch.isdigit())
    return digits[:4] if len(digits) >= 4 else "0000"

def _safe_set_code(value):
    code = _safe_registry_segment(value)
    if code and code[0].isdigit():
        code = "X" + code
    return code

def _pokemon_set_code(set_data):
    return _safe_set_code(set_data.get("ptcgoCode") or set_data.get("id") or "NOSET")

def _pokemon_registry_id(card_data, set_data, language="en"):
    year = _pokemon_year(set_data)
    set_code = _pokemon_set_code(set_data)
    number = _safe_ucrg_number(card_data.get("number"))
    return f"POKEMNPTCG{year}{set_code}#{number}{language}"

def _safe_string(value, fallback=""):
    if value is None:
        return fallback
    return str(value)

def _normalize_for_recognition(value):
    text = unicodedata.normalize("NFKD", _safe_string(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def _recognition_tokens(*values):
    stop_words = {"the", "and", "or", "a", "an", "of", "to", "for", "with", "this", "that", "card", "cards", "pokemon", "pokémon"}
    tokens = []
    seen = set()
    for value in values:
        for token in _normalize_for_recognition(value).split():
            if len(token) < 2 or token in stop_words or token in seen:
                continue
            seen.add(token)
            tokens.append(token)
    return tokens

def _pokemon_compact_card_record(card_data, set_data, language="en"):
    registry_id = _pokemon_registry_id(card_data, set_data, language)
    images = card_data.get("images") or {}
    card_types = card_data.get("types") or []
    subtypes = card_data.get("subtypes") or []
    attacks = card_data.get("attacks") or []
    abilities = card_data.get("abilities") or []
    return {
        "id": _safe_string(card_data.get("id")),
        "name": _safe_string(card_data.get("name")),
        "lang": language,
        "set": _pokemon_set_code(set_data),
        "source_set_id": _safe_string(set_data.get("id")),
        "set_name": _safe_string(set_data.get("name")),
        "series": _safe_string(set_data.get("series")),
        "released_at": _safe_string(set_data.get("releaseDate")),
        "number": _safe_string(card_data.get("number")),
        "supertype": _safe_string(card_data.get("supertype")),
        "subtypes": subtypes,
        "types": card_types,
        "hp": _safe_string(card_data.get("hp")),
        "rarity": _safe_string(card_data.get("rarity")),
        "artist": _safe_string(card_data.get("artist")),
        "flavor_text": _safe_string(card_data.get("flavorText")),
        "attacks": attacks,
        "abilities": abilities,
        "image_large": _safe_string(images.get("large")),
        "image_small": _safe_string(images.get("small")),
        "registry_id": registry_id,
        "registry_image_filename": f"{registry_id}.jpg"
    }

def _pokemon_recognition_card_record(compact):
    tokens = _recognition_tokens(
        compact["name"], compact["set_name"], compact["series"], compact["number"],
        compact["supertype"], " ".join(compact.get("subtypes") or []),
        " ".join(compact.get("types") or []), compact["rarity"], compact["flavor_text"]
    )
    return {
        "id": compact["id"],
        "name": compact["name"],
        "normalized_name": _normalize_for_recognition(compact["name"]),
        "lang": compact["lang"],
        "set": compact["set"],
        "source_set_id": compact["source_set_id"],
        "set_name": compact["set_name"],
        "number": compact["number"],
        "supertype": compact["supertype"],
        "subtypes": compact["subtypes"],
        "types": compact["types"],
        "rarity": compact["rarity"],
        "image_large": compact["image_large"],
        "registry_id": compact["registry_id"],
        "registry_image_filename": compact["registry_image_filename"],
        "search_text": " ".join(tokens),
        "search_tokens": tokens
    }

def write_pokemon_recognition_artifacts(pokemon_sets):
    output_dir = os.path.join(my_registry_folder, "POKEMN")
    os.makedirs(output_dir, exist_ok=True)
    compact_path = os.path.join(output_dir, "PokemonCompact.jsonl")
    recognition_path = os.path.join(output_dir, "CardRecognitionIndex.jsonl")
    sets_path = os.path.join(output_dir, "SetsCompact.jsonl")
    signatures_path = os.path.join(output_dir, "CardImageSignatures.jsonl")
    set_records = {}
    count = 0
    with open(compact_path, "w", encoding="utf-8") as compact_file, \
         open(recognition_path, "w", encoding="utf-8") as recognition_file, \
         open(signatures_path, "w", encoding="utf-8") as signatures_file:
        for set_data in pokemon_sets:
            set_code = _pokemon_set_code(set_data)
            set_records[set_code] = {
                "set": set_code,
                "source_set_id": _safe_string(set_data.get("id")),
                "set_name": _safe_string(set_data.get("name")),
                "series": _safe_string(set_data.get("series")),
                "released_at": _safe_string(set_data.get("releaseDate")),
                "registry_type": "PTCG"
            }
            for card_data in set_data.get("cards") or []:
                compact = _pokemon_compact_card_record(card_data, set_data)
                recognition = _pokemon_recognition_card_record(compact)
                compact_file.write(json.dumps(compact, ensure_ascii=False, separators=(",", ":")) + "\n")
                recognition_file.write(json.dumps(recognition, ensure_ascii=False, separators=(",", ":")) + "\n")
                signatures_file.write(json.dumps({
                    "registry_id": compact["registry_id"],
                    "registry_image_filename": compact["registry_image_filename"],
                    "status": "remote",
                    "image_url": compact["image_large"] or compact["image_small"]
                }, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
    with open(sets_path, "w", encoding="utf-8") as sets_file:
        for record in sorted(set_records.values(), key=lambda item: (item.get("released_at", ""), item.get("set", ""))):
            sets_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"Wrote {count} Pokemon compact records")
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


def _pokemon_lowest_known_usd_rows(registry_id, updated_at, source_url, prices):
    """Return one USD lowest-known row per PokemonTCG price variant.

    PokemonTCG.io's tcgplayer.prices block stores variant dictionaries such as
    normal/holofoil/reverseHolofoil.  Each variant is a distinct physical finish,
    so we keep variants separate and choose the lowest USD value known for that
    exact variant, preferring the explicit low field when present.  Cardmarket/EUR
    data is intentionally ignored for UCReg's normalized price table.
    """
    rows = []
    if not isinstance(prices, dict):
        return rows
    for variant, value in prices.items():
        chosen = None
        source_path = ""
        if isinstance(value, dict):
            for key in ("low", "market", "directLow", "mid", "high"):
                parsed = _price_float(value.get(key))
                if parsed is None:
                    continue
                if chosen is None or parsed < chosen:
                    chosen = parsed
                    source_path = f"tcgplayer.prices.{variant}.{key}"
        else:
            parsed = _price_float(value)
            if parsed is not None:
                chosen = parsed
                source_path = f"tcgplayer.prices.{variant}"
        if chosen is None:
            continue
        rows.append({
            "UCI": registry_id,
            "Provider": "tcgplayer",
            "Currency": "USD",
            "Variant": variant,
            "PriceType": "lowest_known",
            "Price": f"{chosen:.2f}",
            "UpdatedAt": updated_at,
            "SourceURL": source_url,
            "SourcePath": source_path,
        })
    return rows


def _pokemon_source_sets_with_cards(max_cards=0):
    """Load PokemonTCG source sets and cards, attaching cards to their set records."""
    set_path = os.path.join(my_pokemon_data_path, "sets", "en.json")
    with open(set_path, "r", encoding="utf-8") as f:
        sets = json.load(f)
    result = []
    count = 0
    for set_data in sets:
        set_copy = dict(set_data)
        set_id = set_copy.get("id")
        card_path = os.path.join(my_pokemon_data_path, "cards", "en", f"{set_id}.json")
        try:
            with open(card_path, "r", encoding="utf-8") as f:
                cards = json.load(f)
        except FileNotFoundError:
            print(f"Pokemon card JSON missing for set {set_id}: {card_path}")
            cards = []
        if max_cards:
            remaining = max(max_cards - count, 0)
            cards = cards[:remaining]
        set_copy["cards"] = cards
        result.append(set_copy)
        count += len(cards)
        if max_cards and count >= max_cards:
            break
    return result


def write_pokemon_complete_registry_artifacts(max_cards=0, update_prices=False, force_price_refresh=False):
    """Write the full UCReg runtime artifact set for Pokemon.

    This writes the same bundle-facing kinds that Magic has: Cards.csv,
    Sets.csv, PokemonCompact.jsonl, CardRecognitionIndex.jsonl,
    SetsCompact.jsonl, and Prices.csv when price-bearing fields exist in the
    source JSON. Image signatures are intentionally still produced by the
    shared image-signature pass so they reflect actual local images.
    """
    output_dir = os.path.join(my_registry_folder, "POKEMN")
    os.makedirs(output_dir, exist_ok=True)
    if update_prices:
        update_pokemon_price_cache_from_api(force=force_price_refresh, page_size=250)
    price_cache = _load_pokemon_price_cache()
    pokemon_sets = _pokemon_source_sets_with_cards(max_cards=max_cards)

    cards_rows = []
    sets_rows_by_code = {}
    price_rows = []
    compact_path = os.path.join(output_dir, "PokemonCompact.jsonl")
    recognition_path = os.path.join(output_dir, "CardRecognitionIndex.jsonl")
    sets_compact_path = os.path.join(output_dir, "SetsCompact.jsonl")

    with open(compact_path, "w", encoding="utf-8") as compact_file, \
         open(recognition_path, "w", encoding="utf-8") as recognition_file:
        for set_data in pokemon_sets:
            set_code = _pokemon_set_code(set_data)
            year = _pokemon_year(set_data)
            sets_rows_by_code[set_code] = {
                "SetCode": set_code,
                "SourceSetID": _safe_string(set_data.get("id")),
                "Name": _safe_string(set_data.get("name")),
                "Series": _safe_string(set_data.get("series")),
                "PrintedTotal": _safe_string(set_data.get("printedTotal")),
                "Total": _safe_string(set_data.get("total")),
                "ReleaseDate": _safe_string(set_data.get("releaseDate")),
                "UpdatedAt": _safe_string(set_data.get("updatedAt")),
                "Year": year,
                "RegistryType": "PTCG",
                "SymbolURL": _safe_string((set_data.get("images") or {}).get("symbol")),
                "LogoURL": _safe_string((set_data.get("images") or {}).get("logo")),
            }
            for card_data in set_data.get("cards") or []:
                compact = _pokemon_compact_card_record(card_data, set_data)
                recognition = _pokemon_recognition_card_record(compact)
                compact_file.write(json.dumps(compact, ensure_ascii=False, separators=(",", ":")) + "\n")
                recognition_file.write(json.dumps(recognition, ensure_ascii=False, separators=(",", ":")) + "\n")
                cards_rows.append({
                    "UCI": compact["registry_id"],
                    "Name": compact["name"],
                    "CardType": "-".join(compact.get("types") or []) or compact.get("supertype") or "Unknown",
                    "SetCode": compact["set"],
                    "SetName": compact["set_name"],
                    "SourceSetID": compact["source_set_id"],
                    "CollectorNumber": compact["number"],
                    "Language": compact["lang"],
                    "Year": year,
                    "SourceID": compact["id"],
                    "Supertype": compact["supertype"],
                    "Subtypes": ";".join(compact.get("subtypes") or []),
                    "Types": ";".join(compact.get("types") or []),
                    "HP": compact["hp"],
                    "Rarity": compact["rarity"],
                    "Artist": compact["artist"],
                    "FlavorText": compact["flavor_text"],
                    "ImageURL": compact["image_large"],
                    "SmallImageURL": compact["image_small"],
                    "CardFileName": compact["registry_image_filename"],
                })
                cached_price_record = price_cache.get(str(card_data.get("id", "")).strip()) or {}
                tcgplayer = card_data.get("tcgplayer") or cached_price_record.get("tcgplayer") or {}
                cardmarket = card_data.get("cardmarket") or cached_price_record.get("cardmarket") or {}
                price_rows.extend(_pokemon_lowest_known_usd_rows(
                    compact["registry_id"],
                    _safe_string(tcgplayer.get("updatedAt")),
                    _safe_string(tcgplayer.get("url")),
                    tcgplayer.get("prices") or {},
                ))

    set_records = []
    with open(sets_compact_path, "w", encoding="utf-8") as sets_file:
        for row in sorted(sets_rows_by_code.values(), key=lambda item: (item.get("ReleaseDate", ""), item.get("SetCode", ""))):
            set_records.append(row)
            sets_file.write(json.dumps({
                "set": row["SetCode"],
                "source_set_id": row["SourceSetID"],
                "set_name": row["Name"],
                "series": row["Series"],
                "released_at": row["ReleaseDate"],
                "year": row["Year"],
                "registry_type": "PTCG",
                "symbol_url": row["SymbolURL"],
                "logo_url": row["LogoURL"],
            }, ensure_ascii=False, separators=(",", ":")) + "\n")

    _write_csv_file(os.path.join(output_dir, "Cards.csv"), [
        "UCI", "Name", "CardType", "SetCode", "SetName", "SourceSetID",
        "CollectorNumber", "Language", "Year", "SourceID", "Supertype",
        "Subtypes", "Types", "HP", "Rarity", "Artist", "FlavorText",
        "ImageURL", "SmallImageURL", "CardFileName",
    ], cards_rows)
    _write_csv_file(os.path.join(output_dir, "Sets.csv"), [
        "SetCode", "SourceSetID", "Name", "Series", "PrintedTotal", "Total",
        "ReleaseDate", "UpdatedAt", "Year", "RegistryType", "SymbolURL", "LogoURL",
    ], set_records)
    _write_csv_file(os.path.join(output_dir, "Prices.csv"), [
        "UCI", "Provider", "Currency", "Variant", "PriceType", "Price", "UpdatedAt", "SourceURL", "SourcePath",
    ], price_rows)
    if price_rows:
        print(f"Pokemon price extraction complete: {len(price_rows)} price rows written")
    else:
        print("Pokemon price extraction: no per-card price fields found in current source data.")
    print(f"Pokemon complete registry artifacts written: cards={len(cards_rows)} sets={len(set_records)}")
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

class Pokemon:
  # The __init__ method is the constructor. It's called automatically
  # when a new object (instance) of the class is created.
  # 'self' refers to the instance of the class being created.
  def __init__(self, params):
    print("Pokemon registry module initialized")
    self.args = params

  def source_data_available(self):
    try:
      validate_pokemon_source_tree(my_pokemon_data_path)
      return True
    except Exception:
      return False
        
  async def download_data(self, cinter):
    print("Downloading Pokemon Data...")
    await _send_status(cinter, f"{cinter.machineName}: Downloading Pokemon Data...")
    force = _flag_enabled(getattr(self.args, "force", False)) if getattr(self, "args", None) is not None else False
    changed = await download_pokemon_excel(cinter, force=force)
    status = "source data refreshed" if changed else "source data unchanged"
    await _send_status(cinter, f"{cinter.machineName}: Pokemon Data Update Complete - {status}")
    return changed
  
  async def generate_excel(self, cinter):
    print("Loading Pokemon data from JSON files...")
    await _send_status(cinter, f"{cinter.machineName}: Loading Pokemon from source files...")
    limit = _max_cards_from_args(self.args)
    if limit:
      print(f"Pokemon Excel bring-up limit active: first {limit} cards")
    uci_data = await parse_pokemon(cinter, max_cards=limit)
    print("Converting Pokemon data to Excel files...")
    _write_pokemon_excel_files(uci_data)
    # Local registry preparation consumes cached prices. Only explicit price
    # maintenance (including the scheduled update) may contact PokemonTCG.io.
    update_prices = _flag_enabled(getattr(self.args, "update_pokemon_prices", False))
    force_prices = update_prices and _flag_enabled(getattr(self.args, "force", False))
    if update_prices:
      print(f"Pokemon Excel generation includes requested price refresh (force={force_prices})")
    else:
      print("Pokemon Excel generation uses cached prices; live price refresh not requested")
    write_pokemon_complete_registry_artifacts(
        max_cards=limit, update_prices=update_prices, force_price_refresh=force_prices
    )
    await _send_status(cinter, f"{cinter.machineName}: Pokemon Excel/registry artifacts generated")
    return uci_data



  async def update_image_signatures(self, cinter):
    print("Updating Pokemon image signature artifact...")
    await _send_status(cinter, f"{cinter.machineName}: Updating Pokemon image signatures...")
    count = write_image_signatures_for_publisher("POKEMN", "Pokemon")
    await _send_status(cinter, f"{cinter.machineName}: Pokemon image signatures updated: {count}")
    return count

  async def fix_registry(self, cinter):
    print("Fixing Pokemon image filenames from existing local files...")
    await _send_status(cinter, f"{cinter.machineName}: Fixing Pokemon Images...")
    limit = _max_cards_from_args(self.args)
    if limit:
      print(f"Pokemon image migration bring-up limit active: first {limit} cards")
    moved_flat, removed_flat_duplicates, flat_collisions = _move_flat_pokemon_images_into_set_folders()
    uci_data = await parse_pokemon(cinter, max_cards=limit, copy_existing_images=True)
    copied_full = sum(1 for card in uci_data if getattr(card, "ucreg_existing_full_image_copied", False))
    copied_cropped = sum(1 for card in uci_data if getattr(card, "ucreg_existing_cropped_image_copied", False))
    missing_full = sum(1 for card in uci_data if not getattr(card, "ucreg_existing_full_image_found", False))
    missing_cropped = sum(1 for card in uci_data if not getattr(card, "ucreg_existing_cropped_image_found", False))
    print(f"Pokemon image migration complete: full_copied={copied_full} cropped_copied={copied_cropped} flat_moved={moved_flat} flat_duplicates_removed={removed_flat_duplicates} flat_collisions={flat_collisions} full_missing={missing_full} cropped_missing={missing_cropped}")
    await _send_status(cinter, f"{cinter.machineName}: Pokemon image migration complete: full_copied={copied_full} cropped_copied={copied_cropped} flat_moved={moved_flat} full_missing={missing_full} cropped_missing={missing_cropped}")
    return uci_data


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

def validate_pokemon_source_tree(path):
    sets_path = os.path.join(path, "sets", "en.json")
    cards_dir = os.path.join(path, "cards", "en")
    if not os.path.exists(sets_path):
        raise ValueError(f"Missing Pokemon sets file: {sets_path}")
    if not os.path.isdir(cards_dir):
        raise ValueError(f"Missing Pokemon cards folder: {cards_dir}")
    with open(sets_path, "r", encoding="utf-8") as f:
        sets = json.load(f)
    if not isinstance(sets, list) or len(sets) < 50:
        raise ValueError(f"Pokemon set list looks too small: sets={len(sets) if isinstance(sets, list) else 'invalid'}")
    card_files = [name for name in os.listdir(cards_dir) if name.endswith(".json")]
    total_cards = 0
    years = []
    for set_entry in sets:
        release = str(set_entry.get("releaseDate") or "") if isinstance(set_entry, dict) else ""
        if len(release) >= 4 and release[:4].isdigit():
            years.append(int(release[:4]))
    for name in card_files:
        card_path = os.path.join(cards_dir, name)
        try:
            with open(card_path, "r", encoding="utf-8") as f:
                cards = json.load(f)
            if isinstance(cards, list):
                total_cards += len(cards)
        except Exception as exc:
            raise ValueError(f"Failed reading Pokemon card file {card_path}: {exc}")
    if total_cards < 10000:
        raise ValueError(f"Pokemon card data looks too small: cards={total_cards}")
    stats = {
        "sets": len(sets),
        "card_files": len(card_files),
        "total_cards": total_cards,
        "min_year": min(years) if years else None,
        "max_year": max(years) if years else None,
    }
    print("Pokemon source validation OK:")
    print(f"  sets={stats['sets']} card_files={stats['card_files']} total_cards={stats['total_cards']}")
    print(f"  years={stats['min_year']}..{stats['max_year']}")
    return stats


def _download_file_with_progress(url, path, label):
    print(f"Sending request for {label}: {url}")
    response = requests.get(url, stream=True, timeout=300)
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

def _legacy_pokemon_source_candidates():
    legacy_root = str(_registry_paths.source_root.parent)
    return [
        os.path.join(legacy_root, "UCReg", "RawData", "POKEMN", "pokemon-tcg-data-master"),
        os.path.join(legacy_root, "UCReg", "RawData", "Pokemon", "pokemon-tcg-data-master"),
        os.path.join(legacy_root, "RawData", "Pokemon", "pokemon-tcg-data-master"),
    ]


def _seed_pokemon_source_from_legacy(path):
    if os.path.exists(path):
        return False
    for candidate in _legacy_pokemon_source_candidates():
        if os.path.abspath(candidate) == os.path.abspath(path):
            continue
        if not os.path.isdir(candidate):
            continue
        try:
            stats = validate_pokemon_source_tree(candidate)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            shutil.copytree(candidate, path)
            _write_source_manifest(path, {**stats, "seeded_from": candidate, "seeded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            print(f"Seeded Pokemon source from existing legacy folder: {candidate} -> {path}")
            return True
        except Exception as exc:
            print(f"Ignoring invalid Pokemon legacy source {candidate}: {exc}")
    return False


async def fetch_pokemon_zip(cinter, force=False):
    set_path = my_pokemon_path
    os.makedirs(set_path, exist_ok=True)
    extracted_root = my_pokemon_data_path
    if os.path.isdir(extracted_root) and not force:
      if _source_cache_fresh_today(extracted_root):
        print(f"Pokemon source manifest was written today; skipping download: {extracted_root}")
        return False
      try:
        stats = validate_pokemon_source_tree(extracted_root)
        print(f"Pokemon source cache is valid but has not been refreshed today; refreshing once-daily: {extracted_root}")
      except Exception as exc:
        print(f"Pokemon cached source failed validation and will be refreshed: {exc}")

    downloads_dir = os.path.join(set_path, "Downloads")
    os.makedirs(downloads_dir, exist_ok=True)
    zip_path = os.path.join(downloads_dir, "pokemon-tcg-data-master-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + ".zip")
    await _send_status(cinter, f"{cinter.machineName}: Requesting  {my_pokemon_zip_url}")
    _download_file_with_progress(my_pokemon_zip_url, zip_path, "Pokemon TCG data zip")

    temporary_extract = os.path.join(downloads_dir, "pokemon-tcg-data-master-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    shutil.unpack_archive(zip_path, temporary_extract, "zip")
    extracted_candidates = [os.path.join(temporary_extract, name) for name in os.listdir(temporary_extract)]
    extracted_source = next((candidate for candidate in extracted_candidates if os.path.isdir(candidate) and os.path.basename(candidate) == "pokemon-tcg-data-master"), None)
    if not extracted_source:
      raise RuntimeError(f"Pokemon zip did not contain pokemon-tcg-data-master: {zip_path}")
    validate_pokemon_source_tree(extracted_source)

    if os.path.exists(extracted_root):
      backup_path = extracted_root + ".previous"
      if os.path.exists(backup_path):
        shutil.rmtree(backup_path)
      os.replace(extracted_root, backup_path)
      print(f"Saved previous Pokemon source tree: {backup_path}")
    os.replace(extracted_source, extracted_root)
    print(f"Pokemon source refreshed: {extracted_root}")
    stats = validate_pokemon_source_tree(extracted_root)
    _write_source_manifest(extracted_root, {**stats, "source_url": my_pokemon_zip_url, "status": "downloaded"})
    return True


async def fetch_pokemon_json(cinter):
    """Deprecated: Pokemon registry source is the GitHub bulk snapshot only."""
    print("Pokemon live API fetch is deprecated; using GitHub bulk snapshot instead.")
    return await fetch_pokemon_zip(cinter)


async def download_pokemon_excel(cinter, force=False):
    print("Fetching Pokemon card data...")
    changed = await fetch_pokemon_zip(cinter, force=force)
    print("Script finished.")
    return changed

# Pokemon
# Set
# {
#     "id": "base1",
#     "name": "Base",
#     "series": "Base",
#     "printedTotal": 102,
#     "total": 102,
#     "legalities": {
#         "unlimited": "Legal"
#     },
#     "ptcgoCode": "BS",
#     "releaseDate": "1999/01/09",
#     "updatedAt": "2022/10/10 15:12:00",
#     "images": {
#         "symbol": "https://images.pokemontcg.io/base1/symbol.png",
#         "logo": "https://images.pokemontcg.io/base1/logo.png"
#     }
# }

# Card
# {
#     "id": "base1-1",
#     "name": "Alakazam",
#     "supertype": "Pokémon",
#     "subtypes": [
#         "Stage 2"
#     ],
#     "level": "42",
#     "hp": "80",
#     "types": [
#         "Psychic"
#     ],
#     "evolvesFrom": "Kadabra",
#     "abilities": [
#         {
#             "name": "Damage Swap",
#             "text": "As often as you like during your turn (before your attack), you may move 1 damage counter from 1 of your Pokémon to another as long as you don't Knock Out that Pokémon. This power can't be used if Alakazam is Asleep, Confused, or Paralyzed.",
#             "type": "Pokémon Power"
#         }
#     ],
#     "attacks": [
#         {
#             "name": "Confuse Ray",
#             "cost": [
#                 "Psychic",
#                 "Psychic",
#                 "Psychic"
#             ],
#             "convertedEnergyCost": 3,
#             "damage": "30",
#             "text": "Flip a coin. If heads, the Defending Pokémon is now Confused."
#         }
#     ],
#     "weaknesses": [
#         {
#             "type": "Psychic",
#             "value": "×2"
#         }
#     ],
#     "retreatCost": [
#         "Colorless",
#         "Colorless",
#         "Colorless"
#     ],
#     "convertedRetreatCost": 3,
#     "set": {
#         "id": "base1",
#         "name": "Base",
#         "series": "Base",
#         "printedTotal": 102,
#         "total": 102,
#         "legalities": {
#             "unlimited": "Legal"
#         },
#         "ptcgoCode": "BS",
#         "releaseDate": "1999/01/09",
#         "updatedAt": "2022/10/10 15:12:00",
#         "images": {
#             "symbol": "https://images.pokemontcg.io/base1/symbol.png",
#             "logo": "https://images.pokemontcg.io/base1/logo.png"
#         }
#     },
#     "number": "1",
#     "artist": "Ken Sugimori",
#     "rarity": "Rare Holo",
#     "flavorText": "Its brain can outperform a supercomputer. Its intelligence quotient is said to be 5000.",
#     "nationalPokedexNumbers": [
#         65
#     ],
#     "legalities": {
#         "unlimited": "Legal"
#     },
#     "images": {
#         "small": "https://images.pokemontcg.io/base1/1.png",
#         "large": "https://images.pokemontcg.io/base1/1_hires.png"
#     },
#     "tcgplayer": {
#         "url": "https://prices.pokemontcg.io/tcgplayer/base1-1",
#         "updatedAt": "2025/08/11",
#         "prices": {
#             "holofoil": {
#                 "low": 31.07,
#                 "mid": 46.29,
#                 "high": 149.99,
#                 "market": 52.57,
#                 "directLow": 31.07
#             },
#             "1stEditionHolofoil": {
#                 "low": 999.0,
#                 "mid": 999.0,
#                 "high": 999.0,
#                 "market": null,
#                 "directLow": null
#             }
#         }
#     },
#     "cardmarket": {
#         "url": "https://prices.pokemontcg.io/cardmarket/base1-1",
#         "updatedAt": "2025/08/11",
#         "prices": {
#             "averageSellPrice": 88.74,
#             "lowPrice": 32.5,
#             "trendPrice": 127.28,
#             "germanProLow": 0.0,
#             "suggestedPrice": 0.0,
#             "reverseHoloSell": 0.0,
#             "reverseHoloLow": 0.0,
#             "reverseHoloTrend": 0.0,
#             "lowPriceExPlus": 85.0,
#             "avg1": 99.95,
#             "avg7": 138.05,
#             "avg30": 166.58,
#             "reverseHoloAvg1": 0.0,
#             "reverseHoloAvg7": 0.0,
#             "reverseHoloAvg30": 0.0
#         }
#     }
# }




def _strip_leading_year_from_set_fragment(value):
    text = str(value or "")
    if len(text) >= 4 and text[:4].isdigit() and 1900 <= int(text[:4]) <= 2100:
        return text[4:] or text
    return text


def _pokemon_set_folder_from_filename(filename):
    base = os.path.basename(filename)
    stem = os.path.splitext(base)[0]
    upper = stem.upper()
    for marker in ("POKEMNPTCG", "POKEMN", "POKMONPTCG", "POKMON", "POKEPTCG", "POKE"):
        if upper.startswith(marker):
            rest = stem[len(marker):]
            if "#" not in rest:
                return None
            set_code = rest.split("#", 1)[0]
            return _strip_leading_year_from_set_fragment(set_code) or None
    return None


def _pokemon_canonical_filename(filename):
    base = os.path.basename(filename)
    stem, ext = os.path.splitext(base)
    upper = stem.upper()
    for marker in ("POKEMNPTCG", "POKEMN", "POKMONPTCG", "POKMON", "POKEPTCG", "POKE"):
        if upper.startswith(marker):
            rest = stem[len(marker):]
            if "#" not in rest:
                return None
            set_part, number_part = rest.split("#", 1)
            set_part = _strip_leading_year_from_set_fragment(set_part)
            return f"POKEMNPTCG{set_part}#{number_part}{ext}"
    return None


def _move_flat_pokemon_images_into_set_folders():
    moved = 0
    removed_duplicates = 0
    collisions = 0
    for kind in ("Full", "Cropped"):
        root = os.path.join(my_raw_images_folder, "POKEMN", kind)
        if not os.path.isdir(root):
            continue
        for year in list(os.listdir(root)):
            year_dir = os.path.join(root, year)
            if not os.path.isdir(year_dir):
                continue
            for filename in list(os.listdir(year_dir)):
                src_path = os.path.join(year_dir, filename)
                if filename.startswith('.') or not os.path.isfile(src_path):
                    continue
                set_folder = _pokemon_set_folder_from_filename(filename)
                canonical = _pokemon_canonical_filename(filename) or filename
                if not set_folder:
                    continue
                dest_dir = os.path.join(year_dir, set_folder)
                os.makedirs(dest_dir, exist_ok=True)
                dst_path = os.path.join(dest_dir, canonical)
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

            # Repair first-pass set folders such as 2025MEG by moving their
            # contents into MEG and removing the bad year-prefixed folder.
            for folder_name in list(os.listdir(year_dir)):
                old_dir = os.path.join(year_dir, folder_name)
                if folder_name.startswith('.') or not os.path.isdir(old_dir):
                    continue
                normalized_folder = _strip_leading_year_from_set_fragment(folder_name)
                if not normalized_folder:
                    continue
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
                        canonical = _pokemon_canonical_filename(nested_name) or nested_name
                        canonical_set = _pokemon_set_folder_from_filename(canonical) or normalized_folder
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

def _legacy_pokemon_number_candidates(raw_number):
    raw = str(raw_number or "").strip()
    safe = _safe_ucrg_number(raw)
    candidates = []
    for value in (raw, safe):
        if value and value not in candidates:
            candidates.append(value)
        if value.isdigit():
            padded = value.zfill(3)
            if padded not in candidates:
                candidates.append(padded)
            unpadded = str(int(value))
            if unpadded not in candidates:
                candidates.append(unpadded)
    return candidates or ["0"]


def _legacy_pokemon_image_roots():
    legacy_root = str(_registry_paths.source_root.parent)
    return [
        my_data_folder,
        legacy_root + "/",
    ]


def _pokemon_legacy_image_candidates(year, set_code, raw_number, language, image_kind):
    """Return possible old Pokemon image paths for Full or Cropped images.

    The old registry used a TCG/POKE naming scheme in a few different roots.
    We never delete those files; we only copy the first existing candidate into
    the canonical UCReg RawImages/POKEMN/<kind>/<year>/<set>/<UCI>.jpg location.
    """
    kind_folder = "Full" if image_kind == "Full" else "Cropped"
    numbers = _legacy_pokemon_number_candidates(raw_number)
    publishers = ("POKE", "POKEMN")
    extensions = (".jpg", ".jpeg", ".png")
    candidates = []
    for root in _legacy_pokemon_image_roots():
        for publisher in publishers:
            # Newer old-cache/current-cache shape: <RawImages*>/POKE/Full/2006/<file>
            for cache_folder in ("RawImages", "RawImagesOld"):
                base = os.path.join(root, cache_folder, publisher, kind_folder, str(year))
                for number in numbers:
                    for ext in extensions:
                        candidates.append(os.path.join(base, f"TCG.{year}.{publisher}.{set_code}.{number}.{language}{ext}"))
                        candidates.append(os.path.join(base, f"{publisher}PTCG{year}{set_code}#{number}{language}{ext}"))
                        candidates.append(os.path.join(base, f"POKEMNPTCG{set_code}#{number}{language}{ext}"))

            # Legacy registry-image cache shape: RegistryImages/TCG/2006/POKE/CG/<file>
            base = os.path.join(root, "RegistryImages", "TCG", str(year), publisher, str(set_code))
            for number in numbers:
                for ext in extensions:
                    candidates.append(os.path.join(base, f"TCG.{year}.{publisher}.{set_code}.{number}.{language}{ext}"))
                    candidates.append(os.path.join(base, f"{publisher}PTCG{year}{set_code}#{number}{language}{ext}"))
    return candidates


def _copy_file_if_missing_or_changed(source, dest):
    if not source or not os.path.exists(source):
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        try:
            if os.path.getsize(source) == os.path.getsize(dest):
                return False
        except OSError:
            pass
    shutil.copy2(source, dest)
    return True


def _copy_existing_pokemon_images_for_card(card_info, year, set_code, raw_number, language):
    copied = {"Full": False, "Cropped": False}
    found = {"Full": False, "Cropped": False}
    for kind in ("Full", "Cropped"):
        dest = os.path.join(my_raw_images_folder, "POKEMN", kind, str(year), str(set_code), card_info.ucreg_card_file_name)
        if os.path.exists(dest):
            found[kind] = True
            if kind == "Full":
                card_info.ucreg_image_uri = f"file://{dest}"
            else:
                card_info.ucreg_image_uri_cropped = f"file://{dest}"
            continue
        for candidate in _pokemon_legacy_image_candidates(year, set_code, raw_number, language, kind):
            if not os.path.exists(candidate):
                continue
            found[kind] = True
            copied[kind] = _copy_file_if_missing_or_changed(candidate, dest)
            if kind == "Full":
                card_info.ucreg_image_uri = f"file://{dest}"
            else:
                card_info.ucreg_image_uri_cropped = f"file://{dest}"
            print(f"Pokemon image {'copied' if copied[kind] else 'found'}: {candidate} -> {dest}")
            break
    card_info.ucreg_existing_full_image_found = found["Full"]
    card_info.ucreg_existing_cropped_image_found = found["Cropped"]
    card_info.ucreg_existing_full_image_copied = copied["Full"]
    card_info.ucreg_existing_cropped_image_copied = copied["Cropped"]


async def parse_pokemon(cinter, max_cards=0, copy_existing_images=False):
    # Open and read the JSON file
    set_path = os.path.join(my_pokemon_data_path, "sets","en.json")
    await _send_status(cinter, f"{cinter.machineName}: Opening Pokemon Set List:  {set_path}")
    uci_data = []
    with open(set_path, 'r', encoding='utf-8') as file:
        print("Loading Pokemon set data:" +  set_path)
        pokemon_data = json.load(file)
        

        print("Loaded")
        await _send_status(cinter, f"{cinter.machineName}: Opened Pokemon Set List:  {set_path}")
        for set_data in pokemon_data:
          set_name = set_data['name']
          if 'ptcgoCode' in set_data:
            set_code = set_data['ptcgoCode']
          else:
            set_code = set_data['id'].upper()
          release_date = set_data['releaseDate']
          year = release_date.split("/")[0]
          set_id = set_data['id']
          set_json_name = set_id + ".json"
          language = "en"
          card_path = os.path.join(my_pokemon_data_path, "cards", language, set_json_name)
          await _send_status(cinter, f"{cinter.machineName}: Opening Pokemon Set:  {year} {set_code}")

          with open(card_path, 'r', encoding='utf-8') as file2:
            print("Loading Pokemon data:" +  card_path)
            cards_data = json.load(file2)
            set_data["cards"] = cards_data
            print(f"Loaded {len(cards_data)} cards from {set_json_name}" )
            
            for card_data in cards_data:
              card_name = card_data['name']
              card_number = _safe_ucrg_number(card_data.get('number'))
              # await _send_status(cinter, f"{cinter.machineName}:  {card_number} {card_name}")
              # print("Card Data: " + card_name + "," + card_number + "\n")
              

              #More than 1 type
              card_type = ''
              if 'types' in card_data:
                for index in range(len(card_data['types'])):
                  card_type = card_type + card_data['types'][index]
                  if index < len(card_data['types'])-1:
                    card_type = card_type + "-"
              if card_type == "":
                card_type = 'Unknown'
                
              image_uri = "Unknown"
              if 'images' in card_data:
                if 'large' in card_data['images']:
                  image_uri = card_data['images']['large']
                elif 'small' in card_data['images']:
                  image_uri = card_data['images']['small']
                  
              publisher = "POKEMN"

              # Source-registry UCIs include the printed/release year between
              # the registry type and set code.  The shared CinterUCI initializer
              # still emits the older no-year form, so build the canonical
              # Layer-1 id here and use it for every exported artifact/path.
              canonical_uci = f"{publisher}PTCG{year}{set_code}#{card_number}{language}"
              uci = UCI("")
              uci.initialize_from_source_registry(publisher, "PTCG", set_code, card_number, language, year)

              card_file_name = canonical_uci + ".jpg"

              image_uri_cropped = "NOT AVAILABLE"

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

              if copy_existing_images:
                _copy_existing_pokemon_images_for_card(card_info, year, set_code, card_data.get('number'), language)
              
              uci_data.append(card_info)
              if max_cards and len(uci_data) >= max_cards:
                print(f"Pokemon parse limit reached: {len(uci_data)} cards")
                my_prop_folder=os.path.join(my_registry_folder,"POKEMN", "Schema")
                os.makedirs(my_prop_folder,exist_ok=True)
                write_all_values(pokemon_data, my_prop_folder)
                await _send_status(cinter, f"{cinter.machineName}: Loaded {len(uci_data)} cards from {set_path}")
                return uci_data
    
    my_prop_folder=os.path.join(my_registry_folder,"POKEMN", "Schema")
    os.makedirs(my_prop_folder,exist_ok=True)
    write_all_values(pokemon_data, my_prop_folder)
    # Do not write recognition/compact runtime artifacts here. Those belong at
    # the end of the full registry pipeline, after image canonicalization,
    # missing-image recovery, artwork cropping, and image signatures.
        
    print(f"Loaded {len(uci_data)} cards from {set_path}" )
    await _send_status(cinter, f"{cinter.machineName}: Loaded {len(uci_data)} cards from {set_path}")
    return uci_data


def _card_value(card, name, default=""):
    value = getattr(card, name, default)
    if value is None:
        return default
    return value


def _write_pokemon_excel_files(uci_data):
    """Write Pokemon Excel files directly under the UCReg workspace.

    The shared CinterUCI Excel writer still targets the legacy ~/CIIData/Registry
    tree and saves workbooks while it is still moving between set/year groups.
    For Pokemon that can leave an openpyxl workbook with no visible sheets and
    crash with: IndexError: At least one sheet must be visible.

    Layer 1 writes one simple source-derived workbook per release year under:
      ~/CIIData/UCReg/Registry/POKEMN/Excel/<year>/POKEMN<year>.xlsx
    """
    by_year = {}
    for card in uci_data:
        year = str(_card_value(card, "ucreg_year", "Unknown")) or "Unknown"
        by_year.setdefault(year, []).append(card)

    output_root = os.path.join(my_excel_archive_root, "POKEMN")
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
        path = os.path.join(year_folder, f"POKEMN{year}.xlsx")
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
        print(f"Wrote Pokemon Excel workbook: {path} rows={len(rows)}")
