import csv
import hashlib
import json
import os
from urllib.parse import unquote

from cf.build_cinterforge.registry.paths import get_paths

_registry_paths = get_paths()
UCReg_ROOT = str(_registry_paths.source_root)
REGISTRY_ROOT = str(_registry_paths.stage_root)
RAW_IMAGES_ROOT = str(_registry_paths.raw_images_root)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
SOURCE_REGISTRY_TYPES = ("SCRY", "YGDB", "PTCG")


def _file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _bits_to_hex(bits):
    value = 0
    for bit in bits:
        value = (value << 1) | (1 if bit else 0)
    return f"{value:016x}"


def _pil_signature(path):
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to generate CardImageSignatures.jsonl. "
            "Install it with: ../Builds/cinterenv/bin/python -m pip install pillow"
        ) from exc

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        width, height = img.size

        avg_img = img.resize((1, 1))
        avg_rgb = list(avg_img.getpixel((0, 0)))

        gray = ImageOps.grayscale(img)
        ahash_img = gray.resize((8, 8))
        ahash_pixels = list(ahash_img.getdata())
        ahash_avg = sum(ahash_pixels) / max(1, len(ahash_pixels))
        ahash64 = _bits_to_hex(pixel >= ahash_avg for pixel in ahash_pixels)

        dhash_img = gray.resize((9, 8))
        dhash_pixels = list(dhash_img.getdata())
        bits = []
        for y in range(8):
            row = dhash_pixels[y * 9:(y + 1) * 9]
            for x in range(8):
                bits.append(row[x] > row[x + 1])
        dhash64 = _bits_to_hex(bits)

    return {
        "width": width,
        "height": height,
        "avg_rgb": avg_rgb,
        "ahash64": ahash64,
        "dhash64": dhash64,
    }


def _load_existing_signature_records(path):
    records = {}
    if not os.path.exists(path):
        return records

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            key = record.get("registry_id") or record.get("filename") or record.get("path")
            if key:
                records[key] = record
    return records


def _image_index_keys(filename):
    """Return lookup keys for an on-disk image filename.

    Keep exact filenames as the primary/canonical key, but also index stems and
    lowercase variants so transition registry code can still find older cached
    images without renaming the cache in place.
    """
    value = str(filename or "").strip()
    if not value:
        return []

    stem, ext = os.path.splitext(value)
    keys = []

    def add(key):
        key = str(key or "").strip()
        if key and key not in keys:
            keys.append(key)

    add(value)
    add(value.lower())
    if stem:
        add(stem)
        add(stem.lower())

    return keys


def _index_local_image_files(root):
    image_paths = {}
    if not os.path.isdir(root):
        return image_paths

    for current_root, _, filenames in os.walk(root):
        for filename in filenames:
            if filename.startswith("."):
                continue
            lower = filename.lower()
            if not lower.endswith(IMAGE_EXTENSIONS):
                continue
            path = os.path.join(current_root, filename)
            # Keep first match stable. This works with both year-only and
            # year/set folders because canonical filenames should remain unique.
            for key in _image_index_keys(filename):
                image_paths.setdefault(key, path)
    return image_paths


def _case_insensitive_value(row, *names):
    if not isinstance(row, dict):
        return ""
    lookup = {str(key).strip().lower(): value for key, value in row.items()}
    for name in names:
        value = lookup.get(str(name).strip().lower())
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _split_source_registry_uci(registry_id):
    text = str(registry_id or "").strip()
    if "#" not in text:
        return None
    head, tail = text.split("#", 1)
    if len(head) < 14 or len(tail) < 3:
        return None

    publisher = head[:6]
    type_code = head[6:10].upper()
    rest = head[10:]
    if type_code not in SOURCE_REGISTRY_TYPES:
        return None

    language = tail[-2:] if len(tail) >= 2 and tail[-2:].isalpha() else "en"
    number = tail[:-2] if len(tail) >= 2 and tail[-2:].isalpha() else tail

    return {
        "publisher": publisher,
        "type_code": type_code,
        "rest": rest,
        "tail": tail,
        "number": number,
        "language": language,
    }


def _source_registry_old_no_year_filename(registry_id):
    """Return old transition filename that strips YYYY but keeps source type.

    Example:
      KONAMIYGDB2025JUSH#EN040en
      KONAMIYGDBJUSH#EN040en.jpg
    """
    parsed = _split_source_registry_uci(registry_id)
    if not parsed:
        return ""

    rest = parsed["rest"]
    if len(rest) >= 5 and rest[:4].isdigit():
        return parsed["publisher"] + parsed["type_code"] + rest[4:] + "#" + parsed["tail"] + ".jpg"

    return ""


def _source_registry_no_type_filename(registry_id):
    """Return local raw image filename that strips source type but keeps year.

    Example:
      KONAMIYGDB2025JUSH#EN040en
      KONAMI2025JUSH#EN040en.jpg
    """
    parsed = _split_source_registry_uci(registry_id)
    if not parsed:
        return ""
    return parsed["publisher"] + parsed["rest"] + "#" + parsed["tail"] + ".jpg"


def _source_registry_no_type_no_year_filename(registry_id):
    """Return local raw image filename that strips source type and YYYY.

    Example:
      KONAMIYGDB2025JUSH#EN040en
      KONAMIJUSH#EN040en.jpg
    """
    parsed = _split_source_registry_uci(registry_id)
    if not parsed:
        return ""

    rest = parsed["rest"]
    if len(rest) >= 5 and rest[:4].isdigit():
        return parsed["publisher"] + rest[4:] + "#" + parsed["tail"] + ".jpg"

    return ""


def _source_registry_source_id_filename(registry_id, row=None):
    """Return local raw image filename using source/card id after #.

    Yu-Gi-Oh currently has:
      UCI:      KONAMIYGDB2025JUSH#EN040en
      SourceID: 80181649
      Image:    KONAMI2025JUSH#80181649en.jpg
    """
    if not isinstance(row, dict):
        return ""

    parsed = _split_source_registry_uci(registry_id)
    if not parsed:
        return ""

    source_id = _case_insensitive_value(
        row,
        "SourceID",
        "source_id",
        "sourceId",
        "source id",
        "id",
        "ID",
        "konami_id",
        "KonamiID",
        "konami id",
        "card_id",
        "CardID",
        "card id",
    )
    source_id = str(source_id or "").strip()
    if not source_id:
        return ""

    return parsed["publisher"] + parsed["rest"] + "#" + source_id + parsed["language"] + ".jpg"


def _source_registry_source_id_old_no_year_filename(registry_id, row=None):
    """Return transition source-id filename without source type and without year."""
    if not isinstance(row, dict):
        return ""

    parsed = _split_source_registry_uci(registry_id)
    if not parsed:
        return ""

    source_id = _case_insensitive_value(
        row,
        "SourceID",
        "source_id",
        "sourceId",
        "source id",
        "id",
        "ID",
        "konami_id",
        "KonamiID",
        "konami id",
        "card_id",
        "CardID",
        "card id",
    )
    source_id = str(source_id or "").strip()
    if not source_id:
        return ""

    rest = parsed["rest"]
    if len(rest) >= 5 and rest[:4].isdigit():
        return parsed["publisher"] + rest[4:] + "#" + source_id + parsed["language"] + ".jpg"

    return ""


def _candidate_filenames_for_row(registry_id, filename, row=None):
    candidates = []

    def add(value):
        value = str(value or "").strip()
        if not value:
            return
        if not value.lower().endswith(IMAGE_EXTENSIONS):
            value = value + ".jpg"
        if value not in candidates:
            candidates.append(value)

    add(filename)
    add(f"{registry_id}.jpg" if registry_id else "")

    # Current source registry UCI -> local cache filename with printed collector number.
    # KONAMIYGDB2025JUSH#EN040en -> KONAMI2025JUSH#EN040en.jpg
    add(_source_registry_no_type_filename(registry_id))

    # Yu-Gi-Oh local image cache uses source/card id after #.
    # KONAMIYGDB2025JUSH#EN040en + SourceID 80181649
    # -> KONAMI2025JUSH#80181649en.jpg
    add(_source_registry_source_id_filename(registry_id, row if isinstance(row, dict) else None))

    # Older transition cache shapes.
    add(_source_registry_old_no_year_filename(registry_id))
    add(_source_registry_no_type_no_year_filename(registry_id))
    add(_source_registry_source_id_old_no_year_filename(registry_id, row if isinstance(row, dict) else None))

    if isinstance(row, dict):
        source_id = _case_insensitive_value(
            row,
            "SourceID",
            "source_id",
            "sourceId",
            "source id",
            "id",
            "ID",
            "konami_id",
            "KonamiID",
            "konami id",
            "card_id",
            "CardID",
            "card id",
        )
        add(source_id)

        card_file = _case_insensitive_value(
            row,
            "Card File Name",
            "CardFileName",
            "card_file_name",
            "registry_image_filename",
            "image_filename",
            "FileName",
        )
        add(card_file)

    return candidates


def _read_cards_csv_rows(path):
    rows = []
    if not os.path.exists(path):
        print(f"Card image signatures skipped: missing Cards.csv at {path}")
        return rows

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        headerish = sample.splitlines()[0].lower() if sample.splitlines() else ""
        if "uci" in headerish and ("cardfilename" in headerish or "card_file" in headerish or "name" in headerish):
            reader = csv.DictReader(f)
            for row in reader:
                registry_id = _case_insensitive_value(row, "UCI", "uci", "registry_id", "RegistryID")
                if registry_id:
                    rows.append(row)
            return rows

        # Legacy positional fallback used by the original WIZCST writer.
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 2:
                continue
            first = row[0].strip()
            if not first or first.lower() in ("id", "registry_id", "uci", "uci_string"):
                continue
            rows.append(row)
    return rows


def _signature_record_for_row(row, local_image_index, existing_records):
    if isinstance(row, dict):
        registry_id = unquote(_case_insensitive_value(row, "UCI", "uci", "registry_id", "RegistryID"))
        name = unquote(_case_insensitive_value(row, "Name", "Card Name", "card_name", "CardName"))
        type_line = unquote(_case_insensitive_value(row, "CardType", "Card Type", "type_line", "TypeLine", "FrameType"))
        set_name = unquote(_case_insensitive_value(row, "SetName", "Set Name", "set_name", "Set"))
        image_url = unquote(_case_insensitive_value(row, "ImageURL", "Image URL", "Image URI", "image_url", "image_uri", "LargeImageURL", "card_uri"))
        filename = unquote(_case_insensitive_value(row, "Card File Name", "CardFileName", "card_file_name", "registry_image_filename", "image_filename", "FileName")) or f"{registry_id}.jpg"
        art_crop_url = unquote(_case_insensitive_value(row, "CroppedImageURL", "Cropped Image URL", "Cropped Image URI", "art_crop_url", "image_url_cropped", "SmallImageURL"))
        registry_avg_rgb = unquote(_case_insensitive_value(row, "Registry Avg RGB", "RegistryAverageRGB", "registry_avg_rgb"))
    else:
        registry_id = unquote(row[0].strip())
        name = unquote(row[1].strip()) if len(row) > 1 else ""
        type_line = unquote(row[2].strip()) if len(row) > 2 else ""
        set_name = unquote(row[3].strip()) if len(row) > 3 else ""
        image_url = unquote(row[4].strip()) if len(row) > 4 else ""
        filename = unquote(row[5].strip()) if len(row) > 5 and row[5].strip() else f"{registry_id}.jpg"
        art_crop_url = unquote(row[6].strip()) if len(row) > 6 else ""
        registry_avg_rgb = unquote(row[7].strip()) if len(row) > 7 else ""

    image_path = None
    candidates = _candidate_filenames_for_row(registry_id, filename, row if isinstance(row, dict) else None)
    for candidate in candidates:
        image_path = local_image_index.get(candidate) or local_image_index.get(candidate.lower()) or local_image_index.get(os.path.splitext(candidate)[0]) or local_image_index.get(os.path.splitext(candidate)[0].lower())
        if image_path is not None:
            filename = candidate
            break

    base_record = {
        "registry_id": registry_id,
        "filename": filename,
        "name": name,
        "type_line": type_line,
        "set_name": set_name,
        "image_url": image_url,
        "art_crop_url": art_crop_url,
        "registry_avg_rgb": registry_avg_rgb,
        "local_path": image_path or "",
        "filename_candidates": candidates,
        "status": "missing" if not image_path else "ok",
    }

    if not image_path or not os.path.exists(image_path):
        return base_record

    stat = os.stat(image_path)
    file_size = int(stat.st_size)
    mtime = int(stat.st_mtime)

    existing = existing_records.get(registry_id) or existing_records.get(filename)
    if existing and existing.get("file_size") == file_size and existing.get("mtime") == mtime:
        reused = dict(existing)
        reused.update(base_record)
        reused["file_size"] = file_size
        reused["mtime"] = mtime
        reused["status"] = "ok"
        return reused

    signature = _pil_signature(image_path)
    base_record.update(signature)
    base_record["file_size"] = file_size
    base_record["mtime"] = mtime
    base_record["sha1"] = _file_sha1(image_path)
    base_record["status"] = "ok"
    return base_record


def write_image_signatures_for_publisher(publisher, label=None):
    """Generate CardImageSignatures.jsonl for any publisher using Cards.csv.

    This is shared by WIZCST, POKEMN, and KONAMI. It indexes images recursively,
    so it supports both RawImages/<publisher>/Full/<year>/<file> and the newer
    RawImages/<publisher>/Full/<year>/<set>/<file> layout.
    """
    label = label or publisher
    output_dir = os.path.join(REGISTRY_ROOT, publisher)
    os.makedirs(output_dir, exist_ok=True)

    cards_csv_path = os.path.join(output_dir, "Cards.csv")
    signatures_path = os.path.join(output_dir, "CardImageSignatures.jsonl")
    temporary_path = signatures_path + ".tmp"

    full_images_root = os.path.join(RAW_IMAGES_ROOT, publisher, "Full")
    print(f"Indexing local {label} card images under {full_images_root}")
    local_image_index = _index_local_image_files(full_images_root)
    print(f"Found {len(set(local_image_index.values()))} local {label} image file(s)")
    print(f"Indexed {len(local_image_index)} local {label} image lookup key(s)")

    rows = _read_cards_csv_rows(cards_csv_path)
    existing = _load_existing_signature_records(signatures_path)

    written = 0
    ok = 0
    missing = 0
    first_missing_examples = []
    with open(temporary_path, "w", encoding="utf-8") as out:
        for row in rows:
            record = _signature_record_for_row(row, local_image_index, existing)
            if record.get("status") == "ok":
                ok += 1
            else:
                missing += 1
                if len(first_missing_examples) < 5:
                    first_missing_examples.append({
                        "registry_id": record.get("registry_id", ""),
                        "name": record.get("name", ""),
                        "filename_candidates": record.get("filename_candidates", [])[:8],
                    })
            out.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            written += 1
            if written and written % 5000 == 0:
                print(f"{label} image signatures: processed={written} ok={ok} missing={missing}")

    os.replace(temporary_path, signatures_path)
    print(f"Wrote {label} image signatures: {signatures_path} records={written} ok={ok} missing={missing}")
    if first_missing_examples:
        print(f"{label} first missing image examples:")
        for example in first_missing_examples:
            print(json.dumps(example, ensure_ascii=False, sort_keys=True))
    return written
