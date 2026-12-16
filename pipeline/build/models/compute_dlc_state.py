#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

# Direct CLI invocation must still import the canonical storage authority.
_CINTERFORGE_SERVER_ROOT = Path(__file__).resolve().parents[4] / "CinterForgeServer"
if str(_CINTERFORGE_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(_CINTERFORGE_SERVER_ROOT))

from cf.io.CinterIO import cinterforgeBuildsRootPath

EXCLUDED_TOP_LEVEL = {
    ".cloudflare_cache",
}
EXCLUDED_NAMES = {
    "_download_report.json",
    "_onnx_bake_plan.json",
    "_onnx_bake_results.json",
    "cinterforge_dlcs.json",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_file_signature(path: Path) -> str:
    """Return a content-derived signature without hashing entire multi-GB model files."""
    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    h.update(b"\0")
    sample = 1024 * 1024
    with path.open("rb") as f:
        if size <= sample * 3:
            for chunk in iter(lambda: f.read(sample), b""):
                h.update(chunk)
        else:
            h.update(f.read(sample))
            f.seek(max(0, (size // 2) - (sample // 2)))
            h.update(f.read(sample))
            f.seek(max(0, size - sample))
            h.update(f.read(sample))
    return h.hexdigest()


VOLATILE_JSON_KEYS = {
    "generated_at",
    "generated_at_unix",
    "generated_at_utc",
    "updated_at",
    "updated_at_unix",
    "updated_at_utc",
}


def _canonical_json_value(value):
    if isinstance(value, dict):
        return {
            key: _canonical_json_value(item)
            for key, item in sorted(value.items())
            if key not in VOLATILE_JSON_KEYS
        }
    if isinstance(value, list):
        return [_canonical_json_value(item) for item in value]
    return value


def content_digest(path: Path) -> tuple[int, str]:
    if path.suffix.lower() == ".json":
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            canonical = json.dumps(
                _canonical_json_value(value),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            return len(canonical), hashlib.sha256(canonical).hexdigest()
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass
    return path.stat().st_size, sha256_file(path)


def add_file_content(h: "hashlib._Hash", label: str, path: Path) -> None:
    h.update(label.encode("utf-8"))
    h.update(b"\0")
    if not path.is_file():
        h.update(b"missing\0")
        return
    size, digest = content_digest(path)
    h.update(str(size).encode("ascii"))
    h.update(b"\0")
    h.update(digest.encode("ascii"))
    h.update(b"\0")


def iter_model_files(model_root: Path):
    if not model_root.is_dir():
        return
    for path in sorted(model_root.rglob("*"), key=lambda p: p.as_posix().lower()):
        if not path.is_file():
            continue
        try:
            rel = path.relative_to(model_root)
        except ValueError:
            continue
        if not rel.parts or any(part.startswith(".") or part in {"__MACOSX", "Thumbs.db"} for part in rel.parts):
            continue
        if rel.parts[0] in EXCLUDED_TOP_LEVEL:
            continue
        if rel.parts[0].startswith("CinterForge - "):
            # Pack payload cards are downstream products, not DLC source state.
            continue
        if path.name in EXCLUDED_NAMES:
            continue
        yield path, rel


def compute(repo_root: Path) -> dict[str, object]:
    script_root = repo_root / "CinterForgeServer" / "cf" / "build_cinterforge"
    model_root = cinterforgeBuildsRootPath(repo_root) / "Packs" / "Built"
    h = hashlib.sha256()

    # Hash only authored DLC inputs plus the actual model payload tree. Generated
    # manifests are downstream summaries of those inputs. Including them here made
    # a clean DLC pass dirty itself whenever a manifest was rewritten, even when
    # the spreadsheet and model bytes were unchanged.
    content_inputs = sorted((script_root / "input").glob("CinterForge DLCs - *.csv"))
    for path in content_inputs:
        add_file_content(h, f"dlc_csv:{path.name}", path)

    file_count = 0
    total_bytes = 0
    for path, rel in iter_model_files(model_root) or []:
        st = path.stat()
        h.update(rel.as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(str(st.st_size).encode("ascii"))
        h.update(b"\0")
        h.update(stable_file_signature(path).encode("ascii"))
        h.update(b"\0")
        file_count += 1
        total_bytes += st.st_size

    return {
        "schema": "cinterforge.dlc.state.v3",
        "digest": h.hexdigest(),
        "model_files": file_count,
        "model_bytes": total_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()

    state = compute(Path(args.repo_root).resolve())
    text = json.dumps(state, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    else:
        print(state["digest"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
