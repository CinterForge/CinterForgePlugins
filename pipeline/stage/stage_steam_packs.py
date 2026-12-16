#!/usr/bin/env python3
"""Developer-only Pack staging. Runtime must never call this script.

prepare: copy generated full-payload Pack cards to Builds/Packs/Staged.
install: copy final Pack cards into the native CinterForge/PlugIns/Packs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

APP_ID = "4032160"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def application_install():
    server = Path(__file__).resolve().parents[3] / 'CinterForgeServer'
    sys.path.insert(0, str(server))
    from cf.io.CinterIO import application_root
    return application_root(create=True)


def cards_in_final(root):
    cards = sorted(root.rglob("*.jpg")) if root.is_dir() else []
    if not cards:
        raise RuntimeError(f"No final Pack cards in {root}")
    for card in cards:
        if card.stat().st_size < 4 or card.open("rb").read(3) != b"\xff\xd8\xff":
            raise RuntimeError(f"Invalid Pack JPEG: {card}")
    return cards


def copy_verified(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and sha256(source) == sha256(target):
        return False
    tmp = target.with_name(target.name + ".stage-tmp")
    try:
        shutil.copy2(source, tmp)
        if sha256(source) != sha256(tmp):
            raise RuntimeError(f"Pack copy checksum mismatch: {source} -> {tmp}")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prepare", "install"))
    ap.add_argument("--builds-root", type=Path, required=True)
    args = ap.parse_args()
    builds = args.builds_root.resolve()
    final = builds / "Packs/Staged"
    if args.mode == "prepare":
        manifest = builds / "Packs/Manifest/pack_dlc_manifest.json"
        if not manifest.is_file():
            raise RuntimeError(f"Pack generation manifest missing: {manifest}")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        entries = data.get("packs") or data.get("entries")
        if not isinstance(entries, list) or not entries:
            raise RuntimeError(f"No Pack entries in {manifest}; keys={list(data)}")
        sources = []
        identities = set()
        for entry in entries:
            identity = str(entry.get("content_id") or "")
            if not re.fullmatch(r"PACK-[A-Za-z0-9][A-Za-z0-9_-]*", identity) or identity.casefold() in identities:
                raise RuntimeError(f"Missing or duplicate Pack content ID: {identity!r}")
            identities.add(identity.casefold())
            payloads = entry.get("payload_cards", [])
            if not isinstance(payloads, list) or len(payloads) != 1:
                raise RuntimeError(f"{identity}: expected exactly one generated Pack payload Card")
            for item in payloads:
                path = str(item)
                if path.startswith("repo:Builds/"):
                    source = builds / path[len("repo:Builds/"):]
                else:
                    source = Path(path)
                    if not source.is_absolute():
                        source = builds / path.removeprefix("Builds/")
                if (not source.resolve().is_relative_to(builds.resolve())
                        or source.name != f"{identity}.jpg" or not source.is_file()):
                    raise RuntimeError(f"{identity}: invalid or missing generated Pack payload: {source}")
                with source.open("rb") as stream:
                    if stream.read(3) != b"\xff\xd8\xff":
                        raise RuntimeError(f"{identity}: generated payload is not JPEG: {source}")
                sources.append(source)
        if not sources:
            raise RuntimeError("No Pack payload cards generated. Do not use --skip-pack-payload-cards.")
        names = [p.name.casefold() for p in sources]
        if len(set(names)) != len(names):
            raise RuntimeError("Duplicate Pack payload filenames; refusing ambiguous flat DLC/Packs layout")
        final.mkdir(parents=True, exist_ok=True)
        expected = {source.name for source in sources}
        for stale in final.glob("*.jpg"):
            if stale.name not in expected:
                stale.unlink()
                print(f"[packs] removed obsolete generated product: {stale}")
        for source in sources:
            copy_verified(source, final / source.name)
        print(f"[packs] prepared {len(sources)} final Pack cards: {final}")
    else:
        installed = application_install() / "PlugIns/Packs"
        cards = cards_in_final(final)
        changed = sum(copy_verified(card, installed / card.relative_to(final)) for card in cards)
        for card in cards:
            if sha256(card) != sha256(installed / card.relative_to(final)):
                raise RuntimeError(f"Installed Pack verification failed: {card}")
        print(f"[packs] installed={len(cards)} changed={changed} verified={len(cards)} destination={installed}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"[packs][FATAL] {error}", file=sys.stderr)
        sys.exit(1)
