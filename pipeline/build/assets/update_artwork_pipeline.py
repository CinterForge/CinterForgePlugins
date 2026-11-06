#!/usr/bin/env python3
"""Backend orchestrator for CinterForge Update Artwork.

The browser remains only the artwork renderer. This command consumes already-generated
Registry/RAG/template inputs, computes downstream artwork dirtiness, finalizes Pack
payloads, and writes the final report. Source acquisition and RAG generation belong
exclusively to the explicit update-data/update-rags flows.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Source-checkout tools share the filesystem authority in CinterFileIO.
_CINTERFORGE_SOURCE_ROOT = Path(__file__).resolve().parents[4]
_SERVER_ROOT = _CINTERFORGE_SOURCE_ROOT / "CinterForgeServer"
if str(_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVER_ROOT))
from cf.io.CinterFileIO import cinterforgeBuildsRootPath

# Allow this script to be executed directly while importing shared build_cinterforge modules.
_BUILD_CINTERFORGE_ROOT = Path(__file__).resolve().parent.parent
if str(_BUILD_CINTERFORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUILD_CINTERFORGE_ROOT))

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def run(command: list[str], cwd: Path) -> dict[str, Any]:
    print(f"[update_artwork] run: {' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    if completed.stdout:
        print(completed.stdout, end="" if completed.stdout.endswith("\n") else "\n", flush=True)
    if completed.stderr:
        print(completed.stderr, end="" if completed.stderr.endswith("\n") else "\n", file=sys.stderr, flush=True)
    return {
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "command": command,
        "stdout": completed.stdout[-8000:],
        "stderr": completed.stderr[-8000:],
    }




def merge_dirty_target_selections(previous_path: Path, current_path: Path) -> None:
    """Preserve producer dirtiness until Update Artwork successfully consumes it.

    ``update-data`` commits the new aggregate asset input state after rebuilding
    generated templates and Pack payloads, but its ``dirty_targets.json`` is the
    handoff telling the browser renderer which visual masters still need work.
    Update Artwork preflight must not erase that handoff merely because current
    inputs now match the committed aggregate state.
    """
    try:
        previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.is_file() else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        previous = {}
    try:
        current = json.loads(current_path.read_text(encoding="utf-8")) if current_path.is_file() else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        current = {}
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return

    for key in ("dirty_templates", "selected_mod_stems", "selected_pack_stems"):
        merged = {str(value) for value in (previous.get(key) or []) if str(value)}
        merged.update(str(value) for value in (current.get(key) or []) if str(value))
        current[key] = sorted(merged)

    for key in ("registry_changed", "dlc_changed", "pack_definitions_changed", "generator_changed"):
        current[key] = bool(previous.get(key)) or bool(current.get(key))

    merged_items = {}
    for source in (previous.get("items"), current.get("items")):
        if isinstance(source, dict):
            merged_items.update(source)
    current["items"] = merged_items
    current_path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "[update_artwork] preserved pending dirty targets "
        f"templates={len(current.get('dirty_templates') or [])} "
        f"mods={len(current.get('selected_mod_stems') or [])} "
        f"packs={len(current.get('selected_pack_stems') or [])}",
        flush=True,
    )

def main(argv: list[str] | None = None) -> int:
    script_dir = Path(__file__).resolve().parent.parent
    default_repo = script_dir.parents[2]
    parser = argparse.ArgumentParser(description="Run the backend Update Artwork build pipeline.")
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument("--cinter-root", type=Path)
    parser.add_argument("--phase", choices=("prepare", "finalize", "all"), default="all")
    parser.add_argument("--dirty-items-file", type=Path, help="Pending Update Artwork fingerprint file; finalize only the listed dirty MOD/Pack items")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.expanduser().resolve()
    cinter_root = (args.cinter_root or repo_root.parent).expanduser().resolve()
    python = sys.executable
    steps: list[dict[str, Any]] = []

    asset_state_dir = cinterforgeBuildsRootPath(repo_root) / "Intermediates" / "Dirty" / "Assets"
    asset_current = asset_state_dir / "current_inputs.json"
    asset_applied = asset_state_dir / "applied_inputs.json"
    asset_selection = asset_state_dir / "dirty_targets.json"
    artwork_required = asset_state_dir / "artwork_required.json"

    if args.phase in {"prepare", "all"}:
        # A maintainer Update Data pass can change Registry/RAG/template inputs,
        # but those changes have not been materialized into generated templates
        # and Pack payloads until Update Assets runs.  Update Artwork must never
        # advance applied_inputs.json across that gap: doing so would acknowledge
        # the new RAG/input fingerprint without actually rebuilding the asset that
        # embeds it, causing the following Update Assets pass to see a false clean
        # state.  Require the explicit Update Assets handoff before rendering.
        if artwork_required.is_file():
            try:
                required_payload = json.loads(artwork_required.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(
                    f"Update Artwork cannot read maintainer handoff marker {artwork_required}: {exc}"
                ) from exc
            required_reason = str(required_payload.get("reason") or "").strip() if isinstance(required_payload, dict) else ""
            if required_reason.startswith("--update-data"):
                raise RuntimeError(
                    "Update Artwork requires Update Assets first: Update Data changed producer inputs, "
                    "but those RAG/Registry/template changes have not yet been materialized into generated "
                    "templates and Pack payloads. Run Update Assets, then Update Artwork. "
                    f"Pending handoff: {required_reason}"
                )

        # Update Artwork consumes the generated asset state produced by
        # Update Assets.  Planning must not run generate_build_assets again:
        # doing so turns /automation/plan into a second asset build, can rewrite
        # Pack intermediates while the browser is trying to plan renders, and
        # makes the HTTP request take as long as full Pack generation.
        #
        # Prepare is deliberately read/selection-only with respect to generated
        # artwork inputs: snapshot the current generated state, compare it with
        # the last successfully applied artwork state, and preserve any dirty
        # targets handed off by Update Assets.
        state_tool = script_dir / "assets/compute_asset_input_state.py"
        selector = script_dir / "assets/select_dirty_asset_targets.py"
        steps.append(run([
            python, str(state_tool), "--repo-root", str(repo_root), "--output", str(asset_current),
        ], repo_root))
        if not steps[-1]["ok"]:
            return finish(repo_root, args.phase, steps)

        prior_selection = asset_state_dir / "dirty_targets.before_update_artwork.json"
        if asset_selection.is_file():
            shutil.copy2(asset_selection, prior_selection)
        steps.append(run([
            python, str(selector), "--repo-root", str(repo_root),
            "--current", str(asset_current), "--applied", str(asset_applied),
            "--output", str(asset_selection),
        ], repo_root))
        if not steps[-1]["ok"]:
            return finish(repo_root, args.phase, steps)
        merge_dirty_target_selections(prior_selection, asset_selection)
        try:
            prior_selection.unlink()
        except FileNotFoundError:
            pass

        print(
            "[update_artwork] prepare complete; generated assets were not rebuilt. "
            "Update Assets owns source/template generation; Update Artwork owns browser rendering and final packaging.",
            flush=True,
        )

    if args.phase in {"finalize", "all"}:
        generator = script_dir / "assets/generate_build_assets.py"
        steps.append(run([
            python, str(generator), "--repo-root", str(repo_root), "--cinter-root", str(cinter_root),
            "--skip-examples", "--skip-rags", "--mode", "app-finalize",
            "--write-pack-archives", "--stage-pack-payload-cards",
            *(["--dirty-items-file", str(args.dirty_items_file.expanduser().resolve())] if args.dirty_items_file else []),
        ], repo_root))
        if steps[-1]["ok"]:
            state_tool = script_dir / "assets/compute_asset_input_state.py"
            steps.append(run([
                python, str(state_tool), "--repo-root", str(repo_root), "--output", str(asset_current),
            ], repo_root))
            if steps[-1]["ok"]:
                asset_applied.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(asset_current, asset_applied)
                # Only a successful Update Artwork finalize may clear the
                # maintainer-update dirty marker used by product publish.
                artwork_required = asset_state_dir / "artwork_required.json"
                try:
                    artwork_required.unlink()
                except FileNotFoundError:
                    pass
                try:
                    asset_selection.unlink()
                except FileNotFoundError:
                    pass
                print(f"[update_artwork] recorded successful asset input state: {asset_applied}", flush=True)
                print(f"[update_artwork] consumed pending dirty target selection: {asset_selection}", flush=True)

    return finish(repo_root, args.phase, steps)


def finish(repo_root: Path, phase: str, steps: list[dict[str, Any]]) -> int:
    ok = all(bool(step.get("ok")) for step in steps)
    report = {
        "schema": "cinterforge.update_artwork.pipeline.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "ok": ok,
        "steps": steps,
    }
    path = cinterforgeBuildsRootPath(repo_root) / "Intermediates" / "Reports" / "UpdateArtwork" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": ok, "report": str(path), "phase": phase}, indent=2), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
