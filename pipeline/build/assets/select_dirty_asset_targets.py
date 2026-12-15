#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

# Allow this script to be executed directly while importing shared build_cinterforge modules.
_BUILD_CINTERFORGE_ROOT = Path(__file__).resolve().parent.parent
if str(_BUILD_CINTERFORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUILD_CINTERFORGE_ROOT))

import argparse
import json
from pathlib import Path
from typing import Any

from assets.generate_build_assets import (
    _discovered_pack_specs,
    _discovered_model_mods,
    build_packs_root,
    _template_id_from_template_path,
    _unique_output_path,
    build_mods_intermediates_root,
    build_mods_root,
)


def load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding='utf-8'))
    return value if isinstance(value, dict) else {}


def pack_rows(repo_root: Path) -> list[dict[str, Any]]:
    """Use the same enabled product definitions and child ownership as Build."""
    return [
        {"stem": spec["content_id"],
         "cards": set(spec["cards"]) | {spec["template"]},
         "card_path": build_packs_root(repo_root) / f"{spec['content_id']}.jpg"}
        for spec in _discovered_pack_specs(repo_root) if not spec["unavailable_reason"]
    ]


def pack_card_matches_dirty_template(card_id: str, dirty_templates: set[str]) -> bool:
    """Return whether one Pack card identity is owned by a dirty template.

    Most Pack card IDs equal their authored template ID. Source routing is a
    deliberate family: one authored SVG such as ``SOURCE-Timestamp`` supplies
    runtime/source identities such as ``SOURCE-Timestamp-Image`` and
    ``SOURCE-Timestamp-3D``. A change to the family SVG must therefore dirty a
    Pack containing any of those routed identities.
    """
    card = str(card_id or '').strip()
    if not card:
        return False
    if card in dirty_templates:
        return True
    return any(
        template.upper().startswith('SOURCE-') and card.startswith(template + '-')
        for template in dirty_templates
    )


def mod_targets(repo_root: Path) -> list[dict[str, Any]]:
    """Resolve model installer faces from the same source as Build."""
    assigned, _catalog = _discovered_model_mods(repo_root)

    mods_root = build_mods_root(repo_root)
    intermediates_root = build_mods_intermediates_root(repo_root)
    used_names: set[str] = set()
    result: list[dict[str, Any]] = []
    for index, (item, svg) in enumerate(assigned, start=1):
        display_name = str(item.get('name') or item.get('id') or f'MOD {index}').strip()
        suffix = str(item.get('_mod_template_output_suffix') or '').strip()
        card_stem = f'{display_name} - {suffix}' if suffix else display_name
        card_path = _unique_output_path(mods_root, card_stem, '.jpg', used_names)
        result.append({
            'stem': card_path.stem,
            'template_id': _template_id_from_template_path(svg),
            'card_path': card_path,
            'json_path': intermediates_root / f'{card_path.stem}.json',
        })
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description='Resolve changed asset inputs to exact template/MOD/Pack build targets.')
    ap.add_argument('--repo-root', type=Path, required=True)
    ap.add_argument('--current', type=Path, required=True)
    ap.add_argument('--applied', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--exclude-template', action='append', default=[], help='Template ID to exclude from this asset-consumer rebuild (repeatable)')
    ap.add_argument('--force-all', action='store_true', help='Select every current template/MOD/Pack target (used for an explicit update-assets handoff)')
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    current = load(args.current.resolve())
    applied = load(args.applied.resolve())
    cc = current.get('components') if isinstance(current.get('components'), dict) else {}
    ac = applied.get('components') if isinstance(applied.get('components'), dict) else {}

    current_templates = cc.get('templates') if isinstance(cc.get('templates'), dict) else {}
    applied_templates = ac.get('templates') if isinstance(ac.get('templates'), dict) else {}
    excluded_templates = {str(value).strip() for value in args.exclude_template if str(value).strip()}
    # Retired template identities are historical applied-state entries, not
    # artwork jobs. Only a currently authored SVG can be rendered. Report
    # retired IDs separately so migration remains visible without trying to
    # rebuild nonexistent legacy templates.
    retired_templates = sorted(
        name for name in applied_templates
        if name not in current_templates and name not in excluded_templates
    )
    if args.force_all:
        dirty_templates = {name for name in current_templates if name not in excluded_templates}
    else:
        dirty_templates = {
            name for name in current_templates
            if current_templates.get(name) != applied_templates.get(name)
            and name not in excluded_templates
        }
    current_assistant_rags = cc.get('assistant_rags') if isinstance(cc.get('assistant_rags'), dict) else {}
    applied_assistant_rags = ac.get('assistant_rags') if isinstance(ac.get('assistant_rags'), dict) else {}
    retired_rag_templates = sorted(
        name for name in applied_assistant_rags
        if (name not in current_assistant_rags or name not in current_templates)
        and name not in excluded_templates
    )
    # Old conversation plugin IDs may outlive their SVG faces. A RAG change
    # can select only a currently authored template, never a retired identity.
    dirty_templates.update(
        name for name in current_assistant_rags
        if name in current_templates
        and current_assistant_rags.get(name) != applied_assistant_rags.get(name)
        and name not in excluded_templates
    )

    current_registry_digest = cc.get('registry_manifest_digest')
    applied_registry_digest = ac.get('registry_manifest_digest')
    if current_registry_digest is not None and applied_registry_digest is not None:
        registry_changed = current_registry_digest != applied_registry_digest
    elif current_registry_digest is not None and applied_registry_digest is None:
        # State-format migration: the previous successful asset build already used
        # the current registry outputs.  Establish the stable digest without forcing
        # all UCREG templates dirty once merely because the state schema improved.
        registry_changed = False
    else:
        registry_changed = cc.get('registry') != ac.get('registry')
    dlc_changed = cc.get('dlc') != ac.get('dlc')
    definitions_changed = cc.get('pack_definitions') != ac.get('pack_definitions')
    generator_changed = cc.get('generator') != ac.get('generator')

    # Registry data is embedded by the publisher-specific UCREG templates.
    if registry_changed:
        dirty_templates.update(name for name in current_templates if name.startswith('UCREG-'))

    rows = pack_rows(repo_root)
    selected_packs: set[str] = set()
    # Build is the only producer. Catalog or generator changes invalidate
    # current products; ordinary template edits fan out by ownership.
    if args.force_all or definitions_changed or generator_changed or not ac:
        selected_packs.update(row['stem'] for row in rows)
    else:
        for row in rows:
            if not row['card_path'].is_file() or any(pack_card_matches_dirty_template(card_id, dirty_templates) for card_id in row['cards']):
                selected_packs.add(row['stem'])

    resolved_mods = mod_targets(repo_root)
    selected_mods: set[str] = set()
    if args.force_all or dlc_changed or definitions_changed or generator_changed or not ac:
        selected_mods.update(target['stem'] for target in resolved_mods)
    else:
        for target in resolved_mods:
            if target['template_id'] in dirty_templates:
                selected_mods.add(target['stem'])
                continue
            if not target['card_path'].is_file() or not target['json_path'].is_file():
                selected_mods.add(target['stem'])

    if dlc_changed:
        # A changed model can affect any Pack that contains a MOD/model card.
        # Until row-level DLC fingerprints are available, this is deliberately
        # conservative only for a real DLC change—not for unrelated RAG/template changes.
        selected_packs.update(row['stem'] for row in rows)

    items: dict[str, Any] = {}
    for target in resolved_mods:
        if target['stem'] in selected_mods:
            items[f"mod:{target['stem']}"] = {'item': {'target_card_path': f"repo:{target['card_path'].relative_to(repo_root).as_posix()}"}}
    for row in rows:
        if row['stem'] in selected_packs:
            items[f"pack:{row['stem']}"] = {'item': {'target_card_path': f"repo:{row['card_path'].relative_to(repo_root).as_posix()}"}}

    payload = {
        'schema': 'cinterforge.asset.dirty_targets.v1',
        'dirty_templates': sorted(dirty_templates),
        'retired_templates': retired_templates,
        'retired_rag_templates': retired_rag_templates,
        'excluded_templates': sorted(excluded_templates),
        'registry_changed': registry_changed,
        'dlc_changed': dlc_changed,
        'pack_definitions_changed': definitions_changed,
        'generator_changed': generator_changed,
        'selected_mod_stems': sorted(selected_mods),
        'selected_pack_stems': sorted(selected_packs),
        'items': items,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(payload))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
