#!/usr/bin/env python3
from __future__ import annotations

import ast
import io
import tarfile
from pathlib import Path


def _server_root() -> Path:
    return Path(__file__).resolve().parents[3]


def test_no_tarfile_filter_keyword_requires_python_312():
    offenders = []
    for path in _server_root().rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (UnicodeDecodeError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in {"extract", "extractall"}:
                continue
            if any(keyword.arg == "filter" for keyword in node.keywords):
                offenders.append(f"{path}:{node.lineno}")
    assert not offenders, "Python 3.12-only tarfile filter keyword found: " + ", ".join(offenders)


def test_story_pack_safe_extractor_rejects_parent_escape(tmp_path):
    from cf.build_cinterforge.interactiveFiction.build_if_story_pack_bundle import _extract_tar_data_compatible

    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as tf:
        info = tarfile.TarInfo("../escape.txt")
        data = b"bad"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    payload.seek(0)
    with tarfile.open(fileobj=payload, mode="r:gz") as tf:
        try:
            _extract_tar_data_compatible(tf, tmp_path)
        except RuntimeError as exc:
            assert "unsafe path" in str(exc) or "escapes destination" in str(exc)
        else:
            raise AssertionError("unsafe tar path was accepted")
