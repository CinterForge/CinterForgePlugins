#!/usr/bin/env python3
"""Acquire a deterministic Hugging Face dataset subset with Git + Git-Xet.

This is intended for repositories with thousands of Xet-backed files where
snapshot_download's per-file Hub/Xet token traffic can trigger anonymous API
rate limits.  The helper keeps all support binaries/configuration under
Builds/MaintainerTools and never requires a user-global git-xet/git-lfs install.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

SCHEMA = "cinterforge.huggingface-git-subset.v2"
GIT_XET_VERSION = "0.2.1"
GIT_LFS_VERSION = "3.7.1"


def _download(url: str, target: Path) -> None:
    print(f"[huggingface-git] downloading tool: {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "CinterForge-Setup/1.0"})
    with urllib.request.urlopen(req, timeout=180) as response, target.open("wb") as out:
        shutil.copyfileobj(response, out)


def _platform_assets() -> tuple[str, str]:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "darwin":
        arch = "aarch64" if machine in {"arm64", "aarch64"} else "x86_64"
        lfs_arch = "arm64" if arch == "aarch64" else "amd64"
        return (
            f"https://github.com/huggingface/xet-core/releases/download/git-xet-v{GIT_XET_VERSION}/git-xet-macos-{arch}.zip",
            f"https://github.com/git-lfs/git-lfs/releases/download/v{GIT_LFS_VERSION}/git-lfs-darwin-{lfs_arch}-v{GIT_LFS_VERSION}.zip",
        )
    if system == "windows":
        if machine not in {"amd64", "x86_64"}:
            raise RuntimeError(f"unsupported Windows architecture for Git/Xet bootstrap: {machine}")
        return (
            f"https://github.com/huggingface/xet-core/releases/download/git-xet-v{GIT_XET_VERSION}/git-xet-windows-x86_64.zip",
            f"https://github.com/git-lfs/git-lfs/releases/download/v{GIT_LFS_VERSION}/git-lfs-windows-amd64-v{GIT_LFS_VERSION}.zip",
        )
    if system == "linux":
        arch = "aarch64" if machine in {"arm64", "aarch64"} else "x86_64"
        lfs_arch = "arm64" if arch == "aarch64" else "amd64"
        return (
            f"https://github.com/huggingface/xet-core/releases/download/git-xet-v{GIT_XET_VERSION}/git-xet-linux-{arch}.zip",
            f"https://github.com/git-lfs/git-lfs/releases/download/v{GIT_LFS_VERSION}/git-lfs-linux-{lfs_arch}-v{GIT_LFS_VERSION}.tar.gz",
        )
    raise RuntimeError(f"unsupported platform for Git/Xet bootstrap: {system}/{machine}")


def _find_binary(root: Path, names: set[str]) -> Path:
    for path in root.rglob("*"):
        if path.is_file() and path.name.lower() in names:
            return path
    raise RuntimeError(f"expected binary {sorted(names)} was not found after extraction")


def _ensure_git_xet_tools(tools_root: Path) -> Path:
    bin_dir = tools_root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = ".exe" if os.name == "nt" else ""
    git_xet = bin_dir / f"git-xet{exe}"
    git_lfs = bin_dir / f"git-lfs{exe}"
    if git_xet.is_file() and git_lfs.is_file():
        return bin_dir

    xet_url, lfs_url = _platform_assets()
    with tempfile.TemporaryDirectory(prefix="cinterforge-git-xet-") as temp_name:
        temp = Path(temp_name)
        xet_archive = temp / "git-xet.zip"
        _download(xet_url, xet_archive)
        with zipfile.ZipFile(xet_archive) as zf:
            zf.extractall(temp / "xet")
        found_xet = _find_binary(temp / "xet", {"git-xet", "git-xet.exe"})
        shutil.copy2(found_xet, git_xet)

        lfs_archive = temp / ("git-lfs.zip" if lfs_url.endswith(".zip") else "git-lfs.tar.gz")
        _download(lfs_url, lfs_archive)
        lfs_extract = temp / "lfs"
        lfs_extract.mkdir()
        if lfs_url.endswith(".zip"):
            with zipfile.ZipFile(lfs_archive) as zf:
                zf.extractall(lfs_extract)
        else:
            with tarfile.open(lfs_archive, "r:gz") as tf:
                tf.extractall(lfs_extract)
        found_lfs = _find_binary(lfs_extract, {"git-lfs", "git-lfs.exe"})
        shutil.copy2(found_lfs, git_lfs)

    if os.name != "nt":
        for path in (git_xet, git_lfs):
            path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"[huggingface-git] portable Git-Xet tools ready: {bin_dir}", flush=True)
    return bin_dir


def _run(cmd: list[str], env: dict[str, str], cwd: Path | None = None) -> None:
    printable = " ".join(cmd)
    print(f"[huggingface-git] run: {printable}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def _rmtree_force(path: Path) -> None:
    """Remove Git worktree metadata even when Windows marks object files read-only."""
    if not path.exists():
        return

    def _onerror(func, failed_path, exc_info):
        try:
            os.chmod(failed_path, stat.S_IWRITE | stat.S_IREAD)
            func(failed_path)
        except Exception:
            raise exc_info[1]

    shutil.rmtree(path, onerror=_onerror)


def _materialized_counts(root: Path) -> tuple[int, int]:
    animations = sum(1 for p in (root / "animation_motion").glob("*.fbx") if p.is_file() and p.stat().st_size > 4096)
    characters = sum(1 for p in (root / "character_refined_glb").glob("*.glb") if p.is_file() and p.stat().st_size > 4096)
    return animations, characters


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--repo-type", default="dataset")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--path", action="append", default=[])
    parser.add_argument("--min-animations", type=int, default=0)
    parser.add_argument("--min-characters", type=int, default=0)
    args = parser.parse_args()

    destination = Path(args.local_dir).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    tools_root = destination.parents[1] / "HuggingFaceGit"
    bin_dir = _ensure_git_xet_tools(tools_root)
    git = shutil.which("git")
    if not git:
        raise SystemExit("[huggingface-git] ERROR: git is required by maintainer setup but was not found on PATH")

    env = os.environ.copy()
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["GIT_CONFIG_GLOBAL"] = str(tools_root / "gitconfig")
    env["GIT_TERMINAL_PROMPT"] = "0"
    token = env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        # Git/Xet can use the same token without requiring a persistent HF login.
        env["HF_TOKEN"] = token

    _run([git, "lfs", "install", "--skip-repo"], env)
    _run([git, "xet", "install", "--concurrency", "3"], env)

    marker = destination / ".cinterforge_source.json"
    if marker.is_file():
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        animations, characters = _materialized_counts(destination)
        if (
            data.get("schema") == SCHEMA
            and data.get("revision") == args.revision
            and animations >= args.min_animations
            and characters >= args.min_characters
        ):
            print(
                f"[huggingface-git] current checkout ready: animations={animations} characters={characters}",
                flush=True,
            )
            return 0

    work = destination.parent / (destination.name + ".gitxet.tmp")
    repo_url = f"https://huggingface.co/{'datasets/' if args.repo_type == 'dataset' else ''}{args.repo_id}"
    try:
        # Older versions of this helper used Git partial clone
        # (`--filter=blob:none`).  Hugging Face/Xet repositories still keep the
        # LFS/Xet pointer blobs in ordinary Git, and asking Git's promisor
        # machinery to lazily fetch those blobs can fail during checkout with
        # errors such as "expected 'packfile'" / "could not fetch ... from
        # promisor remote".  A failed old worktree contains no authoritative
        # product state, so replace that metadata checkout once and continue
        # with a normal shallow clone.  Large media is still *not* downloaded
        # here because LFS smudging is disabled.
        if (work / ".git").is_dir():
            partial = subprocess.run(
                [git, "-C", str(work), "config", "--get", "remote.origin.promisor"],
                env=env, capture_output=True, text=True, check=False,
            )
            partial_filter = subprocess.run(
                [git, "-C", str(work), "config", "--get", "remote.origin.partialclonefilter"],
                env=env, capture_output=True, text=True, check=False,
            )
            if partial.stdout.strip().lower() == "true" or partial_filter.stdout.strip():
                print(
                    "[huggingface-git] replacing legacy partial-clone worktree before retry; "
                    "payload download will remain sparse/resumable",
                    flush=True,
                )
                _rmtree_force(work)

        if not (work / ".git").is_dir():
            if work.exists():
                _rmtree_force(work)
            # Clone the small Git metadata/pointer objects normally.  Do not use
            # `--filter=blob:none`: Git promisor fetching and Git-Xet/LFS are two
            # different lazy-fetch layers, and combining them is the source of
            # the checkout failure seen on clean maintainer machines.  Skip LFS
            # smudging so the actual FBX/GLB payload is still downloaded only by
            # the explicit, sparse `git lfs pull` below.
            clone_env = env.copy()
            clone_env["GIT_LFS_SKIP_SMUDGE"] = "1"
            _run([git, "clone", "--depth", "1", "--no-checkout", repo_url, str(work)], clone_env)
            _run([git, "-C", str(work), "sparse-checkout", "init", "--cone"], env)
        sparse_dirs = [p for p in args.path if "/" not in p.rstrip("/") and "." not in Path(p).name]
        if sparse_dirs:
            _run([git, "-C", str(work), "sparse-checkout", "set", *sparse_dirs], env)
        _run([git, "-C", str(work), "fetch", "--depth", "1", "origin", args.revision], env)

        # Prevent checkout from smudging every LFS/Xet object reachable from the
        # revision. Sparse checkout controls the worktree, but an unrestricted
        # `git lfs pull` ignores that intent and can download the entire dataset.
        checkout_env = env.copy()
        checkout_env["GIT_LFS_SKIP_SMUDGE"] = "1"
        _run([git, "-C", str(work), "checkout", "--force", "--detach", args.revision], checkout_env)

        include_paths = []
        for requested in args.path:
            requested = requested.strip().strip("/")
            if not requested:
                continue
            if "." in Path(requested).name:
                include_paths.append(requested)
            else:
                include_paths.append(requested + "/**")
        if include_paths:
            include_spec = ",".join(include_paths)
            # This is the only payload download step. Restrict LFS/Xet to exactly
            # the media subtrees/metadata requested by setup. Re-running resumes
            # already-present objects in an interrupted worktree.
            _run([git, "-C", str(work), "lfs", "pull", "--include", include_spec, "--exclude", ""], env)


        animations, characters = _materialized_counts(work)
        if animations < args.min_animations or characters < args.min_characters:
            raise RuntimeError(
                f"incomplete Git/Xet checkout: animations={animations}/{args.min_animations} "
                f"characters={characters}/{args.min_characters}"
            )
        (work / ".cinterforge_revision").write_text(args.revision + "\n", encoding="utf-8")
        (work / ".cinterforge_source.json").write_text(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "repo_id": args.repo_id,
                    "repo_type": args.repo_type,
                    "revision": args.revision,
                    "paths": args.path,
                    "animations": animations,
                    "characters": characters,
                    "acquisition": "git_xet_sparse_checkout",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        # The checkout is an acquisition mechanism, not product state. Once the
        # selected payloads are materialized and validated, discard Git/LFS/Xet
        # metadata and object caches. This prevents several GB of duplicate storage
        # from living beside the actual animations/characters.
        git_dir = work / ".git"
        if git_dir.exists():
            _rmtree_force(git_dir)
        if destination.exists():
            _rmtree_force(destination)
        work.replace(destination)
        print(
            f"[huggingface-git] ready checkout={destination} animations={animations} characters={characters}",
            flush=True,
        )
        return 0
    except KeyboardInterrupt:
        print(f"[huggingface-git] interrupted; resumable Git/Xet worktree preserved: {work}", flush=True)
        raise
    except Exception as exc:
        raise SystemExit(
            f"[huggingface-git] ERROR: Git/Xet acquisition failed; resumable worktree preserved at {work}: {exc}"
        ) from exc


if __name__ == "__main__":
    raise SystemExit(main())
