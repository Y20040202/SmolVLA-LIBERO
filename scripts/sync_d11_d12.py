"""Sync existing D11 and D12 evidence from the simulation server."""

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

REMOTE = "git@github.com:Y20040202/SmolVLA-LIBERO.git"
BRANCH = "main"
MAX_FILE_SIZE = 100 * 1024 * 1024
D11_ROOT_FILES = (
    "env.txt", "lerobot-sha.txt", "pip-freeze.txt", "sources.json", "io-raw.txt", "io-check.md",
)
TEXT_SUFFIXES = {".txt", ".log", ".json", ".jsonl", ".csv", ".tsv", ".md", ".yaml", ".yml"}
MEDIA_SUFFIXES = {".mp4", ".png", ".jpg", ".jpeg"}
TOKEN = re.compile(rb"\b(?:hf_|gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}\b")
URL_AUTH = re.compile(rb"(https?://)[^/\s:@]+:[^/\s@]+@")


def git(*args, cwd=None, capture=False, check=True):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=check, capture_output=capture, text=True,
    )


def evidence_paths(root):
    groups = {
        "D11": [*(root / "d11").rglob("*"), *(root / name for name in D11_ROOT_FILES)],
        "D12": [*(root / "d12").rglob("*"), *root.glob("initial-states.csv")],
    }
    for output in root.glob("baseline-smoke-*"):
        groups["D12"].extend(output.rglob("*") if output.is_dir() else [output])
    for stage, paths in groups.items():
        for path in sorted(set(paths)):
            relative = path.relative_to(root)
            if not path.is_file() or any(part.startswith(".") for part in relative.parts):
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES | MEDIA_SUFFIXES:
                continue
            if path.stat().st_size > MAX_FILE_SIZE:
                print(f"Skipped file above GitHub's limit: {path}", flush=True)
                continue
            yield stage, path, relative


def copy_evidence(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() in MEDIA_SUFFIXES:
        shutil.copyfile(source, target)
        return
    original = source.read_bytes()
    sanitized = TOKEN.sub(b"[REDACTED]", original)
    sanitized = URL_AUTH.sub(rb"\1[REDACTED]@", sanitized)
    if original != sanitized:
        print(f"Redacted credentials in {source.name}", flush=True)
    target.write_bytes(sanitized)


def sync(root):
    matches = list(evidence_paths(root))
    counts = {stage: sum(item[0] == stage for item in matches) for stage in ("D11", "D12")}
    print(f"Server files eligible for sync: D11={counts['D11']}, D12={counts['D12']}", flush=True)
    if not matches:
        raise ValueError(f"No D11 or D12 files were found in {root}")

    with TemporaryDirectory(prefix="smolvla-sync-") as directory:
        checkout = Path(directory) / "repo"
        git("clone", "--quiet", "--depth=1", "--branch", BRANCH, REMOTE, str(checkout))
        target_paths = []
        for _, source, relative in matches:
            target = Path("evidence") / relative
            copy_evidence(source, checkout / target)
            target_paths.append(str(target))
        git("add", "--force", "--", *target_paths, cwd=checkout)
        changed = git("diff", "--cached", "--quiet", cwd=checkout, check=False)
        if changed.returncode == 1:
            git(
                "-c", "user.name=Y20040202", "-c",
                "user.email=297362229+Y20040202@users.noreply.github.com",
                "commit", "--quiet", "-m", "Sync D11 and D12 server experiment evidence", cwd=checkout,
            )
            git("push", "origin", f"HEAD:refs/heads/{BRANCH}", cwd=checkout)
        else:
            changed.check_returncode()
        sha = git("rev-parse", "HEAD", cwd=checkout, capture=True).stdout.strip()
        print(f"GitHub {BRANCH} at {sha}. Compared D11={counts['D11']}, D12={counts['D12']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=os.environ.get(
        "VLA_ROOT", str(Path.home() / "embodied_internship/smolvla-libero-study")
    ))
    args = parser.parse_args()
    try:
        sync(args.project_root.expanduser().resolve() / "evidence")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Sync failed: {error}\n")


if __name__ == "__main__":
    main()
