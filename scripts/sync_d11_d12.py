"""Sync selected experiment evidence from the simulation server."""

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
STAGE_GROUPS = {"d11-d12": ("D11", "D12"), "d13-d15": ("D13", "D14", "D15")}
LATER_FILES = {
    "D13": {"candidates.json", "split.json", "command.json", "adapters.json", "train.log"},
    "D14": {"baseline.log", "lora.log", "eval-lora.log", "eval_info.json", "task_descriptions.json"},
    "D15": {
        "plan.json", "split.json", "summary.json", "paired-results.csv", "trained.json",
        "evaluated.json", "train.log", "eval.log", "samples.csv", "command.json", "eval_prompt.py",
        "original.log", "rewrite.log", "eval_info.json", "task_descriptions.json", "adapter_config.json",
    },
}
D15_FAILURE_REPLAYS = {f"eval_episode_{index}.mp4" for index in (2, 4, 8)}
TOKEN = re.compile(rb"\b(?:hf_|gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}\b")
URL_AUTH = re.compile(rb"(https?://)[^/\s:@]+:[^/\s@]+@")


def git(*args, cwd=None, capture=False, check=True):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=check, capture_output=capture, text=True,
    )


def later_file(stage, path):
    if path.name in LATER_FILES[stage] or path.name.endswith("-initial-states.txt"):
        return True
    if len(path.parts) < 4:
        return False
    _, run, condition, *_ = path.parts
    if stage == "D14":
        return (run.startswith("paired10-") and condition in ("baseline", "lora")
                and path.name == "eval_episode_0.mp4")
    if stage == "D15":
        return (run == "prompt-20261201-144715" and condition in ("original", "rewrite")
                and path.name in D15_FAILURE_REPLAYS)
    return False


def evidence_paths(root, stages=STAGE_GROUPS["d11-d12"]):
    groups = {stage: list((root / stage.lower()).rglob("*")) for stage in stages}
    if "D11" in groups:
        groups["D11"].extend(root / name for name in D11_ROOT_FILES)
    if "D12" in groups:
        groups["D12"].extend(root.glob("initial-states.csv"))
        for output in root.glob("baseline-smoke-*"):
            groups["D12"].extend(output.rglob("*") if output.is_dir() else [output])
    for stage, paths in groups.items():
        for path in sorted(set(paths)):
            relative = path.relative_to(root)
            if not path.is_file() or any(part.startswith(".") for part in relative.parts):
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                continue
            if stage in LATER_FILES:
                if not later_file(stage, relative):
                    continue
            elif path.suffix.lower() not in TEXT_SUFFIXES | MEDIA_SUFFIXES:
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


def sync(root, stages=STAGE_GROUPS["d11-d12"]):
    matches = list(evidence_paths(root, stages))
    counts = {stage: sum(item[0] == stage for item in matches) for stage in stages}
    counts_text = ", ".join(f"{stage}={count}" for stage, count in counts.items())
    stage_label = "–".join((stages[0], stages[-1]))
    print(f"Server files eligible for sync: {counts_text}", flush=True)
    if not matches:
        raise ValueError(f"No {stage_label} files were found in {root}")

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
                "commit", "--quiet", "-m", f"Sync {stage_label} server experiment evidence", cwd=checkout,
            )
            git("push", "origin", f"HEAD:refs/heads/{BRANCH}", cwd=checkout)
        else:
            changed.check_returncode()
        sha = git("rev-parse", "HEAD", cwd=checkout, capture=True).stdout.strip()
        print(f"GitHub {BRANCH} at {sha}. Compared {counts_text}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=os.environ.get(
        "VLA_ROOT", str(Path.home() / "embodied_internship/smolvla-libero-study")
    ))
    parser.add_argument("--stages", choices=tuple(STAGE_GROUPS), default="d11-d12")
    args = parser.parse_args()
    try:
        sync(args.project_root.expanduser().resolve() / "evidence", STAGE_GROUPS[args.stages])
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Sync failed: {error}\n")


if __name__ == "__main__":
    main()
