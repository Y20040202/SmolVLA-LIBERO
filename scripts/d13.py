"""Prepare and train the single-task SmolVLA LIBERO LoRA smoke run."""

import argparse
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DATASET = "lerobot/libero"
DATASET_REVISION = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
BASE_MODEL = "lerobot/smolvla_libero"
TASK = "pick up the black bowl between the plate and the ramekin and place it on the plate"
TASK_INDEX = 34
SEED = 1000
STEPS = 100
CAMERAS = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def find_episodes():
    import pandas as pd
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(
        repo_id=DATASET,
        repo_type="dataset",
        revision=DATASET_REVISION,
        cache_dir=os.environ.get("HF_LEROBOT_HUB_CACHE"),
        allow_patterns=["meta/info.json", "meta/tasks.parquet", "data/*/*.parquet"],
        max_workers=4,
    ))
    tasks = pd.read_parquet(snapshot / "meta/tasks.parquet")["task_index"]
    matches = [int(index) for label, index in tasks.items()
               if " ".join(label.lower().split()) == TASK]
    if matches != [TASK_INDEX]:
        raise ValueError(f"Expected task_index {TASK_INDEX} for the D12 instruction, got {matches}")

    columns = ["episode_index", "task_index"]
    pairs = set()
    for shard in sorted((snapshot / "data").glob("*/*.parquet")):
        rows = pd.read_parquet(shard, columns=columns)[columns].drop_duplicates()
        pairs.update(rows.itertuples(index=False, name=None))
    seen = {int(episode) for episode, _ in pairs}
    total = read_json(snapshot / "meta/info.json")["total_episodes"]
    if len(seen) != total:
        raise ValueError(f"Found {len(seen)}/{total} episodes. Rerun after the data shards finish downloading.")
    return sorted(int(episode) for episode, index in pairs if index == TASK_INDEX)


def prepare(evidence):
    candidates_path = evidence / "candidates.json"
    split_path = evidence / "split.json"
    dataset_info = {
        "repo_id": DATASET, "revision": DATASET_REVISION, "task": TASK, "task_index": TASK_INDEX,
    }
    if candidates_path.exists():
        candidates = read_json(candidates_path)
        if any(candidates.get(key) != value for key, value in dataset_info.items()):
            raise ValueError(f"{candidates_path} specifies a different dataset or task")
        episodes = candidates["candidate_episode_ids"]
    else:
        episodes = find_episodes()
    if len(episodes) < 2 or len(set(episodes)) != len(episodes):
        raise ValueError("Need at least two distinct candidate episodes")
    if not candidates_path.exists():
        write_json(candidates_path, {**dataset_info, "candidate_episode_ids": episodes})

    if split_path.exists():
        split = read_json(split_path)
        if any(split.get(key) != value for key, value in dataset_info.items()):
            raise ValueError(f"{split_path} specifies a different dataset or task")
    else:
        validation = sorted(random.Random(SEED).sample(sorted(episodes), max(1, len(episodes) // 5)))
        split = {
            **dataset_info,
            "seed": SEED,
            "train_episode_ids": sorted(set(episodes) - set(validation)),
            "validation_episode_ids": validation,
        }
        write_json(split_path, split)
    train = split["train_episode_ids"]
    validation = split["validation_episode_ids"]
    if not train or not validation or sorted(train + validation) != sorted(episodes):
        raise ValueError(f"{split_path} must divide the candidate episodes into two disjoint groups")
    print(f"task_index={TASK_INDEX}, candidates={len(episodes)}, train={len(train)}, validation={len(validation)}")
    print(f"Split: {split_path}")
    return train


def complete_checkpoint(path):
    return (path / "config.json").is_file() and (path / "model.safetensors").is_file()


def resolve_base_policy(project, explicit):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not complete_checkpoint(path):
            raise ValueError(f"Expected config.json and model.safetensors in {path}")
        return path

    from huggingface_hub.constants import HF_HUB_CACHE

    default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface/hub"
    cache_roots = {Path(HF_HUB_CACHE), default_cache, project / "hf_cache/hub"}
    if os.environ.get("HF_LEROBOT_HUB_CACHE"):
        cache_roots.add(Path(os.environ["HF_LEROBOT_HUB_CACHE"]))
    snapshots = {
        path.resolve()
        for root in cache_roots
        for path in (root / "models--lerobot--smolvla_libero/snapshots").glob("*")
        if complete_checkpoint(path)
    }
    sources_path = project / "evidence/sources.json"
    if sources_path.is_file():
        model_sha = read_json(sources_path).get("model_sha")
        if model_sha:
            snapshots = {path for path in snapshots if path.name == model_sha}
    if len(snapshots) == 1:
        return snapshots.pop()
    paths = "\n".join(str(path) for path in sorted(snapshots))
    raise ValueError(f"Pass --base-policy with the model directory used in D12. Cached matches:\n{paths or '(none)'}")


def train(project, evidence, episodes, base_policy):
    cli = Path(sys.executable).with_name("lerobot-train")
    if not cli.is_file():
        raise ValueError(f"Could not find lerobot-train beside {sys.executable}. Use the smolvla070 Python.")
    run_id = datetime.now(timezone.utc).strftime("lora-smoke-%Y%m%dT%H%M%S%fZ")
    output = project / "outputs" / run_id
    output.parent.mkdir(parents=True, exist_ok=True)
    run_evidence = evidence / run_id
    run_evidence.mkdir()
    command = [
        str(cli),
        f"--policy.path={base_policy}", "--policy.device=cuda", "--policy.push_to_hub=false",
        f"--dataset.repo_id={DATASET}", f"--dataset.revision={DATASET_REVISION}",
        f"--dataset.episodes={json.dumps(episodes, separators=(',', ':'))}", "--dataset.video_backend=pyav",
        f"--rename_map={json.dumps(CAMERAS, separators=(',', ':'))}",
        "--peft.method_type=LORA", "--peft.r=16", "--peft.lora_alpha=16",
        f"--steps={STEPS}", "--batch_size=1", "--num_workers=0",
        f"--save_freq={STEPS}", "--log_freq=10", "--env_eval_freq=0", f"--seed={SEED}",
        f"--output_dir={output}",
    ]
    write_json(run_evidence / "command.json", command)
    print(f"Base policy: {base_policy}")
    print(f"Training log: {run_evidence / 'train.log'}", flush=True)
    with (run_evidence / "train.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise ValueError(f"Training exited with code {process.returncode}. See {log.name}")

    adapters = sorted(config.parent for config in output.rglob("adapter_config.json")
                      if (config.parent / "adapter_model.safetensors").is_file())
    if not adapters:
        raise ValueError(f"Training exited successfully, but no complete adapter was found in {output}")
    write_json(run_evidence / "adapters.json", [str(path) for path in adapters])
    for path in adapters:
        print(f"Adapter: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train"))
    parser.add_argument("--project-root", type=Path, default=os.environ.get(
        "VLA_ROOT", str(Path.home() / "embodied_internship/smolvla-libero-study")
    ))
    parser.add_argument("--base-policy", default=os.environ.get("BASE_POLICY"))
    args = parser.parse_args()
    project = args.project_root.expanduser().resolve()
    if not project.is_dir():
        parser.error(f"Project directory does not exist: {project}")
    evidence = project / "evidence/d13"
    evidence.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(project / "hf_cache"))
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["PYTHONUNBUFFERED"] = "1"

    try:
        episodes = prepare(evidence)
        if args.mode == "train":
            base_policy = resolve_base_policy(project, args.base_policy)
            train(project, evidence, episodes, base_policy)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"D13: {error}\n")


if __name__ == "__main__":
    main()
