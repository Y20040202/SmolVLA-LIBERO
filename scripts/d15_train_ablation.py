"""Compare original-only and paraphrase-augmented LoRA using the frozen D13 split."""

import argparse
import csv
import fcntl
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp

from d13 import CAMERAS, DATASET, DATASET_REVISION, SEED, TASK, TASK_INDEX, read_json, write_json

TRAIN_PARAPHRASES = (
    "grab the black bowl between the plate and the ramekin and put it on the plate",
    "take the black bowl located between the plate and the ramekin and set it on the plate",
    "move the black bowl sitting between the plate and the ramekin to the plate",
    "Pick up the black bowl between the plate and the ramekin, then put it onto the plate.",
    "Lift the black bowl that sits between the plate and the ramekin and place it on the plate.",
    "Get the black bowl in between the plate and the ramekin and put it on top of the plate.",
    "Transfer the black bowl positioned between the plate and the ramekin onto the plate.",
)
HELD_OUT = "Place the black bowl that is between the plate and the ramekin onto the plate."
PROMPTS = (TASK, *TRAIN_PARAPHRASES)
ARMS = ("control", "augmented")
MODES = ("original", "rewrite")
STEPS = 1000
BATCH_SIZE = 16
D13_RUN = "lora-smoke-20261201T061550723734Z"
D15_RUN = "prompt-20261201-144715"
INIT_STATES = [(0, SEED + index, index) for index in range(10)]
TRAINABLE_PARAMS = (742656, 450788832)
INIT_PATTERN = r"LIBERO_INIT task=(\d+) seed=(\d+) init_state_id=(\d+)"


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def training_batch(batch, episodes, rng):
    frame_ids = list(map(int, batch["index"]))
    episode_ids = list(map(int, batch["episode_index"]))
    task_ids = list(map(int, batch["task_index"]))
    tasks = batch["task"]
    if not 1 <= len(tasks) <= BATCH_SIZE or any(
        len(items) != len(tasks) for items in (frame_ids, episode_ids, task_ids)
    ):
        raise ValueError(f"Expected a consistent training batch of 1 to {BATCH_SIZE} samples")
    if any(ep not in episodes for ep in episode_ids):
        raise ValueError("A sampled episode is outside the frozen D13 training split")
    if any(index != TASK_INDEX or normalize(text) != normalize(TASK)
           for index, text in zip(task_ids, tasks)):
        raise ValueError("Unexpected task in the training batch")

    prompt_ids = [rng.randrange(1, len(PROMPTS)) if rng is not None and rng.random() >= 0.25 else 0
                  for _ in tasks]
    selected = [PROMPTS[idx] if idx else text for idx, text in zip(prompt_ids, tasks)]
    if any(normalize(text) == normalize(HELD_OUT) for text in selected):
        raise ValueError("The held-out D15 instruction reached the training batch")
    return {**batch, "task": selected}, zip(frame_ids, episode_ids, prompt_ids)


def train_worker(arm, trace_path, split_path, *flags):
    from lerobot.scripts import lerobot_train as trainer

    original = trainer._preprocess_dataset_batch
    episodes = set(read_json(Path(split_path))["train_episode_ids"])
    rng = random.Random(SEED + 1) if arm == "augmented" else None
    step = 0
    sys.argv = [sys.argv[0], *flags]
    with Path(trace_path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "frame_id", "episode_id", "prompt_id"))

        def inject(batch, *args, **kwargs):
            nonlocal step
            batch, trace = training_batch(batch, episodes, rng)
            step += 1
            writer.writerows((step, frame, episode, prompt) for frame, episode, prompt in trace)
            if step == 1:
                print(f"TRAIN_INPUT_PROMPTS arm={arm} task={batch['task']!r}", flush=True)
            return original(batch, *args, **kwargs)

        trainer._preprocess_dataset_batch = inject
        try:
            trainer.main()
        finally:
            trainer._preprocess_dataset_batch = original


def eval_worker(mode, *flags):
    from lerobot.scripts import lerobot_eval as evaluator

    original = evaluator.make_pre_post_processors
    sys.argv = [sys.argv[0], *flags]

    def with_prompt(*args, **kwargs):
        preprocess, postprocess = original(*args, **kwargs)
        logged = False

        def apply(observation):
            nonlocal logged
            tasks = observation["task"]
            if not tasks or any(normalize(text) != normalize(TASK) for text in tasks):
                raise ValueError(f"Unexpected LIBERO task: {tasks!r}")
            if mode == "rewrite":
                tasks = [HELD_OUT] * len(tasks)
                observation = {**observation, "task": tasks}
            if not logged:
                print(f"POLICY_INPUT_PROMPT mode={mode} task={tasks[0]!r}", flush=True)
                logged = True
            return preprocess(observation)

        apply.reset = preprocess.reset
        return apply, postprocess

    evaluator.make_pre_post_processors = with_prompt
    try:
        evaluator.main()
    finally:
        evaluator.make_pre_post_processors = original


def invoke(log, *args):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), *map(str, args)]
    write_json(log.with_name("command.json"), command)
    with log.open("x", encoding="utf-8") as dest:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                dest.write(line)
                dest.flush()
            if process.wait():
                raise ValueError(f"Process exited with code {process.returncode}. See {log}")


def frozen_design(project):
    split_path = project / "evidence/d13/split.json"
    split = read_json(split_path)
    episodes = split["train_episode_ids"]
    validation = split["validation_episode_ids"]
    if (len(episodes) != 36 or len(set(episodes)) != 36 or not validation
            or set(episodes) & set(validation)):
        raise ValueError("Expected 36 distinct training episodes and disjoint validation episodes")
    expected = {"repo_id": DATASET, "revision": DATASET_REVISION, "task": TASK, "task_index": TASK_INDEX}
    if any(split.get(key) != val for key, val in expected.items()):
        raise ValueError("The frozen D13 split specifies a different dataset or task")
    archived = read_json(project / "evidence/d13" / D13_RUN / "command.json")
    flags = dict(arg.split("=", 1) for arg in archived[1:] if "=" in arg)
    if (json.loads(flags["--dataset.episodes"]) != episodes
            or flags["--dataset.repo_id"] != DATASET or flags["--dataset.revision"] != DATASET_REVISION):
        raise ValueError("The split does not match the executed D13 training command")
    base = Path(flags["--policy.path"])
    if base.name != "a24f1f380461b665158d52acd140152c79e8b36d" or not all(
        (base / name).is_file() for name in ("config.json", "model.safetensors")
    ):
        raise ValueError(f"Expected the fixed D12 base checkpoint at {base}")
    if normalize(HELD_OUT) in {normalize(text) for text in PROMPTS}:
        raise ValueError("The held-out D15 instruction is in the training pool")
    return base, split


def training_result(run, arm, base, split_path):
    arm_dir = run / arm
    arm_dir.mkdir(exist_ok=True)
    finished = arm_dir / "trained.json"
    if finished.exists():
        return read_json(finished)

    attempt = Path(mkdtemp(prefix="train-", dir=arm_dir))
    output = attempt / "output"
    trace = attempt / "samples.csv"
    log = attempt / "train.log"
    episodes = read_json(split_path)["train_episode_ids"]
    invoke(
        log, "_train", arm, trace, split_path,
        f"--policy.path={base}", "--policy.device=cuda", "--policy.push_to_hub=false",
        "--policy.optimizer_lr=0.0001",
        f"--dataset.repo_id={DATASET}", f"--dataset.revision={DATASET_REVISION}",
        f"--dataset.episodes={json.dumps(episodes)}", "--dataset.video_backend=pyav",
        "--dataset.eval_split=0.0", "--dataset.streaming=false",
        f"--rename_map={json.dumps(CAMERAS)}",
        "--peft.method_type=LORA", "--peft.r=16", "--peft.lora_alpha=16",
        f"--steps={STEPS}", f"--batch_size={BATCH_SIZE}", "--num_workers=0",
        f"--save_freq={STEPS}", "--log_freq=10", "--env_eval_freq=0", "--eval_steps=0", f"--seed={SEED}",
        f"--output_dir={output}",
    )
    content = log.read_text(encoding="utf-8")
    parameters = tuple(int(value) for value in re.findall(
        r"\bnum_(?:learnable|total)_params=(\d+)", content
    ))
    losses = [float(loss) for loss in re.findall(r"\bloss:\s*([-+\w.]+)", content)]
    if parameters != TRAINABLE_PARAMS or not losses or not all(map(math.isfinite, losses)):
        raise ValueError(f"Unexpected LoRA parameter counts or invalid training loss. See {log}")
    adapter = output / "checkpoints" / f"{STEPS:06d}" / "pretrained_model"
    if not all((adapter / name).is_file() for name in ("config.json", "adapter_config.json",
                                                       "adapter_model.safetensors")):
        raise ValueError(f"Incomplete training checkpoint: {adapter}")
    if Path(read_json(adapter / "adapter_config.json")["base_model_name_or_path"]).resolve() != base.resolve():
        raise ValueError(f"Adapter points to a different base checkpoint: {adapter}")
    with trace.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter(row["prompt_id"] for row in rows)
    batch_sizes = Counter(int(row["step"]) for row in rows)
    if (set(batch_sizes) != set(range(1, STEPS + 1))
            or any(size > BATCH_SIZE for size in batch_sizes.values())
            or set(counts) != ({"0"} if arm == "control" else set(map(str, range(len(PROMPTS)))))):
        raise ValueError(f"Training sample counts did not verify. See {trace}")
    result = {"adapter": str(adapter), "trace": str(trace), "log": str(log),
              "final_logged_loss": losses[-1], "parameters": parameters, "prompt_counts": dict(counts),
              "sample_count": len(rows), "short_batches": sum(size < BATCH_SIZE for size in batch_sizes.values())}
    write_json(finished, result)
    return result


def verified_results(log, metric_file, mode):
    content = log.read_text(encoding="utf-8")
    states = [tuple(map(int, row)) for row in re.findall(INIT_PATTERN, content)]
    prompt = TASK if mode == "original" else HELD_OUT
    expected = f"POLICY_INPUT_PROMPT mode={mode} task={prompt!r}"
    if states != INIT_STATES or expected not in content:
        raise ValueError(f"Actual initial states or prompt differ from D15. See {log}")
    [task] = read_json(metric_file)["per_task"]
    successes = task["metrics"]["successes"]
    if (task["task_group"] != "libero_spatial" or task["task_id"] != 0 or len(successes) != len(INIT_STATES)
            or any(type(value) is not bool for value in successes) or sum(successes) != task["n_success"]):
        raise ValueError(f"Inconsistent rollout metrics in {metric_file}")
    return successes


def evaluate(run, arm, mode, adapter):
    parent = run / arm / mode
    parent.mkdir(exist_ok=True)
    finished = parent / "evaluated.json"
    if finished.exists():
        saved = read_json(finished)
        return verified_results(Path(saved["log"]), Path(saved["metrics"]), mode)

    attempt = Path(mkdtemp(prefix="eval-", dir=parent))
    output = attempt / "rollouts"
    log = attempt / "eval.log"
    invoke(
        log, "_eval", mode, f"--policy.path={adapter}", "--policy.use_peft=true",
        "--policy.device=cuda", "--policy.n_action_steps=50",
        "--env.type=libero", "--env.task=libero_spatial", "--env.task_ids=[0]",
        "--env.control_mode=relative", "--env.init_states=true", "--env.hard_reset=true",
        "--eval.n_episodes=10", "--eval.batch_size=1", "--eval.use_async_envs=true", f"--seed={SEED}",
        f"--rename_map={json.dumps(CAMERAS)}", f"--output_dir={output}",
    )
    metrics = output / "eval_info.json"
    successes = verified_results(log, metrics, mode)
    write_json(finished, {"log": str(log), "metrics": str(metrics)})
    return successes


def sample_order(trace):
    with Path(trace).open(newline="", encoding="utf-8") as stream:
        return [(row["step"], row["frame_id"], row["episode_id"]) for row in csv.DictReader(stream)]


def run_experiment(project, run):
    base, split = frozen_design(project)
    prior = project / "evidence/d15" / D15_RUN
    historical = {
        mode: verified_results(prior / f"{mode}.log", prior / mode / "eval_info.json", mode)
        for mode in MODES
    }
    plan = {"base": str(base), "split": split, "train_prompts": list(PROMPTS), "held_out": HELD_OUT,
            "original_probability": 0.25, "batch_size": BATCH_SIZE, "steps": STEPS,
            "seed": SEED, "rank": 16, "alpha": 16, "peak_lr": 0.0001}
    plan_path = run / "plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError(f"Run directory has a different frozen design: {run}")
    write_json(plan_path, plan)
    split_path = run / "split.json"
    write_json(split_path, split)
    training = {arm: training_result(run, arm, base, split_path) for arm in ARMS}
    if sample_order(training["control"]["trace"]) != sample_order(training["augmented"]["trace"]):
        raise ValueError("Train/augmentation arms saw different frame orders")

    outcomes = {f"d13_{mode}": values for mode, values in historical.items()}
    for arm in ARMS:
        for mode in MODES:
            outcomes[f"{arm}_{mode}"] = evaluate(run, arm, mode, training[arm]["adapter"])

    with (run / "paired-results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task_id", "seed", "init_state_id", *outcomes))
        for index, state in enumerate(INIT_STATES):
            writer.writerow((*state, *(int(values[index]) for values in outcomes.values())))

    summary = {key: sum(values) for key, values in outcomes.items()}
    flips = [state[2] for state, was, now in zip(INIT_STATES, outcomes["control_rewrite"],
                                               outcomes["augmented_rewrite"]) if not was and now]
    regressions = [state[2] for state, was, now in zip(INIT_STATES, outcomes["control_rewrite"],
                                                      outcomes["augmented_rewrite"]) if was and not now]
    write_json(run / "summary.json", {"success_counts": summary, "episodes_per_condition": len(INIT_STATES),
                                     "rewrite_fail_to_pass": flips, "rewrite_pass_to_fail": regressions,
                                     "training": training})
    for key, successes in summary.items():
        print(f"{key}: {successes}/{len(INIT_STATES)}")
    print(f"Rewrite recovered init_state_id: {flips} | regressed init_state_id: {regressions}")
    print(f"Results: {run}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=os.environ.get(
        "VLA_ROOT", Path.home() / "embodied_internship/smolvla-libero-study"
    ))
    parser.add_argument("--run-dir", type=Path, help="Reuse completed stages in this exact run directory")
    args = parser.parse_args()
    project = args.project_root.expanduser().resolve()
    if not project.is_dir():
        parser.error(f"Missing project: {project}")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use a single training process for the recorded ablation")
    os.environ.setdefault("HF_HOME", str(project / "hf_cache"))
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    parent = project / "evidence/d15"
    parent.mkdir(parents=True, exist_ok=True)
    run = args.run_dir.expanduser().resolve() if args.run_dir else Path(mkdtemp(prefix="ablation-", dir=parent))
    run.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run}", flush=True)
    try:
        with (run / ".lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_experiment(project, run)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"D15 ablation: {error}\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "_train":
        train_worker(*sys.argv[2:])
    elif mode == "_eval":
        eval_worker(*sys.argv[2:])
    else:
        main()
