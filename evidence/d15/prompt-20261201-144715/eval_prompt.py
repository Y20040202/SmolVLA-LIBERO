import os
from lerobot.scripts import lerobot_eval as evaluator

ORIGINAL = "pick up the black bowl between the plate and the ramekin and place it on the plate"
REWRITE = "Place the black bowl that is between the plate and the ramekin onto the plate."
make_processors = evaluator.make_pre_post_processors

def with_prompt(*args, **kwargs):
    preprocess, postprocess = make_processors(*args, **kwargs)
    mode = os.environ["SMOLVLA_PROMPT_MODE"]
    logged = False

    def apply(observation):
        nonlocal logged
        tasks = observation["task"]
        if not tasks or any(" ".join(text.lower().split()) != ORIGINAL for text in tasks):
            raise ValueError(f"Unexpected LIBERO task: {tasks!r}")
        if mode == "rewrite":
            tasks = [REWRITE] * len(tasks)
            observation = {**observation, "task": tasks}
        if not logged:
            print(f"POLICY_INPUT_PROMPT mode={mode} task={tasks[0]!r}", flush=True)
            logged = True
        return preprocess(observation)

    apply.reset = preprocess.reset
    return apply, postprocess

if __name__ == "__main__":
    evaluator.make_pre_post_processors = with_prompt
    evaluator.main()
