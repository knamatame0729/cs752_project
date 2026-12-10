import argparse
import os

import numpy as np
from metaworld.policies import ENV_POLICY_MAP

from env.metaworld_env import MAX_STEPS, TASKS, VOCAB, MetaWorldMT1Wrapper, encode_instruction


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50, help="demonstrations per task")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="environment seeds")
    parser.add_argument("--reset-physics", action="store_true",
                        help="reset the physics before every episode, as evaluate.py does (for test data)")
    parser.add_argument("--output-path", default="data/three_tasks_50.npz")
    return parser.parse_args()


def main():
    args = parse_args()

    images = []
    states = []
    actions = []
    text_ids = []
    task_index = []
    episode_index = []
    episode_number = 0

    for task_number, task in enumerate(TASKS):
        if task not in args.tasks:
            continue
        words = encode_instruction(TASKS[task])
        for seed in args.seeds:
            if args.reset_physics:
                np.random.seed(seed)     # same placements as evaluate.py
            env = MetaWorldMT1Wrapper(task, seed=seed)
            policy = ENV_POLICY_MAP[task]()

            for episode in range(args.episodes):
                image, state, _ = env.reset(reset_physics=args.reset_physics)
                success = False
                steps = 0
                while not success and steps < MAX_STEPS:
                    # The expert looks at the full MetaWorld observation.
                    action = np.array(policy.get_action(env.last_obs), dtype=np.float32)

                    images.append(image)
                    states.append(state)
                    actions.append(action)
                    text_ids.append(words)
                    task_index.append(task_number)
                    episode_index.append(episode_number)

                    image, state, done, _, info = env.step(action)
                    success = bool(info.get("success", 0))
                    steps += 1

                episode_number += 1
                print(f"{task} seed={seed} episode {episode + 1}/{args.episodes}: {steps} steps, "
                      f"success={int(success)}", flush=True)
            env.close()

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    np.savez_compressed(
        args.output_path,
        images=np.stack(images),
        states=np.stack(states),
        actions=np.stack(actions),
        text_ids=np.stack(text_ids),
        task_index=np.array(task_index),
        episode_index=np.array(episode_index),
        vocab=VOCAB,
    )
    print("Saved", args.output_path, "with", len(images), "steps")


if __name__ == "__main__":
    main()
