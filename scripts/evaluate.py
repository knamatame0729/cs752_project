import argparse
import json
import os

import numpy as np
import torch
from einops import rearrange

from env.metaworld_env import MAX_STEPS, TASKS, MetaWorldMT1Wrapper, encode_instruction
from scripts.train import NETWORK_NAMES, checkpoint_path, get_network

ENV_SEEDS = [43, 44, 45]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", required=True, choices=NETWORK_NAMES)
    parser.add_argument("--seed", type=int, default=42, help="training seed of the checkpoint")
    parser.add_argument("--epochs", type=int, default=800, help="training epochs of the checkpoint")
    parser.add_argument("--checkpoint", default=None, help="default: the checkpoint train.py saves")
    parser.add_argument("--episodes", type=int, default=30, help="episodes per task and env seed")
    args = parser.parse_args()
    if args.checkpoint is None:
        args.checkpoint = checkpoint_path(args.network, args.seed, args.epochs)
    return args


def load_model(Network, checkpoint_file):
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    model = Network(vocab_size=len(checkpoint["vocab"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def image_to_tensor(image):
    """(64, 64, 3) uint8 -> (3, 64, 64) float in 0..1, the same as in training."""
    return rearrange(torch.from_numpy(image), "h w c -> c h w").float() / 255


def run_episode(model, env, words, task):
    """
    Runs one episode and returns (number of steps, success).

    The network sees the last HISTORY images and states (at the start the first one is repeated).
    It predicts CHUNK actions; the robot runs the first EXECUTE of them, then the network predicts again.
    """
    image, state, _ = env.reset(reset_physics=True)
    recent_images = [image_to_tensor(image)] * model.HISTORY
    recent_states = [torch.from_numpy(state)] * model.HISTORY
    planned_actions = []
    success = False

    for step in range(1, MAX_STEPS + 1):
        if len(planned_actions) == 0:
            images = rearrange(recent_images, "t c h w -> 1 t c h w")   # (1, HISTORY, 3, 64, 64)
            states = rearrange(recent_states, "t s -> 1 t s")   # (1, HISTORY, 8)
            with torch.no_grad():
                chunk = model(images, words, states)[0]          # (CHUNK, 4)
            planned_actions = list(chunk[:model.EXECUTE].numpy())

        action = planned_actions.pop(0)
        image, state, done, success, _ = env.step(action)

        # Keep only the last HISTORY images and states.
        recent_images = recent_images[1:] + [image_to_tensor(image)]
        recent_states = recent_states[1:] + [torch.from_numpy(state)]

        if done:
            break
        if success and task != "reach-v3":      # reach always runs 150 steps
            break
    return step, success


def main():
    args = parse_args()
    torch.set_num_threads(1)
    model = load_model(get_network(args.network), args.checkpoint)

    episodes = []
    for task in TASKS:
        words = rearrange(torch.from_numpy(encode_instruction(TASKS[task])), "w -> 1 w")   # (1, 9)
        for env_seed in ENV_SEEDS:
            np.random.seed(env_seed)
            env = MetaWorldMT1Wrapper(task, seed=env_seed)
            for episode in range(args.episodes):
                torch.manual_seed(env_seed * 10000 + episode)
                steps, success = run_episode(model, env, words, task)
                episodes.append({"task": task, "env_seed": env_seed, "episode": episode,
                                 "steps": steps, "success": int(success)})
                print(f"{task} seed={env_seed} episode={episode + 1}/{args.episodes} "
                      f"steps={steps} success={int(success)}", flush=True)
            env.close()

    # Success rate per task.
    summary = {}
    for task in TASKS:
        successes = 0
        num_episodes = 0
        per_seed = {}
        for env_seed in ENV_SEEDS:
            per_seed[env_seed] = 0
        for e in episodes:
            if e["task"] == task:
                successes += e["success"]
                num_episodes += 1
                per_seed[e["env_seed"]] += e["success"]
        rate = 100 * successes / num_episodes
        summary[task] = {"successes": successes, "episodes": num_episodes, "rate": rate,
                         "per_env_seed": per_seed}
        print(f"{task:14s} {successes}/{num_episodes} = {rate:.1f}%  "
              f"(per env seed {list(per_seed.values())})")

    # Average of the three task success rates.
    rate_sum = 0
    for task in TASKS:
        rate_sum += summary[task]["rate"]
    average = rate_sum / len(TASKS)

    total = 0
    for e in episodes:
        total += e["success"]
    print(f"Average over tasks: {average:.1f}%   (all episodes {total}/{len(episodes)})")

    out_dir = f"results/{args.network}"
    os.makedirs(out_dir, exist_ok=True)
    out_file = f"{out_dir}/eval_seed{args.seed}.json"
    with open(out_file, "w") as f:
        json.dump({"network": args.network, "checkpoint": args.checkpoint, "summary": summary,
                   "average_rate": average, "episodes": episodes}, f, indent=1)
    print("Saved", out_file)


if __name__ == "__main__":
    main()
