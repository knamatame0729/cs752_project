import os

# Headless rendering must be set up before MuJoCo and MetaWorld are imported.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
# Our machine uses the Mesa EGL driver installed with Anaconda. If that folder does not exist,
# nothing is set here and the system's default EGL driver is used.
MESA_EGL_DIR = os.path.expanduser("~/anaconda3/share/glvnd/egl_vendor.d")
if os.path.isdir(MESA_EGL_DIR):
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_DIRS", MESA_EGL_DIR)
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "1")

import cv2
import gymnasium as gym
import metaworld  # noqa: F401  (registers the MetaWorld environments)
import mujoco
import numpy as np

TASKS = {
    "reach-v3": "reach the goal",
    "push-v3": "push the object to the goal",
    "pick-place-v3": "pick the object and place it at the goal",
}

MAX_STEPS = 150
IMAGE_SIZE = 64
GREEN = [0.0, 0.8, 0.0, 1.0]
REACH_OBJECT_TOLERANCE = 0.02      # metres the object may move in a reach episode

# Instruction -> word IDs. The vocabulary is fixed: <pad>, <unk> and the 11 words of the instructions.
VOCAB = {"<pad>": 0, "<unk>": 1, "reach": 2, "the": 3, "goal": 4, "push": 5, "object": 6,
         "to": 7, "pick": 8, "and": 9, "place": 10, "it": 11, "at": 12}
MAX_WORDS = 9      # the longest instruction ("pick the object and place it at the goal")


def encode_instruction(instruction):
    """Instruction -> 9 word IDs; short instructions are filled up with <pad> (0)."""
    ids = []
    for word in instruction.lower().split():
        if word in VOCAB:
            ids.append(VOCAB[word])
        else:
            ids.append(VOCAB["<unk>"])
    while len(ids) < MAX_WORDS:
        ids.append(VOCAB["<pad>"])
    return np.array(ids, dtype=np.int64)


class MetaWorldMT1Wrapper:
    """
    One MetaWorld MT1 task with the green goal marker and our success rules.

    reset() returns image (64, 64, 3) uint8, state (8,), info
    step()  returns image, state, done, success, info
    The full MetaWorld observation (39 numbers) of the last reset/step is in self.last_obs.
    """

    def __init__(self, task, seed, camera_name="corner"):
        self.task = task
        self.env = gym.make("Meta-World/MT1", env_name=task, seed=seed,
                            render_mode="rgb_array", camera_name=camera_name)
        self.model = self.env.unwrapped.model
        self.goal_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal")
        self.last_obs = None

    def _extract_state(self, obs):
        """8 numbers: hand x, y, z and gripper for the current frame and the previous frame."""
        return np.concatenate([obs[0:4], obs[18:22]]).astype(np.float32)

    def _object_position(self, obs):
        """x, y, z of the object."""
        return np.array(obs[4:7])

    def _get_image(self):
        """Rendered frame with the green goal, resized to 64x64."""
        self.model.site_rgba[self.goal_site] = GREEN
        image = self.env.render().astype(np.uint8)          # e.g. (480, 480, 3)
        return cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)

    def reset(self, reset_physics=False):
        if reset_physics:
            mujoco.mj_resetData(self.env.unwrapped.model, self.env.unwrapped.data)
        obs, info = self.env.reset()
        self.last_obs = obs
        self.object_start = self._object_position(obs)
        self.hand_reached = False
        self.object_moved = False
        return self._get_image(), self._extract_state(obs), info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        self.last_obs = obs
        done = terminated or truncated
        metaworld_success = bool(info.get("success", 0))

        if self.task == "reach-v3":
            # MetaWorld's reach success means the hand is within 5 cm of the goal.
            if metaworld_success:
                self.hand_reached = True
            distance_moved = np.linalg.norm(self._object_position(obs) - self.object_start)
            if distance_moved > REACH_OBJECT_TOLERANCE:
                self.object_moved = True
            success = self.hand_reached and not self.object_moved
        else:
            success = metaworld_success
        return self._get_image(), self._extract_state(obs), done, success, info

    def close(self):
        self.env.close()
