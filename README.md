# Six networks: three standard and three custom

Vision-language-action networks for three MetaWorld tasks (reach, push, pick-place). Each team member has one standard network and one custom network. Each custom network changes one place in the same member's standard network.

| File | Name | Owner | Type | Change from the standard | Parameters |
|---|---|---|---|---|---|
| `models/cnn_concat.py` | CNN-Concat | Member 1 | Standard | — | 295,876 |
| `models/cnn_film.py` | CNN-FiLM | Member 1 | Custom | FiLM layers in the CNN, driven by the instruction | 353,668 |
| `models/vit_vla.py` | ViT-VLA | Member 2 | Standard | — | 302,724 |
| `models/convstem_vit.py` | ConvStem-ViT | Member 2 | Custom | CNN image tokens and a fixed 2D sine/cosine position code | 364,868 |
| `models/gru_history.py` | GRU-History | Member 3 | Standard | — | 345,156 |
| `models/gru_chunk.py` | GRU-Chunk | Member 3 | Custom | Predicts the next 8 actions and executes 4 | 348,768 |

Files:

```text
(repository root)
├── README.md
├── requirements.txt
├── env/
│   └── metaworld_env.py  the three tasks, success rules, vocabulary and the MetaWorld environment
├── scripts/
│   ├── collect_data.py collect the expert demonstrations (one dataset for all six networks)
│   ├── train.py        train one network:     --network <name>
│   ├── evaluate.py     evaluate one network:  --network <name>
│   ├── data.py         the training samples (used by train.py)
│   └── encoders.py     the image CNN, instruction GRU and state MLP used by several networks
├── models/
│   └── <name>.py       one network each (class Network); each file can be read on its own
└── results/
    └── <name>/         logs and evaluation JSON (created when you run the code, not in git)
```

## Tasks

| Task | Instruction | Success |
|---|---|---|
| `reach-v3` | "reach the goal" | The hand comes within 5 cm of the goal and the object never moves more than 2 cm. The episode always runs 150 steps. |
| `push-v3` | "push the object to the goal" | The object is within 5 cm of the goal (MetaWorld's rule). |
| `pick-place-v3` | "pick the object and place it at the goal" | The object is within 7 cm of the goal (MetaWorld's rule). |

MetaWorld colours the goal marker differently in each task. Here it is green in all three tasks, so reach and pick-place start from the same picture.

For the same seed, the object and goal positions are the same in all three tasks.

The vocabulary has 13 entries: `<pad>`, `<unk>` and 11 words. Every instruction is padded to 9 word IDs.

## Data and training

- **Demonstrations:** 50 per task, from MetaWorld's scripted experts with seed 42, so 150 in total. Each demonstration stops when the expert succeeds. Images are stored at 64×64.
- **State:** 8 numbers, the hand x, y, z and gripper for the current frame and the previous frame. The object and goal positions are not given to the networks.
- **Training:** mean-squared error against the expert actions, Adam with learning rate 1e-4, batch size 64, 800 epochs and training seed 42. The settings are the same for all six networks.

## Test

- 3 tasks × environment seeds 43, 44 and 45 × 30 episodes, which gives 270 episodes per network.
- Each episode runs for at most 150 steps.
- The MuJoCo physics is reset before every episode.
- Evaluation runs on the CPU, one episode after another.

## Setup

Tested on Linux (Ubuntu) with Python 3.11 and an NVIDIA GPU for training. Evaluation and data collection run on the CPU.

```bash
conda create -n CS752 python=3.11 -y
conda activate CS752
pip install -r requirements.txt
```

`requirements.txt` pins the versions we used, including MetaWorld from a fixed GitHub commit.
If you need a different CUDA build of PyTorch, install `torch` first by following https://pytorch.org, then run the command above.

MetaWorld renders the camera images with MuJoCo. Without a screen, MuJoCo uses EGL.
`env/metaworld_env.py` sets this up by itself, so there is nothing to set by hand:

- `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl`: render without a screen.
- Only if `~/anaconda3/share/glvnd/egl_vendor.d` exists (the Mesa EGL driver from Anaconda, which our machine uses): `__EGL_VENDOR_LIBRARY_DIRS` points there and `MUJOCO_EGL_DEVICE_ID=1`. Otherwise the system's default EGL driver is used.

Check that rendering works:

```bash
python -c "from env.metaworld_env import MetaWorldMT1Wrapper as E; e = E('push-v3', seed=0); print(e.reset()[0].shape)"
# (64, 64, 3)
```

## Commands

Run all commands from the repo root.

```bash
python -m scripts.collect_data                        # -> data/three_tasks_50.npz
python -m scripts.train --network cnn_concat          # -> checkpoints/cnn_concat_seed42_e800.pt
python -m scripts.evaluate --network cnn_concat       # -> results/cnn_concat/eval_seed42.json
```

`--network` is one of `cnn_concat`, `cnn_film`, `vit_vla`, `convstem_vit`, `gru_history`, `gru_chunk`.

`data/`, `checkpoints/` and `results/` are not in git, so run `collect_data` first.
