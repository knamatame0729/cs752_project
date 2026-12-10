import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scripts.data import DemonstrationDataset
from scripts.encoders import count_parameters

NETWORK_NAMES = ["cnn_concat", "cnn_film", "vit_vla", "convstem_vit", "gru_history", "gru_chunk", "gru_diffusion"]


def get_network(name):
    """The class Network in models/<name>.py."""
    if name == "cnn_concat":
        from models.cnn_concat import Network
    elif name == "cnn_film":
        from models.cnn_film import Network
    elif name == "vit_vla":
        from models.vit_vla import Network
    elif name == "convstem_vit":
        from models.convstem_vit import Network
    elif name == "gru_history":
        from models.gru_history import Network
    elif name == "gru_chunk":
        from models.gru_chunk import Network
    elif name == "gru_diffusion":
        from models.gru_diffusion import Network
    return Network


def checkpoint_path(name, seed, epochs):
    return f"checkpoints/{name}_seed{seed}_e{epochs}.pt"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", required=True, choices=NETWORK_NAMES)
    parser.add_argument("--dataset-path", default="data/three_tasks_50.npz")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--test-dataset-path", default=None,
                        help="expert demonstrations on the test placements; if given, the test loss is printed")
    parser.add_argument("--test-every", type=int, default=20, help="epochs between two test losses")
    parser.add_argument("--checkpoint-path", default=None, help="default: checkpoint_path(...)")
    return parser.parse_args()


def compute_loss(model, images, words, states, actions):
    if hasattr(model, "training_loss"):
        # Diffusion network: learns to predict the noise added to the expert actions.
        return model.training_loss(images, words, states, actions)
    predicted_actions = model(images, words, states)
    return F.mse_loss(predicted_actions, actions)


def test_loss(model, loader, device):
    """Average loss on the test demonstrations. The random state is saved and restored,
    so measuring the test loss does not change the training run."""
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all()
    torch.manual_seed(0)              # same diffusion noise at every measurement
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for images, words, states, actions in loader:
            images = images.to(device).float() / 255
            loss = compute_loss(model, images, words.to(device), states.to(device), actions.to(device))
            total_loss += loss.item() * len(images)
            count += len(images)
    model.train()
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state_all(cuda_states)
    return total_loss / count


def main():
    args = parse_args()
    name = args.network
    Network = get_network(name)
    torch.set_num_threads(2)

    # Same random numbers every run.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    dataset = DemonstrationDataset(args.dataset_path, history=Network.HISTORY, chunk=Network.CHUNK)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    model = Network(vocab_size=len(dataset.vocab)).to(device)
    test_loader = None
    if args.test_dataset_path is not None:
        test_dataset = DemonstrationDataset(args.test_dataset_path, history=Network.HISTORY, chunk=Network.CHUNK)
        test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"{name}: {dataset.num_episodes} demonstrations, {len(dataset)} training samples, "
          f"history={Network.HISTORY}, chunk={Network.CHUNK}")
    print(f"learned parameters: {count_parameters(model)}")

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, words, states, actions in loader:
            images = images.to(device).float() / 255
            words = words.to(device)
            states = states.to(device)
            actions = actions.to(device)

            loss = compute_loss(model, images, words, states, actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)

        average_loss = total_loss / len(dataset)
        minutes = (time.time() - start_time) / 60
        line = f"Epoch {epoch}/{args.epochs}  loss={average_loss:.5f}"
        if test_loader is not None and (epoch == 1 or epoch % args.test_every == 0):
            line += f"  test_loss={test_loss(model, test_loader, device):.5f}"
        print(f"{line}  ({minutes:.1f} min)", flush=True)

    save_path = args.checkpoint_path or checkpoint_path(name, args.seed, args.epochs)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab": dataset.vocab,
        "name": name,
        "seed": args.seed,
        "epochs": args.epochs,
    }, save_path)
    print("Saved checkpoint:", save_path)


if __name__ == "__main__":
    main()
