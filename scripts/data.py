import numpy as np
import torch
from torch.utils.data import Dataset
from einops import rearrange


class DemonstrationDataset(Dataset):
    def __init__(self, path, history=1, chunk=1):
        data = np.load(path, allow_pickle=True)
        # Images stay uint8 (0..255) to save memory; the training loop divides them by 255.
        self.images = rearrange(torch.from_numpy(data["images"]), "n h w c -> n c h w")
        self.states = torch.from_numpy(data["states"]).float()                # (N, 8)
        self.actions = torch.from_numpy(data["actions"]).float()              # (N, 4)
        self.words = torch.from_numpy(data["text_ids"]).long()                # (N, 9)
        self.vocab = data["vocab"].item()
        episode_index = data["episode_index"]                                 # (N,)

        # Find the first and last row of every demonstration.
        episodes = []                       # list of (first_row, last_row)
        first_row = 0
        for row in range(1, len(episode_index) + 1):
            if row == len(episode_index) or episode_index[row] != episode_index[row - 1]:
                episodes.append((first_row, row - 1))
                first_row = row
        self.num_episodes = len(episodes)

        # For every sample, the rows of its observations and of its actions.
        self.samples = []
        for first_row, last_row in episodes:
            for t in range(first_row, last_row + 1):
                # Observations: steps t-history+1, ..., t (not earlier than the first step).
                observation_rows = []
                for k in range(history - 1, -1, -1):
                    observation_rows.append(max(t - k, first_row))

                # Actions: steps t, ..., t+chunk-1 (not later than the last step).
                action_rows = []
                for k in range(chunk):
                    action_rows.append(min(t + k, last_row))

                self.samples.append((observation_rows, action_rows))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        observation_rows, action_rows = self.samples[i]
        current_row = observation_rows[-1]
        images = self.images[observation_rows]      # (HISTORY, 3, 64, 64)
        words = self.words[current_row]             # (9,)
        states = self.states[observation_rows]      # (HISTORY, 8)
        actions = self.actions[action_rows]         # (CHUNK, 4)
        return images, words, states, actions
