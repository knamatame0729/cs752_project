import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from scripts.encoders import ImageEncoder, InstructionGRU, StateMLP


class Network(nn.Module):
    HISTORY = 8     # time steps the network sees
    CHUNK = 8       # actions it predicts
    EXECUTE = 4     # actions the robot runs before the next prediction

    def __init__(self, vocab_size):
        super().__init__()
        self.image_encoder = ImageEncoder()
        self.instruction_encoder = InstructionGRU(vocab_size)
        self.state_encoder = StateMLP()
        self.step_layer = nn.Linear(384, 128)
        self.time_gru = nn.GRU(128, 128, batch_first=True)
        self.output = nn.Linear(128, 8 * 4)                             # <- the change: 8 actions

    def forward(self, images, words, states):
        """images (B, 8, 3, 64, 64), words (B, 9), states (B, 8, 8) -> actions (B, 8, 4)"""
        instruction_vector = self.instruction_encoder(words)            # (B, 128), same for all steps

        step_vectors = []
        for t in range(self.HISTORY):
            image_vector = self.image_encoder(images[:, t])             # (B, 128)
            state_vector = self.state_encoder(states[:, t])             # (B, 128)
            x = torch.cat([image_vector, instruction_vector, state_vector], dim=1)   # (B, 384)
            step_vectors.append(F.relu(self.step_layer(x)))             # (B, 128)
        step_vectors = rearrange(step_vectors, "t b d -> b t d")   # list of 8 -> (B, 8, 128)

        outputs, _ = self.time_gru(step_vectors)                        # (B, 8, 128)
        actions = self.output(outputs[:, -1])                           # last step -> (B, 32)
        return rearrange(actions, "b (c a) -> b c a", c=8)   # (B, 8, 4)
