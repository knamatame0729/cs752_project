import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from scripts.encoders import ImageEncoder, InstructionGRU, StateMLP


class Network(nn.Module):
    HISTORY = 1     # time steps the network sees
    CHUNK = 1       # actions it predicts
    EXECUTE = 1     # actions the robot runs before the next prediction

    def __init__(self, vocab_size):
        super().__init__()

        # Make condition features
        self.image_encoder = ImageEncoder()
        self.instruction_encoder = InstructionGRU(vocab_size)
        self.state_encoder = StateMLP()

        # Predict action
        self.hidden_layer = nn.Linear(384, 256)
        self.action_layer = nn.Linear(256, 4)

    def forward(self, images, words, states):
        """images (B, 1, 3, 64, 64), words (B, 9), states (B, 1, 8) -> actions (B, 1, 4)"""
        image = images[:, 0]                                   # (B, 3, 64, 64)
        state = states[:, 0]                                   # (B, 8)

        image_vector = self.image_encoder(image)               # (B, 128)
        instruction_vector = self.instruction_encoder(words)   # (B, 128)
        state_vector = self.state_encoder(state)               # (B, 128)

        x = torch.cat([image_vector, instruction_vector, state_vector], dim=1)   # (B, 384)

        x = F.relu(self.hidden_layer(x))                       # (B, 256)
        action = self.action_layer(x)                          # (B, 4)
        
        return rearrange(action, "b a -> b 1 a")   # (B, 1, 4)
