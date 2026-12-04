import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from scripts.encoders import InstructionGRU, PoolAndProject, StateMLP


def film(x, gamma, beta):
    """x (B, C, H, W), gamma and beta (B, C): scale and shift every channel."""
    gamma = rearrange(gamma, "b c -> b c 1 1")
    beta = rearrange(beta, "b c -> b c 1 1")
    return x * (1 + gamma) + beta


class FiLMImageEncoder(nn.Module):
    """Image (B, 3, 64, 64) and instruction vector (B, 128) -> image vector (B, 128)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2)     # 64x64 -> 32x32
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)    # 32x32 -> 16x16
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)   # 16x16 -> 8x8
        self.film = nn.Linear(128, 448)                                       # gammas and betas
        self.pool = PoolAndProject()

    def forward(self, image, instruction_vector):
        f = self.film(instruction_vector)                       # (B, 448)
        gamma1, beta1 = f[:, 0:32], f[:, 32:64]                 # for conv1 (32 channels)
        gamma2, beta2 = f[:, 64:128], f[:, 128:192]             # for conv2 (64 channels)
        gamma3, beta3 = f[:, 192:320], f[:, 320:448]            # for conv3 (128 channels)

        x = F.relu(film(self.conv1(image), gamma1, beta1))      # (B, 32, 32, 32)
        x = F.relu(film(self.conv2(x), gamma2, beta2))          # (B, 64, 16, 16)
        x = F.relu(film(self.conv3(x), gamma3, beta3))          # (B, 128, 8, 8)
        return self.pool(x)                                     # (B, 128)


class Network(nn.Module):
    HISTORY = 1     # time steps the network sees
    CHUNK = 1       # actions it predicts
    EXECUTE = 1     # actions the robot runs before the next prediction

    def __init__(self, vocab_size):
        super().__init__()
        self.image_encoder = FiLMImageEncoder()
        self.instruction_encoder = InstructionGRU(vocab_size)
        self.state_encoder = StateMLP()
        self.fc1 = nn.Linear(384, 256)
        self.fc2 = nn.Linear(256, 4)

    def forward(self, images, words, states):
        """images (B, 1, 3, 64, 64), words (B, 9), states (B, 1, 8) -> actions (B, 1, 4)"""
        image = images[:, 0]                                            # (B, 3, 64, 64)
        state = states[:, 0]                                            # (B, 8)

        instruction_vector = self.instruction_encoder(words)            # (B, 128)
        image_vector = self.image_encoder(image, instruction_vector)    # (B, 128)  <- FiLM
        state_vector = self.state_encoder(state)                        # (B, 128)

        x = torch.cat([image_vector, instruction_vector, state_vector], dim=1)   # (B, 384)
        x = F.relu(self.fc1(x))                                         # (B, 256)
        action = self.fc2(x)                                            # (B, 4)
        return rearrange(action, "b a -> b 1 a")   # (B, 1, 4)
