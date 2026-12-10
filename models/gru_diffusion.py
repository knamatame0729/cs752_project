import math

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from scripts.encoders import ImageEncoder, InstructionGRU, StateMLP

DIFFUSION_STEPS = 100       # number of noise levels (DDPM)


def diffusion_step_code(t, dim=64):
    """Diffusion step t (B,) -> sine/cosine code (B, dim), so the network knows how noisy its input is."""
    half = dim // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)   # (half,)
    angles = rearrange(t.float(), "b -> b 1") * rearrange(frequencies, "f -> 1 f")          # (B, half)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)                         # (B, dim)


class NoisePredictor(nn.Module):
    """Noisy actions (B, A), diffusion step t (B,), condition (B, 128) -> predicted noise (B, A)."""

    def __init__(self, action_size):
        super().__init__()
        self.step_layer = nn.Linear(64, 128)
        self.input_layer = nn.Linear(action_size + 128 + 128, 256)
        self.hidden_layer = nn.Linear(256, 256)
        self.noise_layer = nn.Linear(256, action_size)

    def forward(self, noisy_actions, t, condition):
        step_vector = F.relu(self.step_layer(diffusion_step_code(t)))       # (B, 128)
        x = torch.cat([noisy_actions, step_vector, condition], dim=1)      # (B, A + 256)
        x = F.relu(self.input_layer(x))                                     # (B, 256)
        x = F.relu(self.hidden_layer(x))                                    # (B, 256)
        return self.noise_layer(x)                                          # (B, A)


class Network(nn.Module):
    HISTORY = 8     # time steps the network sees
    CHUNK = 8       # actions it predicts (the diffusion head makes all 8 at once)
    EXECUTE = 4     # actions the robot runs before the next prediction

    def __init__(self, vocab_size):
        super().__init__()
        # Same encoders and GRU as GRU-History / GRU-Chunk.
        self.image_encoder = ImageEncoder()
        self.instruction_encoder = InstructionGRU(vocab_size)
        self.state_encoder = StateMLP()
        self.step_layer = nn.Linear(384, 128)
        self.time_gru = nn.GRU(128, 128, batch_first=True)

        # The change: a diffusion head instead of the Linear output layer.
        self.noise_predictor = NoisePredictor(action_size=self.CHUNK * 4)

        # Noise schedule (fixed numbers, not learned, not saved in the checkpoint).
        betas = torch.linspace(1e-4, 0.02, DIFFUSION_STEPS)        # noise added at each step
        alphas = 1 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)                   # signal left after t steps
        self.register_buffer("betas", betas, persistent=False)
        self.register_buffer("alphas", alphas, persistent=False)
        self.register_buffer("alpha_bars", alpha_bars, persistent=False)

    def encode(self, images, words, states):
        """images (B, HISTORY, 3, 64, 64), words (B, 9), states (B, HISTORY, 8) -> condition (B, 128)"""
        instruction_vector = self.instruction_encoder(words)            # (B, 128), same for all steps

        step_vectors = []
        for t in range(self.HISTORY):
            image_vector = self.image_encoder(images[:, t])             # (B, 128)
            state_vector = self.state_encoder(states[:, t])             # (B, 128)
            x = torch.cat([image_vector, instruction_vector, state_vector], dim=1)   # (B, 384)
            step_vectors.append(F.relu(self.step_layer(x)))             # (B, 128)
        step_vectors = rearrange(step_vectors, "t b d -> b t d")   # list of HISTORY -> (B, HISTORY, 128)

        outputs, _ = self.time_gru(step_vectors)                        # (B, HISTORY, 128)
        return outputs[:, -1]                                           # last step -> (B, 128)

    def training_loss(self, images, words, states, actions):
        """
        Diffusion training: add noise to the expert actions and learn to predict that noise.
        actions (B, CHUNK, 4) -> loss (a number)
        """
        condition = self.encode(images, words, states)                  # (B, 128)

        # The environment clips actions to [-1, 1], so the targets are clipped the same way.
        clean = rearrange(actions.clamp(-1, 1), "b c a -> b (c a)")     # (B, CHUNK*4)
        batch_size = clean.shape[0]

        t = torch.randint(0, DIFFUSION_STEPS, (batch_size,), device=clean.device)   # random noise level
        noise = torch.randn_like(clean)
        alpha_bar = rearrange(self.alpha_bars[t], "b -> b 1")
        noisy = torch.sqrt(alpha_bar) * clean + torch.sqrt(1 - alpha_bar) * noise

        predicted_noise = self.noise_predictor(noisy, t, condition)
        return F.mse_loss(predicted_noise, noise)

    def forward(self, images, words, states):
        """
        Sampling: start from pure noise and remove noise step by step (DDPM).
        images (B, HISTORY, 3, 64, 64), words (B, 9), states (B, HISTORY, 8) -> actions (B, CHUNK, 4)
        """
        condition = self.encode(images, words, states)                  # (B, 128), computed once
        batch_size = condition.shape[0]
        x = torch.randn(batch_size, self.CHUNK * 4, device=condition.device)

        for step in range(DIFFUSION_STEPS - 1, -1, -1):
            t = torch.full((batch_size,), step, device=condition.device, dtype=torch.long)
            predicted_noise = self.noise_predictor(x, t, condition)

            beta = self.betas[step]
            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            x = (x - beta / torch.sqrt(1 - alpha_bar) * predicted_noise) / torch.sqrt(alpha)
            if step > 0:
                x = x + torch.sqrt(beta) * torch.randn_like(x)

        actions = x.clamp(-1, 1)
        return rearrange(actions, "b (c a) -> b c a", c=self.CHUNK)   # (B, CHUNK, 4)
