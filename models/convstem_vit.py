import torch
from torch import nn
from einops import rearrange, repeat

from scripts.encoders import PAD_ID, ImageCNN


def sincos_position_code(grid_size=8, dim=128):
    """Fixed position code for a grid_size x grid_size grid, cells row by row -> (64, 128)."""
    quarter = dim // 4                                                   # 32
    frequencies = 1.0 / 10000 ** (torch.arange(quarter) / quarter)      # (32,)
    code = torch.zeros(grid_size * grid_size, dim)
    for row in range(grid_size):
        for col in range(grid_size):
            cell = row * grid_size + col
            code[cell, 0:32] = torch.sin(row * frequencies)      # row
            code[cell, 32:64] = torch.cos(row * frequencies)
            code[cell, 64:96] = torch.sin(col * frequencies)     # column
            code[cell, 96:128] = torch.cos(col * frequencies)
    return code


class Network(nn.Module):
    HISTORY = 1     # time steps the network sees
    CHUNK = 1       # actions it predicts
    EXECUTE = 1     # actions the robot runs before the next prediction

    def __init__(self, vocab_size):
        super().__init__()
        self.cnn = ImageCNN()                                   # change 1: CNN instead of patches
        self.image_norm = nn.LayerNorm(128)
        self.word_embedding = nn.Embedding(vocab_size, 128)
        self.state_embedding = nn.Linear(8, 128)
        self.cls = nn.Parameter(torch.randn(1, 1, 128) * 0.02)
        self.position = nn.Parameter(torch.randn(1, 11, 128) * 0.02)       # [CLS] + 9 words + state
        # change 2: fixed (not learned) positions for the 64 image tokens
        self.register_buffer("image_position", rearrange(sincos_position_code(), "n d -> 1 n d"), persistent=False)
        layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                           dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.output = nn.Linear(128, 4)

    def forward(self, images, words, states):
        """images (B, 1, 3, 64, 64), words (B, 9), states (B, 1, 8) -> actions (B, 1, 4)"""
        image = images[:, 0]                                    # (B, 3, 64, 64)
        state = states[:, 0]                                    # (B, 8)
        batch_size = image.shape[0]

        # Tokens
        cls_token = repeat(self.cls, "1 1 d -> b 1 d", b=batch_size)   # (B, 1, 128)
        word_tokens = self.word_embedding(words)                # (B, 9, 128)
        state_token = rearrange(self.state_embedding(state), "b d -> b 1 d")   # (B, 1, 128)
        feature_map = self.cnn(image)                           # (B, 128, 8, 8)
        image_tokens = rearrange(feature_map, "b d h w -> b (h w) d") # (B, 64, 128), row by row
        image_tokens = self.image_norm(image_tokens)
        tokens = torch.cat([cls_token, word_tokens, state_token, image_tokens], dim=1)   # (B, 75, 128)
        positions = torch.cat([self.position, self.image_position], dim=1)              # (1, 75, 128)
        tokens = tokens + positions

        # Attention must ignore the <pad> words (True = ignore). Tokens 1..9 are the words.
        ignore = torch.zeros(batch_size, 75, dtype=torch.bool, device=words.device)
        ignore[:, 1:10] = words == PAD_ID

        outputs = self.transformer(tokens, src_key_padding_mask=ignore)   # (B, 75, 128)
        action = self.output(outputs[:, 0])                     # [CLS] token -> (B, 4)
        return rearrange(action, "b a -> b 1 a")   # (B, 1, 4)
