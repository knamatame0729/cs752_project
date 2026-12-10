import torch
from torch import nn
import torch.nn.functional as F
from einops import reduce

PAD_ID = 0     # word ID of <pad>


class ImageCNN(nn.Module):
    """Image (B, 3, 64, 64) -> feature map (B, 128, 8, 8). Every convolution halves the size."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2)     # 64x64 -> 32x32
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)    # 32x32 -> 16x16
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)   # 16x16 -> 8x8

    def forward(self, image):
        x = F.relu(self.conv1(image))     # (B, 32, 32, 32)
        x = F.relu(self.conv2(x))         # (B, 64, 16, 16)
        x = F.relu(self.conv3(x))         # (B, 128, 8, 8)
        return x


class PoolAndProject(nn.Module):
    """Feature map (B, 128, 8, 8) -> average over the 8x8 grid -> Linear -> LayerNorm -> (B, 128)."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(128, 128)
        self.ln = nn.LayerNorm(128)

    def forward(self, feature_map):
        x = reduce(feature_map, "b c h w -> b c", "mean")  # (B, 128)
        return self.ln(self.proj(x))


class ImageEncoder(nn.Module):
    """Image (B, 3, 64, 64) -> vector (B, 128)."""

    def __init__(self):
        super().__init__()
        self.cnn = ImageCNN()
        self.pool = PoolAndProject()

    def forward(self, image):
        return self.pool(self.cnn(image))


class InstructionGRU(nn.Module):
    """Word IDs (B, 9) -> vector (B, 128): the GRU output at the last real (not <pad>) word."""

    def __init__(self, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 64)
        self.gru = nn.GRU(64, 128, batch_first=True)
        self.ln = nn.LayerNorm(128)

    def forward(self, words):
        outputs, _ = self.gru(self.embed(words))              # (B, 9, 128), one output per word
        num_real_words = (words != PAD_ID).sum(dim=1)         
        last_word = num_real_words - 1                        
        batch_index = torch.arange(len(words), device=words.device)
        return self.ln(outputs[batch_index, last_word])       # (B, 128)


class StateMLP(nn.Module):
    """State (B, 8) -> vector (B, 128)."""

    def __init__(self):
        super().__init__()
        self.hidden_layer = nn.Linear(8, 64)
        self.output_layer = nn.Linear(64, 128)
        self.ln = nn.LayerNorm(128)

    def forward(self, state):
        x = F.relu(self.hidden_layer(state))     # (B, 64)
        x = self.output_layer(x)                 # (B, 128)
        return self.ln(x)


def count_parameters(model):
    total = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            total += parameter.numel()
    return total
