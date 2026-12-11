import torch.nn as nn


class BottleneckAdapter(nn.Module):
    """Residual bottleneck applied to graph and text tokens after an encoder block."""

    def __init__(self, d_model, bottleneck_dim=64):
        super().__init__()
        if bottleneck_dim <= 0:
            raise ValueError("Adapter bottleneck_dim must be positive")

        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up = nn.Linear(bottleneck_dim, d_model)

        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden_states):
        correction = self.up(self.activation(self.down(self.norm(hidden_states))))
        return hidden_states + correction
