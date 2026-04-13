import torch
import torch.nn as nn


class GRUClassifier(nn.Module):
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, 1024) from current pipeline
        # GRU expects: (batch, seq_len, features)
        x = x.transpose(1, 2)  # -> (batch, 1024, 1)

        output, h_n = self.gru(x)
        last_hidden = h_n[-1]  # (batch, hidden_size)

        logits = self.classifier(last_hidden)
        return logits