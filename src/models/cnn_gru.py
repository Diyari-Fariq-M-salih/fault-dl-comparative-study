import torch
import torch.nn as nn


class CNNGRUClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        conv_channels: int = 32,
        gru_hidden_size: int = 64,
        gru_num_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(16, conv_channels, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )

        self.gru = nn.GRU(
            input_size=conv_channels,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True,
            dropout=dropout if gru_num_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(gru_hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, 1024)
        x = self.cnn(x)                 # (batch, conv_channels, 256)
        x = x.transpose(1, 2)           # (batch, 256, conv_channels)

        _, h_n = self.gru(x)
        last_hidden = h_n[-1]           # (batch, gru_hidden_size)

        logits = self.classifier(last_hidden)
        return logits