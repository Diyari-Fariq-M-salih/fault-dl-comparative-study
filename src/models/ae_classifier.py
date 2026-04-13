import torch
import torch.nn as nn


class AEClassifier(nn.Module):
    def __init__(self, input_dim: int = 1024, latent_dim: int = 64, num_classes: int = 3) -> None:
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim),
        )

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor):
        # x shape: (batch, 1, 1024)
        x_flat = x.squeeze(1)  # -> (batch, 1024)

        z = self.encoder(x_flat)
        recon = self.decoder(z)
        logits = self.classifier(z)

        return recon, logits