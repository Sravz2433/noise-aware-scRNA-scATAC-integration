"""Biological / technical-noise decomposition of the VAE latent.

z  --bio_net-->    z_bio     (should carry cell identity, free of QC information)
z  --noise_net-->  z_noise   (supervised to predict the measured QC variables)

Two heads:
  qc_head(z_noise)               -> predicts QC            (noise branch SHOULD know QC)
  qc_adversary(reverse(z_bio))   -> adversarially predicts QC (bio branch should NOT)
"""

import torch.nn as nn

from .blocks import MLP, grad_reverse


class LatentDecomposer(nn.Module):
    def __init__(self, latent_dim, bio_dim, noise_dim, qc_dim, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.bio_net = MLP(latent_dim, hidden_dim, bio_dim, dropout)
        self.noise_net = MLP(latent_dim, hidden_dim, noise_dim, dropout)
        self.qc_head = MLP(noise_dim, hidden_dim, qc_dim, dropout)
        self.qc_adversary = MLP(bio_dim, hidden_dim, qc_dim, dropout)

    def forward(self, z, grl_lambda=1.0):
        z_bio = self.bio_net(z)
        z_noise = self.noise_net(z)
        return {
            "z_bio": z_bio,
            "z_noise": z_noise,
            "qc_pred": self.qc_head(z_noise),
            "qc_adv_pred": self.qc_adversary(grad_reverse(z_bio, grl_lambda)),
        }
