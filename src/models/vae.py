"""Variational latent layer (Gaussian, reparameterisation trick)."""

import torch
import torch.nn as nn


class VariationalHead(nn.Module):
    def __init__(self, in_dim, latent_dim):
        super().__init__()
        self.mu = nn.Linear(in_dim, latent_dim)
        self.logvar = nn.Linear(in_dim, latent_dim)

    def forward(self, h, deterministic=False):
        mu = self.mu(h)
        logvar = self.logvar(h).clamp(-10.0, 10.0)
        if deterministic:
            z = mu
        else:
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return z, mu, logvar
