"""Noise-aware cross-modal Transformer.

Four tokens are attended jointly:
    [ RNA token , ATAC token , z_bio token , z_noise token ]

Each token gets a learned "type" embedding so the model knows which is which.
Unlike V1, z_bio is now an input too, so it is no longer a dead branch.
The integrated vector is built from the output RNA and ATAC tokens, which have
had a chance to attend to the bio and noise tokens.
"""

import torch
import torch.nn as nn


class NoiseAwareTransformer(nn.Module):
    def __init__(self, embed_dim, bio_dim, noise_dim, num_heads=8, num_layers=2, ff_dim=512, dropout=0.1):
        super().__init__()
        self.bio_proj = nn.Linear(bio_dim, embed_dim)
        self.noise_proj = nn.Linear(noise_dim, embed_dim)

        self.type_embedding = nn.Parameter(torch.zeros(4, embed_dim))
        nn.init.normal_(self.type_embedding, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Linear(2 * embed_dim, embed_dim)

    def forward(self, h_rna, h_atac, z_bio, z_noise):
        tokens = torch.stack(
            [h_rna, h_atac, self.bio_proj(z_bio), self.noise_proj(z_noise)], dim=1
        )
        tokens = tokens + self.type_embedding
        out = self.out_norm(self.encoder(tokens))
        return self.out_proj(torch.cat([out[:, 0], out[:, 1]], dim=-1))
