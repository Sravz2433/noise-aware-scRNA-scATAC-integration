"""Full V2 model: encoders -> fusion -> VAE -> bio/noise split -> Transformer -> decoders."""

import torch.nn as nn

from .decoders import ATACDecoder, RNADecoder
from .decomposition import LatentDecomposer
from .encoders import Fusion, ModalityEncoder
from .transformer import NoiseAwareTransformer
from .vae import VariationalHead


class NoiseAwareMultiomeModel(nn.Module):
    def __init__(
        self,
        rna_dim,
        lsi_dim,
        n_peaks,
        qc_dim,
        modality_dim=256,
        latent_dim=64,
        bio_dim=32,
        noise_dim=32,
        num_heads=8,
        num_layers=2,
        ff_dim=512,
        dropout=0.1,
        enc_hidden=512,
        rna_dec_hidden=512,
        atac_dec_hidden=1024,
    ):
        super().__init__()
        if bio_dim + noise_dim != latent_dim:
            raise ValueError("bio_dim + noise_dim must equal latent_dim.")

        self.rna_encoder = ModalityEncoder(rna_dim, modality_dim, enc_hidden, dropout)
        self.atac_encoder = ModalityEncoder(lsi_dim, modality_dim, enc_hidden, dropout)
        self.fusion = Fusion(modality_dim, dropout)
        self.vae = VariationalHead(modality_dim, latent_dim)
        self.decomposer = LatentDecomposer(latent_dim, bio_dim, noise_dim, qc_dim, dropout=dropout)
        self.transformer = NoiseAwareTransformer(
            modality_dim, bio_dim, noise_dim, num_heads, num_layers, ff_dim, dropout
        )
        self.rna_decoder = RNADecoder(modality_dim, rna_dim, rna_dec_hidden, dropout)
        self.atac_decoder = ATACDecoder(modality_dim, n_peaks, atac_dec_hidden, dropout)

    def forward(self, rna, atac_lsi, deterministic=False, grl_lambda=1.0):
        h_rna = self.rna_encoder(rna)
        h_atac = self.atac_encoder(atac_lsi)
        h_fused = self.fusion(h_rna, h_atac)

        z, mu, logvar = self.vae(h_fused, deterministic=deterministic)
        parts = self.decomposer(z, grl_lambda=grl_lambda)

        integrated = self.transformer(h_rna, h_atac, parts["z_bio"], parts["z_noise"])

        return {
            "rna_recon": self.rna_decoder(integrated),
            "atac_logits": self.atac_decoder(integrated),
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "integrated": integrated,
            **parts,
        }


def build_model(model_cfg, info):
    """info comes from <processed_dir>/info.json (input sizes are data-dependent)."""
    return NoiseAwareMultiomeModel(
        rna_dim=info["rna_dim"],
        lsi_dim=info["lsi_dim"],
        n_peaks=info["n_peaks"],
        qc_dim=info["qc_dim"],
        **model_cfg,
    )
