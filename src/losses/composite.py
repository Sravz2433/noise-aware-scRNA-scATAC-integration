"""Total training objective.

L = w_rna*L_rna + w_atac*L_atac
  + w_kl * ramp * KL
  + w_qc * MSE(QC_hat(z_noise), QC)               noise branch must know QC
  + w_mag * mean(z_noise^2)                       keep noise latent small
  + w_adv * MSE(Adversary(reverse(z_bio)), QC)    bio branch must NOT know QC
  + w_ind * CrossCorr(z_bio, z_noise)             branches decorrelated

The adversary loss is a *minimax* term: the adversary head minimises it, the
encoder (through gradient reversal) maximises it.
"""

from .reconstruction import atac_loss, rna_loss
from .regularizers import (
    cross_correlation_loss,
    kl_divergence,
    noise_magnitude,
    qc_regression_loss,
)


class CompositeLoss:
    def __init__(self, cfg):
        self.rna_weight = cfg.get("rna_weight", 1.0)
        self.atac_weight = cfg.get("atac_weight", 1.0)
        self.kl_weight = cfg.get("kl_weight", 1e-3)
        self.qc_weight = cfg.get("qc_weight", 1.0)
        self.noise_mag_weight = cfg.get("noise_mag_weight", 1e-3)
        self.adv_weight = cfg.get("adv_weight", 0.1)
        self.indep_weight = cfg.get("indep_weight", 0.1)

    def __call__(self, out, batch, kl_scale=1.0):
        l_rna = rna_loss(out["rna_recon"], batch["rna"])
        l_atac = atac_loss(out["atac_logits"], batch["atac_target"])
        recon = self.rna_weight * l_rna + self.atac_weight * l_atac

        kl = kl_divergence(out["mu"], out["logvar"])
        l_qc = qc_regression_loss(out["qc_pred"], batch["qc"])
        l_mag = noise_magnitude(out["z_noise"])
        l_adv = qc_regression_loss(out["qc_adv_pred"], batch["qc"])
        l_ind = cross_correlation_loss(out["z_bio"], out["z_noise"])

        total = (
            recon
            + self.kl_weight * kl_scale * kl
            + self.qc_weight * l_qc
            + self.noise_mag_weight * l_mag
            + self.adv_weight * l_adv
            + self.indep_weight * l_ind
        )

        parts = {
            "total_loss": total,
            "recon_loss": recon,
            "rna_loss": l_rna,
            "atac_loss": l_atac,
            "kl_loss": kl,
            "qc_loss": l_qc,
            "noise_mag_loss": l_mag,
            "adv_loss": l_adv,
            "indep_loss": l_ind,
        }
        return total, parts
