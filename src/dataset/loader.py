from pathlib import Path

import scanpy as sc


class MultiomeLoader:
    """
    Loader for 10x Genomics Multiome RNA + ATAC data.

    The Cell Ranger ARC HDF5 file contains:
        - Gene Expression
        - ATAC Peaks

    Both modalities share the same cell barcodes.
    """

    def __init__(self, file_path):

        self.file_path = Path(file_path)

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found:\n{self.file_path}"
            )

        if self.file_path.suffix != ".h5":
            raise ValueError(
                "Expected a 10x HDF5 file (.h5)"
            )

    def load(self):
        """
        Load the complete 10x Multiome matrix.
        """

        print("\n" + "=" * 60)
        print("LOADING 10x MULTIOME DATASET")
        print("=" * 60)

        print(f"File: {self.file_path}")

        adata = sc.read_10x_h5(
            self.file_path,
            gex_only=False
        )

        # Make feature names unique
        adata.var_names_make_unique()

        print("\nFull dataset")
        print("-" * 40)
        print(f"Cells    : {adata.n_obs:,}")
        print(f"Features : {adata.n_vars:,}")

        if "feature_types" not in adata.var.columns:
            raise ValueError(
                "'feature_types' column is missing "
                "from the 10x matrix."
            )

        print("\nFeature types")
        print("-" * 40)

        print(
            adata.var["feature_types"]
            .value_counts()
        )

        return adata

    def split_modalities(self, adata):
        """
        Split the combined 10x matrix into
        RNA and ATAC modalities.
        """

        feature_types = adata.var["feature_types"]

        # RNA
        rna_mask = (
            feature_types == "Gene Expression"
        )

        # ATAC
        atac_mask = (
            feature_types == "Peaks"
        )

        if rna_mask.sum() == 0:
            raise ValueError(
                "No Gene Expression features found."
            )

        if atac_mask.sum() == 0:
            raise ValueError(
                "No ATAC Peak features found."
            )

        rna = adata[:, rna_mask].copy()

        atac = adata[:, atac_mask].copy()

        # Make feature names unique
        rna.var_names_make_unique()
        atac.var_names_make_unique()

        # ------------------------------------------------
        # Verify paired cells
        # ------------------------------------------------

        if not rna.obs_names.equals(
            atac.obs_names
        ):
            raise ValueError(
                "RNA and ATAC cell barcodes do not match."
            )

        print("\n" + "=" * 60)
        print("MULTIMODAL DATASET")
        print("=" * 60)

        print(
            f"RNA cells/features  : "
            f"{rna.n_obs:,} × {rna.n_vars:,}"
        )

        print(
            f"ATAC cells/features : "
            f"{atac.n_obs:,} × {atac.n_vars:,}"
        )

        print(
            f"Paired cells        : "
            f"{rna.n_obs:,}"
        )

        print(
            f"Same cell ordering  : "
            f"{rna.obs_names.equals(atac.obs_names)}"
        )

        return rna, atac