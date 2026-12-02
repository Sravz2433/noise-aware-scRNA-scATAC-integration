import numpy as np

from sklearn.model_selection import train_test_split


def split_cells(
    rna,
    atac,
    train_size=0.70,
    val_size=0.15,
    test_size=0.15,
    random_state=42
):
    """
    Split paired multimodal cells.

    RNA and ATAC are NEVER split independently.
    """

    total = (
        train_size +
        val_size +
        test_size
    )

    if not np.isclose(
        total,
        1.0
    ):
        raise ValueError(
            "Train + validation + test "
            "must equal 1.0."
        )

    # ------------------------------------------------
    # Verify pairing
    # ------------------------------------------------

    if not rna.obs_names.equals(
        atac.obs_names
    ):
        raise ValueError(
            "RNA and ATAC cell ordering "
            "does not match."
        )

    indices = np.arange(
        rna.n_obs
    )

    # ------------------------------------------------
    # Train vs temporary
    # ------------------------------------------------

    train_idx, temp_idx = (
        train_test_split(
            indices,
            test_size=(
                val_size + test_size
            ),
            random_state=random_state
        )
    )

    # ------------------------------------------------
    # Validation vs test
    # ------------------------------------------------

    relative_test = (
        test_size /
        (val_size + test_size)
    )

    val_idx, test_idx = (
        train_test_split(
            temp_idx,
            test_size=relative_test,
            random_state=random_state
        )
    )

    print("\n" + "=" * 60)
    print("DATASET SPLIT")
    print("=" * 60)

    print(
        f"Total      : {len(indices):,}"
    )

    print(
        f"Training   : {len(train_idx):,}"
    )

    print(
        f"Validation : {len(val_idx):,}"
    )

    print(
        f"Testing    : {len(test_idx):,}"
    )

    return (
        train_idx,
        val_idx,
        test_idx
    )