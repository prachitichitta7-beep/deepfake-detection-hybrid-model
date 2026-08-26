from __future__ import annotations

import random
from pathlib import Path


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CELEBDF_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "CelebDF"
)

OFFICIAL_TEST_LIST = (
    CELEBDF_ROOT
    / "List_of_testing_videos.txt"
)

BALANCED_TEST_LIST = (
    CELEBDF_ROOT
    / "List_of_testing_videos_balanced.txt"
)


# ============================================================
# Configuration
# ============================================================

RANDOM_SEED = 42
TARGET_PER_CLASS = 178


# ============================================================
# Main
# ============================================================

def main() -> None:

    print("=" * 70)
    print("CREATING BALANCED CELEB-DF EXTERNAL TEST SET")
    print("=" * 70)

    if not OFFICIAL_TEST_LIST.exists():
        raise FileNotFoundError(
            f"Official test list not found:\n"
            f"{OFFICIAL_TEST_LIST}"
        )

    # --------------------------------------------------------
    # Read official test list
    # --------------------------------------------------------

    with OFFICIAL_TEST_LIST.open(
        "r",
        encoding="utf-8",
    ) as file:

        lines = [
            line.strip()
            for line in file
            if line.strip()
        ]

    # --------------------------------------------------------
    # Separate Real and Fake based on folder
    # --------------------------------------------------------

    real_entries = []
    fake_entries = []

    for line in lines:

        parts = line.split(maxsplit=1)

        if len(parts) != 2:
            raise ValueError(
                f"Unexpected line format: {line}"
            )

        relative_path = parts[1]

        if (
            relative_path.startswith("YouTube-real/")
            or relative_path.startswith("Celeb-real/")
        ):
            real_entries.append(line)

        elif relative_path.startswith(
            "Celeb-synthesis/"
        ):
            fake_entries.append(line)

        else:
            raise ValueError(
                f"Unknown Celeb-DF category: "
                f"{relative_path}"
            )

    # --------------------------------------------------------
    # Show original distribution
    # --------------------------------------------------------

    print("\nOFFICIAL TEST SET")
    print("-" * 50)

    print(
        f"Real videos: {len(real_entries)}"
    )

    print(
        f"Fake videos: {len(fake_entries)}"
    )

    print(
        f"Total videos: {len(lines)}"
    )

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    if len(real_entries) < TARGET_PER_CLASS:
        raise RuntimeError(
            "Not enough Real videos."
        )

    if len(fake_entries) < TARGET_PER_CLASS:
        raise RuntimeError(
            "Not enough Fake videos."
        )

    # --------------------------------------------------------
    # Select Real videos
    # --------------------------------------------------------
    # There are exactly 178 Real videos, so all are retained.
    # --------------------------------------------------------

    selected_real = real_entries[:TARGET_PER_CLASS]

    # --------------------------------------------------------
    # Reproducibly sample Fake videos
    # --------------------------------------------------------

    random_generator = random.Random(
        RANDOM_SEED
    )

    selected_fake = random_generator.sample(
        fake_entries,
        TARGET_PER_CLASS,
    )

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    balanced_entries = (
        selected_real
        + selected_fake
    )

    # Shuffle final list reproducibly so classes are not
    # stored in large blocks.
    random_generator.shuffle(
        balanced_entries
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    with BALANCED_TEST_LIST.open(
        "w",
        encoding="utf-8",
    ) as file:

        for entry in balanced_entries:
            file.write(
                entry + "\n"
            )

    # --------------------------------------------------------
    # Verify resulting distribution
    # --------------------------------------------------------

    final_real = sum(
        1
        for line in balanced_entries
        if (
            "YouTube-real/" in line
            or "Celeb-real/" in line
        )
    )

    final_fake = sum(
        1
        for line in balanced_entries
        if "Celeb-synthesis/" in line
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("BALANCED TEST SET CREATED")
    print("=" * 70)

    print(
        f"Real videos: {final_real}"
    )

    print(
        f"Fake videos: {final_fake}"
    )

    print(
        f"Total videos: "
        f"{len(balanced_entries)}"
    )

    print(
        f"Random seed: {RANDOM_SEED}"
    )

    print(
        "\nBalanced test list:"
    )

    print(
        BALANCED_TEST_LIST
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "These videos are for external "
        "cross-dataset TESTING only."
    )

    print(
        "No Celeb-DF samples will be used "
        "for training or validation."
    )


if __name__ == "__main__":
    main()