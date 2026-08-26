from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from configs.config import FFPP_MANIFEST_PATH


def get_source_ids(method: str, video_id: str) -> list[str]:
    """
    Extract original source IDs encoded in FF++ filenames.
    """

    if method == "original":
        return [video_id.zfill(3)]

    parts = video_id.split("_")

    return [part.zfill(3) for part in parts]


def main():

    df = pd.read_csv(
        FFPP_MANIFEST_PATH,
        dtype={"video_id": str},
    )

    # One row per selected video.
    videos = (
        df[
            ["method", "class_name", "video_id"]
        ]
        .drop_duplicates()
        .copy()
    )

    # --------------------------------------------------------
    # Union-Find
    # --------------------------------------------------------

    parent = {}

    def find(x):
        parent.setdefault(x, x)

        if parent[x] != x:
            parent[x] = find(parent[x])

        return parent[x]

    def union(a, b):

        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    # Build connections from manipulated video pairs.
    for _, row in videos.iterrows():

        ids = get_source_ids(
            row["method"],
            row["video_id"],
        )

        for source_id in ids:
            find(source_id)

        if len(ids) > 1:
            first = ids[0]

            for other in ids[1:]:
                union(first, other)

    # --------------------------------------------------------
    # Build connected components
    # --------------------------------------------------------

    components = defaultdict(set)

    for source_id in parent:
        components[find(source_id)].add(source_id)

    component_sizes = sorted(
        [len(component) for component in components.values()],
        reverse=True,
    )

    print("\nSOURCE-ID CONNECTIVITY CHECK")
    print("=" * 60)

    print(
        f"Selected videos: {len(videos)}"
    )

    print(
        f"Unique source IDs: {len(parent)}"
    )

    print(
        f"Connected components: {len(components)}"
    )

    print(
        f"Largest component: {component_sizes[0]}"
    )

    print("\n10 largest components:")

    for index, size in enumerate(
        component_sizes[:10],
        start=1,
    ):
        print(
            f"{index:02d}. {size} source IDs"
        )


if __name__ == "__main__":
    main()