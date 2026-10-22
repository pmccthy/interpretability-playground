#!/usr/bin/env python
"""Select the true/false twin topics from Bürger et al. (2024) and write
materials/truth_topics.csv.

The output is committed, so you only need to rerun this to change the
topic set. Needs network access to raw.githubusercontent.com (or pass
--source-dir pointing at a local copy of the repo's datasets/ folder).
"""

import argparse
from pathlib import Path

from projects.context_shift_geometry.topics import (
    candidate_pairs,
    download_sources,
    select_topics,
)

PROJ = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", type=Path, default=PROJ / "data" / "raw" / "burger")
    ap.add_argument("--out", type=Path, default=PROJ / "materials" / "truth_topics.csv")
    ap.add_argument("--n-per-category", type=int, default=30)
    ap.add_argument("--n-pilot", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    download_sources(args.source_dir)
    cands = candidate_pairs(args.source_dir, seed=args.seed)
    print("usable pairs per category:\n", cands.category.value_counts().to_string())
    topics = select_topics(cands, args.n_per_category, args.n_pilot, seed=args.seed)
    topics.to_csv(args.out, index=False)
    print(f"wrote {len(topics)} topics ({topics.pilot.sum()} pilot) -> {args.out}")


if __name__ == "__main__":
    main()
