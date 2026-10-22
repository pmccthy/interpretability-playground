#!/usr/bin/env python
"""Generate the probing dataset -> <project>/data/dataset.csv"""

import argparse
from pathlib import Path

from projects.refusal_generalisation.dataset import generate_dataset

PROJ = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJ / "data" / "dataset.csv"))
    args = ap.parse_args()

    df = generate_dataset()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} samples to {args.out}")
    print(df.groupby(["harmfulness", "framing", "category"]).size().rename("n"))


if __name__ == "__main__":
    main()
