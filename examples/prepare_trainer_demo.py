"""Prepare the small SST-2 splits used by the upstream Trainer smoke test."""
import argparse
import csv
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
SPLITS = {
    "train": (48, "c7921283b75a42e685f50edecb96798607ea0fcbfd0739ee8975f22c12d55f09"),
    "validation": (16, "fb00fe008f6828f86ba2beda8415a4cf5da0c884f21c5f238c87131b5aa19529"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for split, (per_label, expected) in SPLITS.items():
        file = hf_hub_download(
            "stanfordnlp/sst2", f"data/{split}-00000-of-00001.parquet",
            repo_type="dataset", revision=REVISION, token=False,
        )
        with open(file, "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"{split}: source checksum changed")
        fields = ["idx", "sentence", "label"]
        rows = sorted(pq.read_table(file, columns=fields).to_pylist(), key=lambda row: row["idx"])
        subsets = {label: [row for row in rows if row["label"] == label][:per_label] for label in (0, 1)}
        if any(len(group) != per_label for group in subsets.values()):
            raise ValueError(f"{split}: not enough rows")
        sample = sorted(subsets[0] + subsets[1], key=lambda row: row["idx"])
        if split == "validation" and len({row["sentence"] for row in sample}) != len(sample):
            raise ValueError("held-out sentences must be unique to use them as IDs")
        with (args.output / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sentence", "label"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sample)


if __name__ == "__main__":
    main()
