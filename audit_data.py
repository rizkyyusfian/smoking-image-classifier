"""Report label balance and exact cross-split duplicates without decoding images."""
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path


def audit(root):
    splits = {}
    membership = defaultdict(set)
    for split in ("Training", "Validation", "Testing"):
        counts = Counter()
        for image in (root / split).iterdir():
            if not image.is_file() or image.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            label = image.stem.split("_")[0]
            if label not in ("smoking", "notsmoking"):
                raise ValueError("Unexpected filename prefix")
            counts[label] += 1
            membership[hashlib.sha256(image.read_bytes()).digest()].add(split)
        if len(counts) != 2:
            raise ValueError(f"Expected both labels in {split}")
        splits[split] = counts
    return splits, sum(len(groups) > 1 for groups in membership.values())


if __name__ == "__main__":
    splits, overlap = audit(Path(sys.argv[1] if len(sys.argv) > 1 else "Dataset"))
    for name, counts in splits.items():
        print(name, dict(counts))
    print(f"Distinct file hashes in multiple splits: {overlap}")
