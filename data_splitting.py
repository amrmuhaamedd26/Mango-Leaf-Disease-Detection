
import os
import re
import random
import hashlib
import pandas as pd
import imagehash
from PIL import Image
from collections import defaultdict

DATASET_PATH = "dataset"
SPLITS_PATH = "splits"

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
HASH_THRESHOLD = 5

random.seed(SEED)
os.makedirs(SPLITS_PATH, exist_ok=True)

classes = sorted([
    name for name in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, name))
])

records = []

print("Scanning dataset...")

for label, class_name in enumerate(classes):

    class_path = os.path.join(DATASET_PATH, class_name)

    for filename in sorted(os.listdir(class_path)):

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        path = os.path.join(class_path, filename)

        with Image.open(path) as img:
            img = img.convert("RGB")
            phash = imagehash.phash(img)

        with open(path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()

        match = re.search(r"\d{8}_\d{6}", filename)
        source_id = match.group() if match else None

        records.append({
            "filepath": path.replace("\\", "/"),
            "class_name": class_name,
            "label": label,
            "phash": phash,
            "file_hash": file_hash,
            "source_id": source_id
        })

print(f"Total images: {len(records)}")

# Group similar images using Union-Find
parent = list(range(len(records)))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    root_a = find(a)
    root_b = find(b)

    if root_a != root_b:
        parent[root_b] = root_a


print("Detecting duplicate and similar images...")

for i in range(len(records)):

    for j in range(i + 1, len(records)):

        a = records[i]
        b = records[j]

        same_file = a["file_hash"] == b["file_hash"]

        same_source = (
            a["source_id"] is not None
            and a["source_id"] == b["source_id"]
            and a["label"] == b["label"]
        )

        similar_image = (
            a["phash"] - b["phash"]
        ) <= HASH_THRESHOLD

        if same_file or same_source or similar_image:
            union(i, j)

groups = defaultdict(list)

for i, record in enumerate(records):
    record["group_id"] = find(i)
    groups[find(i)].append(record)

print(f"Independent groups: {len(groups)}")

# Group-aware stratified splitting
split_records = {
    "train": [],
    "validation": [],
    "test": []
}

ratios = {
    "train": TRAIN_RATIO,
    "validation": VAL_RATIO,
    "test": TEST_RATIO
}

class_totals = {
    label: sum(r["label"] == label for r in records)
    for label in range(len(classes))
}

split_counts = {
    split: defaultdict(int)
    for split in split_records
}

group_list = list(groups.values())

random.shuffle(group_list)
group_list.sort(key=len, reverse=True)

for group in group_list:

    group_counts = defaultdict(int)

    for record in group:
        group_counts[record["label"]] += 1

    scores = {}

    for split in split_records:

        score = 0

        for label, count in group_counts.items():

            target = class_totals[label] * ratios[split]
            current = split_counts[split][label]

            before = (current - target) ** 2
            after = (current + count - target) ** 2

            score += (after - before) / max(target, 1)

        scores[split] = score

    selected_split = min(scores, key=scores.get)

    split_records[selected_split].extend(group)

    for label, count in group_counts.items():
        split_counts[selected_split][label] += count

# Save CSV files
columns = [
    "filepath",
    "class_name",
    "label",
    "group_id"
]

for split, items in split_records.items():

    df = pd.DataFrame(items)[columns]

    df = df.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    output_path = os.path.join(
        SPLITS_PATH,
        f"{split}.csv"
    )

    df.to_csv(output_path, index=False)

# Verify no group leakage
train_groups = {
    r["group_id"] for r in split_records["train"]
}

val_groups = {
    r["group_id"] for r in split_records["validation"]
}

test_groups = {
    r["group_id"] for r in split_records["test"]
}

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

assert sum(
    len(items) for items in split_records.values()
) == len(records)

# Print final results
print("\n========== SPLIT SUMMARY ==========")

for split, items in split_records.items():

    print(f"\n{split.upper()}: {len(items)} images")

    for label, class_name in enumerate(classes):

        count = split_counts[split][label]
        print(f"  {class_name}: {count}")

print("\nTotal Images:", len(records))
print("Random Seed:", SEED)
print("Group Leakage Check: PASSED")
print("CSV files saved successfully!")
