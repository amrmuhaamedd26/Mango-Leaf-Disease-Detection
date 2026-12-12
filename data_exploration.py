import os
from collections import Counter
from PIL import Image
import matplotlib.pyplot as plt

DATASET_PATH = "dataset"
RESULTS_PATH = "results"

os.makedirs(RESULTS_PATH, exist_ok=True)

classes = sorted([
    name for name in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, name))
])

class_counts = {}
image_sizes = Counter()
corrupted_images = []
sample_images = {}

for class_name in classes:
    class_path = os.path.join(DATASET_PATH, class_name)
    valid_count = 0

    for filename in os.listdir(class_path):
        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        image_path = os.path.join(class_path, filename)

        try:
            with Image.open(image_path) as img:
                size = img.size
                img.verify()

            with Image.open(image_path) as img:
                img.load()

                if class_name not in sample_images:
                    sample_images[class_name] = img.convert("RGB")

            image_sizes[size] += 1
            valid_count += 1

        except Exception as error:
            corrupted_images.append(image_path)
            print(f"Corrupted image: {image_path} - {error}")

    class_counts[class_name] = valid_count
    print(f"{class_name}: {valid_count}")

print("\n========== DATASET SUMMARY ==========")
print("Total Classes:", len(classes))
print("Total Valid Images:", sum(class_counts.values()))
print("Corrupted Images:", len(corrupted_images))
print("Image Sizes:", dict(image_sizes))

# Class distribution
plt.figure(figsize=(12, 6))
plt.bar(class_counts.keys(), class_counts.values())
plt.title("Mango Leaf Disease - Class Distribution")
plt.xlabel("Disease Classes")
plt.ylabel("Number of Images")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("results/class_distribution.png", dpi=300)
plt.close()

# Sample images
fig, axes = plt.subplots(2, 4, figsize=(15, 8))

for ax in axes.flat:
    ax.axis("off")

for ax, (class_name, image) in zip(
    axes.flat, sample_images.items()
):
    ax.imshow(image)
    ax.set_title(class_name)

plt.suptitle("Mango Leaf Disease - Dataset Samples")
plt.tight_layout()
plt.savefig("results/sample_images.png", dpi=300)
plt.close()

print("\nData exploration completed successfully!")
print("Results saved in the results folder.")