
import tensorflow as tf
import pandas as pd
import json
import os

# Configuration
IMG_SIZE = (150, 150)
BATCH_SIZE = 16
NUM_CLASSES = 8
SEED = 42

tf.keras.utils.set_random_seed(SEED)

AUTOTUNE = tf.data.AUTOTUNE

# Load CSV files
train_df = pd.read_csv("splits/train.csv")
val_df = pd.read_csv("splits/validation.csv")
test_df = pd.read_csv("splits/test.csv")

# Class names
class_names = (
    train_df[["label", "class_name"]]
    .drop_duplicates()
    .sort_values("label")["class_name"]
    .tolist()
)

assert len(class_names) == NUM_CLASSES

# Data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip(
        "horizontal", seed=SEED
    ),
    tf.keras.layers.RandomRotation(
        0.1, seed=SEED + 1
    ),
    tf.keras.layers.RandomZoom(
        0.1, seed=SEED + 2
    ),
    tf.keras.layers.RandomContrast(
        0.1, seed=SEED + 3
    )
], name="data_augmentation")


def load_image(filepath, label):

    image = tf.io.read_file(filepath)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)

    image = tf.cast(image, tf.float32)

    label = tf.one_hot(label, NUM_CLASSES)

    return image, label


def create_dataset(
    dataframe,
    training=False,
    normalize=True
):

    paths = dataframe["filepath"].astype(str).tolist()
    labels = dataframe["label"].astype(int).tolist()

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    if training:
        dataset = dataset.map(
            lambda x, y: (
                data_augmentation(x, training=True),
                y
            ),
            num_parallel_calls=AUTOTUNE
        )

    if normalize:
        dataset = dataset.map(
            lambda x, y: (
                tf.clip_by_value(x, 0.0, 255.0) / 255.0,
                y
            ),
            num_parallel_calls=AUTOTUNE
        )
    else:
        dataset = dataset.map(
            lambda x, y: (
                tf.clip_by_value(x, 0.0, 255.0),
                y
            ),
            num_parallel_calls=AUTOTUNE
        )

    return dataset.prefetch(AUTOTUNE)


def get_datasets(normalize=True):

    train_dataset = create_dataset(
        train_df,
        training=True,
        normalize=normalize
    )

    val_dataset = create_dataset(
        val_df,
        training=False,
        normalize=normalize
    )

    test_dataset = create_dataset(
        test_df,
        training=False,
        normalize=normalize
    )

    return train_dataset, val_dataset, test_dataset


if __name__ == "__main__":

    train_ds, val_ds, test_ds = get_datasets()

    print("\n===== DATA PREPROCESSING =====")

    print("Classes:", class_names)
    print("Number of Classes:", NUM_CLASSES)
    print("Image Size:", IMG_SIZE)
    print("Batch Size:", BATCH_SIZE)

    print("\nTraining Images:", len(train_df))
    print("Validation Images:", len(val_df))
    print("Testing Images:", len(test_df))

    print("\nTraining Batches:", len(train_ds))
    print("Validation Batches:", len(val_ds))
    print("Testing Batches:", len(test_ds))

    for images, labels in train_ds.take(1):

        print("\nImage Batch Shape:", images.shape)
        print("Label Batch Shape:", labels.shape)

        print("Minimum Pixel Value:",
              tf.reduce_min(images).numpy())

        print("Maximum Pixel Value:",
              tf.reduce_max(images).numpy())

    os.makedirs("saved_models", exist_ok=True)

    with open(
        "saved_models/class_names.json",
        "w"
    ) as f:
        json.dump(class_names, f, indent=4)

    print("\nData Preprocessing Completed!")
