
import os
import gc
import time
import json
import argparse
import tensorflow as tf
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_preprocessing import get_datasets
from baseline import build_baseline
from paper_model import build_paper_model
from efficientnet_model import build_efficientnet

SEED = 42
EPOCHS = 30

os.makedirs("results", exist_ok=True)
os.makedirs("saved_models", exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# GPU configuration
gpus = tf.config.list_physical_devices("GPU")

print("Available GPUs:", gpus)

MODEL_CONFIGS = {
    "baseline": {
        "builder": build_baseline,
        "normalize": True
    },
    "paper_cnn": {
        "builder": build_paper_model,
        "normalize": True
    },
    "efficientnet": {
        "builder": build_efficientnet,
        "normalize": False
    }
}


def plot_history(history, model_name):

    epochs = range(
        1, len(history["accuracy"]) + 1
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5)
    )

    # Accuracy
    axes[0].plot(
        epochs,
        history["accuracy"],
        label="Training Accuracy"
    )

    axes[0].plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    axes[0].set_title(
        f"{model_name} - Accuracy"
    )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    # Loss
    axes[1].plot(
        epochs,
        history["loss"],
        label="Training Loss"
    )

    axes[1].plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    axes[1].set_title(
        f"{model_name} - Loss"
    )

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    plt.savefig(
        f"results/{model_name}_training.png",
        dpi=300
    )

    plt.close()


def train_model(model_name, epochs):

    tf.keras.backend.clear_session()
    gc.collect()

    tf.keras.utils.set_random_seed(SEED)

    config = MODEL_CONFIGS[model_name]

    print("\n" + "=" * 60)
    print("TRAINING:", model_name.upper())
    print("=" * 60)

    train_ds, val_ds, _ = get_datasets(
        normalize=config["normalize"]
    )

    model = config["builder"]()

    model.summary()

    model_path = (
        f"saved_models/{model_name}.keras"
    )

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            f"results/{model_name}_history.csv"
        )
    ]

    start_time = time.time()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.time() - start_time

    plot_history(
        history.history,
        model_name
    )

    best_epoch = int(
        pd.Series(
            history.history["val_accuracy"]
        ).idxmax()
    ) + 1

    summary = {
        "model": model_name,
        "total_parameters": model.count_params(),
        "trainable_parameters": int(sum(
            tf.keras.backend.count_params(w)
            for w in model.trainable_weights
        )),
        "epochs_completed": len(
            history.history["loss"]
        ),
        "best_epoch": best_epoch,
        "best_validation_accuracy": float(
            max(history.history["val_accuracy"])
        ),
        "training_time_seconds": training_time
    }

    with open(
        f"results/{model_name}_summary.json",
        "w"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n===== TRAINING SUMMARY =====")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("Best model saved to:", model_path)

    del model, history, train_ds, val_ds

    tf.keras.backend.clear_session()
    gc.collect()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "baseline",
            "paper_cnn",
            "efficientnet",
            "all"
        ],
        default="all"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    args = parser.parse_args()

    if args.model == "all":

        for model_name in MODEL_CONFIGS:
            train_model(
                model_name,
                args.epochs
            )

    else:
        train_model(
            args.model,
            args.epochs
        )

    print("\nTRAINING COMPLETED!")
