
import os
import gc
import time
import json

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from data_preprocessing import (
    create_dataset,
    test_df,
    class_names
)


# Configuration
os.makedirs("results", exist_ok=True)

MODEL_CONFIGS = {
    "baseline": {
        "name": "Baseline CNN",
        "normalize": True
    },
    "paper_cnn": {
        "name": "Paper CNN",
        "normalize": True
    },
    "efficientnet": {
        "name": "EfficientNetB0",
        "normalize": False
    }
}

NUM_CLASSES = len(class_names)
LABELS = list(range(NUM_CLASSES))


def plot_confusion_matrix(y_true, y_pred, model_key):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(
        f"{MODEL_CONFIGS[model_key]['name']} - Confusion Matrix"
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        f"results/{model_key}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        f"results/{model_key}_confusion_matrix.csv"
    )


def evaluate_model(model_key):

    tf.keras.backend.clear_session()
    gc.collect()

    config = MODEL_CONFIGS[model_key]

    print("\n" + "=" * 60)
    print("EVALUATING:", config["name"])
    print("=" * 60)

    # Load the best saved model
    model = tf.keras.models.load_model(
        f"saved_models/{model_key}.keras",
        compile=False
    )

    # Test data without augmentation or shuffling
    test_ds = create_dataset(
        test_df,
        training=False,
        normalize=config["normalize"]
    )

    y_true = []
    y_pred = []
    all_probabilities = []

    inference_time = 0.0

    # Warm-up: exclude first-call initialization
    for images, _ in test_ds.take(1):
        model(images, training=False).numpy()

    # Evaluate all test images
    for images, labels in test_ds:

        start_time = time.perf_counter()

        probabilities = model(
            images,
            training=False
        ).numpy()

        inference_time += (
            time.perf_counter() - start_time
        )

        y_true.extend(
            np.argmax(labels.numpy(), axis=1)
        )

        y_pred.extend(
            np.argmax(probabilities, axis=1)
        )

        all_probabilities.extend(probabilities)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    all_probabilities = np.array(all_probabilities)

    assert len(y_true) == len(test_df)
    assert len(y_pred) == len(test_df)

    np.testing.assert_array_equal(
        y_true,
        test_df["label"].to_numpy()
    )

    # Evaluation metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    test_loss = float(
        tf.reduce_mean(
            tf.keras.losses.categorical_crossentropy(
                tf.one_hot(y_true, NUM_CLASSES),
                all_probabilities
            )
        ).numpy()
    )

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).transpose().to_csv(
        f"results/{model_key}_classification_report.csv"
    )

    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            target_names=class_names,
            zero_division=0
        )
    )

    # Confusion matrix
    plot_confusion_matrix(
        y_true,
        y_pred,
        model_key
    )

    # Save individual predictions
    predictions_df = pd.DataFrame({
        "filepath": test_df["filepath"].tolist(),
        "actual_class": [
            class_names[i] for i in y_true
        ],
        "predicted_class": [
            class_names[i] for i in y_pred
        ],
        "confidence": np.max(
            all_probabilities,
            axis=1
        ),
        "correct": y_true == y_pred
    })

    predictions_df.to_csv(
        f"results/{model_key}_predictions.csv",
        index=False
    )

    # Load training information
    with open(
        f"results/{model_key}_summary.json",
        "r"
    ) as f:
        training_summary = json.load(f)

    summary = {
        "model": config["name"],
        "test_images": int(len(y_true)),
        "correct_predictions": int(
            np.sum(y_true == y_pred)
        ),
        "incorrect_predictions": int(
            np.sum(y_true != y_pred)
        ),
        "test_accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "test_loss": test_loss,
        "best_validation_accuracy":
            training_summary["best_validation_accuracy"],
        "total_parameters":
            training_summary["total_parameters"],
        "trainable_parameters":
            training_summary["trainable_parameters"],
        "epochs_completed":
            training_summary["epochs_completed"],
        "best_epoch":
            training_summary["best_epoch"],
        "training_time_seconds":
            training_summary["training_time_seconds"],
        "inference_time_seconds": float(inference_time),
        "inference_ms_per_image": float(
            inference_time / len(y_true) * 1000
        ),
        "model_size_mb": float(
            os.path.getsize(
                f"saved_models/{model_key}.keras"
            ) / (1024 ** 2)
        )
    }

    with open(
        f"results/{model_key}_evaluation.json",
        "w"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n===== EVALUATION SUMMARY =====")

    for key, value in summary.items():
        print(f"{key}: {value}")

    del model, test_ds
    tf.keras.backend.clear_session()
    gc.collect()

    return summary


def compare_models(results_df):

    results_df.to_csv(
        "results/models_comparison.csv",
        index=False
    )

    # Compare classification metrics
    metrics = [
        "test_accuracy",
        "precision",
        "recall",
        "f1_score"
    ]

    comparison = (
        results_df
        .set_index("model")[metrics] * 100
    )

    ax = comparison.plot(
        kind="bar",
        figsize=(13, 7),
        width=0.8
    )

    plt.title("Models Performance Comparison")
    plt.ylabel("Score (%)")
    plt.xlabel("Model")
    plt.ylim(0, 110)
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f",
            fontsize=8
        )

    plt.tight_layout()

    plt.savefig(
        "results/models_performance_comparison.png",
        dpi=300
    )

    plt.close()

    # Compare training time
    plt.figure(figsize=(9, 6))

    plt.bar(
        results_df["model"],
        results_df["training_time_seconds"]
    )

    plt.title("Training Time Comparison")
    plt.ylabel("Time (seconds)")
    plt.tight_layout()

    plt.savefig(
        "results/training_time_comparison.png",
        dpi=300
    )

    plt.close()

    # Compare number of parameters
    plt.figure(figsize=(9, 6))

    plt.bar(
        results_df["model"],
        results_df["total_parameters"]
    )

    plt.title("Model Complexity Comparison")
    plt.ylabel("Total Parameters")
    plt.ticklabel_format(
        style="plain",
        axis="y"
    )

    plt.tight_layout()

    plt.savefig(
        "results/parameters_comparison.png",
        dpi=300
    )

    plt.close()

    # Compare inference time
    plt.figure(figsize=(9, 6))

    plt.bar(
        results_df["model"],
        results_df["inference_ms_per_image"]
    )

    plt.title("Inference Time Comparison")
    plt.ylabel("Milliseconds per Image")
    plt.tight_layout()

    plt.savefig(
        "results/inference_time_comparison.png",
        dpi=300
    )

    plt.close()


if __name__ == "__main__":

    print("Available GPUs:",
          tf.config.list_physical_devices("GPU"))

    print("Test images:", len(test_df))
    print("Classes:", class_names)

    with open(
        "saved_models/class_names.json",
        "r"
    ) as f:
        saved_classes = json.load(f)

    assert saved_classes == class_names, (
        "Class names order mismatch!"
    )

    all_results = []

    for model_key in MODEL_CONFIGS:

        result = evaluate_model(model_key)
        all_results.append(result)

    results_df = pd.DataFrame(all_results)

    compare_models(results_df)

    print("\n" + "=" * 60)
    print("FINAL MODELS COMPARISON")
    print("=" * 60)

    print(
        results_df[[
            "model",
            "test_accuracy",
            "precision",
            "recall",
            "f1_score",
            "inference_ms_per_image"
        ]].to_string(index=False)
    )

    print("\nEVALUATION COMPLETED!")
    print("All results saved in results/")
