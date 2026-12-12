
import os
import json
import time
from pathlib import Path

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import gradio as gr
import tensorflow as tf
import numpy as np
import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "saved_models"
RESULTS_DIR = BASE_DIR / "results"

IMG_SIZE = (150, 150)

MODEL_CONFIGS = {
    "Baseline CNN": {
        "key": "baseline",
        "normalize": True
    },
    "Paper CNN": {
        "key": "paper_cnn",
        "normalize": True
    },
    "EfficientNetB0": {
        "key": "efficientnet",
        "normalize": False
    }
}

with open(
    MODELS_DIR / "class_names.json",
    "r"
) as f:
    CLASS_NAMES = json.load(f)


# ==================================================
# LOAD TRAINED MODELS
# ==================================================

MODELS = {}

print("Available GPUs:",
      tf.config.list_physical_devices("GPU"))

for name, config in MODEL_CONFIGS.items():

    print(f"Loading {name}...")

    MODELS[name] = tf.keras.models.load_model(
        MODELS_DIR / f"{config['key']}.keras",
        compile=False
    )

print("All models loaded successfully!")


# ==================================================
# DISEASE INFORMATION
# ==================================================

DISEASE_INFO = {
    "Anthracnose":
        "A fungal disease commonly associated with dark "
        "spots and lesions on mango leaves.",

    "Bacterial Canker":
        "A bacterial disease that can cause dark, angular "
        "lesions on mango leaves.",

    "Cutting Weevil":
        "Insect-related damage caused by leaf-cutting "
        "weevils feeding on mango leaves.",

    "Die Back":
        "A disease associated with progressive drying "
        "and deterioration of shoots and branches.",

    "Gall Midge":
        "Insect-related damage that may produce small "
        "galls and abnormal growth on leaves.",

    "Healthy":
        "The model predicts that the leaf belongs "
        "to the healthy class.",

    "Powdery Mildew":
        "A fungal disease commonly associated with "
        "white powder-like growth on plant surfaces.",

    "Sooty Mould":
        "Dark fungal growth on plant surfaces, often "
        "associated with insect-produced honeydew."
}


# ==================================================
# IMAGE PREPROCESSING
# ==================================================

def preprocess_image(image, model_name):

    if image is None:
        raise gr.Error("Please upload a mango leaf image.")

    image = image.convert("RGB")

    image = tf.convert_to_tensor(
        np.array(image),
        dtype=tf.float32
    )

    image = tf.image.resize(image, IMG_SIZE)

    image = tf.clip_by_value(
        image,
        0.0,
        255.0
    )

    if MODEL_CONFIGS[model_name]["normalize"]:
        image = image / 255.0

    image = tf.expand_dims(image, axis=0)

    return image


# ==================================================
# SINGLE MODEL INFERENCE
# ==================================================

def run_prediction(image, model_name):

    processed_image = preprocess_image(
        image,
        model_name
    )

    start_time = time.perf_counter()

    probabilities = MODELS[model_name](
        processed_image,
        training=False
    ).numpy()[0]

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        probabilities[predicted_index]
    )

    scores = {
        name: float(probability)
        for name, probability in zip(
            CLASS_NAMES,
            probabilities
        )
    }

    return (
        predicted_class,
        confidence,
        scores,
        elapsed_ms
    )


# ==================================================
# DISEASE PREDICTION TAB
# ==================================================

def predict_disease(image, model_name):

    disease, confidence, scores, elapsed = (
        run_prediction(image, model_name)
    )

    result = (
        f"## {disease}\n\n"
        f"**Confidence:** {confidence * 100:.2f}%\n\n"
        f"**Selected Model:** {model_name}\n\n"
        f"**Inference Time:** {elapsed:.2f} ms"
    )

    if confidence < 0.70:
        result += (
            "\n\n**Warning:** Low prediction confidence. "
            "Try uploading a clearer mango leaf image."
        )

    description = DISEASE_INFO.get(
        disease,
        "No additional information available."
    )

    return result, scores, description


# ==================================================
# COMPARE ALL MODELS
# ==================================================

def compare_predictions(image):

    if image is None:
        raise gr.Error("Please upload a mango leaf image.")

    rows = []
    all_scores = {}

    for model_name in MODEL_CONFIGS:

        disease, confidence, scores, elapsed = (
            run_prediction(image, model_name)
        )

        rows.append({
            "Model": model_name,
            "Prediction": disease,
            "Confidence (%)": round(
                confidence * 100, 2
            ),
            "Inference (ms)": round(elapsed, 2)
        })

        all_scores[model_name] = scores

    predictions = [
        row["Prediction"]
        for row in rows
    ]

    if len(set(predictions)) == 1:

        agreement = (
            "### Model Agreement\n\n"
            f"All three models predict: "
            f"**{predictions[0]}**"
        )

    else:

        agreement = (
            "### Model Disagreement\n\n"
            "The models produced different predictions. "
            "Review their confidence scores."
        )

    return (
        pd.DataFrame(rows),
        agreement,
        all_scores["Baseline CNN"],
        all_scores["Paper CNN"],
        all_scores["EfficientNetB0"]
    )


# ==================================================
# LOAD EVALUATION RESULTS
# ==================================================

def load_comparison_table():

    df = pd.read_csv(
        RESULTS_DIR / "models_comparison.csv"
    )

    percentage_columns = [
        "best_validation_accuracy",
        "test_accuracy",
        "precision",
        "recall",
        "f1_score"
    ]

    for column in percentage_columns:

        df[column] = (
            df[column] * 100
        ).round(2)

    df["training_time_seconds"] = (
        df["training_time_seconds"].round(2)
    )

    df["inference_ms_per_image"] = (
        df["inference_ms_per_image"].round(3)
    )

    df["model_size_mb"] = (
        df["model_size_mb"].round(2)
    )

    columns = {
        "model": "Model",
        "best_validation_accuracy": "Validation Accuracy (%)",
        "test_accuracy": "Test Accuracy (%)",
        "precision": "Precision (%)",
        "recall": "Recall (%)",
        "f1_score": "F1-Score (%)",
        "correct_predictions": "Correct Predictions",
        "incorrect_predictions": "Incorrect Predictions",
        "total_parameters": "Parameters",
        "training_time_seconds": "Training Time (s)",
        "inference_ms_per_image": "Inference (ms/image)",
        "model_size_mb": "Model Size (MiB)"
    }

    return df[list(columns)].rename(
        columns=columns
    )


def load_model_evaluation(model_name):

    key = MODEL_CONFIGS[model_name]["key"]

    with open(
        RESULTS_DIR / f"{key}_evaluation.json",
        "r"
    ) as f:
        summary = json.load(f)

    report = pd.read_csv(
        RESULTS_DIR /
        f"{key}_classification_report.csv"
    )

    report.rename(
        columns={report.columns[0]: "Class"},
        inplace=True
    )

    report = report.round(4)

    details = (
        f"### {model_name}\n\n"
        f"**Test Accuracy:** "
        f"{summary['test_accuracy'] * 100:.2f}%\n\n"
        f"**Precision:** "
        f"{summary['precision'] * 100:.2f}%\n\n"
        f"**Recall:** "
        f"{summary['recall'] * 100:.2f}%\n\n"
        f"**F1-Score:** "
        f"{summary['f1_score'] * 100:.2f}%\n\n"
        f"**Correct Predictions:** "
        f"{summary['correct_predictions']} / "
        f"{summary['test_images']}\n\n"
        f"**Incorrect Predictions:** "
        f"{summary['incorrect_predictions']}"
    )

    matrix_path = str(
        RESULTS_DIR /
        f"{key}_confusion_matrix.png"
    )

    return details, matrix_path, report


# ==================================================
# LOAD TRAINING RESULTS
# ==================================================

def load_training_analysis(model_name):

    key = MODEL_CONFIGS[model_name]["key"]

    with open(
        RESULTS_DIR / f"{key}_summary.json",
        "r"
    ) as f:
        summary = json.load(f)

    details = (
        f"### {model_name} Training Summary\n\n"
        f"**Total Parameters:** "
        f"{summary['total_parameters']:,}\n\n"
        f"**Trainable Parameters:** "
        f"{summary['trainable_parameters']:,}\n\n"
        f"**Completed Epochs:** "
        f"{summary['epochs_completed']}\n\n"
        f"**Best Epoch:** "
        f"{summary['best_epoch']}\n\n"
        f"**Best Validation Accuracy:** "
        f"{summary['best_validation_accuracy'] * 100:.2f}%\n\n"
        f"**Training Time:** "
        f"{summary['training_time_seconds']:.2f} seconds"
    )

    history = pd.read_csv(
        RESULTS_DIR / f"{key}_history.csv"
    )

    graph = str(
        RESULTS_DIR / f"{key}_training.png"
    )

    return details, graph, history.round(4)


# ==================================================
# INTERFACE STYLING
# ==================================================

CSS = """
.gradio-container {
    max-width: 1450px !important;
    margin: auto !important;
}

#main-header {
    text-align: center;
    background: linear-gradient(
        135deg, #14532d, #15803d
    );
    color: white !important;
    padding: 28px;
    border-radius: 18px;
    margin-bottom: 15px;
}

#main-header h1,
#main-header p {
    color: white !important;
}

#prediction-result {
    border: 2px solid #16a34a;
    border-radius: 14px;
    padding: 18px;
}

#footer {
    text-align: center;
    opacity: 0.75;
    padding: 20px;
}
"""


# ==================================================
# BUILD GRADIO APPLICATION
# ==================================================

default_eval = load_model_evaluation(
    "EfficientNetB0"
)

default_training = load_training_analysis(
    "EfficientNetB0"
)

with gr.Blocks(
    title="Mango Leaf Disease Detection"
) as demo:

    gr.Markdown(
        """
# Mango Leaf Disease Detection

Deep Learning Classification System

**3 CNN Models | 8 Classes | 4,000 Images**
        """,
        elem_id="main-header"
    )

    gr.Markdown(
        """
Upload a mango leaf image to identify its predicted
disease class, compare trained models, and explore
their experimental performance.
        """
    )

    # ==============================================
    # TAB 1: DISEASE PREDICTION
    # ==============================================

    with gr.Tab("Disease Prediction"):

        with gr.Row():

            with gr.Column():

                input_image = gr.Image(
                    type="pil",
                    label="Upload Mango Leaf Image",
                    height=350
                )

                model_selector = gr.Dropdown(
                    choices=list(MODEL_CONFIGS),
                    value="EfficientNetB0",
                    label="Select Classification Model"
                )

                predict_button = gr.Button(
                    "Predict Disease",
                    variant="primary"
                )

                clear_button = gr.Button(
                    "Clear"
                )

            with gr.Column():

                prediction_result = gr.Markdown(
                    "## Waiting for an image...",
                    elem_id="prediction-result"
                )

                probabilities_output = gr.Label(
                    label="Class Probabilities",
                    num_top_classes=8
                )

                disease_description = gr.Textbox(
                    label="Disease Information",
                    lines=4,
                    interactive=False
                )

        predict_button.click(
            fn=predict_disease,
            inputs=[
                input_image,
                model_selector
            ],
            outputs=[
                prediction_result,
                probabilities_output,
                disease_description
            ]
        )

        clear_button.click(
            fn=lambda: (
                None,
                "## Waiting for an image...",
                None,
                ""
            ),
            outputs=[
                input_image,
                prediction_result,
                probabilities_output,
                disease_description
            ]
        )

    # ==============================================
    # TAB 2: MODEL COMPARISON
    # ==============================================

    with gr.Tab("Models Comparison"):

        gr.Markdown(
            """
## Compare All Three Models

Run the same image through all trained models
and compare their predictions.
            """
        )

        with gr.Row():

            comparison_image = gr.Image(
                type="pil",
                label="Upload Mango Leaf",
                height=300
            )

            with gr.Column():

                compare_button = gr.Button(
                    "Compare All Models",
                    variant="primary"
                )

                agreement_output = gr.Markdown()

        comparison_output = gr.Dataframe(
            headers=[
                "Model",
                "Prediction",
                "Confidence (%)",
                "Inference (ms)"
            ],
            interactive=False
        )

        with gr.Row():

            baseline_scores = gr.Label(
                label="Baseline CNN",
                num_top_classes=8
            )

            paper_scores = gr.Label(
                label="Paper CNN",
                num_top_classes=8
            )

            efficientnet_scores = gr.Label(
                label="EfficientNetB0",
                num_top_classes=8
            )

        compare_button.click(
            fn=compare_predictions,
            inputs=comparison_image,
            outputs=[
                comparison_output,
                agreement_output,
                baseline_scores,
                paper_scores,
                efficientnet_scores
            ]
        )

    # ==============================================
    # TAB 3: EVALUATION RESULTS
    # ==============================================

    with gr.Tab("Evaluation Results"):

        gr.Markdown(
            """
## Final Test Set Evaluation

All three models were evaluated using the same
held-out test set of **599 images**.

Precision, Recall and F1-Score use macro averaging.
            """
        )

        gr.Dataframe(
            value=load_comparison_table(),
            label="Final Models Comparison",
            interactive=False
        )

        gr.Image(
            value=str(
                RESULTS_DIR /
                "models_performance_comparison.png"
            ),
            label="Performance Comparison",
            interactive=False
        )

        evaluation_selector = gr.Dropdown(
            choices=list(MODEL_CONFIGS),
            value="EfficientNetB0",
            label="Select Model for Detailed Evaluation"
        )

        with gr.Row():

            evaluation_details = gr.Markdown(
                value=default_eval[0]
            )

            confusion_matrix_output = gr.Image(
                value=default_eval[1],
                label="Confusion Matrix",
                interactive=False
            )

        classification_report_output = gr.Dataframe(
            value=default_eval[2],
            label="Classification Report",
            interactive=False
        )

        evaluation_selector.change(
            fn=load_model_evaluation,
            inputs=evaluation_selector,
            outputs=[
                evaluation_details,
                confusion_matrix_output,
                classification_report_output
            ]
        )

    # ==============================================
    # TAB 4: TRAINING ANALYSIS
    # ==============================================

    with gr.Tab("Training Analysis"):

        gr.Markdown(
            "## Training Performance and Model Complexity"
        )

        training_selector = gr.Dropdown(
            choices=list(MODEL_CONFIGS),
            value="EfficientNetB0",
            label="Select Model"
        )

        with gr.Row():

            training_details = gr.Markdown(
                value=default_training[0]
            )

            training_graph = gr.Image(
                value=default_training[1],
                label="Training and Validation Curves",
                interactive=False
            )

        training_history = gr.Dataframe(
            value=default_training[2],
            label="Training History",
            interactive=False
        )

        training_selector.change(
            fn=load_training_analysis,
            inputs=training_selector,
            outputs=[
                training_details,
                training_graph,
                training_history
            ]
        )

        with gr.Row():

            gr.Image(
                value=str(
                    RESULTS_DIR /
                    "training_time_comparison.png"
                ),
                label="Training Time Comparison",
                interactive=False
            )

            gr.Image(
                value=str(
                    RESULTS_DIR /
                    "parameters_comparison.png"
                ),
                label="Model Complexity Comparison",
                interactive=False
            )

        gr.Image(
            value=str(
                RESULTS_DIR /
                "inference_time_comparison.png"
            ),
            label="Batch Inference Time Comparison",
            interactive=False
        )

    gr.Markdown(
        """
**Mango Leaf Disease Detection — Deep Learning Project**

TensorFlow | Keras | CNN | Transfer Learning | Gradio

Academic prototype. Predictions are not a substitute
for professional plant disease diagnosis.
        """,
        elem_id="footer"
    )


# ==================================================
# LAUNCH APPLICATION
# ==================================================

if __name__ == "__main__":

    demo.queue(
        default_concurrency_limit=1
    ).launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=False,
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="emerald"
        ),
        css=CSS
    )
