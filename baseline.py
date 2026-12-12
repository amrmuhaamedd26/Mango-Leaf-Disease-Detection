
import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (150, 150, 3)
NUM_CLASSES = 8
LEARNING_RATE = 0.001
SEED = 42


def build_baseline():

    tf.keras.utils.set_random_seed(SEED)

    model = models.Sequential([

        layers.Input(shape=IMG_SIZE),

        # Convolutional Block 1
        layers.Conv2D(
            32, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        # Convolutional Block 2
        layers.Conv2D(
            64, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        # Convolutional Block 3
        layers.Conv2D(
            128, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        # Classification
        layers.GlobalAveragePooling2D(),

        layers.Dense(128, activation="relu"),

        layers.Dropout(0.3),

        layers.Dense(
            NUM_CLASSES,
            activation="softmax"
        )

    ], name="Baseline_CNN")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_baseline()

    model.summary()

    # Test model using a dummy image
    dummy_image = tf.zeros((1, 150, 150, 3))

    prediction = model(
        dummy_image,
        training=False
    )

    print("\n===== BASELINE MODEL TEST =====")
    print("Input Shape:", dummy_image.shape)
    print("Output Shape:", prediction.shape)
    print("Total Parameters:", model.count_params())
    print("Probability Sum:",
          tf.reduce_sum(prediction).numpy())

    print("\nBaseline CNN Built Successfully!")
