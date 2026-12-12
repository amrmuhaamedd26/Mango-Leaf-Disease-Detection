
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

IMG_SIZE = (150, 150, 3)
NUM_CLASSES = 8
LEARNING_RATE = 0.001
SEED = 42


def build_efficientnet():

    tf.keras.utils.set_random_seed(SEED)

    # Load pretrained EfficientNetB0
    base_model = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=IMG_SIZE
    )

    # Freeze pretrained layers
    base_model.trainable = False

    inputs = layers.Input(shape=IMG_SIZE)

    # Extract features
    x = base_model(inputs, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        256,
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="EfficientNetB0_Transfer"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_efficientnet()

    model.summary()

    dummy_image = tf.zeros((1, 150, 150, 3))

    prediction = model(
        dummy_image,
        training=False
    )

    print("\n===== EFFICIENTNET MODEL TEST =====")

    print("Input Shape:", dummy_image.shape)
    print("Output Shape:", prediction.shape)
    print("Total Parameters:", model.count_params())

    print("Probability Sum:",
          tf.reduce_sum(prediction).numpy())

    print("\nEfficientNetB0 Built Successfully!")
