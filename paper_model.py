
import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (150, 150, 3)
NUM_CLASSES = 8
LEARNING_RATE = 0.001
SEED = 42


def build_paper_model():

    tf.keras.utils.set_random_seed(SEED)

    model = models.Sequential(
        name="Paper_Custom_CNN"
    )

    model.add(layers.Input(shape=IMG_SIZE))

    # Convolutional Blocks
    filters = [64, 128, 256, 512]
    dropout_rates = [0.3, 0.4, 0.5, 0.5]

    for i, (num_filters, dropout_rate) in enumerate(
        zip(filters, dropout_rates), start=1
    ):

        # First Convolution
        model.add(layers.Conv2D(
            num_filters,
            (3, 3),
            padding="same",
            activation="relu",
            name=f"block{i}_conv1"
        ))

        model.add(layers.BatchNormalization(
            name=f"block{i}_bn1"
        ))

        # Second Convolution
        model.add(layers.Conv2D(
            num_filters,
            (3, 3),
            padding="same",
            activation="relu",
            name=f"block{i}_conv2"
        ))

        model.add(layers.BatchNormalization(
            name=f"block{i}_bn2"
        ))

        # Max Pooling
        model.add(layers.MaxPooling2D(
            pool_size=(2, 2),
            name=f"block{i}_pool"
        ))

        # Dropout
        model.add(layers.Dropout(
            dropout_rate,
            name=f"block{i}_dropout"
        ))

    # Feature Aggregation
    model.add(layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    ))

    # Classification Head
    model.add(layers.Dense(
        1024,
        activation="relu",
        name="dense_1024"
    ))

    model.add(layers.BatchNormalization(
        name="dense_bn"
    ))

    model.add(layers.Dropout(
        0.5,
        name="dense_dropout"
    ))

    # Output Layer
    model.add(layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="predictions"
    ))

    # Compile Model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_paper_model()

    model.summary()

    # Test Model
    dummy_image = tf.zeros((1, 150, 150, 3))

    prediction = model(
        dummy_image,
        training=False
    )

    print("\n===== PAPER MODEL TEST =====")

    print("Input Shape:", dummy_image.shape)
    print("Output Shape:", prediction.shape)
    print("Total Parameters:", model.count_params())

    print("Probability Sum:",
          tf.reduce_sum(prediction).numpy())

    print("\nPaper Custom CNN Built Successfully!")
