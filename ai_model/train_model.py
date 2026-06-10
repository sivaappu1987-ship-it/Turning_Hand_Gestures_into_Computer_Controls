import os
import numpy as np
import tensorflow as tf
try:
    from tensorflow.keras import layers, models
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except ImportError:
    try:
        from keras import layers, models
        from keras.preprocessing.image import ImageDataGenerator
    except ImportError:
        from keras._tf_keras.keras import layers, models
        from keras._tf_keras.keras.preprocessing.image import ImageDataGenerator


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'gesture_model.h5')

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 15


def create_model(num_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*IMAGE_SIZE, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def train():
    if not os.path.exists(DATASET_DIR):
        print('Dataset directory not found. Run collect_dataset.py first.')
        return

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.2,
    )

    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
    )

    validation_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
    )

    model = create_model(train_generator.num_classes)
    model.summary()
    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=EPOCHS,
        verbose=1,
    )

    model.save(MODEL_PATH)
    print(f'Model saved to {MODEL_PATH}')

    return history


if __name__ == '__main__':
    train()