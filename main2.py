import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import kagglehub
from PIL import Image, ImageDraw

# --- Configuration ---
BATCH_SIZE = 32
IMG_SIZE = (160, 160)
INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 10
MODEL_SAVE_PATH = "crack_classifier_model_v3.keras" # Saving as a new, more robust version

def add_hard_negatives(data_dir, num_images=500, img_size=IMG_SIZE):
    """
    Generates images with straight lines and corners to act as "hard negatives"
    and adds them to the 'Negative' class to reduce false positives on joints.
    """
    print(f"--- Starting Hard Negative Mining ---")
    negative_class_path = os.path.join(data_dir, "Negative")
    if not os.path.exists(negative_class_path):
        print(f"Warning: 'Negative' directory not found at {negative_class_path}")
        return

    print(f"Generating {num_images} images with lines/corners and adding to 'Negative' class...")
    for i in range(num_images):
        # Create a light grey background, similar to concrete
        bg_color = np.random.randint(180, 240)
        image = Image.new('L', img_size, color=bg_color)
        draw = ImageDraw.Draw(image)

        # Draw 1-3 random lines to simulate joints, corners, etc.
        num_lines = np.random.randint(1, 4)
        for _ in range(num_lines):
            start_x = np.random.randint(0, img_size[0])
            start_y = np.random.randint(0, img_size[1])
            
            # Make lines mostly horizontal or vertical
            if np.random.rand() > 0.5:
                end_x = np.random.randint(0, img_size[0])
                end_y = start_y + np.random.randint(-5, 5) # Keep it mostly horizontal
            else:
                end_x = start_x + np.random.randint(-5, 5) # Keep it mostly vertical
                end_y = np.random.randint(0, img_size[1])

            # Line color is darker than background, like a joint
            line_color = np.random.randint(50, 150)
            line_width = np.random.randint(1, 3)
            draw.line([(start_x, start_y), (end_x, end_y)], fill=line_color, width=line_width)
        
        # Convert to RGB before saving
        image_rgb = image.convert('RGB')
        image_rgb.save(os.path.join(negative_class_path, f"hard_negative_{i}.jpg"))
    
    print("--- Hard Negative Mining Finished ---")


def download_and_prepare_dataset():
    """Downloads the dataset from Kaggle Hub and returns the path."""
    print("Downloading dataset from Kaggle Hub...")
    path = kagglehub.dataset_download("arunrk7/surface-crack-detection")
    print(f"Dataset ready at: {path}")
    return path

def create_datasets(data_dir):
    """Creates training and validation datasets from the image directory."""
    print("Creating training and validation datasets...")
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )
    
    class_names = train_dataset.class_names
    print(f"Classes found: {class_names}")

    AUTOTUNE = tf.data.AUTOTUNE
    train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
    validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)
    
    return train_dataset, validation_dataset, class_names

# The build_model and plot_history functions remain the same as before.
def build_model(input_shape, class_names):
    data_augmentation = keras.Sequential([layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.2), layers.RandomZoom(0.2)])
    base_model = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base_model.trainable = False
    inputs = keras.Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = keras.Model(inputs, outputs)
    return model, base_model

def plot_history(history, fine_tune_history=None):
    acc = history.history['accuracy'] + (fine_tune_history.history['accuracy'] if fine_tune_history else [])
    val_acc = history.history['val_accuracy'] + (fine_tune_history.history['val_accuracy'] if fine_tune_history else [])
    loss = history.history['loss'] + (fine_tune_history.history['loss'] if fine_tune_history else [])
    val_loss = history.history['val_loss'] + (fine_tune_history.history['val_loss'] if fine_tune_history else [])
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1); plt.plot(acc, label='Training Accuracy'); plt.plot(val_acc, label='Validation Accuracy')
    if fine_tune_history: plt.axvline(len(history.history['accuracy']) - 1, color='red', linestyle='--', label='Start Fine-Tuning')
    plt.legend(loc='lower right'); plt.title('Training and Validation Accuracy')
    plt.subplot(1, 2, 2); plt.plot(loss, label='Training Loss'); plt.plot(val_loss, label='Validation Loss')
    if fine_tune_history: plt.axvline(len(history.history['loss']) - 1, color='red', linestyle='--', label='Start Fine-Tuning')
    plt.legend(loc='upper right'); plt.title('Training and Validation Loss')
    plt.show()


if __name__ == '__main__':
    # 1. Get the data
    data_directory = download_and_prepare_dataset()
    
    # 2. Add Hard Negatives to the dataset to make the model smarter
    add_hard_negatives(data_directory, num_images=1000) # We add 1000 images of lines/joints
    
    # 3. Create TensorFlow datasets
    train_ds, val_ds, class_names = create_datasets(data_directory)
    
    # 4. Build the model
    model, base_model = build_model(input_shape=IMG_SIZE + (3,), class_names=class_names)
    
    # --- Model Compilation and Training (remains the same) ---
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()
    
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(filepath=MODEL_SAVE_PATH, save_best_only=True, monitor='val_accuracy', mode='max', verbose=1)
    early_stopping_callback = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True, verbose=1)

    print("\n--- Starting Initial Model Training ---")
    history = model.fit(train_ds, validation_data=val_ds, epochs=INITIAL_EPOCHS, callbacks=[checkpoint_callback, early_stopping_callback])

    print("\n--- Starting Fine-Tuning ---")
    base_model.trainable = True
    for layer in base_model.layers[:-40]: layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5), loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    fine_tune_history = model.fit(train_ds, validation_data=val_ds, epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS, initial_epoch=history.epoch[-1] + 1, callbacks=[checkpoint_callback, early_stopping_callback])

    print("--- Model Training Finished ---")
    print(f"\nBest model saved to {MODEL_SAVE_PATH}")
    
    plot_history(history, fine_tune_history)