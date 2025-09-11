import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import kagglehub

# --- Configuration ---
BATCH_SIZE = 32
IMG_SIZE = (160, 160)
INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 10 # Epochs for the fine-tuning phase
MODEL_SAVE_PATH = "crack_classifier_model_v2.keras" # Saving as a new version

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

    # Configure dataset for performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
    validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)
    
    return train_dataset, validation_dataset, class_names

def build_model(input_shape, class_names):
    """Builds a model using MobileNetV2 for transfer learning."""
    # 1. Data Augmentation Layers
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
    ])

    # 2. Pre-trained Base Model (MobileNetV2)
    # We don't include the top (classification) layer of MobileNetV2
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False, 
        weights='imagenet'
    )
    base_model.trainable = False # Freeze the base model initially

    # 3. Build the full model
    inputs = keras.Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x) # Preprocess for MobileNetV2
    x = base_model(x, training=False) # Keep base model in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    # The final prediction layer
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = keras.Model(inputs, outputs)
    
    return model, base_model

def plot_history(history, fine_tune_history=None):
    """Plots combined training and validation accuracy and loss."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    if fine_tune_history:
        acc += fine_tune_history.history['accuracy']
        val_acc += fine_tune_history.history['val_accuracy']
        loss += fine_tune_history.history['loss']
        val_loss += fine_tune_history.history['val_loss']

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(acc, label='Training Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    if fine_tune_history:
        plt.axvline(len(history.history['accuracy']) - 1, color='red', linestyle='--', label='Start Fine-Tuning')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(loss, label='Training Loss')
    plt.plot(val_loss, label='Validation Loss')
    if fine_tune_history:
        plt.axvline(len(history.history['loss']) - 1, color='red', linestyle='--', label='Start Fine-Tuning')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.show()

if __name__ == '__main__':
    data_directory = download_and_prepare_dataset()
    train_ds, val_ds, class_names = create_datasets(data_directory)
    
    # Build the model using transfer learning
    model, base_model = build_model(input_shape=IMG_SIZE + (3,), class_names=class_names)
    
    # Compile for initial training
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    model.summary()
    
    # Define Callbacks
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_SAVE_PATH,
        save_best_only=True, # Only save the best model
        monitor='val_accuracy',
        mode='max',
        verbose=1
    )
    early_stopping_callback = tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=3, # Stop after 3 epochs with no improvement
        restore_best_weights=True,
        verbose=1
    )

    # --- Stage 1: Initial Training ---
    print("\n--- Starting Initial Model Training (with frozen base) ---")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        callbacks=[checkpoint_callback, early_stopping_callback]
    )

    # --- Stage 2: Fine-Tuning ---
    print("\n--- Starting Fine-Tuning (unfreezing some layers) ---")
    base_model.trainable = True # Unfreeze the base model
    # Freeze all layers except for the last few
    for layer in base_model.layers[:-40]:
        layer.trainable = False

    # Re-compile with a very low learning rate for fine-tuning
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    fine_tune_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS, # Continue epoch count
        initial_epoch=history.epoch[-1] + 1,
        callbacks=[checkpoint_callback, early_stopping_callback]
    )

    print("--- Model Training Finished ---")
    print(f"\nBest model saved to {MODEL_SAVE_PATH}")
    
    # Visualize training results
    plot_history(history, fine_tune_history)