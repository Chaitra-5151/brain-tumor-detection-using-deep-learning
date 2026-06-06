import os
import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger

import config
from logger import get_logger
from model import build_model
from preprocess import get_data_augmentation_pipeline

logger = get_logger("train")

def load_datasets():
    """Loads training and validation datasets from the mock data directory."""
    logger.info("Loading datasets from: %s", config.MOCK_DATA_DIR)
    
    train_dir = os.path.join(config.MOCK_DATA_DIR, "train")
    val_dir = os.path.join(config.MOCK_DATA_DIR, "val")
    
    # Check if directories exist and have contents
    if not os.path.exists(train_dir) or not os.listdir(train_dir):
        raise FileNotFoundError(f"Training data not found in {train_dir}. Please run generate_synthetic_data.py first.")
        
    # Load using Keras utility
    train_dataset = image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=config.CLASS_NAMES,
        color_mode="rgb",
        batch_size=config.BATCH_SIZE,
        image_size=config.IMAGE_SIZE,
        shuffle=True,
        seed=42
    )
    
    val_dataset = image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=config.CLASS_NAMES,
        color_mode="rgb",
        batch_size=config.BATCH_SIZE,
        image_size=config.IMAGE_SIZE,
        shuffle=False
    )
    
    # Scale images from [0, 255] to [0, 1]
    normalization_layer = tf.keras.layers.Rescaling(1./255)
    train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
    val_dataset = val_dataset.map(lambda x, y: (normalization_layer(x), y))
    
    # Prefetch for performance
    train_dataset = train_dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_dataset = val_dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return train_dataset, val_dataset

def train():
    """Builds, trains, and saves the Brain Tumor Detection model."""
    try:
        # 1. Load datasets
        train_ds, val_ds = load_datasets()
        
        # 2. Get data augmentation pipeline
        data_augmentation = get_data_augmentation_pipeline()
        if data_augmentation:
            # Map augmentation on train dataset
            train_ds = train_ds.map(
                lambda x, y: (data_augmentation(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE
            )
            logger.info("Data augmentation pipeline successfully mapped to training dataset.")
            
        # 3. Build model with optional fine-tuning
        model = build_model(fine_tune_layers=config.FINE_TUNE_LAYERS)

        # 4. Set up Callbacks
        checkpoint_dir = os.path.dirname(config.MODEL_PATH)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = ModelCheckpoint(
            config.MODEL_PATH,
            monitor="val_loss",
            verbose=1,
            save_best_only=True,
            mode="min"
        )
        
        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=5,
            verbose=1,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=3,
            verbose=1,
            min_lr=1e-6
        )
        
        # CSVLogger to save training history details
        csv_log_file = os.path.join(config.OUTPUT_DIR, "training_log.csv")
        csv_logger = CSVLogger(csv_log_file, append=False)
        
        callbacks = [checkpoint, early_stop, reduce_lr, csv_logger]
        
        # 5. Model fitting
        logger.info("Starting model training for %d epochs...", config.EPOCHS)
        history = model.fit(
            train_ds,
            epochs=config.EPOCHS,
            validation_data=val_ds,
            callbacks=callbacks
        )
        
        logger.info("Training completed. Model saved at %s", config.MODEL_PATH)
        
        # 6. Save model history plot
        save_history_plots(history)
        
    except Exception as e:
        logger.error("Error during model training: %s", str(e), exc_info=True)
        raise

def save_history_plots(history):
    """Generates and saves model training and validation loss/accuracy plots."""
    try:
        import matplotlib.pyplot as plt
        
        logger.info("Generating training performance plots...")
        acc = history.history["accuracy"]
        val_acc = history.history["val_accuracy"]
        loss = history.history["loss"]
        val_loss = history.history["val_loss"]
        
        epochs_range = range(len(acc))
        
        plt.figure(figsize=(12, 5))
        
        # Accuracy plot
        plt.subplot(1, 2, 1)
        plt.plot(epochs_range, acc, label="Training Accuracy", color="#3b82f6")
        plt.plot(epochs_range, val_acc, label="Validation Accuracy", color="#10b981")
        plt.legend(loc="lower right")
        plt.title("Training and Validation Accuracy")
        plt.xlabel("Epochs")
        plt.ylabel("Accuracy")
        plt.grid(True, linestyle="--", alpha=0.5)
        
        # Loss plot
        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, loss, label="Training Loss", color="#ef4444")
        plt.plot(epochs_range, val_loss, label="Validation Loss", color="#f59e0b")
        plt.legend(loc="upper right")
        plt.title("Training and Validation Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.grid(True, linestyle="--", alpha=0.5)
        
        os.makedirs(os.path.dirname(config.HISTORY_PLOT_PATH), exist_ok=True)
        plt.tight_layout()
        plt.savefig(config.HISTORY_PLOT_PATH, dpi=150)
        plt.close()
        logger.info("Performance plots saved successfully at %s", config.HISTORY_PLOT_PATH)
        
    except Exception as e:
        logger.error("Failed to generate history plots: %s", str(e), exc_info=True)

if __name__ == "__main__":
    train()
