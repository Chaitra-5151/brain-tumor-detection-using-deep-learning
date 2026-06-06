import cv2
import numpy as np
import tensorflow as tf
from config import IMAGE_SIZE
from logger import get_logger

logger = get_logger("preprocess")

def apply_noise_reduction(image):
    """Applies bilateral filtering to reduce noise while preserving edges."""
    try:
        # OpenCV bilateralFilter requires uint8
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        
        # Apply bilateral filter (d=9, sigmaColor=75, sigmaSpace=75)
        denoised = cv2.bilateralFilter(image, 9, 75, 75)
        return denoised
    except Exception as e:
        logger.warning("Noise reduction failed, returning original: %s", str(e))
        return image

def apply_clahe(image):
    """Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) to grayscale/RGB images."""
    try:
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
            
        # If RGB, convert to LAB to apply CLAHE to L channel (preserving color channels)
        if len(image.shape) == 3 and image.shape[2] == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
            return enhanced
        else:
            # Grayscale
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(image)
    except Exception as e:
        logger.warning("CLAHE enhancement failed, returning original: %s", str(e))
        return image

def preprocess_image_for_inference(image_path):
    """Reads, resizes, denoises, enhances, and normalizes an image for model prediction."""
    try:
        # Load image with OpenCV (reads in BGR)
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found at {image_path}")
            
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Denoise
        image = apply_noise_reduction(image)
        
        # Enhance contrast
        image = apply_clahe(image)
        
        # Resize to VGG16 input shape
        image = cv2.resize(image, IMAGE_SIZE)
        
        # Convert to float32 and scale to [0, 1]
        image_normalized = image.astype(np.float32) / 255.0
        
        # Add batch dimension
        image_batch = np.expand_dims(image_normalized, axis=0)
        
        return image_batch, image
    except Exception as e:
        logger.error("Error preprocessing image for inference: %s", str(e), exc_info=True)
        raise

def preprocess_image_for_training(image_path):
    """Loads and preprocesses image without batch dimension (used in tf.data pipeline)."""
    try:
        # This is a numpy-based function wrapped or used directly
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found at {image_path}")
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = apply_noise_reduction(image)
        image = apply_clahe(image)
        image = cv2.resize(image, IMAGE_SIZE)
        image = image.astype(np.float32) / 255.0
        return image
    except Exception as e:
        logger.error("Error preprocessing image for training: %s", str(e), exc_info=True)
        raise

def get_data_augmentation_pipeline():
    """Returns a Keras Sequential model for on-the-fly data augmentation."""
    try:
        # Data augmentation using Keras layers
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
        ])
        return data_augmentation
    except Exception as e:
        logger.error("Failed to build data augmentation pipeline: %s", str(e))
        return None
