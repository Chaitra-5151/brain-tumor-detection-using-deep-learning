import os
import cv2
import numpy as np
import tensorflow as tf

import config
from logger import get_logger
from preprocess import preprocess_image_for_inference
from model import make_gradcam_heatmap
from keras_compat import load_model_compat

logger = get_logger("predict")

# Global variable to cache the loaded model
_MODEL_CACHE = None

def load_prediction_model():
    """Loads and caches the trained model to speed up multiple inferences."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        if not os.path.exists(config.MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {config.MODEL_PATH}. Please run training first.")
        logger.info("Loading model into memory cache...")
        _MODEL_CACHE = load_model_compat(config.MODEL_PATH)
        logger.info("Model loaded successfully.")
    return _MODEL_CACHE

def superimpose_heatmap(original_image, heatmap, alpha=0.4):
    """
    Superimposes a Grad-CAM heatmap onto the original image.
    
    Args:
        original_image: RGB image numpy array (224, 224, 3)
        heatmap: 2D numpy array containing normalized activation values (0 to 1)
        alpha: Transparency factor of the heatmap overlay
    """
    try:
        # Convert heatmap to 0-255 uint8 range
        heatmap_uint8 = np.uint8(255 * heatmap)
        
        # Apply JET colormap
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Convert colormap BGR (OpenCV default) to RGB
        heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        
        # Ensure image is in 0-255 uint8 format
        if original_image.max() <= 1.0:
            original_image = np.uint8(255 * original_image)
            
        # Superimpose
        superimposed_img = heatmap_color_rgb * alpha + original_image * (1.0 - alpha)
        superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
        
        return superimposed_img
    except Exception as e:
        logger.error("Failed to superimpose heatmap: %s", str(e), exc_info=True)
        return original_image

def predict_mri(image_path, save_heatmap=True):
    """
    Performs inference on a single brain MRI image.
    
    Returns:
        dict: containing class_name, confidence, original_image_path, and heatmap_image_path.
    """
    try:
        # 1. Load model
        model = load_prediction_model()
        
        # 2. Preprocess image
        # image_batch is shape (1, 224, 224, 3), processed_img is shape (224, 224, 3)
        image_batch, processed_img = preprocess_image_for_inference(image_path)
        
        # 3. Predict
        preds = model.predict(image_batch, verbose=0)[0]

        # If the model output is not already normalized, convert it to a
        # probability distribution using softmax.
        if np.any(preds < 0) or not np.isclose(np.sum(preds), 1.0, atol=1e-3):
            probs = tf.nn.softmax(preds).numpy()
            logger.info("Normalized raw model output into softmax probabilities.")
        else:
            probs = preds

        pred_idx = int(np.argmax(probs))
        class_probabilities = [float(p) for p in probs]
        confidence = float(class_probabilities[pred_idx])
        confidence = min(max(confidence, 0.0), 1.0)
        predicted_class = config.CLASS_NAMES[pred_idx]
        
        logger.info("Predicted: %s with confidence %.2f%%", predicted_class, confidence * 100)
        
        # 4. Generate Grad-CAM Heatmap
        heatmap_path = ""
        if save_heatmap:
            # Generate raw heatmap (14, 14) or similar
            heatmap = make_gradcam_heatmap(image_batch, model)
            
            # Resize heatmap to match preprocessed image shape
            heatmap_resized = cv2.resize(heatmap, (processed_img.shape[1], processed_img.shape[0]))
            
            # Superimpose
            overlay_img = superimpose_heatmap(processed_img, heatmap_resized)
            
            # Define output path
            base_filename = os.path.basename(image_path)
            name, ext = os.path.splitext(base_filename)
            heatmap_filename = f"{name}_gradcam{ext}"
            heatmap_path = os.path.join(config.UPLOAD_FOLDER, heatmap_filename)
            
            # Save using OpenCV (BGR conversion needed)
            cv2.imwrite(heatmap_path, cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))
            logger.info("Saved Grad-CAM overlay to %s", heatmap_path)
            
        return {
            "prediction_class": predicted_class,
            "confidence": confidence,
            "class_names": config.CLASS_NAMES,
            "class_probabilities": class_probabilities,
            "original_filename": os.path.basename(image_path),
            "heatmap_filename": os.path.basename(heatmap_path) if heatmap_path else ""
        }
        
    except Exception as e:
        logger.error("Error during prediction on %s: %s", image_path, str(e), exc_info=True)
        raise
