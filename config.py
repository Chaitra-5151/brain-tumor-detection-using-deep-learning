import os

# Base Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MOCK_DATA_DIR = os.path.join(BASE_DIR, "mock_data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
DB_PATH = os.path.join(BASE_DIR, "predictions.db")

# Image Preprocessing Settings
IMAGE_SIZE = (224, 224)  # Required for VGG16
IMAGE_CHANNELS = 3
INPUT_SHAPE = (224, 224, 3)

# Classes
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = len(CLASS_NAMES)

# Model Training Parameters
BATCH_SIZE = 16
EPOCHS = 25
LEARNING_RATE = 1e-4
FINE_TUNE_LAYERS = 4

VALIDATION_SPLIT = 0.2

# Paths for outputs
MODEL_PATH = os.path.join(OUTPUT_DIR, "brain_tumor_model.keras")
HISTORY_PLOT_PATH = os.path.join(OUTPUT_DIR, "training_history.png")
CONFUSION_MATRIX_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
ROC_CURVE_PATH = os.path.join(OUTPUT_DIR, "roc_curve.png")

# Create directories if they do not exist
for directory in [DATA_DIR, MOCK_DATA_DIR, OUTPUT_DIR, UPLOAD_FOLDER]:
    os.makedirs(directory, exist_ok=True)
