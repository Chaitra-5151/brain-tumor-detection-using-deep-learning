# NeuroScan AI: Brain Tumor Detection Using MRI Images

An end-to-end Deep Learning system designed to automate the detection and classification of brain tumors from axial MRI scans. The project leverages **VGG16 Transfer Learning** for feature extraction, **Grad-CAM** (Gradient-weighted Class Activation Mapping) for explainable clinical localization, and a premium **Flask dashboard** styled with glassmorphism for user interaction.

---

## 🌟 Resume-Ready Project Description

**Brain Tumor Detection & Explainable Localization System | Deep Learning / Full-Stack**
* Engineered a modular computer vision pipeline in Python using **TensorFlow/Keras** and **OpenCV** to classify axial brain MRI scans into four clinical categories (Glioma, Meningioma, Pituitary, or Normal) with high accuracy.
* Integrated **Grad-CAM (Gradient-Weighted Class Activation Mapping)** to calculate output gradients relative to the final convolutional layer of the VGG16 base network, generating interactive spatial heatmaps that locate tumors for clinical explainability.
* Designed an edge-preserving preprocessing pipeline utilizing **Bilateral Noise Filtering** and **Luminance-channel CLAHE (Contrast Limited Adaptive Histogram Equalization)** to boost signal-to-noise ratio in low-contrast scans.
* Built a premium, responsive glassmorphic dark-mode web interface using **Flask**, **Tailwind CSS**, and **Chart.js** displaying real-time prediction confidence, Grad-CAM toggles, and multi-class training evaluation history.
* Utilized an **SQLite database** to log diagnostic scans, confidence scores, and path associations, enabling persistent, queryable prediction registry histories.

---

## 📂 Project Structure

```
brain-tumor2/
│
├── config.py                 # Central configurations (hyperparameters, image dimensions, paths)
├── logger.py                 # Custom logger setup for stdout and file logging
├── database.py               # SQLite interface for logging predictions
├── preprocess.py             # Preprocessing utilities (CLAHE, resizing, noise reduction, augmentation)
├── model.py                  # Model architecture (VGG16 transfer learning base + Grad-CAM hook)
├── train.py                  # Model training and checkpoints
├── evaluate.py               # Validation and generation of Confusion Matrix & ROC curves
├── predict.py                # Prediction service and Grad-CAM generation
├── generate_synthetic_data.py# Utility to generate mock brain MRI datasets
│
├── app.py                    # Flask server
├── templates/
│   ├── base.html             # Base layout (Tailwind CSS, fonts, dark theme)
│   ├── index.html            # Main upload and dashboard
│   ├── history.html          # DB logs table and metrics
│   └── dashboard.html        # Visualizations of model performance
│   
├── static/
│   ├── css/
│   │   └── style.css         # Glassmorphism and animations
│   ├── js/
│   │   └── main.js           # Client-side form handling and chart rendering
│   └── uploads/              # Uploaded MRI files (and their Grad-CAM outputs)
│
├── requirements.txt          # Python dependencies
├── ARCHITECTURE.md           # Architecture, schema, and Grad-CAM details
└── VIVA_PREP.md              # Viva and Interview preparation guide
```

---

## 🛠️ Step-by-Step Setup & Installation

Follow these instructions to run the project locally on your system.

### Prerequisites
Make sure you have Python (version 3.8 to 3.12) installed on your system.

### 1. Set Up Virtual Environment
Open your terminal (PowerShell or Bash) and navigate to the project directory:

```bash
# Create a virtual environment named 'venv'
python -m venv venv

# Activate the virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies
Install all required libraries listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 3. Generate Synthetic Data
To enable training the model immediately without waiting to download multi-gigabyte datasets, run the mock data generator script. It creates realistic simulated MRIs representing the brain structure, ventricles, and tumors (gliomas, meningiomas, pituitaries) or normal tissue:

```bash
python generate_synthetic_data.py
```
This writes images to the `mock_data/train/` and `mock_data/val/` directories.

### 4. Train the Model
Train the Transfer Learning VGG16 model on the generated dataset. It runs training, applies callbacks (Early Stopping, Checkpoints, learning rate scheduler), saves the model as a `.keras` file, and saves the accuracy/loss plots:

```bash
python train.py
```

### 5. Evaluate the Model
Evaluate the trained model on the validation dataset to compile precision/recall metrics, confusion matrix, and ROC curves:

```bash
python evaluate.py
```

### 6. Launch the Web Application
Run the Flask server:

```bash
python app.py
```

Open your web browser and go to:
**`http://localhost:5000`**

---

## 🔬 Core Algorithms & Workflow

1. **Preprocessing**: The user uploads an image. The backend applies an OpenCV bilateral filter for edge-preserving denoising, converts the image to LAB color space to apply Contrast Limited Adaptive Histogram Equalization (CLAHE) on the L channel, and resizes it to $224 \times 224 \times 3$.
2. **Feature Extraction**: The preprocessed image is fed into a VGG16 base network. High-level spatial activations are captured.
3. **Classification**: The features pass through a Global Average Pooling layer, a Dense layer (256 nodes, L2 regularization, Dropout=0.5), and a final Softmax output layer.
4. **Localization (Grad-CAM)**: The class prediction score is backpropagated to the last convolutional layer of VGG16 (`block5_conv3`). Gradients are average-pooled to weight feature channel importance, creating a localized heatmap indicating the tumor location.
5. **Storage & UI Presentation**: The prediction details and file paths are saved to the SQLite database. The web interface displays the original scan, prediction class, confidence value, and the superimposed Grad-CAM heatmap overlay.
