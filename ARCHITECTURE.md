# NeuroScan AI System Architecture

This document provides a technical overview of the system architecture, processing pipeline, data flow, database schema, and machine learning methodology implemented in the **Brain Tumor Detection System**.

---

## 1. High-Level System Architecture

The application is built as a modular machine learning system integrated with a Flask web application and a SQLite database.

```mermaid
graph TD
    A[User MRI Upload] -->|Raw Image| B[Preprocessing Pipeline]
    B -->|Bilateral Noise Filter| C[CLAHE Enhancement]
    C -->|Resize 224x224 & Normalize| D[Feature Extraction: VGG16 Base]
    D -->|Feature Maps| E[Classification Head]
    E -->|Predictions| F[Softmax Output]
    F -->|Top Class & Score| G[Grad-CAM Heatmap Generator]
    F -->|Logging| H[SQLite Database]
    G -->|Activation Overlay| I[Flask Web Dashboard]
    H -->|Prediction History| I
```

### Main Components
1. **Flask Web Dashboard (`app.py`)**: Serving the user interface, routing upload requests, fetching database records, and hosting performance plots.
2. **Database Layer (`database.py`)**: Interfacing with SQLite, logging prediction history, and tracking confidence levels over time.
3. **Preprocessing Pipeline (`preprocess.py`)**: Applying computer vision operations to enhance scan contrast and remove scanning noise.
4. **Deep Learning Model (`model.py`, `predict.py`)**: Compiling the VGG16 transfer learning base, classification head, and implementing Grad-CAM.
5. **CLI Operations (`train.py`, `evaluate.py`)**: Local tools to execute batch training, output history logs, and compile performance curves.

---

## 2. Image Preprocessing Pipeline

Medical MRI images often display high variance in contrast, brightness, and high-frequency noise depending on the scanner hardware. To optimize model generalization, we implement a robust image preprocessing pipeline:

1. **Bilateral Filtering**: 
   * Smooths flat tissue areas (e.g. brain matter, skull cavity) while preserving sharp edges.
   * Unlike standard Gaussian blur, bilateral filtering computes a weighted average of pixels based on both spatial distance and radiometric difference (pixel intensity similarity).
   * **Formula**:
     $$I^{filtered}(x) = \frac{1}{W_p} \sum_{x_i \in \Omega} I(x_i) f_r(\|I(x_i) - I(x)\|) g_s(\|x_i - x\|)$$

2. **CLAHE (Contrast Limited Adaptive Histogram Equalization)**:
   * Standard Histogram Equalization spreads pixel intensities globally, which can over-amplify noise in background regions of MRIs.
   * CLAHE operates on localized tiles (8x8 grid) to enhance contrast locally. It clips the histogram at a predefined limit (clipLimit=2.0) to prevent excessive noise amplification, redistribution, and artifact introduction.
   * For RGB images, we convert to **LAB color space**, apply CLAHE exclusively to the **L (Luminance) channel**, and convert back to RGB. This prevents color distortions.

3. **Normalization**:
   * Rescales pixel intensities from standard range $[0, 255]$ to the range $[0.0, 1.0]$.
   * Fits within VGG16 input activation range.

---

## 3. Neural Network Architecture (VGG16 Transfer Learning)

The model is built on top of the **VGG16** convolutional neural network, pre-trained on the ImageNet dataset.

| Layer Type | Input Shape | Output Shape | Parameters | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | (224, 224, 3) | (224, 224, 3) | 0 | RGB Axial Brain MRI Scan |
| **VGG16 Base** | (224, 224, 3) | (7, 7, 512) | 14,714,688 | Frozen pretrained feature extractor |
| **Global Avg Pooling**| (7, 7, 512) | (512) | 0 | Spatial feature compression |
| **Dense (FC)** | (512) | (256) | 131,328 | Relu activation, L2 regularization (0.001) |
| **Dropout** | (256) | (256) | 0 | Rate: 0.5 (prevent overfitting) |
| **Output (Dense)** | (256) | (4) | 1,028 | Softmax (Glioma, Meningioma, Pituitary, Normal) |

---

## 4. Grad-CAM (Gradient-Weighted Class Activation Mapping)

To make our deep learning model explainable and clinically verifiable, we implement **Grad-CAM**. This technique highlights the spatial regions of the image that contributed most to the model's classification decision.

### Gradient Computation Process
1. We capture the output feature maps $A^k$ of the last convolutional layer (`block5_conv3` in VGG16) and the prediction score $y^c$ of the top-predicted class $c$.
2. We compute the gradient of $y^c$ with respect to the feature map activations $A^k$:
   $$\frac{\partial y^c}{\partial A^k}$$
3. We perform global average pooling on these gradients to get the channel importance weights $\alpha_c^k$:
   $$\alpha_c^k = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k}$$
   where $Z$ is the height $\times$ width of the feature map.
4. We compute a weighted combination of forward activation maps, and follow by a **ReLU** (Rectified Linear Unit) activation to keep only features that have a positive influence on the target class score:
   $$L_{Grad-CAM}^c = ReLU\left(\sum_{k} \alpha_c^k A^k\right)$$
5. The resulting heatmap is resized to $224 \times 224$, mapped to a JET colormap, and superimposed on the original scan.

---

## 5. Database Schema

We use an SQLite database (`predictions.db`) to log inference records.

### `predictions` Table
```sql
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    prediction_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    original_path TEXT NOT NULL,
    heatmap_path TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

- **id**: Unique identifier for each scanned MRI.
- **filename**: Name of the saved image file on disk.
- **prediction_class**: Classification output (glioma / meningioma / pituitary / notumor).
- **confidence**: Score output by the softmax layer (range 0.0 to 1.0).
- **original_path**: Full local disk path to the uploaded image.
- **heatmap_path**: Full local disk path to the output Grad-CAM overlay image.
- **timestamp**: ISO Date and time when the scan was executed.
