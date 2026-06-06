# Project Viva & Technical Interview Prep Guide

This guide compiles critical technical questions, conceptual explanations, and architectural defenses designed to prepare you for project vivas, software engineering, and AI/ML portfolio interviews.

---

## 1. Machine Learning & Deep Learning Core

### Q1: Why did you choose VGG16 over building a custom CNN from scratch?
* **Answer**: Building a CNN from scratch requires massive amounts of labeled medical data and extensive computation time to learn basic visual features (like edges, textures, and shape gradients).
* **Transfer Learning Advantage**: VGG16 is a pre-trained network trained on 1.4 million images from ImageNet. The lower layers of VGG16 have already learned robust edge detectors and textural filters that are highly transferable to medical images.
* **Architecture Benefits**: VGG16 uses a simple, sequential architecture of $3\times3$ convolutions with max-pooling, followed by fully connected layers. This simplicity makes it a reliable baseline. By freezing the convolutional base and adding a customized classification head, we leverage pre-trained weights to achieve high accuracy with a small dataset and minimal training time.

### Q2: What is Transfer Learning, and what are the two main ways it is used?
* **Answer**: Transfer Learning is a machine learning technique where a model developed for a task is reused as the starting point for a model on a second task.
* **The Two Modes**:
  1. **Feature Extraction**: We freeze the entire convolutional base of the pre-trained model and only train the weights of the newly added classification head. This is what we did in our project (since the dataset is small, training the entire model would lead to catastrophic overfitting).
  2. **Fine-Tuning**: After training the classification head, we unfreeze a few of the top convolutional layers of the base model and train them alongside our head at a very low learning rate. This allows the model to fine-tune its high-level feature extraction filters for the specific shape details of brain tumors.

### Q3: Explain how Grad-CAM works in simple terms.
* **Answer**: Grad-CAM (Gradient-weighted Class Activation Mapping) is an explainability technique. It tells us *where* the model is looking in the image when it makes a classification.
* **The Mechanism**:
  1. It takes the output of the very last convolutional layer (e.g. `block5_conv3` in VGG16) because convolutional layers retain spatial/geometric information that fully connected layers lose.
  2. It computes the gradient of the predicted class score (the raw output value before Softmax) with respect to the feature maps of that last conv layer.
  3. These gradients tell us how much a change in each pixel of the feature map would change the final class score (i.e. pixel importance).
  4. It averages these gradients to get a single weight for each feature channel, multiplies the feature maps by these weights, sums them up, and runs the output through a ReLU activation (to keep only positive activations).
  5. The result is a heatmap showing which parts of the MRI scan triggered the prediction.

---

## 2. Image Preprocessing & Computer Vision

### Q4: Why did you use a Bilateral Filter instead of a standard Gaussian Blur?
* **Answer**: Gaussian Blur reduces noise by smoothing the entire image, which blurs the boundaries and edges of the tumor.
* **Bilateral Filter Advantage**: The bilateral filter is an **edge-preserving smoothing filter**. It takes into account both spatial distance (pixels close to each other) and radiometric difference (pixels with similar color/brightness values). It blurs flat tissue areas to reduce scanning noise, but leaves sharp transitions (like the border of a tumor mass) intact, preserving essential diagnostic features.

### Q5: What is CLAHE, and why is it preferred over Global Histogram Equalization?
* **Answer**: Histogram Equalization spreads out the most frequent intensity values, stretching the contrast. If applied globally to a brain MRI, it over-amplifies noise in the black background cavity and washes out subtle gray-matter/white-matter structures.
* **CLAHE Advantage**: CLAHE (Contrast Limited Adaptive Histogram Equalization) operates on small, local regions of the image (called tiles, e.g., 8x8) to perform local contrast stretching. Additionally, it clips the histogram at a certain threshold (e.g. clipLimit=2.0) to prevent excessive noise amplification. This results in natural-looking contrast enhancement that reveals fine anatomical details.

---

## 3. Web & Systems Engineering

### Q6: How is prediction history handled, and why did you choose SQLite?
* **Answer**: Prediction history is saved inside a SQLite database table.
* **Reasoning**: SQLite is a serverless, self-contained, configuration-free, and transactional database engine. It stores the entire database as a single file (`predictions.db`) directly in the project workspace. For a portfolio project, desktop demonstration, or prototype, it is highly portable, fast, and does not require setting up a separate database server (like PostgreSQL or MySQL).

### Q7: What are the main production challenges you would face deploying this system in a hospital?
* **Answer**:
  1. **Data Privacy (HIPAA / GDPR)**: Patient MRI scans are Protected Health Information (PHI). Transmission, storage, and access must be encrypted end-to-end, and database logs must comply with local privacy regulations.
  2. **Inference Latency**: Running deep learning models on a CPU can be slow. In production, we would deploy the model using an optimized inference engine like **TensorFlow Serving** or **ONNX Runtime**, running on a GPU-enabled node.
  3. **Data Drift & Generalization**: A model trained on a specific MRI machine scanner might fail when deployed to a clinic that uses different magnetic strengths (e.g. 1.5 Tesla vs 3 Tesla) or scan protocols (T1, T2, FLAIR). Constant monitoring and active retraining pipelines are required.
