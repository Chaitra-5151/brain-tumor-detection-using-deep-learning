import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import tensorflow as tf

import config
from logger import get_logger
from train import load_datasets
from keras_compat import load_model_compat

logger = get_logger("evaluate")

def evaluate():
    """Evaluates the trained model on the validation dataset and generates performance plots/logs."""
    try:
        logger.info("Starting model evaluation...")
        
        # 1. Check if model exists
        if not os.path.exists(config.MODEL_PATH):
            raise FileNotFoundError(f"Trained model not found at {config.MODEL_PATH}. Please train the model first.")
            
        # 2. Load model
        logger.info("Loading model from: %s", config.MODEL_PATH)
        model = load_model_compat(config.MODEL_PATH)
        
        # 3. Load datasets
        _, val_ds = load_datasets()
        
        # 4. Extract all true labels and predictions
        y_true = []
        y_pred_probs = []
        
        logger.info("Running inference on validation dataset...")
        for images, labels in val_ds:
            preds = model.predict(images, verbose=0)
            y_true.extend(np.argmax(labels.numpy(), axis=1))
            y_pred_probs.extend(preds)
            
        y_true = np.array(y_true)
        y_pred_probs = np.array(y_pred_probs)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        # 5. Calculate metrics
        logger.info("Calculating classification metrics...")
        report = classification_report(y_true, y_pred, target_names=config.CLASS_NAMES)
        logger.info("\nClassification Report:\n%s", report)
        
        # Save classification report to text file
        report_path = os.path.join(config.OUTPUT_DIR, "classification_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info("Saved classification report to %s", report_path)
        
        # 6. Generate and save Confusion Matrix
        save_confusion_matrix(y_true, y_pred)
        
        # 7. Generate and save ROC Curve
        save_roc_curve(y_true, y_pred_probs)
        
        # 8. CDSS Expansion: Compute and save class-specific metrics in JSON
        save_class_metrics_json(y_true, y_pred, y_pred_probs)
        
        logger.info("Model evaluation completed successfully.")
        
    except Exception as e:
        logger.error("Error during evaluation: %s", str(e), exc_info=True)
        raise

def save_confusion_matrix(y_true, y_pred):
    """Plots and saves the confusion matrix."""
    try:
        logger.info("Plotting confusion matrix...")
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt="d", 
            cmap="Blues", 
            xticklabels=config.CLASS_NAMES, 
            yticklabels=config.CLASS_NAMES,
            cbar=True,
            annot_kws={"size": 12, "weight": "bold"}
        )
        
        plt.title("Confusion Matrix - Brain Tumor Detection", fontsize=14, pad=15)
        plt.ylabel("Actual Category", fontsize=12)
        plt.xlabel("Predicted Category", fontsize=12)
        plt.xticks(rotation=45)
        plt.yticks(rotation=45)
        plt.tight_layout()
        
        plt.savefig(config.CONFUSION_MATRIX_PATH, dpi=150)
        plt.close()
        logger.info("Confusion matrix plot saved at: %s", config.CONFUSION_MATRIX_PATH)
    except Exception as e:
        logger.error("Failed to save confusion matrix: %s", str(e))

def save_roc_curve(y_true, y_pred_probs):
    """Plots and saves the ROC (Receiver Operating Characteristic) curve."""
    try:
        logger.info("Plotting ROC curve...")
        # Binarize output classes for ROC calculation
        y_true_binarized = label_binarize(y_true, classes=[0, 1, 2, 3])
        
        plt.figure(figsize=(10, 8))
        colors = ["#3b82f6", "#10b981", "#ef4444", "#8b5cf6"]
        
        for i in range(config.NUM_CLASSES):
            fpr, tpr, _ = roc_curve(y_true_binarized[:, i], y_pred_probs[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(
                fpr, 
                tpr, 
                color=colors[i], 
                lw=2, 
                label=f"ROC: {config.CLASS_NAMES[i]} (AUC = {roc_auc:.2f})"
            )
            
        # Plot diagonal random classifier line
        plt.plot([0, 1], [0, 1], color="#6b7280", lw=2, linestyle="--")
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate (FPR)", fontsize=12)
        plt.ylabel("True Positive Rate (TPR)", fontsize=12)
        plt.title("ROC Curve (Receiver Operating Characteristic) - Multiclass", fontsize=14, pad=15)
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        
        plt.savefig(config.ROC_CURVE_PATH, dpi=150)
        plt.close()
        logger.info("ROC Curve plot saved at: %s", config.ROC_CURVE_PATH)
        
    except Exception as e:
        logger.error("Failed to save ROC curve: %s", str(e), exc_info=True)

def save_class_metrics_json(y_true, y_pred, y_pred_probs):
    """Computes and saves per-class binary metrics to JSON for interactive dashboards."""
    try:
        logger.info("Computing per-class binary metrics for JSON export...")
        y_true_binarized = label_binarize(y_true, classes=[0, 1, 2, 3])
        
        metrics_dict = {}
        for c in range(config.NUM_CLASSES):
            class_name = config.CLASS_NAMES[c]
            
            # Binary target vectors
            y_true_binary = (y_true == c).astype(int)
            y_pred_binary = (y_pred == c).astype(int)
            
            # Confusion matrix
            cm = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1])
            tn, fp, fn, tp = [int(x) for x in cm.ravel()]
            
            # Precision, Recall, F1
            precision = float(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
            recall = float(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            f1 = float(2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0)
            
            # ROC curve points
            fpr, tpr, _ = roc_curve(y_true_binarized[:, c], y_pred_probs[:, c])
            roc_auc = float(auc(fpr, tpr))
            
            metrics_dict[class_name] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
                "confusion_matrix": {
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp
                },
                "roc_curve": {
                    "fpr": [float(x) for x in fpr],
                    "tpr": [float(x) for x in tpr],
                    "auc": round(roc_auc, 4)
                }
            }
            
        json_path = os.path.join(config.OUTPUT_DIR, "class_metrics.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metrics_dict, f, indent=4)
        logger.info("Successfully exported class-specific metrics JSON to %s", json_path)
    except Exception as e:
        logger.error("Failed to save class metrics JSON: %s", str(e), exc_info=True)

if __name__ == "__main__":
    evaluate()
