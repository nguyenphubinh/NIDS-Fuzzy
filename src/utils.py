import os
import csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc

def setup_directories(base_dir):
    """
    Creates necessary directories for logging outputs.
    """
    dirs = [
        os.path.join(base_dir, 'outputs'),
        os.path.join(base_dir, 'outputs', 'plots'),
        os.path.join(base_dir, 'outputs', 'datasets'),
        os.path.join(base_dir, 'outputs', 'logs'),
        os.path.join(base_dir, 'outputs', 'models')
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return dirs

def log_experiment_results(csv_path, experiment_info, metrics):
    """
    Logs experiment parameters and results to a local CSV file.
    Appends or creates the file if it does not exist.
    """
    file_exists = os.path.exists(csv_path)
    
    # Define fields
    fields = [
        'smote_threshold', 'model_name', 'accuracy', 
        'precision_macro', 'recall_macro', 'f1_macro', 'f1_weighted',
        'auc_roc', 'auc_pr', 'fpr', 'fnr', 'training_time_s', 'latency_ms_per_1000'
    ]
    
    row = {**experiment_info, **metrics}
    
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, 0.0) for k in fields})
        
    print(f"Logged experiment results to {csv_path}")
    
    # Print markdown table summary
    df = pd.read_csv(csv_path)
    print("\n--- Current Experiments Summary ---")
    print(df.to_markdown(index=False))
    print("-----------------------------------\n")

def plot_learning_curves(history, filepath, model_name, threshold):
    """
    Plots training and validation Loss and Accuracy.
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # 1. Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    plt.title(f'Loss Curve - {model_name} (SMOTE: {threshold})')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--')
    plt.legend()
    
    # 2. Accuracy Curve
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    plt.plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    plt.title(f'Accuracy Curve - {model_name} (SMOTE: {threshold})')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved Learning Curves to {filepath}")

def plot_confusion_matrix_heatmap(y_true, y_pred, class_names, filepath, model_name, threshold):
    """
    Vẽ ma trận nhầm lẫn (Confusion Matrix) sử dụng Seaborn Heatmap.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized) # handle zero divisions
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_normalized, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        cbar=True, square=True
    )
    plt.title(f'Normalized Confusion Matrix - {model_name} (SMOTE: {threshold})')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved Confusion Matrix to {filepath}")

def plot_roc_pr_curves(y_true, y_prob, class_names, roc_filepath, pr_filepath, model_name, threshold):
    """
    Vẽ biểu đồ ROC Curve và Precision-Recall Curve cho từng lớp dữ liệu.
    Vẽ tuần tự, xóa mảng trung gian sau mỗi class để tránh OOM.
    """
    import gc
    num_classes = len(class_names)
    
    # 1. ROC Curves
    plt.figure(figsize=(10, 8))
    for c in range(num_classes):
        y_true_binary = (y_true == c).astype(int)
        if np.sum(y_true_binary) == 0:
            continue
        y_prob_c = y_prob[:, c]
        fpr, tpr, thresholds_roc = roc_curve(y_true_binary, y_prob_c)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{class_names[c]} (AUC = {roc_auc:.4f})')
        # Xóa ngay mảng trung gian sau mỗi class
        del y_true_binary, y_prob_c, fpr, tpr, thresholds_roc
        
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title(f'ROC Curves - {model_name} (SMOTE: {threshold})')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--')
    plt.tight_layout()
    plt.savefig(roc_filepath, dpi=300)
    plt.close()
    gc.collect()  # Dọn RAM sau khi xong ROC
    print(f"Saved ROC curves to {roc_filepath}")
    
    # 2. PR Curves
    plt.figure(figsize=(10, 8))
    for c in range(num_classes):
        y_true_binary = (y_true == c).astype(int)
        if np.sum(y_true_binary) == 0:
            continue
        y_prob_c = y_prob[:, c]
        precision, recall, thresholds_pr = precision_recall_curve(y_true_binary, y_prob_c)
        pr_auc = auc(recall, precision)
        plt.plot(recall, precision, label=f'{class_names[c]} (AUC = {pr_auc:.4f})')
        # Xóa ngay mảng trung gian sau mỗi class
        del y_true_binary, y_prob_c, precision, recall, thresholds_pr
        
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall (Sensitivity)')
    plt.ylabel('Precision (Positive Predictive Value)')
    plt.title(f'Precision-Recall Curves - {model_name} (SMOTE: {threshold})')
    plt.legend(loc="lower left")
    plt.grid(True, linestyle='--')
    plt.tight_layout()
    plt.savefig(pr_filepath, dpi=300)
    plt.close()
    gc.collect()
    print(f"Saved PR curves to {pr_filepath}")


# ==========================================
# STUB FUNCTIONS (wandb removed for team use)
# ==========================================
def init_wandb(project_name=None, run_name=None, config=None):
    """No-op stub. W&B đã được loại bỏ khỏi repo nhóm."""
    return None

def log_to_wandb(metrics, epoch=None):
    """No-op stub."""
    pass

def log_visualizations_to_wandb(confusion_path=None, roc_path=None, pr_path=None, learning_curve_path=None):
    """No-op stub."""
    pass

def finish_wandb():
    """No-op stub."""
    pass
