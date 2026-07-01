import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, precision_recall_curve, auc, confusion_matrix
)

def calculate_advanced_metrics(y_true, y_pred, y_prob, num_classes):
    """
    Calculates Accuracy, Macro/Weighted Precision, Recall, F1, AUC,
    PR AUC, and multi-class False Positive / False Negative Rates.
    """
    acc = accuracy_score(y_true, y_pred)

    # Precision, Recall, F1 (Macro & Weighted)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )

    # Multi-class ROC AUC (One-Vs-Rest)
    try:
        if num_classes == 2:
            auc_roc = roc_auc_score(y_true, y_prob[:, 1])
        else:
            auc_roc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
    except Exception as e:
        print(f"Warning: ROC AUC calculation failed: {e}. Defaulting to 0.5")
        auc_roc = 0.5

    # Multi-class PR AUC (Macro Average of PR Curves)
    pr_aucs = []
    for c in range(num_classes):
        y_true_binary = (y_true == c).astype(int)
        if np.sum(y_true_binary) == 0:
            continue
        y_prob_c = y_prob[:, c]
        precision_c, recall_c, _ = precision_recall_curve(y_true_binary, y_prob_c)
        pr_aucs.append(auc(recall_c, precision_c))
        del y_true_binary, y_prob_c, precision_c, recall_c

    auc_pr = np.mean(pr_aucs) if len(pr_aucs) > 0 else 0.5
    del pr_aucs

    # Calculate Multi-class FPR and FNR using One-Vs-Rest confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    fpr_list = []
    fnr_list = []

    for c in range(num_classes):
        tp = cm[c, c]
        fn = np.sum(cm[c, :]) - tp
        fp = np.sum(cm[:, c]) - tp
        tn = np.sum(cm) - tp - fn - fp

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        fpr_list.append(fpr)
        fnr_list.append(fnr)

    macro_fpr = np.mean(fpr_list)
    macro_fnr = np.mean(fnr_list)

    return {
        'accuracy': acc,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'auc_roc': auc_roc,
        'auc_pr': auc_pr,
        'fpr': macro_fpr,
        'fnr': macro_fnr
    }
