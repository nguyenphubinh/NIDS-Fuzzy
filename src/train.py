import time
import numpy as np
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    roc_auc_score, precision_recall_curve, auc, confusion_matrix
)

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()

def get_device():
    """
    Returns the appropriate hardware device (CUDA, MPS, or CPU).
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def create_pytorch_dataloader(X, y, batch_size=2048, shuffle=True):
    """
    Converts pandas/numpy arrays into a PyTorch DataLoader.
    """
    # Convert inputs to float32 features and int64 labels
    X_tensor = torch.tensor(X.values if hasattr(X, 'values') else X, dtype=torch.float32)
    y_tensor = torch.tensor(y.values if hasattr(y, 'values') else y, dtype=torch.long)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True, num_workers=2)

def train_pytorch_model(model, train_loader, val_loader, num_classes, class_weights=None, 
                        epochs=30, lr=0.001, device=None, early_stopping_patience=5):
    """
    Trains a PyTorch model with early stopping, tracking losses and training time.
    """
    if device is None:
        device = get_device()
        
    model = model.to(device)
    
    # Loss Function (with optional class weights)
    if class_weights is not None:
        weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = FocalLoss(gamma=2.0, weight=weights_tensor)
    else:
        criterion = FocalLoss(gamma=2.0)
        
    # Phân nhóm tham số để tránh co rút (weight decay) các tham số mờ (centers, sigmas), bias và batchnorm
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(kw in name.lower() for kw in ['bias', 'bn', 'norm', 'center', 'sigma', 'sigmas', 'centers']):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
            
    optimizer_grouped_parameters = [
        {'params': decay_params, 'weight_decay': 1e-4},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'epoch_times': []
    }
    
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        
        # Training Phase
        model.train()
        train_loss = 0.0
        train_preds = []
        train_trues = []
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_x.size(0)
            _, preds = torch.max(outputs, 1)
            train_preds.extend(preds.cpu().numpy())
            train_trues.extend(batch_y.cpu().numpy())
            
        train_loss /= len(train_loader.dataset)
        train_acc = accuracy_score(train_trues, train_preds)
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_trues = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item() * batch_x.size(0)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_trues.extend(batch_y.cpu().numpy())
                
        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(val_trues, val_preds)
        
        epoch_end = time.time()
        epoch_duration = epoch_end - epoch_start
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['epoch_times'].append(epoch_duration)
        
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | Time: {epoch_duration:.2f}s")
              
        # LR Scheduler step
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()
        
        # Early Stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break
                
    total_training_time = time.time() - start_time
    print(f"Training completed in {total_training_time:.2f}s")
    
    # Load best model weights
    if best_model_state is not None:
        print(f"Loading best model weights (Val Loss: {best_val_loss:.4f}) for final evaluation...")
        model.load_state_dict(best_model_state)
        
    return model, history, total_training_time

def evaluate_pytorch_model(model, data_loader, num_classes, device=None):
    """
    Evaluates PyTorch model, collects predictions, probabilities, 
    and latency metric.
    """
    print("Evaluating PyTorch model on Test Set...")
    if device is None:
        device = get_device()
        
    model = model.to(device)
    model.eval()
    
    y_true = []
    y_pred = []
    y_prob = []
    
    # Measure inference time precisely (in milliseconds)
    start_time = time.time()
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            
            # Get probabilities (Softmax)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            y_true.append(batch_y.numpy())
            y_pred.append(preds.cpu().numpy())
            y_prob.append(probs.cpu().numpy())
            
            # Giải phóng GPU tensor ngay sau mỗi batch
            del batch_x, outputs, probs, preds
            
    end_time = time.time()
    
    # Calculate Latency: Milliseconds per 1000 samples
    total_samples = len(data_loader.dataset)
    total_time_ms = (end_time - start_time) * 1000.0
    latency_per_1000 = (total_time_ms / total_samples) * 1000.0
    
    # Gộp kết quả 1 lần duy nhất (tránh dùng list.extend vốn tốn RAM hơn)
    return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(y_prob), latency_per_1000

def train_lgbm_model(model, X_train, y_train, X_val, y_val):
    """
    Trains LightGBM classifier and measures training time.
    """
    start_time = time.time()
    print("Training LightGBM model...")
    
    # Train the model
    evals_result = {}
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_names=['val'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30, verbose=False),
            lgb.record_evaluation(evals_result)
        ]
    )
    
    training_time = time.time() - start_time
    print(f"LightGBM training completed in {training_time:.2f}s")
    return model, training_time, evals_result

def evaluate_lgbm_model(model, X_test, y_test):
    """
    Evaluates LightGBM, measures latency.
    """
    print("Evaluating LightGBM model on Test Set...")
    start_time = time.time()
    
    # Get predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    end_time = time.time()
    
    total_samples = len(X_test)
    total_time_ms = (end_time - start_time) * 1000.0
    latency_per_1000 = (total_time_ms / total_samples) * 1000.0
    
    y_true = y_test.values if hasattr(y_test, 'values') else y_test
    return np.array(y_true), np.array(y_pred), np.array(y_prob), latency_per_1000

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
    # Binary case (num_classes=2): chỉ dùng y_prob[:, 1] (xác suất class dương)
    try:
        if num_classes == 2:
            auc_roc = roc_auc_score(y_true, y_prob[:, 1])
        else:
            auc_roc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
    except Exception as e:
        print(f"Warning: ROC AUC calculation failed: {e}. Defaulting to 0.5")
        auc_roc = 0.5
        
    # Multi-class PR AUC (Macro Average of PR Curves)
    # Tính tuần tự và xóa mảng trung gian sau mỗi class để tránh OOM
    pr_aucs = []
    for c in range(num_classes):
        y_true_binary = (y_true == c).astype(int)
        if np.sum(y_true_binary) == 0:
            continue
        y_prob_c = y_prob[:, c]
        precision_c, recall_c, _ = precision_recall_curve(y_true_binary, y_prob_c)
        pr_aucs.append(auc(recall_c, precision_c))
        del y_true_binary, y_prob_c, precision_c, recall_c  # xóa ngay sau khi dùng
        
    auc_pr = np.mean(pr_aucs) if len(pr_aucs) > 0 else 0.5
    del pr_aucs
    
    # Calculate Multi-class False Positive Rate (FPR) and False Negative Rate (FNR)
    # Using One-Vs-Rest confusion matrix for each class
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    
    fpr_list = []
    fnr_list = []
    
    for c in range(num_classes):
        # Class-specific values
        tp = cm[c, c]
        fn = np.sum(cm[c, :]) - tp
        fp = np.sum(cm[:, c]) - tp
        tn = np.sum(cm) - tp - fn - fp
        
        # False Positive Rate (FPR) = FP / (FP + TN)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        # False Negative Rate (FNR) = FN / (FN + TP)
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
        fpr_list.append(fpr)
        fnr_list.append(fnr)
        
    # Macro averages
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
