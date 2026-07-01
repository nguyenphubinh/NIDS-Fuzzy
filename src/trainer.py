import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
import os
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
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def create_pytorch_dataloader(X, y, batch_size=2048, shuffle=True):
    X_tensor = torch.tensor(X.values if hasattr(X, 'values') else X, dtype=torch.float32)
    y_tensor = torch.tensor(y.values if hasattr(y, 'values') else y, dtype=torch.long)
    dataset = TensorDataset(X_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True, num_workers=2)

def train_pytorch_model(model, train_loader, val_loader, num_classes, class_weights=None, 
                        epochs=50, lr=0.001, device=None, early_stopping_patience=50,
                        checkpoint_path=None):
    """
    Trains a PyTorch model with early stopping, tracking losses and training time.
    Supports dynamic compute_loss hook for custom joint/ensemble loss.
    """
    if device is None:
        device = get_device()
        
    model = model.to(device)
    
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
    
    start_epoch = 1
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        try:
            print(f"Loading checkpoint from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None and scheduler is not None:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['best_val_loss']
            patience_counter = checkpoint['patience_counter']
            history = checkpoint['history']
            print(f"Resuming training from epoch {start_epoch}...")
        except Exception as e:
            print(f"Failed to load checkpoint ({e}). Training from scratch.")
            
    start_time = time.time()
    
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        
        # Training Phase
        model.train()
        train_loss = 0.0
        train_preds = []
        train_trues = []
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            
            # Dynamic Loss Hook: call custom compute_loss if defined by SOTA model
            if hasattr(model, 'compute_loss'):
                loss = model.compute_loss(batch_x, batch_y, criterion)
            else:
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_x.size(0)
            
            # For metrics: get predictions
            if hasattr(model, 'compute_loss'):
                with torch.no_grad():
                    outputs = model(batch_x)
                    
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
                
                # Dynamic Loss Hook for validation loss consistency
                if hasattr(model, 'compute_loss'):
                    loss = model.compute_loss(batch_x, batch_y, criterion)
                    outputs = model(batch_x)
                else:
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
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['epoch_times'].append(epoch_duration)
        
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | Time: {epoch_duration:.2f}s")
              
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()
        
        # Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break
                
        # Save checkpoint after each epoch
        if checkpoint_path is not None:
            try:
                # Ensure parent directory exists
                parent_dir = os.path.dirname(os.path.abspath(checkpoint_path))
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                    'best_val_loss': best_val_loss,
                    'patience_counter': patience_counter,
                    'history': history
                }
                torch.save(checkpoint, checkpoint_path)
                print(f"Checkpoint saved to {checkpoint_path}")
            except Exception as e:
                print(f"Failed to save checkpoint: {e}")
                
    total_training_time = time.time() - start_time
    print(f"Training completed in {total_training_time:.2f}s")
    
    if best_model_state is not None:
        print(f"Loading best model weights (Val Loss: {best_val_loss:.4f}) for final evaluation...")
        model.load_state_dict(best_model_state)
        
    # Clean up checkpoint on successful completion
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        try:
            os.remove(checkpoint_path)
            print(f"Cleaned up checkpoint file: {checkpoint_path}")
        except Exception as e:
            print(f"Failed to remove checkpoint file: {e}")
        
    return model, history, total_training_time

def evaluate_pytorch_model(model, data_loader, num_classes, device=None):
    print("Evaluating PyTorch model on Test Set...")
    if device is None:
        device = get_device()
        
    model = model.to(device)
    model.eval()
    
    y_true = []
    y_pred = []
    y_prob = []
    
    start_time = time.time()
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            y_true.append(batch_y.numpy())
            y_pred.append(preds.cpu().numpy())
            y_prob.append(probs.cpu().numpy())
            
            del batch_x, outputs, probs, preds
            
    end_time = time.time()
    
    total_samples = len(data_loader.dataset)
    total_time_ms = (end_time - start_time) * 1000.0
    latency_per_1000 = (total_time_ms / total_samples) * 1000.0
    
    return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(y_prob), latency_per_1000
