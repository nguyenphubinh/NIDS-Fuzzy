import torch
import torch.nn as nn
import lightgbm as lgb

class MLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) for Tabular NIDS classification.
    Features: Batch Normalization, ReLU Activation, and Dropout for regularization.
    """
    def __init__(self, input_dim, num_classes, dropout_rate=0.2):
        super(MLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        return self.network(x)


class CNN1D(nn.Module):
    """
    1D Convolutional Neural Network (1D-CNN) for feature extraction from tabular data.
    Input shape: (Batch, Features)
    Internal representation: (Batch, 1, Features)
    """
    def __init__(self, input_dim, num_classes, dropout_rate=0.2):
        super(CNN1D, self).__init__()
        
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8) # Force output sequence length to 8
        )
        
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 8, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        # x is (Batch, Features), reshape to (Batch, 1, Features)
        x = x.unsqueeze(1)
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1) # Flatten
        x = self.fc_layers(x)
        return x


class TabularLSTM(nn.Module):
    """
    Recurrent Neural Network with Bidirectional LSTM units for NIDS tabular data.
    Treats each feature as a distinct time-step in a sequence.
    Input shape: (Batch, Features)
    Internal representation: (Batch, Features, 1)
    """
    def __init__(self, input_dim, num_classes, hidden_dim=64, num_layers=2, dropout_rate=0.2):
        super(TabularLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM processes sequence of length = input_dim, with 1 feature per step
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0.0
        )
        
        # Bidirectional means output dimension is hidden_dim * 2
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        # x is (Batch, Features), reshape to (Batch, Features, 1)
        x = x.unsqueeze(-1)
        
        # LSTM output: (Batch, Seq_Len, Hidden_Dim * 2)
        out, _ = self.lstm(x)
        
        # Take the last time-step's output for classification
        out = out[:, -1, :]
        
        out = self.fc(out)
        return out


def get_lgbm_model(random_state=42, n_jobs=-1):
    """
    Returns an optimized LightGBM classifier with stable configurations and memory limits.
    """
    return lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=63,
        random_state=random_state,
        n_jobs=n_jobs,
        objective='multiclass',
        class_weight='balanced',
        # --- Overfitting Prevention ---
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        # --- Memory Optimizations ---
        max_bin=127,                 # Reduce from default 255 to save memory
        force_col_wise=True,         # Better memory usage for large tabular data
        histogram_pool_size=10240    # Limit histogram memory to ~10GB
    )
