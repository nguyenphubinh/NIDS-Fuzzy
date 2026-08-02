import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .layers import FuzzyMembershipLayer, FuzzyRuleLayer, FuzzyGLU, FuzzySelfAttention, FuzzyResidualBlock, ANFISLayer, FuzzyInputAttentionLayer


# =====================================================================
# 1. FuzzyDNN: Deep Neural Network with Adaptive Fuzzy Options
# =====================================================================
class FuzzyDNN(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Deep Neural Network (MLP)
    Kiến trúc mạng nơ-ron sâu đa tầng (MLP) có khả năng tích hợp Fuzzy:
    - 'none':   Không có Fuzzy. Mạng DNN chuẩn.
    - 'input':  Tích hợp FuzzyMembershipLayer ở đầu vào.
    - 'glu':  Dùng FuzzyGLU ở các lớp ẩn thay vì chuẩn ReLU.
    - 'output': Dùng FuzzyRuleLayer giải mờ ở lớp phân loại cuối.
    """
    def __init__(self, input_dim, num_classes, fuzzy_mode='input', num_rules=3, dropout_rate=0.2):
        super().__init__()
        self.fuzzy_mode = fuzzy_mode
        
        # 1. Đầu vào: Fuzzy hoặc Không Fuzzy
        if fuzzy_mode in ('extraction', 'attention', 'extraction_output'):
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules)
            in_dim = input_dim * num_rules
            if fuzzy_mode == 'attention':
                self.attn = FuzzySelfAttention(embed_dim=num_rules, num_heads=1)
        elif fuzzy_mode == 'input':
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules, concat_original=True)
            in_dim = input_dim * num_rules + input_dim
        elif fuzzy_mode in ('extraction_attention', 'extraction_attention_output'):
            self.fuzzy_in = FuzzyInputAttentionLayer(input_dim, num_rules, num_heads=1)
            in_dim = input_dim * num_rules
        else:
            self.fuzzy_in = None
            in_dim = input_dim
            
        # 2. Các lớp ẩn
        self.hidden1 = nn.Linear(in_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        
        self.hidden2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        
        self.hidden3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        
        # Áp dụng FuzzyGLU hoặc Residual Gate hoặc Activation chuẩn
        if fuzzy_mode == 'glu':
            self.f_glu1 = FuzzyGLU(256)
            self.f_glu2 = FuzzyGLU(128)
            self.f_glu3 = FuzzyGLU(64)
        elif fuzzy_mode == 'residual_gate':
            self.res_block1 = FuzzyResidualBlock(256, 256)
            self.res_block2 = FuzzyResidualBlock(128, 128)
            self.res_block3 = FuzzyResidualBlock(64, 64)
            self.f_glu1 = None
        else:
            self.f_glu1 = None
            
        self.dropout = nn.Dropout(dropout_rate)
        
        # 3. Đầu ra (Phân loại): Fuzzy hoặc Tuyến tính
        if fuzzy_mode in ('output', 'extraction_attention_output', 'extraction_output'):
            self.fc = FuzzyRuleLayer(64, num_classes)
        else:
            self.fc = nn.Linear(64, num_classes)
            
    def forward_features(self, x):
        if self.fuzzy_in is not None:
            if self.fuzzy_mode == 'attention':
                B = x.size(0)
                x_f = self.fuzzy_in(x)
                x_seq = x_f.view(B, self.fuzzy_in.input_dim, self.fuzzy_in.num_rules)
                x_attn = self.attn(x_seq)
                x = x_attn.view(B, -1)
            else:
                x = self.fuzzy_in(x)
            
        # Lớp ẩn 1
        h1 = self.hidden1(x)
        if self.fuzzy_mode == 'glu':
            h1 = self.f_glu1(self.bn1(h1))
        else:
            h1 = F.relu(self.bn1(h1))
        h1 = self.dropout(h1)
        if self.fuzzy_mode == 'residual_gate':
            h1 = self.res_block1(h1)
        
        # Lớp ẩn 2
        h2 = self.hidden2(h1)
        if self.fuzzy_mode == 'glu':
            h2 = self.f_glu2(self.bn2(h2))
        else:
            h2 = F.relu(self.bn2(h2))
        h2 = self.dropout(h2)
        if self.fuzzy_mode == 'residual_gate':
            h2 = self.res_block2(h2)
        
        # Lớp ẩn 3
        h3 = self.hidden3(h2)
        if self.fuzzy_mode == 'glu':
            h3 = self.f_glu3(self.bn3(h3))
        else:
            h3 = F.relu(self.bn3(h3))
        h3 = self.dropout(h3)
        if self.fuzzy_mode == 'residual_gate':
            h3 = self.res_block3(h3)
            
        return h3

    def forward(self, x):
        features = self.forward_features(x)
        return self.fc(features)


# =====================================================================
# 2. FuzzyGRU: Tabular GRU with Adaptive Fuzzy Options
# =====================================================================
class FuzzyGRU(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Tabular GRU
    Mạng RNN sử dụng các cổng GRU 2 chiều để học tuần tự đặc trưng dạng bảng.
    Tương thích với các chế độ fuzzy khác nhau.
    """
    def __init__(self, input_dim, num_classes, fuzzy_mode='input', num_rules=3,
                 hidden_dim=64, num_layers=2, dropout_rate=0.2):
        super().__init__()
        self.fuzzy_mode = fuzzy_mode
        
        if fuzzy_mode in ('extraction', 'attention', 'extraction_output'):
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules)
        elif fuzzy_mode == 'input':
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules, concat_original=True)
        elif fuzzy_mode in ('extraction_attention', 'extraction_attention_output'):
            self.fuzzy_in = FuzzyInputAttentionLayer(input_dim, num_rules, num_heads=1)
        else:
            self.fuzzy_in = None
            
        self.gru = nn.GRU(
            input_size=1, hidden_size=hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0.0
        )
        
        gru_out_dim = hidden_dim * 2  # Bidirectional output
        
        if fuzzy_mode == 'attention':
            self.attn = FuzzySelfAttention(embed_dim=gru_out_dim, num_heads=2)
        elif fuzzy_mode == 'residual_gate':
            self.res_block = FuzzyResidualBlock(gru_out_dim, gru_out_dim)
            
        if fuzzy_mode == 'glu':
            self.fc = nn.Sequential(
                FuzzyGLU(gru_out_dim),
                nn.Dropout(dropout_rate),
                nn.Linear(gru_out_dim, num_classes)
            )
        elif fuzzy_mode in ('output', 'extraction_attention_output', 'extraction_output'):
            self.fc = nn.Sequential(
                nn.Linear(gru_out_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                FuzzyRuleLayer(64, num_classes)
            )
        else:  # 'none', 'input', 'attention', 'residual_gate'
            self.fc = nn.Sequential(
                nn.Linear(gru_out_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, num_classes)
            )
            
    def forward_features(self, x):
        if self.fuzzy_in is not None:
            x = self.fuzzy_in(x)
            
        # x_seq: (Batch, Seq_Len, 1)
        x_seq = x.unsqueeze(-1)
        out, _ = self.gru(x_seq)
        if self.fuzzy_mode == 'attention':
            out = self.attn(out)
        out = out[:, -1, :]  # Lấy timestep cuối
        if self.fuzzy_mode == 'residual_gate':
            out = self.res_block(out)
        return out

    def forward(self, x):
        features = self.forward_features(x)
        return self.fc(features)


# =====================================================================
# 2b. FuzzyLSTM: LSTM with Adaptive Fuzzy Options
# =====================================================================
class FuzzyLSTM(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Tabular LSTM
    Mạng RNN sử dụng các cổng LSTM 2 chiều để học tuần tự đặc trưng dạng bảng.
    Tương thích với các chế độ fuzzy khác nhau.
    """
    def __init__(self, input_dim, num_classes, fuzzy_mode='input', num_rules=3,
                 hidden_dim=64, num_layers=2, dropout_rate=0.2):
        super().__init__()
        self.fuzzy_mode = fuzzy_mode
        
        if fuzzy_mode in ('extraction', 'attention', 'extraction_output'):
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules)
        elif fuzzy_mode == 'input':
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules, concat_original=True)
        elif fuzzy_mode in ('extraction_attention', 'extraction_attention_output'):
            self.fuzzy_in = FuzzyInputAttentionLayer(input_dim, num_rules, num_heads=1)
        else:
            self.fuzzy_in = None
            
        self.lstm = nn.LSTM(
            input_size=1, hidden_size=hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0.0
        )
        
        lstm_out_dim = hidden_dim * 2  # Bidirectional output
        
        if fuzzy_mode == 'attention':
            self.attn = FuzzySelfAttention(embed_dim=lstm_out_dim, num_heads=2)
        elif fuzzy_mode == 'residual_gate':
            self.res_block = FuzzyResidualBlock(lstm_out_dim, lstm_out_dim)
            
        if fuzzy_mode == 'glu':
            self.fc = nn.Sequential(
                FuzzyGLU(lstm_out_dim),
                nn.Dropout(dropout_rate),
                nn.Linear(lstm_out_dim, num_classes)
            )
        elif fuzzy_mode in ('output', 'extraction_attention_output', 'extraction_output'):
            self.fc = nn.Sequential(
                nn.Linear(lstm_out_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                FuzzyRuleLayer(64, num_classes)
            )
        else:  # 'none', 'input', 'attention', 'residual_gate'
            self.fc = nn.Sequential(
                nn.Linear(lstm_out_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, num_classes)
            )
            
    def forward_features(self, x):
        if self.fuzzy_in is not None:
            x = self.fuzzy_in(x)
            
        # x_seq: (Batch, Seq_Len, 1)
        x_seq = x.unsqueeze(-1)
        out, _ = self.lstm(x_seq)
        if self.fuzzy_mode == 'attention':
            out = self.attn(out)
        out = out[:, -1, :]  # Lấy timestep cuối
        if self.fuzzy_mode == 'residual_gate':
            out = self.res_block(out)
        return out

    def forward(self, x):
        features = self.forward_features(x)
        return self.fc(features)


# =====================================================================
# 3. FuzzyCNN1D: 1D CNN with Adaptive Fuzzy Options
# =====================================================================
class FuzzyCNN1D(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - 1D Convolutional Neural Network
    Mạng CNN 1D để học các đặc trưng không gian (spatial) từ dữ liệu bảng.
    Biến đổi đầu vào thành (Batch, 1, Features) rồi đưa qua các tầng chập.
    """
    def __init__(self, input_dim, num_classes, fuzzy_mode='input', num_rules=3, dropout_rate=0.2):
        super().__init__()
        self.fuzzy_mode = fuzzy_mode
        
        if fuzzy_mode in ('extraction', 'attention', 'extraction_output'):
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules)
            conv_in_features = input_dim * num_rules
        elif fuzzy_mode == 'input':
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules, concat_original=True)
            conv_in_features = input_dim * num_rules + input_dim
        elif fuzzy_mode in ('extraction_attention', 'extraction_attention_output'):
            self.fuzzy_in = FuzzyInputAttentionLayer(input_dim, num_rules, num_heads=1)
            conv_in_features = input_dim * num_rules
        else:
            self.fuzzy_in = None
            conv_in_features = input_dim
            
        # Mạng chập 1 chiều
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8)  # Đảm bảo sequence length ra luôn là 8
        )
        
        flatten_dim = 64 * 8  # 512
        
        if fuzzy_mode == 'attention':
            self.attn = FuzzySelfAttention(embed_dim=64, num_heads=4)
        elif fuzzy_mode == 'residual_gate':
            self.res_block = FuzzyResidualBlock(flatten_dim, flatten_dim)
            
        if fuzzy_mode == 'glu':
            self.fc = nn.Sequential(
                nn.Linear(flatten_dim, 128),
                FuzzyGLU(128),
                nn.Dropout(dropout_rate),
                nn.Linear(128, num_classes)
            )
        elif fuzzy_mode in ('output', 'extraction_attention_output', 'extraction_output'):
            self.fc = nn.Sequential(
                nn.Linear(flatten_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                FuzzyRuleLayer(128, num_classes)
            )
        else:  # 'none', 'input', 'attention', 'residual_gate'
            self.fc = nn.Sequential(
                nn.Linear(flatten_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, num_classes)
            )
            
    def forward_features(self, x):
        if self.fuzzy_in is not None:
            x = self.fuzzy_in(x)
            
        # Reshape to (Batch, 1, Conv_Features)
        x_seq = x.unsqueeze(1)
        c_out = self.conv_layers(x_seq)
        if self.fuzzy_mode == 'attention':
            c_out = c_out.transpose(1, 2)
            c_out = self.attn(c_out)
            c_out = c_out.transpose(1, 2)
        c_flat = c_out.contiguous().view(c_out.size(0), -1)  # Flatten
        if self.fuzzy_mode == 'residual_gate':
            c_flat = self.res_block(c_flat)
        return c_flat

    def forward(self, x):
        features = self.forward_features(x)
        return self.fc(features)


# =====================================================================
# 4. FuzzyCNNLSTM: Combined CNN 1D and LSTM
# =====================================================================
class FuzzyCNNLSTM(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - CNN-LSTM Architecture
    Kết hợp 1D Conv trích xuất đặc trưng bậc thấp và LSTM học chuỗi dài (long-term dependencies).
    """
    def __init__(self, input_dim, num_classes, fuzzy_mode='input', num_rules=3,
                 hidden_dim=64, num_layers=2, dropout_rate=0.2):
        super().__init__()
        self.fuzzy_mode = fuzzy_mode
        
        if fuzzy_mode in ('extraction', 'attention', 'extraction_output'):
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules)
        elif fuzzy_mode == 'input':
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules, concat_original=True)
        elif fuzzy_mode in ('extraction_attention', 'extraction_attention_output'):
            self.fuzzy_in = FuzzyInputAttentionLayer(input_dim, num_rules, num_heads=1)
        else:
            self.fuzzy_in = None
            
        # CNN Feature Extractor
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)  # Output size: (Batch, 32, 16)
        )
        
        # LSTM processes sequence of length 16, input_size 32 per step
        self.lstm = nn.LSTM(
            input_size=32, hidden_size=hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0.0
        )
        
        lstm_out_dim = hidden_dim * 2
        
        if fuzzy_mode == 'attention':
            self.attn = FuzzySelfAttention(embed_dim=lstm_out_dim, num_heads=2)
        elif fuzzy_mode == 'residual_gate':
            self.res_block = FuzzyResidualBlock(lstm_out_dim, lstm_out_dim)
            
        if fuzzy_mode == 'glu':
            self.fc = nn.Sequential(
                FuzzyGLU(lstm_out_dim),
                nn.Dropout(dropout_rate),
                nn.Linear(lstm_out_dim, num_classes)
            )
        elif fuzzy_mode in ('output', 'extraction_attention_output', 'extraction_output'):
            self.fc = nn.Sequential(
                nn.Linear(lstm_out_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                FuzzyRuleLayer(64, num_classes)
            )
        else:  # 'none', 'input', 'attention', 'residual_gate'
            self.fc = nn.Sequential(
                nn.Linear(lstm_out_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, num_classes)
            )
            
    def forward_features(self, x):
        if self.fuzzy_in is not None:
            x = self.fuzzy_in(x)
            
        # Reshape to (Batch, 1, Features)
        x_seq = x.unsqueeze(1)
        c_out = self.conv(x_seq)  # (Batch, 32, 16)
        c_out = c_out.transpose(1, 2)  # (Batch, 16, 32)
        
        out_lstm, _ = self.lstm(c_out)
        if self.fuzzy_mode == 'attention':
            out_lstm = self.attn(out_lstm)
        out_lstm = out_lstm[:, -1, :]  # Lấy timestep cuối
        if self.fuzzy_mode == 'residual_gate':
            out_lstm = self.res_block(out_lstm)
        return out_lstm

    def forward(self, x):
        features = self.forward_features(x)
        return self.fc(features)


# =====================================================================
# 5. FuzzyCNNGRU: Combined CNN 1D and GRU
# =====================================================================
class FuzzyCNNGRU(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - CNN-GRU Architecture
    Kết hợp 1D Conv trích xuất đặc trưng và GRU để học chuỗi nhanh và gọn nhẹ hơn LSTM.
    """
    def __init__(self, input_dim, num_classes, fuzzy_mode='input', num_rules=3,
                 hidden_dim=64, num_layers=2, dropout_rate=0.2):
        super().__init__()
        self.fuzzy_mode = fuzzy_mode
        
        if fuzzy_mode in ('extraction', 'attention', 'extraction_output'):
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules)
        elif fuzzy_mode == 'input':
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules, concat_original=True)
        elif fuzzy_mode in ('extraction_attention', 'extraction_attention_output'):
            self.fuzzy_in = FuzzyInputAttentionLayer(input_dim, num_rules, num_heads=1)
        else:
            self.fuzzy_in = None
            
        # CNN Feature Extractor
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)  # Output size: (Batch, 32, 16)
        )
        
        # GRU processes sequence of length 16, input_size 32 per step
        self.gru = nn.GRU(
            input_size=32, hidden_size=hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0.0
        )
        
        gru_out_dim = hidden_dim * 2
        
        if fuzzy_mode == 'attention':
            self.attn = FuzzySelfAttention(embed_dim=gru_out_dim, num_heads=2)
        elif fuzzy_mode == 'residual_gate':
            self.res_block = FuzzyResidualBlock(gru_out_dim, gru_out_dim)
            
        if fuzzy_mode == 'glu':
            self.fc = nn.Sequential(
                FuzzyGLU(gru_out_dim),
                nn.Dropout(dropout_rate),
                nn.Linear(gru_out_dim, num_classes)
            )
        elif fuzzy_mode in ('output', 'extraction_attention_output', 'extraction_output'):
            self.fc = nn.Sequential(
                nn.Linear(gru_out_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                FuzzyRuleLayer(64, num_classes)
            )
        else:  # 'none', 'input', 'attention', 'residual_gate'
            self.fc = nn.Sequential(
                nn.Linear(gru_out_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, num_classes)
            )
            
    def forward_features(self, x):
        if self.fuzzy_in is not None:
            x = self.fuzzy_in(x)
            
        # Reshape to (Batch, 1, Features)
        x_seq = x.unsqueeze(1)
        c_out = self.conv(x_seq)  # (Batch, 32, 16)
        c_out = c_out.transpose(1, 2)  # (Batch, 16, 32)
        
        out_gru, _ = self.gru(c_out)
        if self.fuzzy_mode == 'attention':
            out_gru = self.attn(out_gru)
        out_gru = out_gru[:, -1, :]  # Lấy timestep cuối
        if self.fuzzy_mode == 'residual_gate':
            out_gru = self.res_block(out_gru)
        return out_gru

    def forward(self, x):
        features = self.forward_features(x)
        return self.fc(features)


# =====================================================================
# 6. FuzzyAutoEncoderClassifier: Adaptive Joint representation model
# =====================================================================
class FuzzyAutoEncoderClassifier(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Joint AutoEncoder Classifier
    Hệ thống kết hợp Autoencoder nén không gian và Classifier.
    Tính toán Joint Loss: Classification (Focal Loss) + 0.1 * Reconstruction (MSE).
    """
    def __init__(self, input_dim, num_classes, fuzzy_mode='input', num_rules=3,
                 latent_dim=32, dropout_rate=0.2):
        super().__init__()
        self.fuzzy_mode = fuzzy_mode
        
        if fuzzy_mode in ('extraction', 'attention', 'extraction_output'):
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules)
            enc_input_dim = input_dim * num_rules
            if fuzzy_mode == 'attention':
                self.attn = FuzzySelfAttention(embed_dim=num_rules, num_heads=1)
        elif fuzzy_mode == 'input':
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules, concat_original=True)
            enc_input_dim = input_dim * num_rules + input_dim
        elif fuzzy_mode in ('extraction_attention', 'extraction_attention_output'):
            self.fuzzy_in = FuzzyInputAttentionLayer(input_dim, num_rules, num_heads=1)
            enc_input_dim = input_dim * num_rules
        else:
            self.fuzzy_in = None
            enc_input_dim = input_dim
            
        # Encoder
        if fuzzy_mode == 'glu':
            self.encoder = nn.Sequential(
                nn.Linear(enc_input_dim, 128),
                FuzzyGLU(128),
                nn.Dropout(dropout_rate),
                nn.Linear(128, latent_dim),
                nn.BatchNorm1d(latent_dim),
                nn.ReLU()
            )
        else:
            self.encoder = nn.Sequential(
                nn.Linear(enc_input_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, latent_dim),
                nn.BatchNorm1d(latent_dim),
                nn.ReLU()
            )
            
        # Decoder để tái cấu trúc
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, enc_input_dim)
        )
        
        if fuzzy_mode == 'residual_gate':
            self.res_block = FuzzyResidualBlock(latent_dim, latent_dim)

        # Classifier từ latent space
        if fuzzy_mode == 'output':
            self.classifier = nn.Sequential(
                nn.Linear(latent_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                FuzzyRuleLayer(64, num_classes)
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(latent_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, num_classes)
            )
            
        self._enc_input_dim = enc_input_dim
        
    def _get_enc_input(self, x):
        if self.fuzzy_in is not None:
            if self.fuzzy_mode == 'attention':
                B = x.size(0)
                x_f = self.fuzzy_in(x)
                x_seq = x_f.view(B, self.fuzzy_in.input_dim, self.fuzzy_in.num_rules)
                x_attn = self.attn(x_seq)
                return x_attn.view(B, -1)
            return self.fuzzy_in(x)
        return x
        
    def forward_features(self, x):
        z = self.encoder(self._get_enc_input(x))
        if self.fuzzy_mode == 'residual_gate':
            z = self.res_block(z)
        return z

    def forward(self, x):
        z = self.forward_features(x)
        return self.classifier(z)
        
    def compute_loss(self, x, y, criterion):
        x_enc = self._get_enc_input(x)
        z = self.forward_features(x)
        reconstructed = self.decoder(z)
        logits = self.classifier(z)
        
        class_loss = criterion(logits, y)
        recon_loss = F.mse_loss(reconstructed, x_enc)
        
        # Joint loss: 90% phân loại và 10% tái cấu trúc đặc trưng
        return class_loss + 0.1 * recon_loss


# =====================================================================
# 7. FuzzyANFISModel: Neuro-Fuzzy Hybrid Classification Model
# =====================================================================
class FuzzyANFISModel(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Neuro-Fuzzy Hybrid Classifier
    Mô hình lai kết hợp mạng nơ-ron sâu trích xuất đặc trưng (Backbone)
    nén không gian đặc trưng về compress_dim và phân loại qua lớp ANFIS.
    """
    def __init__(self, backbone_model, backbone_out_dim, compress_dim=128, num_rules=512, num_classes=2):
        super().__init__()
        self.backbone = backbone_model
        
        # Compressor
        self.compressor = nn.Sequential(
            nn.Linear(backbone_out_dim, compress_dim),
            nn.BatchNorm1d(compress_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # ANFIS classification layer
        self.anfis = ANFISLayer(input_dim=compress_dim, num_rules=num_rules, num_classes=num_classes)
        
    def forward(self, x):
        if hasattr(self.backbone, 'forward_features'):
            feats = self.backbone.forward_features(x)
        else:
            feats = self.backbone(x)
            
        compressed = self.compressor(feats)
        return self.anfis(compressed)
        
    def compute_loss(self, x, y, criterion):
        # Support joint loss if the backbone has a custom loss function (like AutoEncoder)
        if hasattr(self.backbone, 'compute_loss'):
            x_enc = self.backbone._get_enc_input(x)
            z = self.backbone.forward_features(x)
            reconstructed = self.backbone.decoder(z)
            
            logits = self.forward(x)
            class_loss = criterion(logits, y)
            
            # Reconstruction loss based on the encoder representations
            recon_loss = F.mse_loss(reconstructed, x_enc)
            return class_loss + 0.1 * recon_loss
        else:
            logits = self.forward(x)
            return criterion(logits, y)


# =====================================================================
# Model Registry for easy extensibility
# =====================================================================
MODEL_REGISTRY = {
    'DNN': {
        'class': FuzzyDNN,
        'backbone_out_dim': 64,
        'is_recurrent_or_large': False
    },
    'GRU': {
        'class': FuzzyGRU,
        'backbone_out_dim': 128,
        'is_recurrent_or_large': True
    },
    'LSTM': {
        'class': FuzzyLSTM,
        'backbone_out_dim': 128,
        'is_recurrent_or_large': True
    },
    'CNN1D': {
        'class': FuzzyCNN1D,
        'backbone_out_dim': 512,
        'is_recurrent_or_large': False
    },
    'CNNLSTM': {
        'class': FuzzyCNNLSTM,
        'backbone_out_dim': 128,
        'is_recurrent_or_large': True
    },
    'CNNGRU': {
        'class': FuzzyCNNGRU,
        'backbone_out_dim': 128,
        'is_recurrent_or_large': True
    },
    'AutoEncoder': {
        'class': FuzzyAutoEncoderClassifier,
        'backbone_out_dim': 32,
        'is_recurrent_or_large': False
    }
}

