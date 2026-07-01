import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class FuzzyMembershipLayer(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Differentiable Gaussian Membership Layer
    Lớp mờ thích ứng tự học trong PyTorch.
    Tính toán giá trị độ thuộc mờ Gauss cho các thuộc tính đầu vào.
    Các tham số tâm (mean/centers) và độ rộng (sigma/sigmas) là các nn.Parameter
    sẽ được huấn luyện (thích ứng) thông qua thuật toán Backpropagation và AdamW.
    """
    def __init__(self, input_dim, num_rules=3, concat_original=False):
        super().__init__()
        self.input_dim = input_dim
        self.num_rules = num_rules  # Số lượng tập mờ cho mỗi feature (e.g. 3 = Low, Med, High)
        self.concat_original = concat_original
        
        # Khởi tạo các tham số học được cho hàm Gauss: Mean (tâm) và Sigma (độ rộng)
        # Shape: (input_dim, num_rules)
        self.centers = nn.Parameter(torch.Tensor(input_dim, num_rules))
        self.sigmas = nn.Parameter(torch.Tensor(input_dim, num_rules))
        
        self.reset_parameters()
        self.register_buffer('initialized', torch.tensor(False))
        
    def reset_parameters(self):
        # Khởi tạo mặc định dự phòng theo phân phối chuẩn
        nn.init.normal_(self.centers, mean=0.0, std=1.0)
        nn.init.ones_(self.sigmas)  # Khởi tạo độ rộng ban đầu là 1.0
        
    def initialize_from_data(self, x):
        """
        Tự động điều chỉnh tâm (centers) và độ rộng (sigmas) theo phân bố thực tế của dữ liệu.
        """
        with torch.no_grad():
            mean = x.mean(dim=0)  # (input_dim,)
            std = x.std(dim=0)    # (input_dim,)
            std = torch.clamp(std, min=1e-3)
            
            # Căn chỉnh tâm mờ theo phân bố thực tế của từng đặc trưng
            if self.num_rules == 3:
                self.centers[:, 0].copy_(mean - std)      # Thấp
                self.centers[:, 1].copy_(mean)            # Trung bình
                self.centers[:, 2].copy_(mean + std)      # Cao
            elif self.num_rules == 2:
                self.centers[:, 0].copy_(mean - 0.5 * std)
                self.centers[:, 1].copy_(mean + 0.5 * std)
            else:
                for r in range(self.num_rules):
                    factor = (r - (self.num_rules - 1) / 2.0)
                    self.centers[:, r].copy_(mean + factor * std)
            
            # Khởi tạo độ rộng bằng chính độ lệch chuẩn thực tế
            self.sigmas.copy_(std.unsqueeze(-1).expand(-1, self.num_rules))
            
            # dữ liệu đầu vào nằm trong [0, 1]
            # giới hạn tâm mờ trong [0, 1] để đảm bảo ngữ nghĩa vật lý của tập mờ
            if x.min() >= 0.0 and x.max() <= 1.0:
                self.centers.data.clamp_(0.0, 1.0)
                self.sigmas.data.clamp_(0.01, 0.5)
        
    def forward(self, x):
        # Tự động hiệu chuẩn tham số mờ ở batch đầu tiên
        if not self.initialized:
            self.initialize_from_data(x)
            self.initialized.copy_(torch.tensor(True))
            
        # x: (Batch, input_dim) -> Cần biến đổi thành độ thuộc mờ Gauss
        B = x.size(0)
        
        # Mở rộng x thành shape: (Batch, input_dim, num_rules)
        x_expanded = x.unsqueeze(-1).expand(B, self.input_dim, self.num_rules)
        
        # Đảm bảo sigmas luôn dương để tránh chia cho 0 hoặc bị âm
        safe_sigmas = torch.clamp(self.sigmas, min=1e-5)
        
        # Công thức Gauss: mu = exp(-0.5 * ((x - center) / sigma) ** 2)
        # centers/sigmas có shape (input_dim, num_rules)
        # Cần đưa thêm chiều batch: centers.unsqueeze(0) -> (1, input_dim, num_rules)
        diff = (x_expanded - self.centers.unsqueeze(0)) / safe_sigmas.unsqueeze(0)
        memberships = torch.exp(-0.5 * (diff ** 2))
        
        # membership shape: (Batch, input_dim, num_rules)
        # Flatten thành shape (Batch, input_dim * num_rules) để truyền tới các lớp tiếp theo
        reshaped = memberships.reshape(B, self.input_dim * self.num_rules)
        if self.concat_original:
            return torch.cat([x, reshaped], dim=-1)
        return reshaped


class FuzzyRuleLayer(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Differentiable Fuzzy Rule Layer
    Lớp luật mờ có khả năng học, thực hiện giải mờ (Defuzzification).
    Nhận các độ thuộc mờ, kết hợp tuyến tính thông qua các trọng số luật (consequent weights)
    để cho ra logits lớp đầu ra.
    """
    def __init__(self, num_rules, out_features):
        super().__init__()
        self.num_rules = num_rules
        self.out_features = out_features
        
        # Trọng số luật kết luận (Consequent weights)
        self.rule_weights = nn.Parameter(torch.Tensor(out_features, num_rules))
        nn.init.kaiming_uniform_(self.rule_weights, a=np.sqrt(5))
        
    def forward(self, x):
        # x: (Batch, num_rules) - các mức kích hoạt của luật hoặc đặc trưng mờ
        # Output: (Batch, out_features)
        return F.linear(x, self.rule_weights)


class FuzzyGLU(nn.Module):
    """
    Fuzzy Gated Linear Unit (Thích ứng).
    Thay thế hàm sigmoid gate trong mạng GLU bằng hàm Gaussian membership học được (adaptive).
    """
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.centers = nn.Parameter(torch.Tensor(dim))
        self.sigmas = nn.Parameter(torch.Tensor(dim))
        
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.normal_(self.centers, mean=0.0, std=1.0)
        nn.init.ones_(self.sigmas)

    def forward(self, x):
        x_left = self.linear1(x)
        x_right = self.linear2(x)
        safe_sigmas = torch.clamp(self.sigmas, min=1e-5)
        # Áp dụng hàm Gauss thích ứng làm cơ chế lọc cổng
        gate = torch.exp(-0.5 * ((x_right - self.centers) / safe_sigmas) ** 2)
        return x_left * gate


class FuzzySelfAttention(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Standalone Fuzzy Self-Attention Module
    Cơ chế Fuzzy Self-Attention độc lập (Plug-and-Play).
    Sử dụng khoảng cách Euclidean và hàm liên thuộc Gaussian thay vì nhân vô hướng và Softmax.
    """
    def __init__(self, embed_dim, num_heads=1, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # Learnable Gaussian width parameter sigma per head
        self.sigma = nn.Parameter(torch.ones(1, num_heads, 1, 1))
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x shape: (B, L, C)
        B, L, C = x.size()
        
        # 1. Dự chiếu tuyến tính Q, K, V
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, d_k)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, d_k)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, d_v)
        
        # 2. Tính Khoảng cách Euclidean (Euclidean Distance Matrix):
        # D_ij = 1/d_k * sum_m (q_im - k_jm)^2
        # Sử dụng công thức: (q - k)^2 = q^2 + k^2 - 2 * q * k
        q_sq = torch.sum(q ** 2, dim=-1, keepdim=True)  # (B, H, L, 1)
        k_sq = torch.sum(k ** 2, dim=-1, keepdim=True).transpose(-1, -2)  # (B, H, 1, L)
        q_k = torch.matmul(q, k.transpose(-1, -2))  # (B, H, L, L)
        
        D = torch.clamp(q_sq + k_sq - 2 * q_k, min=0.0) / self.head_dim  # (B, H, L, L)
        
        # 3. Áp dụng Hàm mũ Gaussian (Fuzzy Membership) với Max Subtraction Trick ổn định số học
        safe_sigma = torch.clamp(self.sigma, min=1e-5)
        exponent = -D / (2 * (safe_sigma ** 2))
        max_exponent, _ = torch.max(exponent, dim=-1, keepdim=True)
        W = torch.exp(exponent - max_exponent)  # (B, H, L, L)
        
        # 4. Chuẩn hóa tránh Triệt tiêu Đạo hàm
        A = W / (torch.sum(W, dim=-1, keepdim=True) + 1e-9)  # (B, H, L, L)
        A = self.dropout(A)
        
        # 5. Tính Đầu ra (Output = A x V)
        out = torch.matmul(A, v)  # (B, H, L, d_v)
        out = out.transpose(1, 2).contiguous().view(B, L, C)  # (B, L, C)
        return self.out_proj(out)


class FuzzyInputAttentionLayer(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Combined Fuzzy Input and Fuzzy Attention Layer
    Kết hợp lớp mờ hóa đầu vào (FuzzyMembershipLayer) và tự chú ý mờ (FuzzySelfAttention)
    vào trong một module duy nhất, dễ dàng thay thế và sử dụng lại.
    """
    def __init__(self, input_dim, num_rules=3, num_heads=1, dropout=0.0):
        super().__init__()
        self.input_dim = input_dim
        self.num_rules = num_rules
        
        # 1. Module mờ hóa đầu vào (Fuzzification)
        self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules=num_rules)
        
        # 2. Module tự chú ý mờ (Fuzzy Attention)
        # Chiều nhúng (embed_dim) chính là số luật mờ (num_rules)
        self.attn = FuzzySelfAttention(embed_dim=num_rules, num_heads=num_heads, dropout=dropout)
        
    def forward(self, x):
        B = x.size(0)
        
        # Bước 1: Mờ hóa đầu vào
        # x_f shape: (Batch, input_dim * num_rules)
        x_f = self.fuzzy_in(x)
        
        # Bước 2: Định hình lại thành chuỗi (Sequence)
        # x_seq shape: (Batch, Sequence Length = input_dim, Embed Dim = num_rules)
        x_seq = x_f.view(B, self.input_dim, self.num_rules)
        
        # Bước 3: Áp dụng tự chú ý mờ
        # x_attn shape: (Batch, input_dim, num_rules)
        x_attn = self.attn(x_seq)
        
        # Bước 4: Làm phẳng để đưa vào các lớp tiếp theo (FCN, CNN, RNN)
        # out shape: (Batch, input_dim * num_rules)
        out = x_attn.view(B, -1)
        
        return out


class FuzzyResidualGate(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Fuzzy Residual Gate
    Đo lường độ bất định thông qua khoảng cách Euclidean đối với tập luật.
    Tính toán cổng mờ g và hòa trộn: y = (1 - g) * x_old + g * x_new
    """
    def __init__(self, dim, num_rules=8):
        super().__init__()
        self.dim = dim
        self.num_rules = num_rules
        
        # Centers and sigmas for the fuzzy rules
        self.centers = nn.Parameter(torch.Tensor(num_rules, dim))
        self.sigmas = nn.Parameter(torch.Tensor(num_rules, dim))
        
        # Gating parameter: W and b
        self.gate_linear = nn.Linear(num_rules, 1)
        
        self.reset_parameters()
        self.register_buffer('initialized', torch.tensor(False))
        
    def reset_parameters(self):
        # Initialize centers uniformly in [0, 1]
        nn.init.uniform_(self.centers, 0.0, 1.0)
        nn.init.constant_(self.sigmas, 0.2)
        nn.init.zeros_(self.gate_linear.weight)
        nn.init.constant_(self.gate_linear.bias, 0.0)
        
    def initialize_from_data(self, x):
        with torch.no_grad():
            mean = x.mean(dim=0)
            std = x.std(dim=0).clamp(min=1e-3)
            
            # Distribute centers around mean
            for r in range(self.num_rules):
                factor = (r - (self.num_rules - 1) / 2.0) / max(1, self.num_rules // 2)
                self.centers[r].copy_(mean + factor * 2.0 * std)
            
            self.sigmas.copy_(std.unsqueeze(0).expand(self.num_rules, -1))
            
            # If data is scaled in [0, 1] (as in QuantileScaler)
            if x.min() >= 0.0 and x.max() <= 1.0:
                self.centers.data.clamp_(0.0, 1.0)
                self.sigmas.data.clamp_(0.01, 0.5)

    def forward(self, x_old, x_new):
        if not self.initialized:
            self.initialize_from_data(x_old)
            self.initialized.copy_(torch.tensor(True))
            
        B, D = x_old.size()
        
        # Compute membership for each rule using Euclidean distance
        x_exp = x_old.unsqueeze(1)  # (B, 1, D)
        centers_exp = self.centers.unsqueeze(0)  # (1, num_rules, D)
        sigmas_exp = self.sigmas.unsqueeze(0).clamp(min=1e-5)  # (1, num_rules, D)
        
        diff = (x_exp - centers_exp) / sigmas_exp
        dist_sq = torch.mean(diff ** 2, dim=-1)  # (B, num_rules)
        mu = torch.exp(-0.5 * dist_sq)  # (B, num_rules)
        
        # Sigmoid gating
        g = torch.sigmoid(self.gate_linear(mu))  # (B, 1)
        
        # y = (1 - g) * x_old + g * x_new
        return (1.0 - g) * x_old + g * x_new


class FuzzyResidualBlock(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Fuzzy Gated Residual Block
    Sử dụng Fuzzy Residual Gate để hòa trộn thông tin từ shortcut và core processing layer.
    """
    def __init__(self, in_dim, out_dim, num_rules=8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # Dimensionality Matching
        if in_dim != out_dim:
            self.shortcut_proj = nn.Linear(in_dim, out_dim)
        else:
            self.shortcut_proj = nn.Identity()
            
        # Core Network (Branch 2)
        self.core_net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim)
        )
        
        # Fuzzy Residual Gate (Branch 3)
        self.fuzzy_gate = FuzzyResidualGate(out_dim, num_rules=num_rules)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x_old = self.shortcut_proj(x)
        x_new = self.core_net(x)
        y = self.fuzzy_gate(x_old, x_new)
        return self.relu(y)


class ANFISLayer(nn.Module):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Adaptive Neuro-Fuzzy Inference System (ANFIS) Layer
    Triển khai lớp ANFIS 5 lớp thích ứng trong PyTorch với giải thuật TSK (Takagi-Sugeno-Kang).
    """
    def __init__(self, input_dim, num_rules=512, num_classes=2):
        super().__init__()
        self.input_dim = input_dim
        self.num_rules = num_rules
        self.num_classes = num_classes
        
        # Layer 1: Antecedent parameters (Gaussian membership function parameters)
        self.centers = nn.Parameter(torch.Tensor(num_rules, input_dim))
        self.sigmas = nn.Parameter(torch.Tensor(num_rules, input_dim))
        
        # Layer 4: Consequent parameters for linear combination: f_i = x * W_i + b_i
        self.consequent_weights = nn.Parameter(torch.Tensor(num_rules, input_dim, num_classes))
        self.consequent_biases = nn.Parameter(torch.Tensor(num_rules, num_classes))
        
        self.reset_parameters()
        self.register_buffer('initialized', torch.tensor(False))
        
    def reset_parameters(self):
        # Initial guess of centers uniform in [0, 1]
        nn.init.uniform_(self.centers, 0.0, 1.0)
        nn.init.constant_(self.sigmas, 0.2)
        
        # Consequent parameters: random initialization
        nn.init.kaiming_uniform_(self.consequent_weights, a=np.sqrt(5))
        nn.init.zeros_(self.consequent_biases)
        
    def initialize_from_data(self, x):
        with torch.no_grad():
            mean = x.mean(dim=0)
            std = x.std(dim=0).clamp(min=1e-3)
            
            # Distribute centers for the rules
            for r in range(self.num_rules):
                factor = (r - (self.num_rules - 1) / 2.0) / max(1, self.num_rules // 2)
                self.centers[r].copy_(mean + factor * 2.0 * std)
                
            self.sigmas.copy_(std.unsqueeze(0).expand(self.num_rules, -1))
            
            if x.min() >= 0.0 and x.max() <= 1.0:
                self.centers.data.clamp_(0.0, 1.0)
                self.sigmas.data.clamp_(0.01, 0.5)

    def forward(self, x):
        if not self.initialized:
            self.initialize_from_data(x)
            self.initialized.copy_(torch.tensor(True))
            
        B, D = x.size()
        
        # Layer 1 & 2: Gaussian fuzzification & product T-norm rule firing strengths
        # Computed in log-space to prevent numerical underflow for large input dimensions D
        x_exp = x.unsqueeze(1)  # (B, 1, D)
        centers_exp = self.centers.unsqueeze(0)  # (1, num_rules, D)
        sigmas_exp = self.sigmas.unsqueeze(0).clamp(min=1e-5)  # (1, num_rules, D)
        
        diff = (x_exp - centers_exp) / sigmas_exp
        log_w = -0.5 * torch.sum(diff ** 2, dim=-1)  # (B, num_rules)
        
        # Layer 3: Normalization with Max Subtraction Trick for stability
        max_log_w, _ = torch.max(log_w, dim=-1, keepdim=True)
        w = torch.exp(log_w - max_log_w)
        w_bar = w / (torch.sum(w, dim=-1, keepdim=True) + 1e-9)  # (B, num_rules)
        
        # Layer 4: Consequent Outputs
        # f: (B, num_rules, num_classes)
        f = torch.einsum('bd,rdc->brc', x, self.consequent_weights) + self.consequent_biases.unsqueeze(0)
        
        # Layer 5: Defuzzified Output Synthesis
        # out: (B, num_classes)
        out = torch.einsum('br,brc->bc', w_bar, f)
        return out
