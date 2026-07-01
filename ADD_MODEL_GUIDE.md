# Hướng dẫn chi tiết cách thêm Model mới vào hệ thống NIDS-Fuzzy

Tài liệu này hướng dẫn cách phát triển và tích hợp một kiến trúc mô hình học sâu mới (ví dụ: `FuzzyTransformer`, `FuzzyResNet`, v.v.) vào dự án **NIDS-Fuzzy** thông qua cơ chế quản lý tập trung **Model Registry**.

Nhờ kiến trúc Registry Pattern, việc thêm mô hình mới cực kỳ đơn giản và an toàn, chỉ cần thực hiện 2 bước chính trong mã nguồn mà không cần thay đổi bất kỳ logic huấn luyện hay đánh giá nào của pipeline.

---

## Quy trình 3 bước tích hợp Model mới

### Bước 1: Viết Class mô hình mới trong [src/models.py](file:///d:/Fuzzy_Research/src/models.py)

Tạo Class mô hình mới thừa kế từ `nn.Module`. Mô hình này cần tuân thủ các giao thức (interface) chung của hệ thống để có thể tương thích với các chế độ Fuzzy (`none`, `input`, `glu`, `output`, `anfis`).

#### Các yêu cầu thiết kế đối với Class mô hình:

1. **Hàm khởi tạo (`__init__`)**:
   Nhận tối thiểu các đối số sau:
   - `input_dim`: Số lượng đặc trưng đầu vào (kích thước vector input).
   - `num_classes`: Số lượng phân lớp ngõ ra (2 lớp cho Stage 1, 14 lớp cho Stage 2, 15 lớp cho 1-Stage).
   - `fuzzy_mode`: Chế độ tích hợp Fuzzy (`'none'`, `'input'`, `'glu'`, `'output'`, `'extraction'`).

2. **Hỗ trợ các chế độ Fuzzy**:
   - `'none'`: Không sử dụng bất kỳ lớp mờ nào (Mô hình học sâu chuẩn).
   - `'input'`: Sử dụng lớp mờ ở đầu vào kết hợp (ghép nối tiếp) với các đặc trưng gốc (`concat_original=True`).
   - `'glu'`: Sử dụng `FuzzyGLU` làm lớp kích hoạt ở các tầng ẩn thay cho ReLU.
   - `'output'`: Sử dụng lớp giải mờ luật ở tầng phân loại cuối cùng (như `FuzzyRuleLayer`).
   - `'extraction'`: Sử dụng lớp mờ ở đầu vào nhưng **bỏ toàn bộ đặc trưng gốc đi** (`concat_original=False`), chỉ giữ lại các giá trị membership thu được. Chế độ này được sử dụng tự động khi chạy với **ANFIS** để làm backbone trích xuất các đặc trưng mờ nguyên bản trước khi chuyển qua `ANFISLayer`.

3. **Phương thức `forward_features(self, x)`** (Khuyên dùng):
   Mô hình nên triển khai phương thức này để trả về đặc trưng ở lớp áp chót (lớp ẩn cuối cùng trước khi phân loại). Điều này giúp module ANFIS (`FuzzyANFISModel`) có thể tự động trích xuất đặc trưng backbone một cách chuẩn xác.

---

### Bước 2: Đăng ký mô hình vào `MODEL_REGISTRY`

Đi tới cuối file [src/models.py](file:///d:/Fuzzy_Research/src/models.py), bạn sẽ thấy từ điển `MODEL_REGISTRY`. Hãy thêm cấu hình cho mô hình mới của bạn vào đây:

```python
MODEL_REGISTRY = {
    # ... Các mô hình đã có ...
    
    'TenModelCuaBan': {
        'class': TenClassMoHinhMoi,
        'backbone_out_dim': 128,          # Số chiều vector đặc trưng ngõ ra của backbone (khi chạy ANFIS)
        'is_recurrent_or_large': False   # True nếu mô hình là GRU/LSTM/Transformer lớn cần giảm batch size để tránh OOM
    }
}
```

*Lưu ý:* `TenModelCuaBan` sẽ là tên đại diện khi bạn truyền tham số chạy từ command line (không phân biệt chữ hoa/thường hay ký tự gạch ngang/gạch dưới). Ví dụ: truyền `--models tenmodelcuaban` hoặc `--models Ten-Model_Cua_Ban` đều được tự động ánh xạ chính xác.

---

### Bước 3: Chạy Smoke Test để kiểm tra kiểm thử tích hợp

Sau khi đăng ký thành công, hãy chạy smoke test để đảm bảo mô hình mới hoạt động trơn tru trên toàn bộ luồng huấn luyện, lưu checkpoint, đánh giá metric và ghi log kết quả:

```bash
python run_fuzzy_experiments.py --data_dir outputs/datasets --1stage --models TenModelCuaBan --epochs 2 --smoke_test
```

Nếu test thành công, mô hình của bạn đã tích hợp 100% vào hệ thống!

---

## Ví dụ minh họa: Thêm mô hình `FuzzyTransformer`

Dưới đây là mã nguồn ví dụ hoàn chỉnh để thêm mô hình Transformer mờ.

### 1. Viết code Class trong [src/models.py](file:///d:/Fuzzy_Research/src/models.py)

```python
class FuzzyTransformer(nn.Module):
    def __init__(self, input_dim, num_classes, fuzzy_mode='input', num_rules=3, dropout_rate=0.2):
        super().__init__()
        self.fuzzy_mode = fuzzy_mode
        
        # 1. Fuzzy Input Layer
        if fuzzy_mode == 'extraction':
            # Chỉ trích xuất đặc trưng mờ, bỏ đặc trưng gốc
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules, concat_original=False)
            actual_input_dim = input_dim * num_rules
        elif fuzzy_mode == 'input':
            # Trích xuất đặc trưng mờ và ghép nối tiếp với đặc trưng gốc
            self.fuzzy_in = FuzzyMembershipLayer(input_dim, num_rules, concat_original=True)
            actual_input_dim = input_dim * num_rules + input_dim
        else:
            self.fuzzy_in = None
            actual_input_dim = input_dim
            
        # Tầng chuyển đổi tuyến tính chiếu lên số chiều ẩn của Transformer
        self.input_projection = nn.Linear(actual_input_dim, 64)
        
        # 2. Backbone Transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=dropout_rate, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Lớp kích hoạt mờ FuzzyGLU ở các lớp ẩn (nếu chọn chế độ 'glu')
        if fuzzy_mode == 'glu':
            self.fuzzy_act = FuzzyGLU(in_features=64, num_rules=num_rules)
        else:
            self.fuzzy_act = nn.ReLU()
            
        # 3. Output layer (Chỉ dùng khi KHÔNG chạy ANFIS)
        self.classifier = nn.Linear(64, num_classes)
        
    def forward_features(self, x):
        # Hỗ trợ Fuzzy đầu vào
        if self.fuzzy_in is not None:
            x = self.fuzzy_in(x)
            
        # Transformer nhận đầu vào dạng (Batch, Seq_len, Feature)
        # Giả định dữ liệu bảng dạng (Batch, Feature), ta bổ sung seq_dim = 1
        x_proj = self.input_projection(x).unsqueeze(1)
        feats = self.transformer_encoder(x_proj)
        feats = feats.squeeze(1) # Trả về dạng (Batch, 64)
        
        # Áp dụng hàm kích hoạt mờ hoặc ReLU
        if self.fuzzy_mode == 'glu':
            # FuzzyGLU cần đầu vào cũ và đầu vào mới
            feats = self.fuzzy_act(feats, feats)
        else:
            feats = self.fuzzy_act(feats)
            
        return feats # Trả về vector đặc trưng 64 chiều
        
    def forward(self, x):
        feats = self.forward_features(x)
        return self.classifier(feats)
```

### 2. Đăng ký vào `MODEL_REGISTRY` (Cuối file [src/models.py](file:///d:/Fuzzy_Research/src/models.py))

```python
MODEL_REGISTRY = {
    # Các mô hình cũ...
    'DNN': {
        'class': FuzzyDNN,
        'backbone_out_dim': 64,
        'is_recurrent_or_large': False
    },
    
    # Đăng ký mô hình mới
    'Transformer': {
        'class': FuzzyTransformer,
        'backbone_out_dim': 64,           # Trùng với chiều ngõ ra của forward_features
        'is_recurrent_or_large': True     # Transformer tính toán nặng, đặt True để tự hạ batch size
    }
}
```

### 3. Chạy thử nghiệm thực tế:

Chạy kiểm thử với ANFIS (backbone sẽ tự động chuyển sang chế độ `'extraction'` để trích xuất vector đặc trưng 64 chiều trước khi đưa vào ANFISLayer):
```bash
python run_fuzzy_experiments.py --data_dir outputs/datasets --1stage --fuzzy_mode anfis --models Transformer --epochs 2 --smoke_test
```

Chạy kiểm thử với Fuzzy GLU:
```bash
python run_fuzzy_experiments.py --data_dir outputs/datasets --1stage --fuzzy_mode glu --models Transformer --epochs 2 --smoke_test
```
