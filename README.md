# NIDS-Fuzzy: Fuzzy Logic cho Hệ thống Phát hiện Xâm nhập Mạng

Repo dùng chung cho nhóm nghiên cứu — tích hợp Fuzzy Logic thích ứng (Adaptive Gaussian Membership) vào các kiến trúc học sâu để phân loại lưu lượng mạng (Network Intrusion Detection System).

## Mô hình hỗ trợ

| Kiến trúc | Mô tả |
|-----------|-------|
| **FuzzyDNN** | Deep Neural Network + Fuzzy Membership |
| **FuzzyGRU** | Gated Recurrent Unit + Fuzzy |
| **FuzzyCNN1D** | 1D Convolutional Neural Network + Fuzzy |
| **FuzzyCNNLSTM** | CNN-LSTM hybrid + Fuzzy |
| **FuzzyCNNGRU** | CNN-GRU hybrid + Fuzzy |
| **FuzzyAutoEncoder** | AutoEncoder Classifier + Fuzzy |
| **FuzzyANFIS** | ANFIS (Adaptive Neuro-Fuzzy Inference System) |

## Chế độ Fuzzy (fuzzy_mode)

- `none` — Không Fuzzy (baseline)
- `input` — Fuzzy ở đầu vào
- `input_concat` — Fuzzy + nối thêm đầu vào gốc
- `model` — Fuzzy GLU ở các lớp ẩn
- `output` — Fuzzy ở lớp đầu ra
- `attention` — Fuzzy + Self-Attention
- `residual_gate` — Fuzzy Residual Gate
- `anfis` — ANFIS toàn phần
- `input_attention` — Fuzzy Input Attention

## Cấu trúc thư mục

```
NIDS-Fuzzy/
├── run_fuzzy2_experiments.py   # Script chính để chạy thực nghiệm
├── requirements.txt            # Dependencies
├── TEAM_GUIDE.md               # Hướng dẫn chi tiết cho nhóm
│
├── src/                        # Module chung
│   ├── preprocessing.py        # Load metadata, filter classes
│   ├── train.py                # Metrics calculation
│   └── utils.py                # Plotting, CSV logging
│
├── src_sota/                   # Training engine
│   └── train.py                # Train loop, evaluation, checkpoint
│
└── src_fuzzy2/                 # Fuzzy2 Adaptive models
    ├── layers.py               # FuzzyMembershipLayer, FuzzyRuleLayer, ANFIS, etc.
    ├── models.py               # 7 mô hình Fuzzy
    ├── preprocessing.py        # Fuzzification
    └── postprocessing.py       # FuzzyDecisionRefiner
```

## Cách sử dụng nhanh

### 1. Clone repo
```bash
git clone https://github.com/<GITHUB_USERNAME>/NIDS-Fuzzy.git
cd NIDS-Fuzzy
```

### 2. Cài dependencies (nếu chạy local)
```bash
pip install -r requirements.txt
```

### 3. Chạy thực nghiệm
```bash
# Binary Classification (Stage 1)
python run_fuzzy2_experiments.py --data_dir <ĐƯỜNG_DẪN_DATASET> --stage 1 --fuzzy_mode input --models DNN,GRU,CNN1D

# Multi-class Attack Classification (Stage 2)
python run_fuzzy2_experiments.py --data_dir <ĐƯỜNG_DẪN_DATASET> --stage 2 --fuzzy_mode input --models DNN,GRU

# Smoke test (chạy nhanh để kiểm tra pipeline)
python run_fuzzy2_experiments.py --smoke_test --models DNN --stage 1
```

### 4. Tham số dòng lệnh

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `--data_dir` | auto-detect | Thư mục chứa file parquet |
| `--models` | `DNN,GRU,CNN1D,CNNLSTM,CNNGRU,AutoEncoder` | Models cần train |
| `--fuzzy_mode` | `input` | Chế độ tích hợp Fuzzy |
| `--stage` | `1` | Stage 1 (Binary) hoặc 2 (Multi-class) |
| `--epochs` | `50` | Số epoch training |
| `--patience` | `99999` | Early stopping patience |
| `--subsample` | `1.0` | Tỷ lệ subsampling (0.5 = 50%) |
| `--anfis_rules` | `512` | Số rules cho ANFIS |
| `--drop_centroids` | `false` | Bỏ cột khoảng cách KMeans |
| `--smoke_test` | `false` | Chạy test nhanh |

## Kết quả đầu ra

Tất cả kết quả được lưu trong thư mục `outputs/` (không được push lên GitHub):
- `outputs/logs/` — CSV so sánh kết quả các mô hình
- `outputs/plots/` — Learning curves, Confusion Matrix, ROC, PR curves
- `outputs/models/` — Model checkpoints (.pt)

## Xem thêm

Đọc [TEAM_GUIDE.md](TEAM_GUIDE.md) để biết cách:
- Setup Kaggle Notebook để chạy với GPU
- Quy trình commit/push code
- Phân chia công việc nhóm
