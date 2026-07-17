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
| **FuzzyCNNBiLSTM** | CNN-BiLSTM từ Code_Train, hỗ trợ nhiều fuzzy_mode |
| **FuzzyFTTransformer** | FT-Transformer từ Code_Train, hỗ trợ nhiều fuzzy_mode |
| **FuzzyNODE** | NODE từ Code_Train, hỗ trợ nhiều fuzzy_mode |
| **FuzzyRelationNet** | RelationNet từ Code_Train, hỗ trợ nhiều fuzzy_mode |
| **FuzzySAINT** | SAINT từ Code_Train, hỗ trợ nhiều fuzzy_mode |

> **Lưu ý**: **ANFIS** được thiết kế dưới dạng một lớp mờ đặc biệt (`ANFISLayer`) và được cấu hình thông qua chế độ `--fuzzy_mode anfis` kết hợp trực tiếp lên 6 mô hình nền học sâu kể trên.

## Chế độ Fuzzy (fuzzy_mode)

- `none` — Không Fuzzy (baseline)
- `input` — Fuzzy ở đầu vào (Fuzzy + nối thêm đầu vào gốc)
- `extraction` — Trích xuất đặc trưng mờ ở đầu vào (chỉ dùng đặc trưng mờ)
- `glu` — Fuzzy GLU ở các lớp ẩn
- `output` — Fuzzy ở lớp đầu ra
- `attention` — Fuzzy + Self-Attention
- `residual_gate` — Fuzzy Residual Gate
- `anfis` — ANFIS toàn phần
- `extraction_attention` — Fuzzy Extraction Attention

## Cấu trúc thư mục

```
NIDS-Fuzzy/
├── run_fuzzy_experiments.py    # Script chính để chạy thực nghiệm
├── requirements.txt            # Dependencies
├── TEAM_GUIDE.md               # Hướng dẫn chi tiết cho nhóm
│
└── src/                        # Toàn bộ source code
    ├── __init__.py              # Package docs
    ├── preprocessing.py         # Load metadata, filter classes
    ├── utils.py                 # Setup directories, CSV logging, plotting
    ├── metrics.py               # Advanced metrics (Accuracy, F1, AUC, FPR, FNR)
    ├── trainer.py               # Training loop, evaluation, dataloader, checkpoint
    ├── layers.py                # Fuzzy layers (Gaussian, ANFIS, GLU, Attention, etc.)
    ├── models.py                # 6 Fuzzy models (DNN, GRU, CNN1D, CNN-LSTM, ...) & ANFIS wrapper
    └── postprocessing.py        # FuzzyDecisionRefiner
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

#### Chạy 2-stage (Phân tách Nhị phân & Phân loại cuộc tấn công)
```bash
# Stage 1: Phân loại nhị phân (Normal vs Attack)
python run_fuzzy_experiments.py --data_dir <ĐƯỜNG_DẪN_DATASET> --stage 1 --fuzzy_mode input --models DNN,GRU,CNN1D

# Stage 2: Phân loại chi tiết cuộc tấn công (Chỉ các lớp Attack)
python run_fuzzy_experiments.py --data_dir <ĐƯỜNG_DẪN_DATASET> --stage 2 --fuzzy_mode input --models DNN,GRU
```

#### Chạy 1-stage (Phân loại toàn bộ các lớp trực tiếp bao gồm cả Benign)
```bash
# 1-Stage: Phân loại trực tiếp tất cả các lớp (Benign + Attacks) trong 1 model duy nhất
python run_fuzzy_experiments.py --data_dir <ĐƯỜNG_DẪN_DATASET> --1stage --fuzzy_mode input --models DNN,GRU
```

#### Chạy thử nghiệm nhanh (Smoke Test)
```bash
python run_fuzzy_experiments.py --smoke_test --models DNN --stage 1
```

### 4. Tham số dòng lệnh

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `--data_dir` | auto-detect | Thư mục chứa file parquet |
| `--models` | `DNN,GRU,CNN1D,CNNLSTM,CNNGRU,AutoEncoder` | Models cần train |
| `--fuzzy_mode` | `input` | Chế độ tích hợp Fuzzy |
| `--stage` | `1` | Phân loại: 1 (Binary), 2 (Multi-class Attacks), 3 (Direct Multi-class gồm Benign + Attacks) |
| `--epochs` | `50` | Số epoch training |
| `--patience` | `99999` | Early stopping patience |
| `--subsample` | `1.0` | Tỷ lệ subsampling (0.5 = 50%) |
| `--anfis_rules` | `512` | Số rules cho ANFIS |
| `--drop_centroids` | `false` | Bỏ cột khoảng cách KMeans |
| `--smoke_test` | `false` | Chạy test nhanh |

### Chạy các model Code_Train

```bash
python run_fuzzy_experiments.py --data_dir <ĐƯỜNG_DẪN_DATASET> --1stage --fuzzy_mode input --models FuzzyCNNBiLSTM,FuzzyFTTransformer,FuzzyNODE,FuzzyRelationNet,FuzzySAINT
```

## Kết quả đầu ra

Tất cả kết quả được lưu trong thư mục `outputs/` (không được push lên GitHub):

```
outputs/
├── logs/                          # CSV so sánh kết quả
│   └── results_comparison_fuzzy_input_stage1.csv
├── models/                        # Model checkpoints (.pt)
│   └── Fuzzy_input_Stage1_DNN_balanced.pt
└── plots/                         # Biểu đồ chia theo model
    ├── DNN/
    │   ├── learning_curve_input_stage1.png
    │   ├── cm_input_stage1.png
    │   ├── roc_input_stage1.png
    │   └── pr_input_stage1.png
    ├── GRU/
    │   └── ...
    ├── CNN1D/
    ├── CNNLSTM/
    ├── CNNGRU/
    └── AutoEncoder/
```

## Xem thêm

Đọc [TEAM_GUIDE.md](TEAM_GUIDE.md) để biết cách:
- Setup Kaggle Notebook để chạy với GPU
- Quy trình commit/push code
- Phân chia công việc nhóm

Đọc [ADD_MODEL_GUIDE.md](ADD_MODEL_GUIDE.md) để biết cách:
- Phát triển và tích hợp kiến trúc mô hình học sâu mới thông qua Model Registry.

Đọc [KAGGLE_SETUP_GUIDE.md](KAGGLE_SETUP_GUIDE.md) để biết cách:
- Lấy token GitHub và thiết lập Kaggle Secrets để clone code chạy thực nghiệm trên đám mây.
