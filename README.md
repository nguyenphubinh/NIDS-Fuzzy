# NIDS-Fuzzy: Fuzzy Logic cho Há»‡ thá»‘ng PhÃ¡t hiá»‡n XÃ¢m nháº­p Máº¡ng

Repo dÃ¹ng chung cho nhÃ³m nghiÃªn cá»©u â€” tÃ­ch há»£p Fuzzy Logic thÃ­ch á»©ng (Adaptive Gaussian Membership) vÃ o cÃ¡c kiáº¿n trÃºc há»c sÃ¢u Ä‘á»ƒ phÃ¢n loáº¡i lÆ°u lÆ°á»£ng máº¡ng (Network Intrusion Detection System).

## MÃ´ hÃ¬nh há»— trá»£

| Kiáº¿n trÃºc | MÃ´ táº£ |
|-----------|-------|
| **FuzzyDNN** | Deep Neural Network + Fuzzy Membership |
| **FuzzyGRU** | Gated Recurrent Unit + Fuzzy |
| **FuzzyCNN1D** | 1D Convolutional Neural Network + Fuzzy |
| **FuzzyCNNLSTM** | CNN-LSTM hybrid + Fuzzy |
| **FuzzyCNNGRU** | CNN-GRU hybrid + Fuzzy |
| **FuzzyAutoEncoder** | AutoEncoder Classifier + Fuzzy |
| **FuzzyANFIS** | ANFIS (Adaptive Neuro-Fuzzy Inference System) |

## Cháº¿ Ä‘á»™ Fuzzy (fuzzy_mode)

- `none` â€” KhÃ´ng Fuzzy (baseline)
- `input` â€” Fuzzy á»Ÿ Ä‘áº§u vÃ o
- `input_concat` â€” Fuzzy + ná»‘i thÃªm Ä‘áº§u vÃ o gá»‘c
- `model` â€” Fuzzy GLU á»Ÿ cÃ¡c lá»›p áº©n
- `output` â€” Fuzzy á»Ÿ lá»›p Ä‘áº§u ra
- `attention` â€” Fuzzy + Self-Attention
- `residual_gate` â€” Fuzzy Residual Gate
- `anfis` â€” ANFIS toÃ n pháº§n
- `input_attention` â€” Fuzzy Input Attention

## Cáº¥u trÃºc thÆ° má»¥c

```
NIDS-Fuzzy/
â”œâ”€â”€ run_fuzzy_experiments.py   # Script chÃ­nh Ä‘á»ƒ cháº¡y thá»±c nghiá»‡m
â”œâ”€â”€ requirements.txt            # Dependencies
â”œâ”€â”€ TEAM_GUIDE.md               # HÆ°á»›ng dáº«n chi tiáº¿t cho nhÃ³m
â”‚
â””â”€â”€ src/                        # ToÃ n bá»™ source code
    â”œâ”€â”€ __init__.py              # Package docs
    â”œâ”€â”€ preprocessing.py         # Load metadata, filter classes
    â”œâ”€â”€ utils.py                 # Setup directories, CSV logging, plotting
    â”œâ”€â”€ metrics.py               # Advanced metrics (Accuracy, F1, AUC, FPR, FNR)
    â”œâ”€â”€ trainer.py               # Training loop, evaluation, dataloader, checkpoint
    â”œâ”€â”€ layers.py                # Fuzzy layers (Gaussian, ANFIS, GLU, Attention, etc.)
    â”œâ”€â”€ models.py                # 7 Fuzzy models (DNN, GRU, CNN1D, CNN-LSTM, ...)
    â””â”€â”€ postprocessing.py        # FuzzyDecisionRefiner
```

## CÃ¡ch sá»­ dá»¥ng nhanh

### 1. Clone repo
```bash
git clone https://github.com/<GITHUB_USERNAME>/NIDS-Fuzzy.git
cd NIDS-Fuzzy
```

### 2. CÃ i dependencies (náº¿u cháº¡y local)
```bash
pip install -r requirements.txt
```

### 3. Cháº¡y thá»±c nghiá»‡m
```bash
# Binary Classification (Stage 1)
python run_fuzzy_experiments.py --data_dir <ÄÆ¯á»œNG_DáºªN_DATASET> --stage 1 --fuzzy_mode input --models DNN,GRU,CNN1D

# Multi-class Attack Classification (Stage 2)
python run_fuzzy_experiments.py --data_dir <ÄÆ¯á»œNG_DáºªN_DATASET> --stage 2 --fuzzy_mode input --models DNN,GRU

# Smoke test (cháº¡y nhanh Ä‘á»ƒ kiá»ƒm tra pipeline)
python run_fuzzy_experiments.py --smoke_test --models DNN --stage 1
```

### 4. Tham sá»‘ dÃ²ng lá»‡nh

| Tham sá»‘ | Máº·c Ä‘á»‹nh | MÃ´ táº£ |
|---------|----------|-------|
| `--data_dir` | auto-detect | ThÆ° má»¥c chá»©a file parquet |
| `--models` | `DNN,GRU,CNN1D,CNNLSTM,CNNGRU,AutoEncoder` | Models cáº§n train |
| `--fuzzy_mode` | `input` | Cháº¿ Ä‘á»™ tÃ­ch há»£p Fuzzy |
| `--stage` | `1` | Stage 1 (Binary) hoáº·c 2 (Multi-class) |
| `--epochs` | `50` | Sá»‘ epoch training |
| `--patience` | `99999` | Early stopping patience |
| `--subsample` | `1.0` | Tá»· lá»‡ subsampling (0.5 = 50%) |
| `--anfis_rules` | `512` | Sá»‘ rules cho ANFIS |
| `--drop_centroids` | `false` | Bá» cá»™t khoáº£ng cÃ¡ch KMeans |
| `--smoke_test` | `false` | Cháº¡y test nhanh |

## Káº¿t quáº£ Ä‘áº§u ra

Táº¥t cáº£ káº¿t quáº£ Ä‘Æ°á»£c lÆ°u trong thÆ° má»¥c `outputs/` (khÃ´ng Ä‘Æ°á»£c push lÃªn GitHub):

```
outputs/
â”œâ”€â”€ logs/                          # CSV so sÃ¡nh káº¿t quáº£
â”‚   â””â”€â”€ results_comparison_fuzzy_input_stage1.csv
â”œâ”€â”€ models/                        # Model checkpoints (.pt)
â”‚   â””â”€â”€ Fuzzy_input_Stage1_DNN_balanced.pt
â””â”€â”€ plots/                         # Biá»ƒu Ä‘á»“ chia theo model
    â”œâ”€â”€ DNN/
    â”‚   â”œâ”€â”€ learning_curve_input_stage1.png
    â”‚   â”œâ”€â”€ cm_input_stage1.png
    â”‚   â”œâ”€â”€ roc_input_stage1.png
    â”‚   â””â”€â”€ pr_input_stage1.png
    â”œâ”€â”€ GRU/
    â”‚   â””â”€â”€ ...
    â”œâ”€â”€ CNN1D/
    â”œâ”€â”€ CNNLSTM/
    â”œâ”€â”€ CNNGRU/
    â””â”€â”€ AutoEncoder/
```

## Xem thÃªm

Äá»c [TEAM_GUIDE.md](TEAM_GUIDE.md) Ä‘á»ƒ biáº¿t cÃ¡ch:
- Setup Kaggle Notebook Ä‘á»ƒ cháº¡y vá»›i GPU
- Quy trÃ¬nh commit/push code
- PhÃ¢n chia cÃ´ng viá»‡c nhÃ³m
