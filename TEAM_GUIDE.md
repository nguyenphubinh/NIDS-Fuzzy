# HÆ°á»›ng dáº«n NhÃ³m: Clone, Setup & Cháº¡y Thá»±c nghiá»‡m

TÃ i liá»‡u hÆ°á»›ng dáº«n chi tiáº¿t cho **táº¥t cáº£ thÃ nh viÃªn nhÃ³m** Ä‘á»ƒ clone repo, thiáº¿t láº­p mÃ´i trÆ°á»ng, vÃ  cháº¡y thá»±c nghiá»‡m Fuzzy trÃªn Kaggle hoáº·c mÃ¡y tÃ­nh cÃ¡ nhÃ¢n.

---

## 1. Chuáº©n bá»‹ Git (chá»‰ lÃ m 1 láº§n)

### 1.1 CÃ i Ä‘áº·t Git
Táº£i vÃ  cÃ i Ä‘áº·t tá»« [git-scm.com](https://git-scm.com/).

### 1.2 Cáº¥u hÃ¬nh thÃ´ng tin cÃ¡ nhÃ¢n
```bash
git config --global user.name "TÃªn_ÄÄƒng_Nháº­p_GitHub"
git config --global user.email "email_cua_ban@example.com"
```

### 1.3 Clone repo vá» mÃ¡y
```bash
git clone https://github.com/<GITHUB_USERNAME>/NIDS-Fuzzy.git
cd NIDS-Fuzzy
```

---

## 2. Cháº¡y trÃªn Kaggle Notebook (Khuyáº¿n nghá»‹ â€” cÃ³ GPU miá»…n phÃ­)

### 2.1 Cáº¥u hÃ¬nh Kaggle Secrets
Táº¡i Kaggle Notebook, vÃ o **Add-ons â†’ Secrets** vÃ  thÃªm:

| Label | Value |
|-------|-------|
| `GITHUB_USERNAME` | TÃªn Ä‘Äƒng nháº­p GitHub cá»§a ngÆ°á»i sá»Ÿ há»¯u repo |
| `GITHUB_TOKEN` | Personal Access Token (xem má»¥c 3 bÃªn dÆ°á»›i) |

> **LÆ°u Ã½**: Báº­t **Internet on** táº¡i **Session options**.

### 2.2 Cell 1 â€” Clone code má»›i nháº¥t tá»« GitHub
DÃ¡n Ä‘oáº¡n code sau vÃ o **Cell Ä‘áº§u tiÃªn** cá»§a Kaggle Notebook:

```python
import os
import shutil
from kaggle_secrets import UserSecretsClient

# Reset working directory
os.chdir('/kaggle/working')

# Náº¡p thÃ´ng tin báº£o máº­t
user_secrets = UserSecretsClient()
github_token = user_secrets.get_secret("GITHUB_TOKEN")
github_username = user_secrets.get_secret("GITHUB_USERNAME")
repo_name = "NIDS-Fuzzy"

# LÃ m sáº¡ch thÆ° má»¥c cÅ©
working_dir = "/kaggle/working"
repo_dir = os.path.join(working_dir, repo_name)
if os.path.exists(repo_dir):
    shutil.rmtree(repo_dir)
    print("âœ“ Cleaned up old repository directory.")

# Clone code má»›i nháº¥t
clone_url = f"https://{github_username}:{github_token}@github.com/{github_username}/{repo_name}.git"
print("Downloading the latest code from GitHub...")
os.system(f"git clone {clone_url} {repo_dir}")
print("âœ“ Code synchronized successfully!")

# Chuyá»ƒn working directory
os.chdir(repo_dir)
print(f"âœ“ Current working directory: {os.getcwd()}")
```

### 2.3 Cell 2 â€” CÃ i dependencies & Cháº¡y thá»±c nghiá»‡m

```python
# CÃ i thÆ° viá»‡n bá»• trá»£
!pip install -q hdbscan tabulate

# === CHáº Y THá»°C NGHIá»†M ===
# Thay <ÄÆ¯á»œNG_DáºªN_DATASET> báº±ng Ä‘Æ°á»ng dáº«n dataset trÃªn Kaggle
# VÃ­ dá»¥: /kaggle/input/nf-v3-process-balanced

# Stage 1 - Binary Classification
!python run_fuzzy_experiments.py \
    --data_dir "/kaggle/input/nf-v3-process-balanced" \
    --stage 1 \
    --fuzzy_mode input \
    --models DNN,GRU,CNN1D,CNNLSTM,CNNGRU,AutoEncoder \
    --epochs 50

# Stage 2 - Multi-class Attack Classification  
!python run_fuzzy_experiments.py \
    --data_dir "/kaggle/input/nf-v3-process-balanced" \
    --stage 2 \
    --fuzzy_mode input \
    --models DNN,GRU,CNN1D,CNNLSTM,CNNGRU,AutoEncoder \
    --epochs 50
```

> **Máº¹o**: Má»—i thÃ nh viÃªn cÃ³ thá»ƒ cháº¡y **khÃ¡c fuzzy_mode** hoáº·c **khÃ¡c models** Ä‘á»ƒ chia nhau thá»±c nghiá»‡m!

---

## 3. Táº¡o GitHub Personal Access Token (PAT)

Náº¿u repo lÃ  **Public**, báº¡n cÃ³ thá»ƒ clone bÃ¬nh thÆ°á»ng mÃ  khÃ´ng cáº§n Token. NhÆ°ng Ä‘á»ƒ push code hoáº·c clone nhanh trÃªn Kaggle:

1. VÃ o GitHub â†’ **Settings** â†’ **Developer settings** â†’ **Personal access tokens** â†’ **Tokens (classic)**
2. **Generate new token (classic)**
3. Cáº¥u hÃ¬nh:
   - **Note**: `Kaggle-NIDS-Token`
   - **Expiration**: `90 days` hoáº·c `No expiration`
   - **Scopes**: TÃ­ch chá»n `repo`
4. Nháº¥n **Generate token** vÃ  **lÆ°u láº¡i token** (`ghp_...`).

---

## 4. Quy trÃ¬nh Cáº­p nháº­t Code (HÃ ng ngÃ y)

### Khi báº¡n sá»­a code á»Ÿ mÃ¡y cÃ¡ nhÃ¢n:
```bash
git add .
git commit -m "feat: thÃªm mÃ´ hÃ¬nh FuzzyXYZ má»›i"
git push origin main
```

### Khi muá»‘n láº¥y code má»›i nháº¥t tá»« nhÃ³m:
```bash
git pull origin main
```

### TrÃªn Kaggle Notebook:
Chá»‰ cáº§n **cháº¡y láº¡i Cell 1** â†’ code má»›i nháº¥t Ä‘Æ°á»£c táº£i vá» tá»± Ä‘á»™ng.

---

## 5. PhÃ¢n chia CÃ´ng viá»‡c NhÃ³m (Gá»£i Ã½)

Má»—i ngÆ°á»i cÃ³ thá»ƒ cháº¡y song song cÃ¡c thá»±c nghiá»‡m khÃ¡c nhau:

| ThÃ nh viÃªn | CÃ´ng viá»‡c gá»£i Ã½ |
|------------|-----------------|
| **NgÆ°á»i 1** | `--fuzzy_mode input --stage 1` + `--fuzzy_mode input --stage 2` |
| **NgÆ°á»i 2** | `--fuzzy_mode attention --stage 1` + `--fuzzy_mode model --stage 2` |
| **NgÆ°á»i 3** | `--fuzzy_mode anfis --stage 1` + `--fuzzy_mode residual_gate --stage 2` |

Hoáº·c phÃ¢n theo model:

| ThÃ nh viÃªn | Models |
|------------|--------|
| **NgÆ°á»i 1** | `--models DNN,GRU` |
| **NgÆ°á»i 2** | `--models CNN1D,CNNLSTM` |
| **NgÆ°á»i 3** | `--models CNNGRU,AutoEncoder` |

> **Quan trá»ng**: Káº¿t quáº£ CSV sáº½ tá»± Ä‘á»™ng ghi vÃ o `outputs/logs/`. Má»—i ngÆ°á»i sau khi cháº¡y xong hÃ£y táº£i file CSV káº¿t quáº£ vá» vÃ  chia sáº» vá»›i nhÃ³m.

---

## 6. Xá»­ lÃ½ Lá»—i ThÆ°á»ng Gáº·p

| Lá»—i | Giáº£i phÃ¡p |
|-----|-----------|
| `FileNotFoundError: Missing train dataset` | Kiá»ƒm tra `--data_dir` cÃ³ Ä‘Ãºng Ä‘Æ°á»ng dáº«n dataset khÃ´ng |
| `CUDA out of memory` | Giáº£m batch_size trong code hoáº·c dÃ¹ng `--subsample 0.5` |
| `ModuleNotFoundError: No module named 'hdbscan'` | Cháº¡y `pip install hdbscan` |
| `ImportError: lightgbm` | Cháº¡y `pip install lightgbm` |
| Git push bá»‹ rejected | Cháº¡y `git pull origin main` trÆ°á»›c, giáº£i quyáº¿t conflict rá»“i push láº¡i |

---

## 7. Cáº¥u trÃºc Dataset Cáº§n CÃ³

Script mong Ä‘á»£i cÃ¡c file parquet sau trong `--data_dir`:

**Stage 1** (Binary Classification):
- `train_s1_balanced.parquet`
- `val_balanced.parquet` (hoáº·c `val_processed.parquet` hoáº·c `test_balanced.parquet`)
- `test_balanced.parquet` (hoáº·c `test_processed.parquet`)

**Stage 2** (Multi-class):
- `train_s2_balanced.parquet`
- (val vÃ  test giá»‘ng Stage 1)

**Metadata** (tÃ¹y chá»n):
- `class_mapping.pkl` â€” Mapping tÃªn lá»›p â†’ ID
- `class_weights.json` â€” Trá»ng sá»‘ cÃ¡c lá»›p
