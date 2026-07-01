# Hướng dẫn Nhóm: Clone, Setup & Chạy Thực nghiệm

Tài liệu hướng dẫn chi tiết cho **tất cả thành viên nhóm** để clone repo, thiết lập môi trường, và chạy thực nghiệm Fuzzy trên Kaggle hoặc máy tính cá nhân.

---

## 1. Chuẩn bị Git (chỉ làm 1 lần)

### 1.1 Cài đặt Git
Tải và cài đặt từ [git-scm.com](https://git-scm.com/).

### 1.2 Cấu hình thông tin cá nhân
```bash
git config --global user.name "Ten_Dang_Nhap_GitHub"
git config --global user.email "email_cua_ban@example.com"
```

### 1.3 Clone repo về máy
```bash
git clone https://github.com/<GITHUB_USERNAME>/NIDS-Fuzzy.git
cd NIDS-Fuzzy
```

---

## 2. Chạy trên Kaggle Notebook (Khuyến nghị — có GPU miễn phí)

### 2.1 Cấu hình Kaggle Secrets
Tại Kaggle Notebook, vào **Add-ons -> Secrets** và thêm:

| Label | Value |
|-------|-------|
| `GITHUB_USERNAME` | Tên đăng nhập GitHub của người sở hữu repo |
| `GITHUB_TOKEN` | Personal Access Token (xem mục 3 bên dưới) |

> **Lưu ý**: Bật **Internet on** tại **Session options**.

### 2.2 Cell 1 — Clone code mới nhất từ GitHub
Dán đoạn code sau vào **Cell đầu tiên** của Kaggle Notebook:

```python
import os
import shutil
from kaggle_secrets import UserSecretsClient

# Reset working directory
os.chdir('/kaggle/working')

# Nạp thông tin bảo mật
user_secrets = UserSecretsClient()
github_token = user_secrets.get_secret("GITHUB_TOKEN")
github_username = user_secrets.get_secret("GITHUB_USERNAME")
repo_name = "NIDS-Fuzzy"

# Làm sạch thư mục cũ
working_dir = "/kaggle/working"
repo_dir = os.path.join(working_dir, repo_name)
if os.path.exists(repo_dir):
    shutil.rmtree(repo_dir)
    print("✓ Cleaned up old repository directory.")

# Clone code mới nhất
clone_url = f"https://{github_username}:{github_token}@github.com/{github_username}/{repo_name}.git"
print("Downloading the latest code from GitHub...")
os.system(f"git clone {clone_url} {repo_dir}")
print("✓ Code synchronized successfully!")

# Chuyển working directory
os.chdir(repo_dir)
print(f"✓ Current working directory: {os.getcwd()}")
```

### 2.3 Cell 2 — Cài dependencies & Chạy thực nghiệm

```python
# Cài thư viện bổ trợ
!pip install -q hdbscan tabulate

# === CHẠY THỰC NGHIỆM ===
# Thay <ĐƯỜNG_DẪN_DATASET> bằng đường dẫn dataset trên Kaggle
# Ví dụ: /kaggle/input/nf-v3-process-balanced

# --- CHẠY THỰC NGHIỆM 2 STAGE (Truyền thống) ---
# Stage 1 - Binary Classification
!python run_fuzzy_experiments.py \
    --data_dir "/kaggle/input/nf-v3-process-balanced" \
    --stage 1 \
    --fuzzy_mode input \
    --models DNN,GRU,CNN1D \
    --epochs 50

# Stage 2 - Multi-class Attack Classification  
!python run_fuzzy_experiments.py \
    --data_dir "/kaggle/input/nf-v3-process-balanced" \
    --stage 2 \
    --fuzzy_mode input \
    --models DNN,GRU \
    --epochs 50

# --- CHẠY THỰC NGHIỆM 1 STAGE (Trực tiếp phân loại 15 lớp) ---
# Stage 3 - Direct Multi-class Classification (bao gồm cả Benign và các loại Attack)
!python run_fuzzy_experiments.py \
    --data_dir "/kaggle/input/nf-v3-process-balanced" \
    --stage 3 \
    --fuzzy_mode input \
    --models DNN,GRU \
    --epochs 50
```

> **Mẹo**: Mỗi thành viên có thể chạy **khác fuzzy_mode** hoặc **khác models** để chia nhau thực nghiệm!

---

## 3. Tạo GitHub Personal Access Token (PAT)

Nếu repo là **Public**, bạn có thể clone bình thường mà không cần Token. Nhưng để push code hoặc clone nhanh trên Kaggle:

1. Vào GitHub -> **Settings** -> **Developer settings** -> **Personal access tokens** -> **Tokens (classic)**
2. **Generate new token (classic)**
3. Cấu hình:
   - **Note**: `Kaggle-NIDS-Token`
   - **Expiration**: `90 days` hoặc `No expiration`
   - **Scopes**: Tích chọn `repo`
4. Nhấn **Generate token** và **lưu lại token** (`ghp_...`).

---

## 4. Quy trình Cập nhật Code (Hàng ngày)

### Khi bạn sửa code ở máy cá nhân:
```bash
git add .
git commit -m "feat: thêm mô hình FuzzyXYZ mới"
git push origin main
```

### Khi muốn lấy code mới nhất từ nhóm:
```bash
git pull origin main
```

### Trên Kaggle Notebook:
Chỉ cần **chạy lại Cell 1** -> code mới nhất được tải về tự động.

---

## 5. Phân chia Công việc Nhóm (Gợi ý)

Mỗi người có thể chạy song song các thực nghiệm khác nhau:

| Thành viên | Công việc gợi ý |
|------------|-----------------|
| **Người 1** | `--fuzzy_mode input --stage 1` (Binary) & `--fuzzy_mode input --stage 3` (1-stage) |
| **Người 2** | `--fuzzy_mode attention --stage 1` & `--fuzzy_mode model --stage 2` |
| **Người 3** | `--fuzzy_mode anfis --stage 1` & `--fuzzy_mode residual_gate --stage 3` |

Hoặc phân theo model:

| Thành viên | Models |
|------------|--------|
| **Người 1** | `--models DNN,GRU` |
| **Người 2** | `--models CNN1D,CNNLSTM` |
| **Người 3** | `--models CNNGRU,AutoEncoder` |

> **Quan trọng**: Kết quả CSV sẽ tự động ghi vào `outputs/logs/`. Mỗi người sau khi chạy xong hãy tải file CSV kết quả về và chia sẻ với nhóm.

---

## 6. Xử lý Lỗi Thường Gặp

| Lỗi | Giải pháp |
|-----|-----------|
| `FileNotFoundError: Missing train dataset` | Kiểm tra `--data_dir` có đúng đường dẫn dataset không |
| `CUDA out of memory` | Giảm batch_size trong code hoặc dùng `--subsample 0.5` |
| `ModuleNotFoundError: No module named 'hdbscan'` | Chạy `pip install hdbscan` |
| `ImportError: lightgbm` | Chạy `pip install lightgbm` |
| Git push bị rejected | Chạy `git pull origin main` trước, giải quyết conflict rồi push lại |

---

## 7. Cấu trúc Dataset Cần Có

Script mong đợi các file parquet sau trong `--data_dir`:

**2-Stage (Truyền thống):**
- Stage 1: `train_s1_balanced.parquet`, `val_balanced.parquet`, `test_balanced.parquet`
- Stage 2: `train_s2_balanced.parquet`, `val_balanced.parquet`, `test_balanced.parquet`

**1-Stage (Tất cả trong một):**
- Chỉ cần file gộp chung: `train_balanced.parquet` (hoặc `train_processed.parquet`, `train.parquet`), cùng với `val_balanced.parquet` và `test_balanced.parquet`

**Metadata (tùy chọn):**
- `class_mapping.pkl` — Mapping tên lớp -> ID
- `class_weights.json` — Trọng số các lớp
