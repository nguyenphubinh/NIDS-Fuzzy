# Hướng dẫn liên kết GitHub Private với Kaggle Notebook bằng Kaggle Secrets

Tài liệu này hướng dẫn chi tiết cách các thành viên trong nhóm lấy thông tin tài khoản GitHub (Username & Personal Access Token) và thiết lập cấu hình bảo mật trên Kaggle để có thể tải mã nguồn riêng tư (Private Repo) về chạy thực nghiệm.

---

## Phần 1: Lấy GitHub Username và Tạo Personal Access Token (PAT)

Vì kho lưu trữ **NIDS-Fuzzy** là riêng tư (Private), mật khẩu thông thường của bạn sẽ không sử dụng được để clone trực tiếp. Bạn cần tạo một mã Token truy cập cá nhân (PAT) để định danh.

### 1. Tìm GitHub Username của bạn
- Đăng nhập vào GitHub.
- Nhìn lên góc trên cùng bên phải, nhấp vào ảnh đại diện của bạn.
- Chuỗi chữ đậm xuất hiện ngay dưới tên của bạn chính là **GitHub Username** (ví dụ: `nguyenphubinh`).

### 2. Tạo Personal Access Token (Classic)
- Truy cập thẳng vào trang quản lý Token hoặc tự tìm theo hướng dẫn:
  1. Vào **Settings** (Cài đặt tài khoản của bạn) -> kéo xuống dưới cùng bên trái chọn **Developer settings**.
  2. Chọn **Personal access tokens** -> chọn tiếp **Tokens (classic)**.
  3. Nhấp vào nút **Generate new token** -> Chọn **Generate new token (classic)**.
- Điền các thông tin:
  - **Note**: Ghi nhớ mục đích sử dụng (ví dụ: `Kaggle-NIDS-Fuzzy`).
  - **Expiration**: Chọn thời hạn hoạt động của Token (ví dụ: `30 days` hoặc `No expiration` tùy bạn).
  - **Select scopes**: Tích chọn vào mục **`repo`** (đây là quyền quan trọng nhất, cho phép đọc/ghi các repository private).
- Kéo xuống dưới cùng nhấn **Generate token**.
- **QUAN TRỌNG**: Sao chép chuỗi mã vừa hiển thị (bắt đầu bằng `ghp_...`) và lưu lại vào nơi an toàn. Mã này chỉ xuất hiện **DUY NHẤT MỘT LẦN**, nếu bạn tải lại trang bạn sẽ không xem lại được nữa.

---

## Phần 2: Cấu hình Add-on Secrets trên Kaggle Notebook

Kaggle cung cấp tính năng **Secrets** để lưu trữ thông tin nhạy cảm một cách bảo mật mà không bị lộ khi bạn chia sẻ Notebook.

1. Mở Notebook của bạn trên Kaggle.
2. Trên thanh công cụ phía trên của trình soạn thảo Notebook, nhấp vào mục **Add-ons** -> chọn **Secrets**.
3. Thêm mới 2 khóa bảo mật (Secrets) bằng cách nhập tên nhãn (Label) và giá trị tương ứng:

   | Nhãn (Label) | Giá trị (Value) |
   | :--- | :--- |
   | **`GITHUB_USERNAME`** | Nhập GitHub Username của bạn (ví dụ: `nguyenphubinh`) |
   | **`GITHUB_TOKEN`** | Dán mã Token cá nhân bạn vừa copy ở Phần 1 (ví dụ: `ghp_XSu...`) |

4. Nhấn **Save** để lưu lại. Đồng thời hãy đảm bảo đã tích chọn hộp kiểm cho phép Notebook này truy cập vào 2 khóa này.

---

## Phần 3: Chạy code clone dự án trên Kaggle

Sau khi đã thêm Secrets, bạn tạo một Code Cell ở đầu Kaggle Notebook và dán đoạn mã sau vào để thực hiện tải toàn bộ mã nguồn về huấn luyện:

```python
# Tải mã nguồn từ GitHub Private về môi trường làm việc của Kaggle
import os
import shutil
from kaggle_secrets import UserSecretsClient

# 1. Chuyển thư mục làm việc về /kaggle/working để tránh lỗi đường dẫn
os.chdir('/kaggle/working')

# 2. Đọc thông tin xác thực từ Kaggle Secrets
user_secrets = UserSecretsClient()
github_token = user_secrets.get_secret("GITHUB_TOKEN")
github_username = user_secrets.get_secret("GITHUB_USERNAME")
repo_name = "NIDS-Fuzzy" 

# 3. Dọn dẹp thư mục cũ nếu có để tránh xung đột mã nguồn
working_dir = "/kaggle/working"
repo_dir = os.path.join(working_dir, repo_name)
if os.path.exists(repo_dir):
    shutil.rmtree(repo_dir)
    print(f"✓ Đã dọn dẹp thư mục cũ tại: {repo_dir}")

# 4. Clone repo về Kaggle
clone_url = f"https://{github_username}:{github_token}@github.com/{github_username}/{repo_name}.git"
print("Đang tải mã nguồn mới nhất từ GitHub...")
os.system(f"git clone {clone_url} {repo_dir}")
print("✓ Đồng bộ mã nguồn thành công!")

# 5. Chuyển không gian làm việc của Python vào bên trong thư mục dự án
os.chdir(repo_dir)
print(f"✓ Thư mục chạy hiện tại: {os.getcwd()}")
```

Bây giờ bạn đã có thể bắt đầu import các module hoặc chạy trực tiếp thực nghiệm bằng các lệnh như:
```python
# Chạy thực nghiệm phân loại 1-stage
!python run_fuzzy_experiments.py --data_dir /đường_dẫn_dataset/ --1stage --fuzzy_mode extraction_attention --models DNN
```

---

## Giải pháp thay thế nhanh: Nhập trực tiếp qua Input Prompt (Không cần cấu hình Add-on)

Nếu bạn chạy thực nghiệm trên nhiều tài khoản Kaggle khác nhau (ví dụ: dùng chung nhiều tài khoản phụ để lấy thêm GPU hours miễn phí) và thấy việc cài đặt **Add-on Secrets** cho từng tài khoản quá phiền phức, bạn có thể sử dụng thư viện `getpass` của Python để **dán trực tiếp Token lúc chạy cell**:

```python
import os
import shutil
import getpass

# 1. Chuyển thư mục làm việc về /kaggle/working
os.chdir('/kaggle/working')

# 2. Điền thông tin cố định và nhập Token động
github_username = "nguyenphubinh" # Username của chủ repo
repo_name = "NIDS-Fuzzy"

# Hiện hộp nhập liệu bảo mật (ẩn ký tự khi nhập)
github_token = getpass.getpass("Dán GitHub Token (ghp_...) của bạn rồi nhấn Enter: ")

# 3. Dọn dẹp thư mục cũ
working_dir = "/kaggle/working"
repo_dir = os.path.join(working_dir, repo_name)
if os.path.exists(repo_dir):
    shutil.rmtree(repo_dir)
    print(f"✓ Đã dọn dẹp thư mục cũ tại: {repo_dir}")

# 4. Clone repo sử dụng Token vừa nhập
clone_url = f"https://{github_username}:{github_token}@github.com/nguyenphubinh/{repo_name}.git"
print("Đang tải mã nguồn mới nhất từ GitHub...")
os.system(f"git clone {clone_url} {repo_dir}")
print("✓ Đồng bộ mã nguồn thành công!")

# 5. Chuyển vào thư mục dự án
os.chdir(repo_dir)
print(f"✓ Thư mục chạy hiện tại: {os.getcwd()}")
```

* **Ưu điểm**: Hoạt động ngay lập tức trên mọi tài khoản Kaggle mới tạo mà không cần click chuột cấu hình Add-on. An toàn vì Token không bị lưu cứng vào code và tự động biến mất khi đóng Notebook.
* **Cách dùng**: Khi chạy Cell này, một ô nhập liệu sẽ xuất hiện. Bạn chỉ cần nhấn `Ctrl+V` để dán Token (ghp_...) của bạn vào đó và nhấn `Enter`.
* **Hạn chế**: Cách này **không tương thích** với tính năng **"Save Version" -> "Save & Run All (Commit)"** của Kaggle vì chế độ chạy ngầm này không hỗ trợ tương tác nhập liệu và sẽ bị treo (Timeout).

---

## Cách 3: Khai báo Token trực tiếp dưới dạng chuỗi (String) trong Code (Tốt nhất cho Save Version ngầm)

Nếu bạn muốn sử dụng tính năng **Save & Run All (Commit)** để Notebook tự huấn luyện ngầm trên nhiều tài khoản Kaggle phụ mà không cần cấu hình nút Add-on Secrets thủ công, bạn có thể gán thẳng Token của bạn vào biến:

```python
import os
import shutil

# 1. Chuyển thư mục làm việc về /kaggle/working
os.chdir('/kaggle/working')

# 2. Khai báo trực tiếp Token (Chỉ áp dụng khi Kaggle Notebook là PRIVATE)
github_username = "nguyenphubinh"
github_token = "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"  # Điền Token của bạn ở đây
repo_name = "NIDS-Fuzzy"

# 3. Dọn dẹp thư mục cũ
working_dir = "/kaggle/working"
repo_dir = os.path.join(working_dir, repo_name)
if os.path.exists(repo_dir):
    shutil.rmtree(repo_dir)
    print(f"✓ Đã dọn dẹp thư mục cũ tại: {repo_dir}")

# 4. Clone repo sử dụng Token
clone_url = f"https://{github_username}:{github_token}@github.com/{github_username}/{repo_name}.git"
print("Đang tải mã nguồn mới nhất từ GitHub...")
os.system(f"git clone {clone_url} {repo_dir}")
print("✓ Đồng bộ mã nguồn thành công!")

# 5. Chuyển vào thư mục dự án
os.chdir(repo_dir)
print(f"✓ Thư mục chạy hiện tại: {os.getcwd()}")
```

> [!CAUTION]
> Bạn chỉ được sử dụng Cách 3 khi **đảm bảo chắc chắn rằng Kaggle Notebook của bạn đang để ở chế độ PRIVATE** (Chỉ mình bạn xem được). Tuyệt đối không để lộ Token ra công chúng nếu bạn chuyển Notebook sang chế độ PUBLIC.
