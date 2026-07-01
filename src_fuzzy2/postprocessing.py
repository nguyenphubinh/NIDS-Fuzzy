import numpy as np
import torch

class FuzzyDecisionRefiner:
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Fuzzy Decision Refiner
    Bộ tinh chỉnh quyết định dựa trên suy luận luật mờ.
    Sử dụng thông tin về độ tin cậy tối đa của lớp dự báo kết hợp với trọng số lỗi (nếu có)
    để điều chỉnh hoặc củng cố dự báo cuối cùng, tăng cường khả năng phát hiện và giảm FPR.
    """
    def __init__(self, confidence_threshold=0.8):
        self.confidence_threshold = confidence_threshold
        
    def refine_predictions(self, logits, class_weights=None):
        """
        Nhận logits đầu ra của mô hình, chuyển hóa thành xác suất mờ
        và áp dụng luật suy luận mờ cơ bản để làm mịn/tinh chỉnh quyết định.
        """
        probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
        B, C = probs.shape
        
        refined_preds = []
        
        for i in range(B):
            sample_prob = probs[i]
            max_idx = np.argmax(sample_prob)
            max_prob = sample_prob[max_idx]
            
            # Quy tắc mờ mẫu: 
            # NẾU dự đoán là lớp tấn công (max_idx != 0) 
            # VÀ độ tin cậy cực thấp (< 0.45) 
            # THÌ giải mờ bằng cách kiểm tra xem có nên giữ nguyên hay chuyển về Benign (0) để giảm cảnh báo giả
            if max_idx != 0 and max_prob < 0.45:
                # Nếu không có class_weights ưu tiên cực cao cho lớp này
                if class_weights is not None and class_weights[max_idx] < 1.5:
                    # Chuyển đổi mờ: Chuyển dự đoán thành Benign để tránh FPR
                    max_idx = 0
            
            refined_preds.append(max_idx)
            
        return np.array(refined_preds)
