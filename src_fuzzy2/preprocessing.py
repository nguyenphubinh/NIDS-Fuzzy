import numpy as np
import pandas as pd
import torch

def fuzzify_features(X, num_membership_funcs=3):
    """
    [FUZZY SECOND DIRECTORY - ADAPTIVE] - Static Fuzzification
    Chuyển đổi dữ liệu thuộc tính cứng (Crisp Features) thành các giá trị độ thuộc mờ (Fuzzy Membership Values)
    bằng cách sử dụng các hàm thuộc mờ Gauss tương ứng với các phân vùng Low, Medium, High.
    
    Tham số:
    ---------
    X: pandas.DataFrame hoặc numpy.ndarray, shape (B, F)
        Ma trận đặc trưng đầu vào cứng.
    num_membership_funcs: int, default=3
        Số lượng hàm thuộc mờ cho mỗi thuộc tính.
        
    Trả về:
    -------
    X_fuzzy: numpy.ndarray, shape (B, F * num_membership_funcs)
        Ma trận độ thuộc mờ sau khi fuzzify.
    """
    X_arr = X.values if hasattr(X, 'values') else np.array(X)
    B, F = X_arr.shape
    
    # Tính toán mean và std cho từng feature để làm tham số cho hàm thuộc mờ Gauss
    means = np.mean(X_arr, axis=0)
    stds = np.std(X_arr, axis=0) + 1e-8
    
    fuzzy_features = []
    
    for i in range(F):
        feature_col = X_arr[:, i]
        m = means[i]
        s = stds[i]
        
        # 1. Hàm thuộc "Low" (lệch trái)
        low_val = np.exp(-0.5 * ((feature_col - (m - s)) / s) ** 2)
        # 2. Hàm thuộc "Medium" (nằm ở trung tâm)
        med_val = np.exp(-0.5 * ((feature_col - m) / s) ** 2)
        # 3. Hàm thuộc "High" (lệch phải)
        high_val = np.exp(-0.5 * ((feature_col - (m + s)) / s) ** 2)
        
        fuzzy_features.extend([low_val, med_val, high_val])
        
    # Xếp chồng thành ma trận mới shape (B, F * 3)
    X_fuzzy = np.column_stack(fuzzy_features)
    return X_fuzzy
