import os
import pandas as pd
import numpy as np
import pickle

data_dir = 'outputs/datasets'
os.makedirs(data_dir, exist_ok=True)

# Generate mock data
num_samples = 200
num_features = 78  # Standard NIDS features

np.random.seed(42)
features = {f'feature_{i}': np.random.randn(num_samples).astype(np.float32) for i in range(num_features)}
# 0 = benign, 1-14 are different attack classes
features['Label'] = np.random.choice(range(15), size=num_samples).astype(np.int32)
df = pd.DataFrame(features)

# 1-Stage Dataset (combines all classes, including Benign)
df.to_parquet(os.path.join(data_dir, 'train_balanced.parquet'), index=False)

# Stage 1 Dataset (Binary: Benign vs Attack)
df_s1 = df.copy()
df_s1['Label'] = df_s1['Label'].apply(lambda x: 0 if x == 0 else 1)
df_s1.to_parquet(os.path.join(data_dir, 'train_s1_balanced.parquet'), index=False)

# Stage 2 Dataset (Multi-class over Attacks: excludes Benign)
df_s2 = df[df['Label'] != 0].copy()
df_s2.to_parquet(os.path.join(data_dir, 'train_s2_balanced.parquet'), index=False)

# Validation & Test Sets (includes all classes)
df.to_parquet(os.path.join(data_dir, 'val_balanced.parquet'), index=False)
df.to_parquet(os.path.join(data_dir, 'test_balanced.parquet'), index=False)

# Save class mapping
class_mapping = {'benign': 0}
for i in range(1, 15):
    class_mapping[f'attack_{i}'] = i

with open(os.path.join(data_dir, 'class_mapping.pkl'), 'wb') as f:
    pickle.dump(class_mapping, f)

print(f"Mock datasets generated successfully in '{data_dir}' for both 1-Stage and 2-Stage experiments.")
