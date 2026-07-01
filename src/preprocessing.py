import os
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import euclidean_distances
import hdbscan
from imblearn.over_sampling import SMOTE

def load_metadata(data_dir):
    """
    Loads mapping and scaling metadata from the directory.
    Normalizes class_mapping robustly to a flat dict of {class_name (str): class_id (int)}.
    """
    class_mapping = None
    class_weights = None
    
    mapping_path = os.path.join(data_dir, 'class_mapping.pkl')
    weights_path = os.path.join(data_dir, 'class_weights.json')
    
    if os.path.exists(mapping_path):
        try:
            with open(mapping_path, 'rb') as f:
                raw_mapping = pickle.load(f)
                
            # 1. Handle Pandas DataFrame and Series cases
            import pandas as pd
            if isinstance(raw_mapping, pd.DataFrame):
                if raw_mapping.shape[1] >= 2:
                    raw_mapping = dict(zip(raw_mapping.iloc[:, 0], raw_mapping.iloc[:, 1]))
                else:
                    raw_mapping = raw_mapping.iloc[:, 0].to_dict()
            elif isinstance(raw_mapping, pd.Series):
                raw_mapping = raw_mapping.to_dict()
                
            # 2. Handle nested dictionary cases (e.g., {'Label': {'Benign': 0, ...}})
            if isinstance(raw_mapping, dict):
                first_val = next(iter(raw_mapping.values()), None)
                if isinstance(first_val, dict):
                    print(f"Unwrapping nested dictionary from class_mapping.pkl")
                    raw_mapping = first_val
                    
            # 3. Clean and standardize to flat {str: int} mapping
            if isinstance(raw_mapping, dict):
                cleaned_mapping = {}
                for k, v in raw_mapping.items():
                    if isinstance(k, (str, int)) and isinstance(v, (str, int)):
                        # If key is int and value is str, swap them to standardize {name: id}
                        if isinstance(k, int) and isinstance(v, str):
                            cleaned_mapping[str(v)] = int(k)
                        else:
                            cleaned_mapping[str(k)] = int(v)
                class_mapping = cleaned_mapping
                print(f"Successfully loaded and normalized class_mapping: {class_mapping}")
            else:
                print("Warning: class_mapping.pkl loaded format is not a recognized dictionary or pandas object.")
        except Exception as e:
            print(f"Error loading/normalizing class_mapping.pkl: {e}")
            class_mapping = None
            
    if os.path.exists(weights_path):
        try:
            with open(weights_path, 'r') as f:
                class_weights = json.load(f)
        except Exception as e:
            print(f"Error loading class_weights.json: {e}")
            
    return class_mapping, class_weights

def filter_classes(df, label_col, class_mapping):
    """
    Drops specific classes: analysis, mitm, ransomware, shellcode, theft, web attack, worm.
    Handles both string labels and integer labels mapped via class_mapping.
    """
    classes_to_drop = ['analysis', 'mitm', 'ransomware', 'shellcode', 'theft', 'web attack', 'worm']
    
    # Identify unique values in the label column
    unique_vals = df[label_col].unique()
    
    # If the label column has string labels
    if isinstance(unique_vals[0], str):
        df_filtered = df[~df[label_col].isin(classes_to_drop)].copy()
        print(f"Filtered out string classes {classes_to_drop}. Rows reduced from {len(df)} to {len(df_filtered)}")
        return df_filtered
        
    # If the label column has integer labels, map the dropped names to integers
    if class_mapping is not None:
        # Create a reverse mapping or name mapping search
        ids_to_drop = []
        for name, idx in class_mapping.items():
            if any(drop_name.lower().replace(" ", "") in name.lower().replace(" ", "") for drop_name in classes_to_drop):
                ids_to_drop.append(idx)
        
        # Drop these IDs
        df_filtered = df[~df[label_col].isin(ids_to_drop)].copy()
        dropped_names = [name for name, idx in class_mapping.items() if idx in ids_to_drop]
        print(f"Filtered out integer classes corresponding to: {dropped_names}. Rows reduced from {len(df)} to {len(df_filtered)}")
        return df_filtered
    else:
        # Fallback if no class mapping is provided but we have integer labels
        print("Warning: Label column is numeric but class_mapping.pkl is missing. No classes were dropped.")
        return df

class HybridDownsampler:
    """
    Performs memory-safe and mathematically robust downsampling on massive datasets
    using MiniBatchKMeans micro-clustering followed by HDBSCAN density clustering.
    """
    def __init__(self, target_samples=1000000, n_clusters=10000, random_state=42):
        self.target_samples = target_samples
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit_resample_class(self, X_class, y_label):
        """
        Downsamples a single class to target_samples using the Hybrid approach.
        """
        N = len(X_class)
        if N <= self.target_samples:
            # No downsampling needed if it's already smaller than target_samples
            return X_class, np.full(N, y_label)
            
        print(f"Downsampling class {y_label} from {N} to {self.target_samples} using Hybrid HDBSCAN...")
        
        # Memory safety guard: If the class is extremely large (> 2,000,000 samples),
        # pre-sample to 2,000,000 samples randomly to prevent OOM in MiniBatchKMeans.
        MAX_PRE_SAMPLE = 2000000
        if N > MAX_PRE_SAMPLE:
            print(f"  [Memory Guard] Class size {N} is extremely large. Pre-sampling to a representative subset of {MAX_PRE_SAMPLE} rows before micro-clustering...")
            X_class_working = X_class.sample(n=MAX_PRE_SAMPLE, random_state=self.random_state)
            N_working = MAX_PRE_SAMPLE
        else:
            X_class_working = X_class
            N_working = N
            
        # Step 1: Micro-clustering using MiniBatchKMeans (Fast & Memory Efficient)
        # Adapt n_clusters if N is relatively small (should not exceed N/3)
        actual_clusters = min(self.n_clusters, N_working // 3)
        kmeans = MiniBatchKMeans(
            n_clusters=actual_clusters,
            batch_size=10000,
            random_state=self.random_state,
            n_init=1
        )
        
        # Fit and get cluster assignments
        cluster_labels = kmeans.fit_predict(X_class_working)
        centroids = kmeans.cluster_centers_
        
        # Count the number of original samples in each cluster (weights)
        weights = np.bincount(cluster_labels, minlength=actual_clusters)
        
        # Step 2: HDBSCAN on Centroids (Fast & low memory because size is actual_clusters)
        print("Running HDBSCAN on centroids...")
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=15,
            min_samples=5,
            prediction_data=True
        )
        hdbscan_labels = clusterer.fit_predict(centroids)
        
        # Step 3: Outlier/Noise Filtering
        # Identify noise centroids (label == -1)
        noise_centroid_indices = np.where(hdbscan_labels == -1)[0]
        valid_centroid_indices = np.where(hdbscan_labels != -1)[0]
        
        # Filter original samples: keep only samples belonging to valid (non-noise) centroids
        valid_mask = ~np.isin(cluster_labels, noise_centroid_indices)
        X_valid = X_class_working[valid_mask]
        cluster_labels_valid = cluster_labels[valid_mask]
        
        print(f"Outlier removal complete. Removed {N_working - len(X_valid)} noisy samples.")
        
        # Recalculate weights for valid centroids
        valid_weights = weights[valid_centroid_indices]
        total_valid_weight = np.sum(valid_weights)
        
        if total_valid_weight == 0 or len(valid_centroid_indices) == 0:
            # Fallback in case HDBSCAN marks everything as noise (highly unlikely, but safe code)
            print("Warning: HDBSCAN marked all centroids as noise. Falling back to all centroids.")
            valid_centroid_indices = np.arange(actual_clusters)
            valid_weights = weights
            X_valid = X_class_working
            cluster_labels_valid = cluster_labels
            total_valid_weight = N_working
            
        # Step 4: Proportional Distribution of Target Samples
        # Distribute the 1,000,000 target samples proportionally among the valid centroids
        proportions = valid_weights / total_valid_weight
        allocated_samples = np.round(proportions * self.target_samples).astype(int)
        
        # Adjust rounding errors to ensure we get exactly self.target_samples
        diff = self.target_samples - np.sum(allocated_samples)
        if diff != 0:
            # Adjust the largest clusters
            adjust_indices = np.argsort(allocated_samples)[::-1][:abs(diff)]
            for idx in adjust_indices:
                allocated_samples[idx] += np.sign(diff)
                
        # Step 5: Hybrid Proximity-Diversity Selection (70% proximity + 30% random)
        selected_indices = []
        
        for i, c_idx in enumerate(valid_centroid_indices):
            n_to_select = allocated_samples[i]
            if n_to_select <= 0:
                continue
                
            # Get original indices of samples belonging to this cluster centroid
            in_cluster_mask = (cluster_labels_valid == c_idx)
            cluster_indices = np.where(in_cluster_mask)[0]
            cluster_size = len(cluster_indices)
            
            if cluster_size <= n_to_select:
                # If cluster has fewer samples than allocated, take all
                selected_indices.extend(X_valid.index[cluster_indices])
            else:
                # Compute distances to the centroid
                cluster_features = X_valid.iloc[cluster_indices]
                centroid_vector = centroids[c_idx].reshape(1, -1)
                distances = euclidean_distances(cluster_features, centroid_vector).flatten()
                
                # Sort by distance (ascending)
                sorted_idx_in_cluster = np.argsort(distances)
                
                # 70% closest (Proximity)
                n_proximity = int(0.7 * n_to_select)
                proximity_indices = sorted_idx_in_cluster[:n_proximity]
                
                # 30% remaining (Random/Diversity)
                n_random = n_to_select - n_proximity
                remaining_indices = sorted_idx_in_cluster[n_proximity:]
                
                np.random.seed(self.random_state)
                random_selected = np.random.choice(remaining_indices, size=n_random, replace=False)
                
                combined_idx = np.concatenate([proximity_indices, random_selected])
                selected_indices.extend(X_valid.index[cluster_indices[combined_idx]])
                
        # Return the selected rows and class label
        X_resampled = X_class_working.loc[selected_indices].copy()
        y_resampled = np.full(len(X_resampled), y_label)
        
        print(f"Resampling completed: Kept {len(X_resampled)} samples.")
        return X_resampled, y_resampled

def balance_training_data(df, label_col, class_mapping, smote_threshold, random_state=42):
    """
    Main pipeline to balance the training dataframe:
    - Downsamples major classes (> 1M) using Hybrid HDBSCAN to exactly 1M.
    - Upsamples minor classes (< smote_threshold) using SMOTE to exactly smote_threshold.
    - Keeps intermediate classes untouched.
    """
    print(f"\n--- Starting Data Balancing Pipeline (SMOTE Threshold = {smote_threshold}) ---")
    
    # 1. Split into features and label
    X = df.drop(columns=[label_col])
    y = df[label_col]
    
    # 2. Downsample large classes (> 1,000,000) using Hybrid Downsampler
    downsampler = HybridDownsampler(target_samples=1000000, random_state=random_state)
    
    unique_classes = y.unique()
    X_balanced_list = []
    y_balanced_list = []
    
    untouched_classes_info = []
    
    for c in unique_classes:
        class_mask = (y == c)
        c_size = np.sum(class_mask)
        
        X_c = X[class_mask]
        
        if c_size > 1000000:
            # Apply Hybrid Downsampler
            X_res, y_res = downsampler.fit_resample_class(X_c, c)
            X_balanced_list.append(X_res)
            y_balanced_list.append(pd.Series(y_res, index=X_res.index))
        else:
            # Let it pass for now; minor classes will be handled by SMOTE later
            # Intermediate classes will also pass and remain untouched
            X_balanced_list.append(X_c)
            y_balanced_list.append(y[class_mask])
            if c_size >= smote_threshold:
                untouched_classes_info.append((c, c_size))
                
    X_mid = pd.concat(X_balanced_list)
    y_mid = pd.concat(y_balanced_list)
    
    # Print statistics before SMOTE
    print("\nClass sizes after Downsampling (before SMOTE):")
    for c in unique_classes:
        print(f"  Class {c}: {np.sum(y_mid == c)} samples")
        
    # 3. Apply SMOTE to minor classes (< smote_threshold)
    minor_classes = []
    sampling_strategy = {}
    
    for c in unique_classes:
        c_size = np.sum(y_mid == c)
        if c_size < smote_threshold:
            minor_classes.append(c)
            sampling_strategy[c] = smote_threshold
            
    if len(minor_classes) > 0:
        print(f"\nApplying SMOTE on minor classes: {minor_classes} up to {smote_threshold} samples...")
        smote = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)
        # SMOTE requires numeric input, make sure types are correct
        X_resampled, y_resampled = smote.fit_resample(X_mid, y_mid)
        
        # Convert back to DataFrame
        df_balanced = pd.DataFrame(X_resampled, columns=X.columns)
        df_balanced[label_col] = y_resampled
    else:
        print("\nNo classes require SMOTE upsampling.")
        df_balanced = X_mid.copy()
        df_balanced[label_col] = y_mid
        
    # Print final statistics
    print("\nFinal Balanced Class Distribution:")
    for c in unique_classes:
        c_final_size = np.sum(df_balanced[label_col] == c)
        status = "Untouched"
        if c in minor_classes:
            status = f"Upsampled (SMOTE to {smote_threshold})"
        elif np.sum(y == c) > 1000000:
            status = "Downsampled (HDBSCAN to 1M)"
        print(f"  Class {c}: {c_final_size} samples ({status})")
        
    return df_balanced

def balance_training_data_disk(train_path, label_col, class_mapping, ids_to_drop, label_remap, smote_threshold, random_state=42, temp_dir='temp_balancing'):
    """
    Highly optimized, disk-backed NIDS data balancing pipeline:
    - Processes classes one-by-one to keep maximum RAM usage below 2GB.
    - Saves intermediate balanced/untouched classes to Kaggle's disk.
    - Applies SMOTE only to minor classes without keeping major classes in memory.
    - Merges all processed parts at the end using PyArrow.
    """
    import os
    import gc
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pandas as pd
    from src.preprocessing import HybridDownsampler
    from imblearn.over_sampling import SMOTE
    
    os.makedirs(temp_dir, exist_ok=True)
    print(f"\n--- Starting Disk-Backed Data Balancing Pipeline (SMOTE Threshold = {smote_threshold}) ---")
    
    # 1. Load only the label column to count class sizes
    print("Scanning label column from disk...")
    labels_table = pq.read_table(train_path, columns=[label_col])
    y_all = labels_table[label_col].to_pandas()
    
    # Get unique valid classes (excluding dropped classes) and their sizes
    unique_classes = sorted([c for c in y_all.unique() if c not in ids_to_drop])
    class_sizes = {c: int((y_all == c).sum()) for c in unique_classes}
    print(f"Detected {len(unique_classes)} active classes after filtering.")
    print("Class sizes:", class_sizes)
    
    # Determine keep_ratio for each active class to restrict memory usage
    # We want at most MAX_PRE_SAMPLE = 2,000,000 rows per class on disk before K-Means/HDBSCAN
    MAX_PRE_SAMPLE = 2000000
    
    keep_ratios = {}
    for c in unique_classes:
        c_size = class_sizes[c]
        if c_size > MAX_PRE_SAMPLE:
            keep_ratios[c] = MAX_PRE_SAMPLE / c_size
        else:
            keep_ratios[c] = 1.0
            
    # Get schema and prepare writers
    schema = pq.read_schema(train_path)
    
    # Cast schema on the fly to float32 and int32 for memory efficiency
    new_fields = []
    for field in schema:
        if pa.types.is_floating(field.type):
            new_fields.append(field.with_type(pa.float32()))
        elif pa.types.is_integer(field.type):
            new_fields.append(field.with_type(pa.int32()))
        else:
            new_fields.append(field)
    new_schema = pa.schema(new_fields)
    
    # Define possible secondary label columns to drop to prevent leakage
    possible_labels = ['Attack_idx', 'attack_idx', 'attack_type', 'Attack', 'Category', 'category', 'class', 'Class', 'label', 'Label']
    other_label_cols = [col for col in possible_labels if col != label_col]
    
    # Exclude other_label_cols from new_schema for temporary files
    temp_fields = [f for f in new_fields if f.name not in other_label_cols]
    temp_schema = pa.schema(temp_fields)
    
    # Open parquet writers for each class
    writers = {}
    class_temp_paths = {}
    for c in unique_classes:
        mapped_label = label_remap[c]
        temp_path = os.path.join(temp_dir, f"temp_pre_sampled_class_{mapped_label}.parquet")
        writers[c] = pq.ParquetWriter(temp_path, temp_schema, compression='snappy')
        class_temp_paths[c] = temp_path
        
    # Free y_all to save memory
    del y_all, labels_table
    gc.collect()
    
    # 2. Iterate through parquet file in batches (Single Pass)
    print("Streaming batches and writing pre-sampled class files to disk...")
    pf = pq.ParquetFile(train_path)
    rng = np.random.default_rng(random_state)
    
    # We read in large, efficient batches of 1,000,000 rows
    for batch in pf.iter_batches(batch_size=1000000):
        table_batch = pa.Table.from_batches([batch])
        table_batch = table_batch.cast(new_schema)
        
        # Drop secondary label columns
        existing_other_cols = [col for col in other_label_cols if col in table_batch.column_names]
        if existing_other_cols:
            table_batch = table_batch.drop(existing_other_cols)
            
        # Convert batch to pandas for slicing/mapping
        df_batch = table_batch.to_pandas()
        
        for c in unique_classes:
            mask = (df_batch[label_col] == c)
            if not mask.any():
                continue
                
            df_c = df_batch[mask].copy()
            
            # Map the label column to continuous range
            df_c[label_col] = df_c[label_col].map(label_remap)
            
            # On-the-fly random subsampling to prevent OOM
            ratio = keep_ratios[c]
            if ratio < 1.0:
                keep_mask = rng.random(len(df_c)) < ratio
                df_c = df_c[keep_mask]
                if len(df_c) == 0:
                    continue
            
            # Write to the class writer
            table_c = pa.Table.from_pandas(df_c, schema=temp_schema, preserve_index=False)
            writers[c].write_table(table_c)
            
    # Close all writers
    for c in unique_classes:
        writers[c].close()
        
    print("Pre-sampling complete. Class temporary files created on disk.")
    gc.collect()
    
    # 3. Read and process class-by-class
    temp_files = []
    minor_dfs = []
    
    for c in unique_classes:
        mapped_label = label_remap[c]
        temp_path = class_temp_paths[c]
        original_size = class_sizes[c]
        
        # Read the pre-sampled class (guaranteed to be under 2,000,000 rows!)
        table_c = pq.read_table(temp_path)
        df_c = table_c.to_pandas()
        c_sampled_size = len(df_c)
        
        print(f"\nProcessing Class {c} (mapped {mapped_label}): size={c_sampled_size} (original size={original_size})...")
        
        X_c = df_c.drop(columns=[label_col])
        y_c = df_c[label_col]
        
        if original_size > 1000000:
            # Major class: Downsample using HybridDownsampler to 1M
            downsampler = HybridDownsampler(target_samples=1000000, random_state=random_state)
            X_res, y_res = downsampler.fit_resample_class(X_c, mapped_label)
            
            df_res = pd.DataFrame(X_res, columns=X_c.columns)
            df_res[label_col] = y_res
            
            final_temp_path = os.path.join(temp_dir, f"class_{mapped_label}_downsampled.parquet")
            df_res.to_parquet(final_temp_path, index=False)
            temp_files.append(final_temp_path)
            print(f"Saved downsampled Class {c} (mapped: {mapped_label}) to {final_temp_path}")
            
        elif original_size >= smote_threshold:
            # Intermediate class: Save untouched directly to disk
            final_temp_path = os.path.join(temp_dir, f"class_{mapped_label}_untouched.parquet")
            df_c.to_parquet(final_temp_path, index=False)
            temp_files.append(final_temp_path)
            print(f"Saved untouched Class {c} (mapped: {mapped_label}) to {final_temp_path}")
            
        else:
            # Minor class: Collect in RAM for SMOTE upsampling
            minor_dfs.append(df_c)
            print(f"Collected Class {c} (mapped: {mapped_label}) in RAM for SMOTE.")
            
        # Free memory and remove the temporary pre-sampled file
        del table_c, df_c, X_c, y_c
        try:
            os.remove(temp_path)
        except Exception:
            pass
        gc.collect()
        
    # 4. Apply SMOTE to minor classes
    if minor_dfs:
        print("\n--- Applying SMOTE to minor classes ---")
        df_minors = pd.concat(minor_dfs, ignore_index=True)
        del minor_dfs
        gc.collect()
        
        X_minors = df_minors.drop(columns=[label_col])
        y_minors = df_minors[label_col]
        
        sampling_strategy = {ml: smote_threshold for ml in y_minors.unique()}
        
        smote = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)
        X_res, y_res = smote.fit_resample(X_minors, y_minors)
        
        df_minors_res = pd.DataFrame(X_res, columns=X_minors.columns)
        df_minors_res[label_col] = y_res
        
        final_temp_path = os.path.join(temp_dir, "minor_classes_upsampled.parquet")
        df_minors_res.to_parquet(final_temp_path, index=False)
        temp_files.append(final_temp_path)
        print(f"Saved upsampled minor classes to {final_temp_path}")
        
        del df_minors, X_minors, y_minors, df_minors_res, X_res, y_res
        gc.collect()
        
    # 5. Concatenate all final files on disk using PyArrow
    print("\n--- Merging balanced dataset parts from disk ---")
    tables = [pq.read_table(tf) for tf in temp_files]
    merged_table = pa.concat_tables(tables, promote_options="permissive")
    df_balanced = merged_table.to_pandas()
    
    # Cleanup all final temporary files and directory
    for tf in temp_files:
        try:
            os.remove(tf)
        except Exception:
            pass
    try:
        os.rmdir(temp_dir)
    except Exception:
        pass
        
    print(f"Merged successfully. Final dataset shape: {df_balanced.shape}")
    
    # Print final statistics
    print("\nFinal Balanced Class Distribution:")
    for mapped_label in sorted(df_balanced[label_col].unique()):
        count = (df_balanced[label_col] == mapped_label).sum()
        print(f"  Class {mapped_label}: {count} samples")
        
    return df_balanced
