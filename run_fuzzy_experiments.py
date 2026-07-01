import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import argparse
import numpy as np
import pandas as pd
import torch
import pickle

from src.preprocessing import filter_classes, load_metadata
from src.utils import (
    setup_directories, log_experiment_results, plot_learning_curves,
    plot_confusion_matrix_heatmap, plot_roc_pr_curves
)
from src.models import (
    FuzzyDNN, FuzzyGRU, FuzzyCNN1D,
    FuzzyCNNLSTM, FuzzyCNNGRU, FuzzyAutoEncoderClassifier,
    FuzzyANFISModel
)
from src.trainer import (
    create_pytorch_dataloader, train_pytorch_model, evaluate_pytorch_model, get_device
)
from src.metrics import calculate_advanced_metrics


def drop_leakage_columns(df, label_col):
    """
    Identifies and drops any potential label leakage columns (e.g. metadata, auxiliary labels) 
    from the features, keeping only the designated target label_col.
    """
    leakage_keywords = ['attack', 'label', 'class', 'category', 'anomaly', 'idx']
    cols_to_drop = [
        col for col in df.columns 
        if any(kw in col.lower() for kw in leakage_keywords) and col.lower() != label_col.lower()
    ]
    if len(cols_to_drop) > 0:
        print(f"Dropping potential label leakage columns: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)
    return df

def run_pipeline(data_dir, models_to_run, smoke_test=False, random_state=42, stage='1', drop_centroids=False, fuzzy_mode='input', epochs=50, patience=99999, subsample=1.0, anfis_rules=512):
    """
    Orchestration loop to run Fuzzy Adaptive models experiments on pre-balanced datasets.
    Supports Stage 1 (Binary Classification) and Stage 2 (Multi-class over Attacks).
    """
    # Normalize stage representation
    stage = str(stage)
    if stage == '3':
        stage = '1stage'
    stage_label = '1Stage' if stage == '1stage' else f"Stage{stage}"
    stage_file_suffix = '1stage' if stage == '1stage' else f"stage{stage}"
    stage_display = "1-Stage" if stage == '1stage' else f"Stage {stage}"

    device = get_device()
    
    # Normalize model names to handle variations like CNN-LSTM, CNN_LSTM, or lowercase inputs
    cleaned_models = []
    for m in models_to_run:
        m_clean = m.strip().upper().replace("-", "").replace("_", "")
        if m_clean == 'AUTOENCODER':
            cleaned_models.append('AutoEncoder')
        elif m_clean in ('DNN', 'GRU', 'CNN1D', 'CNNLSTM', 'CNNGRU'):
            cleaned_models.append(m_clean)
        else:
            cleaned_models.append(m)
    models_to_run = cleaned_models
    
    print(f"Using ADAPTIVE FUZZY {stage_display} compute device: {device} | Drop Centroids: {drop_centroids} | Fuzzy Mode: {fuzzy_mode}")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    setup_directories(base_dir)
    csv_results_path = os.path.join(base_dir, 'outputs', 'logs', f'results_comparison_fuzzy_{fuzzy_mode}_{stage_file_suffix}.csv')
    
    # Setup dataset filenames based on stage and availability
    if stage == '2':
        train_filename = 'train_s2_balanced.parquet'
        # Fallback nếu không có file train_s2_balanced
        if not os.path.exists(os.path.join(data_dir, train_filename)):
            for fb in ['train_balanced.parquet', 'train_processed.parquet', 'train.parquet']:
                if os.path.exists(os.path.join(data_dir, fb)):
                    train_filename = fb
                    break
    elif stage == '1stage':
        # Mặc định tìm file gộp chung cho 1-stage
        train_filename = 'train_balanced.parquet'
        for fb in ['train_balanced.parquet', 'train_processed.parquet', 'train.parquet', 'train_s1_balanced.parquet']:
            if os.path.exists(os.path.join(data_dir, fb)):
                train_filename = fb
                break
    else:
        train_filename = 'train_s1_balanced.parquet'
        # Fallback nếu không có file train_s1_balanced
        if not os.path.exists(os.path.join(data_dir, train_filename)):
            for fb in ['train_balanced.parquet', 'train_processed.parquet', 'train.parquet']:
                if os.path.exists(os.path.join(data_dir, fb)):
                    train_filename = fb
                    break
        
    val_filename = 'val_balanced.parquet'
    if not os.path.exists(os.path.join(data_dir, val_filename)):
        val_filename = 'val_processed.parquet'
        if not os.path.exists(os.path.join(data_dir, val_filename)):
            val_filename = 'test_balanced.parquet'
            
    test_filename = 'test_balanced.parquet'
    if not os.path.exists(os.path.join(data_dir, test_filename)):
        test_filename = 'test_processed.parquet'
        
    train_path = os.path.join(data_dir, train_filename)
    val_path = os.path.join(data_dir, val_filename)
    test_path = os.path.join(data_dir, test_filename)
    
    print(f"Selected train path: {train_path}")
    print(f"Selected val path: {val_path}")
    print(f"Selected test path: {test_path}")
    
    if not os.path.exists(train_path):
        # Fallback cục bộ nếu chạy debug tại máy người dùng mà chưa tải kaggle dataset về
        local_fallback = os.path.join(base_dir, train_filename)
        if os.path.exists(local_fallback):
            train_path = local_fallback
            val_path = os.path.join(base_dir, val_filename)
            test_path = os.path.join(base_dir, test_filename)
        else:
            raise FileNotFoundError(f"Missing train dataset at {train_path}. Please check your path.")
        
    def load_parquet_optimized(file_path, class_mapping=None):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            
            schema = pq.read_schema(file_path)
            col_names = schema.names
            possible_labels = ['Attack_idx', 'attack_idx', 'attack_type', 'Attack', 'Category', 'category', 'class', 'Class', 'label', 'Label']
            label_col = next((pl for pl in possible_labels if pl in col_names), col_names[-1])
            
            label_field = schema.field(label_col)
            is_numeric = pa.types.is_integer(label_field.type)
            
            classes_to_drop = ['analysis', 'mitm', 'ransomware', 'shellcode', 'theft', 'web attack', 'worm']
            ids_to_drop = []
            
            if is_numeric:
                if class_mapping is not None:
                    for name, idx in class_mapping.items():
                        if any(drop_name.lower().replace(" ", "") in name.lower().replace(" ", "") for drop_name in classes_to_drop):
                            ids_to_drop.append(idx)
            else:
                ids_to_drop = classes_to_drop
                
            filters = None
            if len(ids_to_drop) > 0:
                filters = [(label_col, 'not in', ids_to_drop)]
                
            new_fields = []
            for field in schema:
                if pa.types.is_floating(field.type):
                    new_fields.append(field.with_type(pa.float32()))
                elif pa.types.is_integer(field.type):
                    new_fields.append(field.with_type(pa.int32()))
                else:
                    new_fields.append(field)
            new_schema = pa.schema(new_fields)
            
            table = pq.read_table(file_path, filters=filters)
            table = table.cast(new_schema)
            
            df = table.to_pandas()
            return df, label_col
        except Exception as e:
            print(f"PyArrow optimized read failed: {e}")
            df = pd.read_parquet(file_path)
            col_names = df.columns
            possible_labels = ['Attack_idx', 'attack_idx', 'attack_type', 'Attack', 'Category', 'category', 'class', 'Class', 'label', 'Label']
            label_col = next((pl for pl in possible_labels if pl in col_names), col_names[-1])
            return df, label_col

    # Load Metadata
    class_mapping = None
    try:
        class_mapping, _ = load_metadata(data_dir)
    except Exception as e:
        print(f"Could not load metadata: {e}. Attempting auto-detection of classes.")
        
    import pyarrow.parquet as pq
    schema = pq.read_schema(train_path)
    col_names = schema.names
    possible_labels = ['Attack_idx', 'attack_idx', 'attack_type', 'Attack', 'Category', 'category', 'class', 'Class', 'label', 'Label']
    label_col = next((pl for pl in possible_labels if pl in col_names), col_names[-1])
    
    labels_table = pq.read_table(train_path, columns=[label_col])
    y_train_raw = labels_table[label_col].to_pandas()
    
    classes_to_drop = ['analysis', 'mitm', 'ransomware', 'shellcode', 'theft', 'web attack', 'worm']
    ids_to_drop = []
    if class_mapping is not None:
        for name, idx in class_mapping.items():
            if any(drop_name.lower().replace(" ", "") in name.lower().replace(" ", "") for drop_name in classes_to_drop):
                ids_to_drop.append(idx)
                
    benign_idx = 0
    if class_mapping is not None:
        for name, idx in class_mapping.items():
            if 'benign' in name.lower():
                benign_idx = idx
                break
                
    if stage == '1' and benign_idx not in y_train_raw.unique():
        raw_counts = y_train_raw.value_counts()
        if len(raw_counts) > 0:
            most_frequent_class = raw_counts.index[0]
            print(f" [AUTO-DETECT] Benign class set to: {most_frequent_class}")
            benign_idx = most_frequent_class

    unique_train_labels = sorted([c for c in y_train_raw.unique() if c not in ids_to_drop])
    
    # Mappings
    if stage == '1':
        label_remap = {orig: (0 if orig == benign_idx else 1) for orig in unique_train_labels}
        num_classes = 2
        class_names = ["Benign", "Attack"]
    elif stage == '2':
        unique_train_labels = sorted([c for c in unique_train_labels if c != benign_idx])
        label_remap = {orig: idx for idx, orig in enumerate(unique_train_labels)}
        num_classes = len(unique_train_labels)
        
        class_names = []
        if class_mapping is not None:
            id_to_name = {idx: name for name, idx in class_mapping.items()}
            class_names = [id_to_name.get(orig, f"Class {orig}") for orig in unique_train_labels]
        else:
            class_names = [f"Class {idx}" for idx in range(num_classes)]
    elif stage == '1stage':
        # 1-stage direct classification (including Benign)
        attacks = sorted([c for c in unique_train_labels if c != benign_idx])
        ordered_labels = [benign_idx] + attacks
        label_remap = {orig: idx for idx, orig in enumerate(ordered_labels)}
        num_classes = len(ordered_labels)
        
        class_names = []
        if class_mapping is not None:
            id_to_name = {idx: name for name, idx in class_mapping.items()}
            class_names = [id_to_name.get(orig, f"Class {orig}") for orig in ordered_labels]
        else:
            class_names = ["Benign"] + [f"Class {idx}" for idx in range(1, num_classes)]
            
    print(f"Active classes for Fuzzy {stage_display}: {num_classes} classes")
    print(f"Class names: {class_names}")
    
    del y_train_raw, labels_table
    gc.collect()
    
    print("Loading val dataset...")
    df_val_filtered, _ = load_parquet_optimized(val_path, class_mapping)
    df_val_filtered = drop_leakage_columns(df_val_filtered, label_col)
    
    print("Loading test dataset...")
    df_test_filtered, _ = load_parquet_optimized(test_path, class_mapping)
    df_test_filtered = drop_leakage_columns(df_test_filtered, label_col)
    
    if stage == '2':
        df_val_filtered = df_val_filtered[df_val_filtered[label_col] != benign_idx]
        df_test_filtered = df_test_filtered[df_test_filtered[label_col] != benign_idx]
        
    df_val_filtered[label_col] = df_val_filtered[label_col].map(label_remap)
    df_test_filtered[label_col] = df_test_filtered[label_col].map(label_remap)
    
    df_val_filtered = df_val_filtered.dropna(subset=[label_col])
    df_test_filtered = df_test_filtered.dropna(subset=[label_col])
    
    df_val_filtered[label_col] = df_val_filtered[label_col].astype(np.int32)
    df_test_filtered[label_col] = df_test_filtered[label_col].astype(np.int32)
    
    # Subsampling configuration (defaults to 1.0 -> 100% of data)
    if subsample < 1.0:
        print(f"Applying {subsample * 100:.0f}% stratified subsampling to validation and test datasets...")
        df_val_filtered = df_val_filtered.groupby(label_col, group_keys=False).apply(
            lambda x: x.sample(n=max(1, int(len(x) * subsample)), random_state=random_state)
        )
        df_test_filtered = df_test_filtered.groupby(label_col, group_keys=False).apply(
            lambda x: x.sample(n=max(1, int(len(x) * subsample)), random_state=random_state)
        )
    else:
        print("Using 100% of validation and test datasets.")
    
    if drop_centroids:
        centroid_cols = [col for col in df_val_filtered.columns if 'centroid_dist_' in col]
        if len(centroid_cols) > 0:
            df_val_filtered = df_val_filtered.drop(columns=centroid_cols)
            df_test_filtered = df_test_filtered.drop(columns=centroid_cols)

    if smoke_test:
        df_val_filtered = df_val_filtered.sample(n=min(100, len(df_val_filtered)), random_state=random_state)
        df_test_filtered = df_test_filtered.sample(n=min(100, len(df_test_filtered)), random_state=random_state)
        
    X_val = df_val_filtered.drop(columns=[label_col])
    y_val = df_val_filtered[label_col]
    X_test = df_test_filtered.drop(columns=[label_col])
    y_test = df_test_filtered[label_col]
    
    print(f"Loading training dataset from: {train_path}")
    df_train_balanced = pd.read_parquet(train_path)
    df_train_balanced = drop_leakage_columns(df_train_balanced, label_col)
    
    df_train_balanced = df_train_balanced[~df_train_balanced[label_col].isin(ids_to_drop)]
    if stage == '2':
        df_train_balanced = df_train_balanced[df_train_balanced[label_col] != benign_idx]
        
    df_train_balanced[label_col] = df_train_balanced[label_col].map(label_remap)
    df_train_balanced = df_train_balanced.dropna(subset=[label_col])
    df_train_balanced[label_col] = df_train_balanced[label_col].astype(np.int32)
    
    if drop_centroids:
        centroid_cols = [col for col in df_train_balanced.columns if 'centroid_dist_' in col]
        if len(centroid_cols) > 0:
            df_train_balanced = df_train_balanced.drop(columns=centroid_cols)

    if smoke_test:
        df_train_balanced = df_train_balanced.sample(n=min(200, len(df_train_balanced)), random_state=random_state)
    elif subsample < 1.0:
        print(f"Applying {subsample * 100:.0f}% stratified subsampling to training dataset...")
        df_train_balanced = df_train_balanced.groupby(label_col, group_keys=False).apply(
            lambda x: x.sample(n=max(1, int(len(x) * subsample)), random_state=random_state)
        )
    else:
        print("Using 100% of training dataset.")
        
    X_train_bal = df_train_balanced.drop(columns=[label_col])
    y_train_bal = df_train_balanced[label_col]
    
    X_train_bal = X_train_bal[X_val.columns]  # Align columns
    
    # Model Training Loop
    for model_name in models_to_run:
        # Check if already completed
        if os.path.exists(csv_results_path):
            try:
                df_done = pd.read_csv(csv_results_path)
                already_done = df_done[df_done['model_name'] == model_name]
                if len(already_done) > 0:
                    print(f"\n[SKIP] Adaptive Fuzzy {model_name} (Stage {stage}) already exists in CSV results.")
                    del df_done
                    continue
                del df_done
            except Exception:
                pass

        print(f"\n--- Training Adaptive Fuzzy {model_name} ({stage_display}, Mode: {fuzzy_mode}) ---")
        
        run_name = f"Fuzzy_{fuzzy_mode}_{stage_label}_{model_name}_balanced"
        config = {
            "model": model_name,
            "stage": stage,
            "fuzzy_mode": fuzzy_mode,
            "device": str(device),
            "num_classes": num_classes,
            "random_state": random_state,
            "experiment_type": f"Fuzzy-Adaptive-{fuzzy_mode}-{stage_label}"
        }
        

        
        # Tạo thư mục plot riêng cho từng model
        model_plot_dir = os.path.join(base_dir, 'outputs', 'plots', model_name)
        os.makedirs(model_plot_dir, exist_ok=True)
        
        learning_curve_path = os.path.join(
            model_plot_dir, f"learning_curve_{fuzzy_mode}_{stage_file_suffix}.png"
        ) if not smoke_test else None
        
        # Batch size management to avoid CUDA memory overflow on sequential recurrent nets
        if model_name in ('GRU', 'CNNLSTM', 'CNNGRU'):
            batch_size = 2048 if not smoke_test else 64
        else:
            batch_size = 4096 if not smoke_test else 128
            
        train_loader = create_pytorch_dataloader(X_train_bal, y_train_bal, batch_size=batch_size, shuffle=True)
        val_loader = create_pytorch_dataloader(X_val, y_val, batch_size=batch_size, shuffle=False)
        test_loader = create_pytorch_dataloader(X_test, y_test, batch_size=batch_size, shuffle=False)
        
        input_dim = X_train_bal.shape[1]
        
        # Instantiate model dynamically
        if fuzzy_mode == 'anfis':
            backbone_fuzzy_mode = 'extraction'
            if model_name == 'DNN':
                backbone = FuzzyDNN(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=backbone_fuzzy_mode)
                backbone_out_dim = 64
            elif model_name == 'GRU':
                backbone = FuzzyGRU(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=backbone_fuzzy_mode)
                backbone_out_dim = 128
            elif model_name == 'CNN1D':
                backbone = FuzzyCNN1D(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=backbone_fuzzy_mode)
                backbone_out_dim = 512
            elif model_name == 'CNNLSTM':
                backbone = FuzzyCNNLSTM(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=backbone_fuzzy_mode)
                backbone_out_dim = 128
            elif model_name == 'CNNGRU':
                backbone = FuzzyCNNGRU(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=backbone_fuzzy_mode)
                backbone_out_dim = 128
            elif model_name == 'AutoEncoder':
                backbone = FuzzyAutoEncoderClassifier(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=backbone_fuzzy_mode)
                backbone_out_dim = 32
            else:
                raise ValueError(f"Unknown Fuzzy backbone model: {model_name}")
                
            model = FuzzyANFISModel(
                backbone_model=backbone,
                backbone_out_dim=backbone_out_dim,
                compress_dim=128,
                num_rules=anfis_rules,
                num_classes=num_classes
            )
        else:
            if model_name == 'DNN':
                model = FuzzyDNN(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=fuzzy_mode)
            elif model_name == 'GRU':
                model = FuzzyGRU(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=fuzzy_mode)
            elif model_name == 'CNN1D':
                model = FuzzyCNN1D(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=fuzzy_mode)
            elif model_name == 'CNNLSTM':
                model = FuzzyCNNLSTM(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=fuzzy_mode)
            elif model_name == 'CNNGRU':
                model = FuzzyCNNGRU(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=fuzzy_mode)
            elif model_name == 'AutoEncoder':
                model = FuzzyAutoEncoderClassifier(input_dim=input_dim, num_classes=num_classes, fuzzy_mode=fuzzy_mode)
            else:
                raise ValueError(f"Unknown Fuzzy model name: {model_name}")
            
        train_epochs = epochs if not smoke_test else 1
        train_patience = patience if not smoke_test else 1
        checkpoint_path = os.path.join(
            base_dir, 'outputs', 'models', f"checkpoint_Fuzzy_{fuzzy_mode}_{stage_label}_{model_name}_balanced.pt"
        )
        model, history, training_time = train_pytorch_model(
            model, train_loader, val_loader, 
            num_classes=num_classes, epochs=train_epochs, 
            device=device, early_stopping_patience=train_patience,
            checkpoint_path=checkpoint_path
        )
        
        if learning_curve_path:
            plot_learning_curves(history, learning_curve_path, f"Fuzzy_{stage_label}_{model_name}", "balanced")
            
        # Test Evaluation
        y_test_eval, y_pred_eval, y_prob_eval, latency = evaluate_pytorch_model(
            model, test_loader, num_classes, device
        )
        
        if not smoke_test:
            confusion_path = os.path.join(model_plot_dir, f"cm_{fuzzy_mode}_{stage_file_suffix}.png")
            roc_path = os.path.join(model_plot_dir, f"roc_{fuzzy_mode}_{stage_file_suffix}.png")
            pr_path = os.path.join(model_plot_dir, f"pr_{fuzzy_mode}_{stage_file_suffix}.png")
            
            plot_confusion_matrix_heatmap(y_test_eval, y_pred_eval, class_names, confusion_path, f"Fuzzy_{fuzzy_mode}_{stage_label}_{model_name}", "balanced")
            plot_roc_pr_curves(y_test_eval, y_prob_eval, class_names, roc_path, pr_path, f"Fuzzy_{fuzzy_mode}_{stage_label}_{model_name}", "balanced")

            
        # Save checkpoints
        model_save_path = os.path.join(base_dir, 'outputs', 'models', f"Fuzzy_{fuzzy_mode}_{stage_label}_{model_name}_balanced.pt")
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        torch.save(model.state_dict(), model_save_path)
        print(f"[SAVE] Saved Fuzzy {stage_display} {model_name} model to {model_save_path}")
        
        if stage == '2':
            print("\n--- Running End-to-End Cascade Evaluation ---")
            s1_model_path = os.path.join(base_dir, 'outputs', 'models', f"Fuzzy_{fuzzy_mode}_Stage1_{model_name}_balanced.pt")
            
            if os.path.exists(s1_model_path):

                if fuzzy_mode == 'anfis':
                    backbone_fuzzy_mode = 'extraction'
                    if model_name == 'DNN':
                        s1_backbone = FuzzyDNN(input_dim=input_dim, num_classes=2, fuzzy_mode=backbone_fuzzy_mode)
                        backbone_out_dim = 64
                    elif model_name == 'GRU':
                        s1_backbone = FuzzyGRU(input_dim=input_dim, num_classes=2, fuzzy_mode=backbone_fuzzy_mode)
                        backbone_out_dim = 128
                    elif model_name == 'CNN1D':
                        s1_backbone = FuzzyCNN1D(input_dim=input_dim, num_classes=2, fuzzy_mode=backbone_fuzzy_mode)
                        backbone_out_dim = 512
                    elif model_name == 'CNNLSTM':
                        s1_backbone = FuzzyCNNLSTM(input_dim=input_dim, num_classes=2, fuzzy_mode=backbone_fuzzy_mode)
                        backbone_out_dim = 128
                    elif model_name == 'CNNGRU':
                        s1_backbone = FuzzyCNNGRU(input_dim=input_dim, num_classes=2, fuzzy_mode=backbone_fuzzy_mode)
                        backbone_out_dim = 128
                    elif model_name == 'AutoEncoder':
                        s1_backbone = FuzzyAutoEncoderClassifier(input_dim=input_dim, num_classes=2, fuzzy_mode=backbone_fuzzy_mode)
                        backbone_out_dim = 32
                    s1_model = FuzzyANFISModel(
                        backbone_model=s1_backbone,
                        backbone_out_dim=backbone_out_dim,
                        compress_dim=128,
                        num_rules=anfis_rules,
                        num_classes=2
                    ).to(device)
                else:
                    if model_name == 'DNN': s1_model = FuzzyDNN(input_dim=input_dim, num_classes=2, fuzzy_mode=fuzzy_mode).to(device)
                    elif model_name == 'GRU': s1_model = FuzzyGRU(input_dim=input_dim, num_classes=2, fuzzy_mode=fuzzy_mode).to(device)
                    elif model_name == 'CNN1D': s1_model = FuzzyCNN1D(input_dim=input_dim, num_classes=2, fuzzy_mode=fuzzy_mode).to(device)
                    elif model_name == 'CNNLSTM': s1_model = FuzzyCNNLSTM(input_dim=input_dim, num_classes=2, fuzzy_mode=fuzzy_mode).to(device)
                    elif model_name == 'CNNGRU': s1_model = FuzzyCNNGRU(input_dim=input_dim, num_classes=2, fuzzy_mode=fuzzy_mode).to(device)
                    elif model_name == 'AutoEncoder': s1_model = FuzzyAutoEncoderClassifier(input_dim=input_dim, num_classes=2, fuzzy_mode=fuzzy_mode).to(device)
                
                s1_model.load_state_dict(torch.load(s1_model_path, map_location=device))
                s1_model.eval()
                
                test_15_df, _ = load_parquet_optimized(test_path, class_mapping)
                test_15_df = drop_leakage_columns(test_15_df, label_col)
                test_15_df = test_15_df[~test_15_df[label_col].isin(ids_to_drop)]
                
                if drop_centroids:
                    centroid_cols = [col for col in test_15_df.columns if 'centroid_dist_' in col]
                    if len(centroid_cols) > 0:
                        test_15_df = test_15_df.drop(columns=centroid_cols)
                        
                X_test_15 = test_15_df.drop(columns=[label_col])
                X_test_15 = X_test_15[X_val.columns]
                
                dummy_y = np.zeros(len(X_test_15))
                loader_15 = create_pytorch_dataloader(X_test_15, dummy_y, batch_size=batch_size, shuffle=False)
                
                s1_preds = []
                with torch.no_grad():
                    for xb, _ in loader_15:
                        out = s1_model(xb.to(device))
                        s1_preds.append(torch.argmax(out, dim=1).cpu().numpy())
                s1_preds = np.concatenate(s1_preds)
                
                attack_idx = np.where(s1_preds == 1)[0]
                benign_indices = np.where(s1_preds == 0)[0]
                
                s2_preds = []
                if len(attack_idx) > 0:
                    X_attacks = X_test_15.iloc[attack_idx]
                    dummy_y_att = np.zeros(len(X_attacks))
                    att_loader = create_pytorch_dataloader(X_attacks, dummy_y_att, batch_size=batch_size, shuffle=False)
                    model.eval()
                    with torch.no_grad():
                        for xb, _ in att_loader:
                            out = model(xb.to(device))
                            s2_preds.append(torch.argmax(out, dim=1).cpu().numpy())
                    s2_preds = np.concatenate(s2_preds)
                    
                stage2_remap_inv = {idx: orig for orig, idx in label_remap.items()}
                
                active_15_classes = sorted([benign_idx] + list(label_remap.keys()))
                final_15_remap = {orig: idx for idx, orig in enumerate(active_15_classes)}
                
                final_preds_15 = np.zeros(len(test_15_df), dtype=int)
                final_preds_15[benign_indices] = final_15_remap[benign_idx]
                
                for i, orig_idx in enumerate(attack_idx):
                    pred_stage2 = s2_preds[i]
                    orig_label_idx = stage2_remap_inv[pred_stage2]
                    final_preds_15[orig_idx] = final_15_remap[orig_label_idx]
                    
                y_true_15 = test_15_df[label_col].map(final_15_remap).values
                
                y_test_eval = y_true_15
                y_pred_eval = final_preds_15
                y_prob_eval = np.eye(len(active_15_classes))[final_preds_15]
                num_classes = len(active_15_classes)
                
                id_to_name = {idx: name for name, idx in class_mapping.items()}
                class_names = [id_to_name.get(orig, f"Class {orig}") for orig in active_15_classes]
                
                print("[OK] End-to-End Cascade Evaluation completed. Computing metrics for 15 classes...")
                
                if not smoke_test:
                    cm_path = os.path.join(model_plot_dir, f"cm_cascade_15_classes_{fuzzy_mode}.png")
                    plot_confusion_matrix_heatmap(y_test_eval, y_pred_eval, class_names, cm_path, f"Cascade Fuzzy {model_name}", "balanced")
                    print(f"Saved 15-class Confusion Matrix to {cm_path}")
            else:
                print(f"[WARNING] Stage 1 model not found ({s1_model_path}). Falling back to 14-class standalone test.")
                
        
        del model, train_loader, val_loader, test_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()
        
        metrics = calculate_advanced_metrics(y_test_eval, y_pred_eval, y_prob_eval, num_classes)
        print(f"Fuzzy {stage_display} {model_name} Results | Acc: {metrics['accuracy']:.4f} | F1 Macro: {metrics['f1_macro']:.4f}")
        

        
        # Log to local CSV comparing results
        experiment_info = {
            'smote_threshold': 'balanced',
            'model_name': model_name
        }
        csv_metrics = {
            'fuzzy_mode': fuzzy_mode,
            'accuracy': metrics['accuracy'],
            'precision_macro': metrics['precision_macro'],
            'recall_macro': metrics['recall_macro'],
            'f1_macro': metrics['f1_macro'],
            'f1_weighted': metrics['f1_weighted'],
            'auc_roc': metrics['auc_roc'],
            'auc_pr': metrics['auc_pr'],
            'fpr': metrics['fpr'],
            'fnr': metrics['fnr'],
            'training_time_s': training_time,
            'latency_ms_per_1000': latency
        }
        log_experiment_results(csv_results_path, experiment_info, csv_metrics)
        gc.collect()
        
    print("\n=======================================================")
    print(f" ALL ADAPTIVE FUZZY [{fuzzy_mode.upper()}] {stage_display.upper()} EXPERIMENTS COMPLETED!")
    print(f"Results recorded at: {csv_results_path}")
    print("=======================================================")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="NIDS Adaptive Fuzzy Deep Learning Experiment Pipeline")
    
    default_data_dir = '/kaggle/input/datasets/nguyennhuwz/nf-v3-process-balanced'
    if not os.path.exists(default_data_dir):
        default_data_dir = '/kaggle/input/nf-v3-process-balanced'
        if not os.path.exists(default_data_dir):
            default_data_dir = '.'
            
    parser.add_argument('--data_dir', type=str, default=default_data_dir, help="Directory containing balanced parquet files")
    parser.add_argument('--smoke_test', action='store_true', help="Run quick smoke test check")
    parser.add_argument('--models', type=str, default='DNN,GRU,CNN1D,CNNLSTM,CNNGRU,AutoEncoder',
                        help="Comma-separated Adaptive Fuzzy models to train")
    parser.add_argument('--fuzzy_mode', type=str, default='input', choices=['none', 'input', 'extraction', 'model', 'output', 'attention', 'residual_gate', 'anfis', 'input_attention'],
                        help="Fuzzy integration position: 'none', 'input', 'extraction', 'model', 'output', 'attention', 'residual_gate', 'anfis', or 'input_attention'")
    parser.add_argument('--stage', type=str, default='1', choices=['1', '2', '3', '1stage'],
                        help="Classification stage: 1 (Binary), 2 (Multi-class attacks), or 3/1stage (Direct Multi-class including Benign)")
    parser.add_argument('--1stage', dest='one_stage', action='store_true',
                        help="Run as 1-Stage classification (direct multi-class including Benign, overrides --stage)")
    parser.add_argument('--drop_centroids', action='store_true',
                        help="Drop KMeans distance columns")
    parser.add_argument('--epochs', type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument('--patience', type=int, default=99999,
                        help="Patience for early stopping (set to high value to disable early stopping)")
    parser.add_argument('--subsample', type=float, default=1.0,
                        help="Subsampling ratio (e.g. 0.5 for 50%%, default 1.0 for 100%% data)")
    parser.add_argument('--anfis_rules', type=int, default=512, choices=[256, 512, 1024],
                        help="Number of rules for ANFIS layer")
    
    args = parser.parse_args()
    models_to_run = [m.strip() for m in args.models.split(',')]
    
    stage = args.stage
    if args.one_stage:
        stage = '1stage'
        
    run_pipeline(
        data_dir=args.data_dir,
        models_to_run=models_to_run,
        smoke_test=args.smoke_test,
        stage=stage,
        drop_centroids=args.drop_centroids,
        fuzzy_mode=args.fuzzy_mode,
        epochs=args.epochs,
        patience=args.patience,
        subsample=args.subsample,
        anfis_rules=args.anfis_rules
    )
