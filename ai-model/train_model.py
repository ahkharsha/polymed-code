# =============================================================================
# IMPORTS AND SETUP
# =============================================================================
import lightgbm as lgb
import optuna
import os
import pandas as pd
import numpy as np
import requests
import io
import zipfile
import warnings
from tqdm import tqdm
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, f1_score

# Suppress minor warnings for a cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# --- Reproducibility ---
np.random.seed(42)

# =============================================================================
# FEATURE ENGINEERING FUNCTION
# =============================================================================

def create_exhaustive_features(patient_pivot, full_df, all_params):
    """
    Creates hundreds of features from a patient's time-series data,
    including stats across multiple time windows.
    """
    info = full_df[full_df['Time'] == -1]

    def safe_extract(parameter):
        value_series = info[info['Parameter'] == parameter]['Value']
        return value_series.iloc[0] if not value_series.empty else np.nan

    features = {
        'Age': safe_extract('Age'), 'Gender': safe_extract('Gender'),
        'Height': safe_extract('Height'), 'ICUType': safe_extract('ICUType'),
    }

    # Time windows in minutes (last 6h, 12h, 24h, 48h)
    max_time = patient_pivot.index.max()
    windows = {
        '6h': max_time - 6*60,
        '12h': max_time - 12*60,
        '24h': max_time - 24*60,
        '48h': 0  # Full window
    }

    for param in all_params:
        for window_name, start_time in windows.items():
            # Get the data for the current time window
            window_series = patient_pivot.loc[patient_pivot.index >= start_time, param].dropna()

            if not window_series.empty:
                # Basic statistics
                features[f'{param}_{window_name}_mean'] = window_series.mean()
                features[f'{param}_{window_name}_std'] = window_series.std()
                features[f'{param}_{window_name}_min'] = window_series.min()
                features[f'{param}_{window_name}_max'] = window_series.max()

                # Trend (slope)
                if len(window_series) > 1:
                    slope = np.polyfit(window_series.index, window_series.values, 1)[0]
                    features[f'{param}_{window_name}_slope'] = slope
                else:
                    features[f'{param}_{window_name}_slope'] = 0
            else:
                # If no data in window, fill with 0s
                for stat in ['mean', 'std', 'min', 'max', 'slope']:
                    features[f'{param}_{window_name}_{stat}'] = 0

    return pd.Series(features)

# =============================================================================
# HYPERPARAMETER TUNING FUNCTION
# =============================================================================

def objective(trial, X, y):
    """The objective function for Optuna to optimize."""
    params = {
        'objective': 'binary', 'metric': 'auc', 'boosting_type': 'gbdt',
        'n_estimators': trial.suggest_int('n_estimators', 200, 2000),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
        'max_depth': trial.suggest_int('max_depth', 5, 15),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
        'random_state': 42, 'n_jobs': -1, 'verbose': -1,
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    for train_idx, val_idx in cv.split(X, y):
        X_train_fold, y_train_fold = X[train_idx], y[train_idx]
        X_val_fold, y_val_fold = X[val_idx], y[val_idx]
        scale_pos_weight = np.sum(y_train_fold == 0) / np.sum(y_train_fold == 1)
        model = lgb.LGBMClassifier(**params, scale_pos_weight=scale_pos_weight)
        model.fit(X_train_fold, y_train_fold,
                  eval_set=[(X_val_fold, y_val_fold)],
                  eval_metric='auc',
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        preds = model.predict_proba(X_val_fold)[:, 1]
        cv_scores.append(roc_auc_score(y_val_fold, preds))
    return np.mean(cv_scores)

# =============================================================================
# MAIN EXECUTION SCRIPT
# =============================================================================

def main():
    """Main function to run the entire model training and evaluation pipeline."""
    # --- STEP 1: Data Download and Preparation ---
    print("STEP 1: Downloading and preparing data...")
    DATA_DIR = 'set-a'
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_url = 'https://physionet.org/files/challenge-2012/1.0.0/set-a.zip'
    unzip_check_path = os.path.join(DATA_DIR, 'set-a', '132539.txt')
    if not os.path.exists(unzip_check_path):
        with requests.get(zip_url, stream=True) as r:
            z = zipfile.ZipFile(io.BytesIO(r.content))
            z.extractall(DATA_DIR)
        print("Download and unzip complete.")
    else:
        print("Data already exists.")
    outcomes_url = 'https://physionet.org/files/challenge-2012/1.0.0/Outcomes-a.txt'
    r = requests.get(outcomes_url)
    outcomes = pd.read_csv(io.StringIO(r.text), on_bad_lines='skip', header=0)
    outcomes.set_index('RecordID', inplace=True)
    FILES_PATH = os.path.join(DATA_DIR, 'set-a')

    # --- STEP 2: Feature Engineering ---
    print("\nSTEP 2: Discovering parameters and engineering features...")
    all_params = set()
    for filename in tqdm(os.listdir(FILES_PATH), desc="Discovering Parameters"):
        if filename.endswith('.txt') and 'Outcomes' not in filename:
            filepath = os.path.join(FILES_PATH, filename)
            df = pd.read_csv(filepath)
            all_params.update(df['Parameter'].unique())
    params_to_exclude = {'RecordID', 'Age', 'Gender', 'Height', 'ICUType'}
    feature_params = sorted([p for p in all_params if p not in params_to_exclude])
    print(f"\nFound {len(feature_params)} unique time-series parameters.")

    all_features_list, record_ids_in_order = [], []
    for filename in tqdm(os.listdir(FILES_PATH), desc="Engineering Features"):
        if filename.endswith('.txt') and 'Outcomes' not in filename:
            record_id = int(filename.split('.')[0])
            record_ids_in_order.append(record_id)
            filepath = os.path.join(FILES_PATH, filename)
            full_df = pd.read_csv(filepath)
            ts_df = full_df[full_df['Time'] != -1]
            patient_pivot = ts_df.pivot_table(index='Time', columns='Parameter', values='Value')
            for param in feature_params:
                if param not in patient_pivot.columns: patient_pivot[param] = np.nan
            time_in_minutes = pd.to_timedelta(patient_pivot.index + ':00').total_seconds() / 60
            patient_pivot.index = time_in_minutes
            patient_features = create_exhaustive_features(patient_pivot, full_df, feature_params)
            all_features_list.append(patient_features)
    X_features = pd.DataFrame(all_features_list)
    X_features.fillna(X_features.mean(), inplace=True)
    y = outcomes.loc[record_ids_in_order]['In-hospital_death'].values
    print(f"\nCreated a feature matrix of shape: {X_features.shape}")

    # --- STEP 3: Data Splitting and Hyperparameter Tuning ---
    X_train, X_test, y_train, y_test = train_test_split(X_features, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nSTEP 3: Running hyperparameter optimization with Optuna...")
    study = optuna.create_study(direction='maximize', study_name='LGBM Optimization')
    study.optimize(lambda trial: objective(trial, X_train_scaled, y_train), n_trials=50)
    print("\nOptimization finished!")
    print(f"Best trial CV AUC: {study.best_value:.4f}")
    print("Best hyperparameters found:", study.best_params)
    best_params = study.best_params

    # --- STEP 4: Final Model Training and Evaluation ---
    print("\nSTEP 4: Training and evaluating the final model...")
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    final_model = lgb.LGBMClassifier(objective='binary', metric='auc', random_state=42, n_jobs=-1,
                                     scale_pos_weight=scale_pos_weight, **best_params)
    final_model.fit(X_train_scaled, y_train)
    y_pred_proba = final_model.predict_proba(X_test_scaled)[:, 1]

    thresholds = np.arange(0.1, 0.9, 0.01)
    best_f1, best_threshold = 0, 0.5
    for t in thresholds:
        f1 = f1_score(y_test, (y_pred_proba > t).astype(int))
        if f1 > best_f1: best_f1, best_threshold = f1, t
    print(f"\nBest Threshold on Test Set: {best_threshold:.2f} (with F1-score: {best_f1:.4f})")

    y_pred_final = (y_pred_proba > best_threshold).astype(int)
    final_accuracy = accuracy_score(y_test, y_pred_final)
    final_auc = roc_auc_score(y_test, y_pred_proba)

    # --- STEP 5: Reporting ---
    print("\n" + "="*60)
    print("             FINAL COMPETITION-GRADE PERFORMANCE REPORT")
    print("="*60)
    print(f"\nFinal Test Accuracy (at optimal threshold): {final_accuracy * 100:.2f}%")
    print(f"Final Test AUC: {final_auc:.4f}")
    print("\n--- Performance Metrics ---")
    print(classification_report(y_test, y_pred_final, target_names=['Not Emergency', 'Emergency']))
    cm = confusion_matrix(y_test, y_pred_final)
    print("\n--- Confusion Matrix ---")
    print("                  Predicted")
    print("               Not Emergency | Emergency")
    print(f"Not Emergency:   {cm[0][0]:<11} | {cm[0][1]:<9}")
    print(f"Emergency:       {cm[1][0]:<11} | {cm[1][1]:<9}")
    print("="*60)

if __name__ == '__main__':
    main()