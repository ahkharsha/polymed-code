!pip install optuna

# =============================================================================
# IMPORTS AND SETUP
# =============================================================================
import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import requests
import io
import zipfile
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, f1_score, confusion_matrix,
    classification_report, accuracy_score, roc_curve, precision_recall_curve
)
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar

import lightgbm as lgb
import optuna

import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Set global constants for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("viridis")

# =============================================================================
# STEP 1: DATA DOWNLOADING AND PREPARATION
# =============================================================================
print("STEP 1: Downloading and preparing data...")
DATA_DIR = 'set-a'
os.makedirs(DATA_DIR, exist_ok=True)

# Download and unzip the dataset if it doesn't exist
zip_url = 'https://physionet.org/files/challenge-2012/1.0.0/set-a.zip'
unzip_check_path = os.path.join(DATA_DIR, 'set-a', '132539.txt') # A sample file to check if unzip is done

if not os.path.exists(unzip_check_path):
    with requests.get(zip_url, stream=True) as r:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        z.extractall(DATA_DIR)
    print("Download and unzip complete.")
else:
    print("Data already exists.")

# Download outcomes data
outcomes_url = 'https://physionet.org/files/challenge-2012/1.0.0/Outcomes-a.txt'
r = requests.get(outcomes_url)
outcomes = pd.read_csv(io.StringIO(r.text), on_bad_lines='skip', header=0)
outcomes.set_index('RecordID', inplace=True)

FILES_PATH = os.path.join(DATA_DIR, 'set-a')

# =============================================================================
# STEP 2.1: ADVANCED FEATURE ENGINEERING (Function Definition)
# =============================================================================

def create_exhaustive_features(patient_pivot, full_df, all_params):
    """
    Creates hundreds of features from a patient's time-series data,
    including stats across multiple time windows (6h, 12h, 24h, 48h)
    and trend slopes.
    """
    # Safely extract static info (Age, Gender, etc.)
    info = full_df[full_df['Time'] == -1]
    def safe_extract(parameter):
        value_series = info[info['Parameter'] == parameter]['Value']
        return value_series.iloc[0] if not value_series.empty else np.nan

    features = {
        'Age': safe_extract('Age'), 'Gender': safe_extract('Gender'),
        'Height': safe_extract('Height'), 'ICUType': safe_extract('ICUType'),
    }

    # Define time windows in minutes
    max_time = patient_pivot.index.max()
    windows = {
        '6h': max_time - 6*60,
        '12h': max_time - 12*60,
        '24h': max_time - 24*60,
        '48h': 0  # Full window from the start
    }

    # Loop through each parameter and each time window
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

                # Trend (slope of a linear fit)
                if len(window_series) > 1:
                    # x-values are the timestamps, y-values are the measurements
                    slope = np.polyfit(window_series.index, window_series.values, 1)[0]
                    features[f'{param}_{window_name}_slope'] = slope
                else:
                    features[f'{param}_{window_name}_slope'] = 0
            else:
                # If no data in the window, fill features with 0
                for stat in ['mean', 'std', 'min', 'max', 'slope']:
                    features[f'{param}_{window_name}_{stat}'] = 0

    return pd.Series(features)

# =============================================================================
# STEP 2.2: ADVANCED FEATURE ENGINEERING (Execution)
# =============================================================================
print("STEP 2: Engineering features with advanced logic (multi-window stats & slopes)...")

# First, discover all unique time-series parameters across all files
all_params = set()
all_files = [f for f in os.listdir(FILES_PATH) if f.endswith('.txt') and 'Outcomes' not in f]
for filename in tqdm(all_files, desc="Discovering Parameters"):
    filepath = os.path.join(FILES_PATH, filename)
    df = pd.read_csv(filepath)
    all_params.update(df['Parameter'].unique())

# Exclude static parameters from the time-series feature list
params_to_exclude = {'RecordID', 'Age', 'Gender', 'Height', 'ICUType'}
feature_params = sorted([p for p in all_params if p not in params_to_exclude])
print(f"\nFound {len(feature_params)} unique time-series parameters.")

# Now, build the advanced feature matrix for all patients
all_features_list = []
record_ids_in_order = []
for filename in tqdm(all_files, desc="Engineering Features"):
    record_id = int(filename.split('.')[0])
    record_ids_in_order.append(record_id)
    filepath = os.path.join(FILES_PATH, filename)

    full_df = pd.read_csv(filepath)
    ts_df = full_df[full_df['Time'] != -1]

    # Pivot the table to have time as index and parameters as columns
    patient_pivot = ts_df.pivot_table(index='Time', columns='Parameter', values='Value')

    # Ensure all possible parameters exist as columns (fill with NaN if not present)
    for param in feature_params:
        if param not in patient_pivot.columns:
            patient_pivot[param] = np.nan

    # Convert time from HH:MM to minutes from start
    time_in_minutes = pd.to_timedelta(patient_pivot.index + ':00').total_seconds() / 60
    patient_pivot.index = time_in_minutes

    # Create features using the advanced function
    patient_features = create_exhaustive_features(patient_pivot, full_df, feature_params)
    all_features_list.append(patient_features)

X = pd.DataFrame(all_features_list)
X.fillna(X.median(), inplace=True)
y = outcomes.loc[record_ids_in_order]['In-hospital_death']

print(f"\nCreated a new, more complex feature matrix of shape: {X.shape}")

# =============================================================================
# STEP 3: HYPERPARAMETER TUNING FOR LIGHTGBM (10-FOLD CV)
# =============================================================================
def objective(trial, X, y):
    params = {
        'objective': 'binary', 'metric': 'auc', 'boosting_type': 'gbdt',
        'n_estimators': trial.suggest_int('n_estimators', 200, 2000),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
        'max_depth': trial.suggest_int('max_depth', 5, 15),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'random_state': RANDOM_STATE, 'n_jobs': -1, 'verbose': -1,
    }

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = []

    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
        model = lgb.LGBMClassifier(**params, scale_pos_weight=scale_pos_weight)

        model.fit(X_train_scaled, y_train,
                  eval_set=[(X_val_scaled, y_val)],
                  eval_metric='auc',
                  callbacks=[lgb.early_stopping(50, verbose=False)])

        preds = model.predict_proba(X_val_scaled)[:, 1]
        cv_scores.append(roc_auc_score(y_val, preds))

    return np.mean(cv_scores)

print("STEP 3: Running hyperparameter optimization with Optuna (using 10-fold CV)...\n")
study = optuna.create_study(direction='maximize', study_name='LGBM_10Fold_Tune')
# For a quicker run, reduce n_trials (e.g., to 10). 50 is recommended for better results.
study.optimize(lambda trial: objective(trial, X, y), n_trials=50, show_progress_bar=True)

print("\nOptimization finished!")
print(f"Best trial CV AUC: {study.best_value:.4f}")
print("Best hyperparameters found:", study.best_params)
best_params = study.best_params

# =============================================================================
# STEP 4: FINAL MODEL EVALUATION (10-FOLD CV) FOR BOTH MODELS
# =============================================================================
print("\nSTEP 4: Running final model evaluation with 10-fold cross-validation for both models...")

RECALL_TARGET = 0.70

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

# --- Metrics storage for LightGBM ---
lgbm_metrics = {'acc': [], 'auc': [], 'prec': [], 'rec': [], 'f1': []}
lgbm_conf_matrices = []
lgbm_all_preds = []
lgbm_all_true = []


# --- Metrics storage for Logistic Regression ---
lr_metrics = {'acc': [], 'auc': [], 'prec': [], 'rec': [], 'f1': []}
lr_conf_matrices = []
lr_all_preds = []
lr_all_true = []


for fold, (train_idx, test_idx) in enumerate(tqdm(cv.split(X, y), total=10, desc="CV Folds")):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- FIX: Impute any NaNs created by the scaler before fitting models ---
    X_train_scaled = np.nan_to_num(X_train_scaled)
    X_test_scaled = np.nan_to_num(X_test_scaled)


    # --- LightGBM Model ---
    scale_pos_weight_lgbm = np.sum(y_train == 0) / np.sum(y_train == 1)
    lgbm_model = lgb.LGBMClassifier(objective='binary', metric='auc', random_state=RANDOM_STATE,
                                    n_jobs=-1, scale_pos_weight=scale_pos_weight_lgbm, **best_params)
    lgbm_model.fit(X_train_scaled, y_train)
    y_pred_proba_lgbm = lgbm_model.predict_proba(X_test_scaled)[:, 1]

    # Calibrate threshold for LGBM
    precision_vals, recall_vals, threshold_vals = precision_recall_curve(y_test, y_pred_proba_lgbm)
    valid_indices = np.where(recall_vals[:-1] >= RECALL_TARGET)[0]
    if len(valid_indices) > 0:
        best_precision_index = valid_indices[precision_vals[valid_indices].argmax()]
        best_threshold_lgbm = threshold_vals[best_precision_index]
    else:
        best_threshold_lgbm = 0.5  # Fallback

    y_pred_lgbm = (y_pred_proba_lgbm > best_threshold_lgbm).astype(int)
    lgbm_all_preds.extend(y_pred_lgbm)
    lgbm_all_true.extend(y_test)


    # --- Logistic Regression Model ---
    scale_pos_weight_lr = np.sum(y_train == 0) / np.sum(y_train == 1)
    lr_model = LogisticRegression(random_state=RANDOM_STATE, class_weight={0: 1, 1: scale_pos_weight_lr}, solver='liblinear')
    lr_model.fit(X_train_scaled, y_train)
    y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

    # Calibrate threshold for LR
    precision_vals_lr, recall_vals_lr, threshold_vals_lr = precision_recall_curve(y_test, y_pred_proba_lr)
    valid_indices_lr = np.where(recall_vals_lr[:-1] >= RECALL_TARGET)[0]
    if len(valid_indices_lr) > 0:
        best_precision_index_lr = valid_indices_lr[precision_vals_lr[valid_indices_lr].argmax()]
        best_threshold_lr = threshold_vals_lr[best_precision_index_lr]
    else:
        best_threshold_lr = 0.5 # Fallback

    y_pred_lr = (y_pred_proba_lr > best_threshold_lr).astype(int)
    lr_all_preds.extend(y_pred_lr)
    lr_all_true.extend(y_test)


    # --- Store Metrics for LGBM ---
    report_lgbm = classification_report(y_test, y_pred_lgbm, output_dict=True, zero_division=0)
    lgbm_metrics['acc'].append(accuracy_score(y_test, y_pred_lgbm))
    lgbm_metrics['auc'].append(roc_auc_score(y_test, y_pred_proba_lgbm))
    lgbm_metrics['prec'].append(report_lgbm.get('1', {}).get('precision', 0.0))
    lgbm_metrics['rec'].append(report_lgbm.get('1', {}).get('recall', 0.0))
    lgbm_metrics['f1'].append(report_lgbm.get('1', {}).get('f1-score', 0.0))
    lgbm_conf_matrices.append(confusion_matrix(y_test, y_pred_lgbm, labels=[0, 1]))

    # --- Store Metrics for LR ---
    report_lr = classification_report(y_test, y_pred_lr, output_dict=True, zero_division=0)
    lr_metrics['acc'].append(accuracy_score(y_test, y_pred_lr))
    lr_metrics['auc'].append(roc_auc_score(y_test, y_pred_proba_lr))
    lr_metrics['prec'].append(report_lr.get('1', {}).get('precision', 0.0))
    lr_metrics['rec'].append(report_lr.get('1', {}).get('recall', 0.0))
    lr_metrics['f1'].append(report_lr.get('1', {}).get('f1-score', 0.0))
    lr_conf_matrices.append(confusion_matrix(y_test, y_pred_lr, labels=[0, 1]))


print("\nFinal evaluation complete.")

# =============================================================================
# STEP 5.1: REPORTING AND STATISTICAL TESTS
# =============================================================================

# --- 1. Performance Reports ---
print("\n" + "="*80)
print("             LIGHTGBM (PROPOSED) PERFORMANCE REPORT (10-FOLD CV)")
print("="*80)
print(f"Mean Accuracy: {np.mean(lgbm_metrics['acc'])*100:.2f}% ± {np.std(lgbm_metrics['acc'])*100:.2f}%")
print(f"Mean AUC:      {np.mean(lgbm_metrics['auc']):.4f} ± {np.std(lgbm_metrics['auc']):.4f}")
print(f"Mean Precision (Emergency): {np.mean(lgbm_metrics['prec'])*100:.2f}% ± {np.std(lgbm_metrics['prec'])*100:.2f}%")
print(f"Mean Recall (Emergency):    {np.mean(lgbm_metrics['rec'])*100:.2f}% ± {np.std(lgbm_metrics['rec'])*100:.2f}%")
print(f"Mean F1-Score (Emergency):  {np.mean(lgbm_metrics['f1']):.4f} ± {np.std(lgbm_metrics['f1']):.4f}")
print("="*80)


print("\n" + "="*80)
print("         LOGISTIC REGRESSION (BASELINE) PERFORMANCE REPORT (10-FOLD CV)")
print("="*80)
print(f"Mean Accuracy: {np.mean(lr_metrics['acc'])*100:.2f}% ± {np.std(lr_metrics['acc'])*100:.2f}%")
print(f"Mean AUC:      {np.mean(lr_metrics['auc']):.4f} ± {np.std(lr_metrics['auc']):.4f}")
print(f"Mean Precision (Emergency): {np.mean(lr_metrics['prec'])*100:.2f}% ± {np.std(lr_metrics['prec'])*100:.2f}%")
print(f"Mean Recall (Emergency):    {np.mean(lr_metrics['rec'])*100:.2f}% ± {np.std(lr_metrics['rec'])*100:.2f}%")
print(f"Mean F1-Score (Emergency):  {np.mean(lr_metrics['f1']):.4f} ± {np.std(lr_metrics['f1']):.4f}")
print("="*80)


# --- 2. Statistical Tests ---
print("\n" + "="*80)
print("                       STATISTICAL SIGNIFICANCE TESTS")
print("="*80)

# Paired t-test on AUC scores
t_stat, p_t_test = stats.ttest_rel(lgbm_metrics['auc'], lr_metrics['auc'])
print(f"\n1. Paired t-test on AUC scores:")
print(f"   - T-statistic: {t_stat:.4f}")
print(f"   - P-value: {p_t_test:.4f}")
if p_t_test < 0.05:
    print("   - Conclusion: The difference in AUC scores is statistically significant.")
else:
    print("   - Conclusion: The difference in AUC scores is not statistically significant.")

# Wilcoxon signed-rank test on AUC scores
w_stat, p_wilcoxon = stats.wilcoxon(lgbm_metrics['auc'], lr_metrics['auc'])
print(f"\n2. Wilcoxon signed-rank test on AUC scores:")
print(f"   - W-statistic: {w_stat:.4f}")
print(f"   - P-value: {p_wilcoxon:.4f}")
if p_wilcoxon < 0.05:
    print("   - Conclusion: The difference in AUC scores is statistically significant.")
else:
    print("   - Conclusion: The difference in AUC scores is not statistically significant.")

# McNemar's Test on aggregated predictions
lgbm_correct = np.array(lgbm_all_preds) == np.array(lgbm_all_true)
lr_correct = np.array(lr_all_preds) == np.array(lr_all_true)

lgbm_win_lr_lose = np.sum(lgbm_correct & ~lr_correct)
lr_win_lgbm_lose = np.sum(lr_correct & ~lgbm_correct)

contingency_table = [[np.sum(lgbm_correct & lr_correct), lr_win_lgbm_lose],
                     [lgbm_win_lr_lose, np.sum(~lgbm_correct & ~lr_correct)]]

mcnemar_result = mcnemar(contingency_table, exact=True)
print(f"\n3. McNemar's test on classification errors (aggregated over 10 folds):")
print(f"   - Contingency Table (Correct/Incorrect):")
print(f"     LGBM Correct, LR Correct: {contingency_table[0][0]}")
print(f"     LGBM Wrong,   LR Correct: {contingency_table[0][1]} (LR wins)")
print(f"     LGBM Correct, LR Wrong:   {contingency_table[1][0]} (LGBM wins)")
print(f"     LGBM Wrong,   LR Wrong:   {contingency_table[1][1]}")
print(f"\n   - Statistic: {mcnemar_result.statistic:.4f}")
print(f"   - P-value: {mcnemar_result.pvalue:.4f}")
if mcnemar_result.pvalue < 0.05:
    print("   - Conclusion: There is a statistically significant difference in the errors made by the two models.")
else:
    print("   - Conclusion: There is no statistically significant difference in the errors made by the two models.")

print("="*80)

# Cell 9
# =============================================================================
# STEP 5.2: PLOTTING (Complete Model Comparison)
# =============================================================================

# --- 1. Aggregated Confusion Matrix for LightGBM ---
agg_cm_lgbm = np.sum(lgbm_conf_matrices, axis=0)
plt.figure(figsize=(8, 6))
sns.heatmap(agg_cm_lgbm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Emergency', 'Emergency'],
            yticklabels=['Not Emergency', 'Emergency'])
plt.title('LGBM Aggregated Confusion Matrix (from 10-Fold CV)', fontsize=16)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('Actual Label', fontsize=12)
plt.show()


# --- 2. Aggregated Confusion Matrix for Logistic Regression ---
agg_cm_lr = np.sum(lr_conf_matrices, axis=0)
plt.figure(figsize=(8, 6))
sns.heatmap(agg_cm_lr, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Not Emergency', 'Emergency'],
            yticklabels=['Not Emergency', 'Emergency'])
plt.title('LR Aggregated Confusion Matrix (from 10-Fold CV)', fontsize=16)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('Actual Label', fontsize=12)
plt.show()


# --- 3. Combined ROC Curve for visualization ---
plt.figure(figsize=(10, 8))
tprs_lgbm, tprs_lr = [], []
base_fpr = np.linspace(0, 1, 101)

cv_roc_data = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
for fold, (train_idx, test_idx) in enumerate(cv_roc_data.split(X, y)):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    scaler = StandardScaler().fit(X_train)
    X_train_scaled, X_test_scaled = scaler.transform(X_train), scaler.transform(X_test)

    # --- FIX: Impute any NaNs created by the scaler ---
    X_train_scaled = np.nan_to_num(X_train_scaled)
    X_test_scaled = np.nan_to_num(X_test_scaled)

    # LGBM Probas
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    lgbm_model = lgb.LGBMClassifier(**best_params, scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE).fit(X_train_scaled, y_train)
    y_pred_proba_lgbm_fold = lgbm_model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba_lgbm_fold)
    tpr = np.interp(base_fpr, fpr, tpr)
    tpr[0] = 0.0
    tprs_lgbm.append(tpr)

    # LR Probas
    lr_model = LogisticRegression(random_state=RANDOM_STATE, class_weight={0: 1, 1: scale_pos_weight}, solver='liblinear').fit(X_train_scaled, y_train)
    y_pred_proba_lr_fold = lr_model.predict_proba(X_test_scaled)[:, 1]
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr_fold)
    tpr_lr = np.interp(base_fpr, fpr_lr, tpr_lr)
    tpr_lr[0] = 0.0
    tprs_lr.append(tpr_lr)

mean_tprs_lgbm = np.mean(tprs_lgbm, axis=0)
mean_tprs_lgbm[-1] = 1.0
mean_auc_lgbm = np.mean(lgbm_metrics['auc'])
std_auc_lgbm = np.std(lgbm_metrics['auc'])

mean_tprs_lr = np.mean(tprs_lr, axis=0)
mean_tprs_lr[-1] = 1.0
mean_auc_lr = np.mean(lr_metrics['auc'])
std_auc_lr = np.std(lr_metrics['auc'])

plt.plot(base_fpr, mean_tprs_lgbm, 'b-', label=f"Mean ROC (LGBM) = {mean_auc_lgbm:.4f} ± {std_auc_lgbm:.4f}", lw=2)
plt.plot(base_fpr, mean_tprs_lr, 'g-', label=f"Mean ROC (LR) = {mean_auc_lr:.4f} ± {std_auc_lr:.4f}", lw=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlim([-0.01, 1.01])
plt.ylim([-0.01, 1.01])
plt.ylabel('True Positive Rate', fontsize=12)
plt.xlabel('False Positive Rate', fontsize=12)
plt.title('ROC Curve Comparison (Averaged over 10 Folds)', fontsize=16)
plt.legend(loc='lower right')
plt.show()


# --- 4. AUC Score Distribution Box Plot (Comparison) ---
# Create a DataFrame for plotting
auc_df = pd.DataFrame({
    'LGBM': lgbm_metrics['auc'],
    'Logistic Regression': lr_metrics['auc']
})

plt.figure(figsize=(8, 6))
sns.boxplot(data=auc_df, palette=['lightblue', 'lightgreen'])
plt.title('Comparison of AUC Score Distributions (10-Fold CV)', fontsize=16)
plt.ylabel('Area Under the Curve (AUC)', fontsize=12)
plt.ylim(0.7, 0.95)
plt.show()


# --- 5. Precision-Recall Curve (Comparison) ---
plt.figure(figsize=(10, 8))
base_recall = np.linspace(0, 1, 101)

# Collect P-R data for both models
precisions_lgbm, precisions_lr = [], []

cv_pr_data = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
for fold, (train_idx, test_idx) in enumerate(cv_pr_data.split(X, y)):
    # Data prep
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    scaler = StandardScaler().fit(X_train)
    X_train_scaled, X_test_scaled = scaler.transform(X_train), scaler.transform(X_test)

    # --- FIX: Impute any NaNs created by the scaler ---
    X_train_scaled = np.nan_to_num(X_train_scaled)
    X_test_scaled = np.nan_to_num(X_test_scaled)
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)

    # LGBM
    lgbm_model = lgb.LGBMClassifier(**best_params, scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE).fit(X_train_scaled, y_train)
    y_pred_proba_lgbm = lgbm_model.predict_proba(X_test_scaled)[:, 1]
    p_lgbm, r_lgbm, _ = precision_recall_curve(y_test, y_pred_proba_lgbm)
    precisions_lgbm.append(np.interp(base_recall, r_lgbm[::-1], p_lgbm[::-1]))

    # Logistic Regression
    lr_model = LogisticRegression(random_state=RANDOM_STATE, class_weight={0: 1, 1: scale_pos_weight}, solver='liblinear').fit(X_train_scaled, y_train)
    y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
    p_lr, r_lr, _ = precision_recall_curve(y_test, y_pred_proba_lr)
    precisions_lr.append(np.interp(base_recall, r_lr[::-1], p_lr[::-1]))

# Plotting
mean_precisions_lgbm = np.mean(precisions_lgbm, axis=0)
mean_precisions_lr = np.mean(precisions_lr, axis=0)

plt.plot(base_recall, mean_precisions_lgbm, 'b-', label='Mean P-R Curve (LGBM)', lw=2)
plt.plot(base_recall, mean_precisions_lr, 'g-', label='Mean P-R Curve (LR)', lw=2)

no_skill = len(y[y==1]) / len(y)
plt.plot([0, 1], [no_skill, no_skill], 'k--', label='No-Skill Classifier')

plt.xlim([-0.01, 1.01])
plt.ylim([-0.01, 1.01])
plt.xlabel('Recall (Sensitivity)', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve Comparison (Averaged over 10 Folds)', fontsize=16)
plt.legend(loc='best')
plt.show()

# =============================================================================
# STEP 5.2: PLOTTING (Complete Model Comparison)
# =============================================================================

# --- 1. Aggregated Confusion Matrix for LightGBM ---
agg_cm_lgbm = np.sum(lgbm_conf_matrices, axis=0)
plt.figure(figsize=(8, 6))
sns.heatmap(agg_cm_lgbm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Emergency', 'Emergency'],
            yticklabels=['Not Emergency', 'Emergency'])
plt.title('LGBM Aggregated Confusion Matrix (from 10-Fold CV)', fontsize=16)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('Actual Label', fontsize=12)
plt.show()


# --- 2. Aggregated Confusion Matrix for Logistic Regression ---
agg_cm_lr = np.sum(lr_conf_matrices, axis=0)
plt.figure(figsize=(8, 6))
sns.heatmap(agg_cm_lr, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Not Emergency', 'Emergency'],
            yticklabels=['Not Emergency', 'Emergency'])
plt.title('LR Aggregated Confusion Matrix (from 10-Fold CV)', fontsize=16)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('Actual Label', fontsize=12)
plt.show()


# --- 3. Combined ROC Curve for visualization ---
plt.figure(figsize=(10, 8))
tprs_lgbm, tprs_lr = [], []
base_fpr = np.linspace(0, 1, 101)

cv_roc_data = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
for fold, (train_idx, test_idx) in enumerate(cv_roc_data.split(X, y)):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    scaler = StandardScaler().fit(X_train)
    X_train_scaled, X_test_scaled = scaler.transform(X_train), scaler.transform(X_test)

    # --- FIX: Impute any NaNs created by the scaler ---
    X_train_scaled = np.nan_to_num(X_train_scaled)
    X_test_scaled = np.nan_to_num(X_test_scaled)

    # LGBM Probas
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    lgbm_model = lgb.LGBMClassifier(**best_params, scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE).fit(X_train_scaled, y_train)
    y_pred_proba_lgbm_fold = lgbm_model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba_lgbm_fold)
    tpr = np.interp(base_fpr, fpr, tpr)
    tpr[0] = 0.0
    tprs_lgbm.append(tpr)

    # LR Probas
    lr_model = LogisticRegression(random_state=RANDOM_STATE, class_weight={0: 1, 1: scale_pos_weight}, solver='liblinear').fit(X_train_scaled, y_train)
    y_pred_proba_lr_fold = lr_model.predict_proba(X_test_scaled)[:, 1]
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr_fold)
    tpr_lr = np.interp(base_fpr, fpr_lr, tpr_lr)
    tpr_lr[0] = 0.0
    tprs_lr.append(tpr_lr)

mean_tprs_lgbm = np.mean(tprs_lgbm, axis=0)
mean_tprs_lgbm[-1] = 1.0
mean_auc_lgbm = np.mean(lgbm_metrics['auc'])
std_auc_lgbm = np.std(lgbm_metrics['auc'])

mean_tprs_lr = np.mean(tprs_lr, axis=0)
mean_tprs_lr[-1] = 1.0
mean_auc_lr = np.mean(lr_metrics['auc'])
std_auc_lr = np.std(lr_metrics['auc'])

plt.plot(base_fpr, mean_tprs_lgbm, 'b-', label=f"Mean ROC (LGBM) = {mean_auc_lgbm:.4f} ± {std_auc_lgbm:.4f}", lw=2)
plt.plot(base_fpr, mean_tprs_lr, 'g-', label=f"Mean ROC (LR) = {mean_auc_lr:.4f} ± {std_auc_lr:.4f}", lw=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlim([-0.01, 1.01])
plt.ylim([-0.01, 1.01])
plt.ylabel('True Positive Rate', fontsize=12)
plt.xlabel('False Positive Rate', fontsize=12)
plt.title('ROC Curve Comparison (Averaged over 10 Folds)', fontsize=16)
plt.legend(loc='lower right')
plt.show()


# --- 4. AUC Score Distribution Box Plot (Comparison) ---
# Create a DataFrame for plotting
auc_df = pd.DataFrame({
    'LGBM': lgbm_metrics['auc'],
    'Logistic Regression': lr_metrics['auc']
})

plt.figure(figsize=(8, 6))
sns.boxplot(data=auc_df, palette=['lightblue', 'lightgreen'])
plt.title('Comparison of AUC Score Distributions (10-Fold CV)', fontsize=16)
plt.ylabel('Area Under the Curve (AUC)', fontsize=12)
plt.ylim(0.7, 0.95)
plt.show()


# --- 5. Precision-Recall Curve (Comparison) ---
plt.figure(figsize=(10, 8))
base_recall = np.linspace(0, 1, 101)

# Collect P-R data for both models
precisions_lgbm, precisions_lr = [], []

cv_pr_data = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
for fold, (train_idx, test_idx) in enumerate(cv_pr_data.split(X, y)):
    # Data prep
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    scaler = StandardScaler().fit(X_train)
    X_train_scaled, X_test_scaled = scaler.transform(X_train), scaler.transform(X_test)

    # --- FIX: Impute any NaNs created by the scaler ---
    X_train_scaled = np.nan_to_num(X_train_scaled)
    X_test_scaled = np.nan_to_num(X_test_scaled)

    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)

    # LGBM
    lgbm_model = lgb.LGBMClassifier(**best_params, scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE).fit(X_train_scaled, y_train)
    y_pred_proba_lgbm = lgbm_model.predict_proba(X_test_scaled)[:, 1]
    p_lgbm, r_lgbm, _ = precision_recall_curve(y_test, y_pred_proba_lgbm)
    precisions_lgbm.append(np.interp(base_recall, r_lgbm[::-1], p_lgbm[::-1]))

    # Logistic Regression
    lr_model = LogisticRegression(random_state=RANDOM_STATE, class_weight={0: 1, 1: scale_pos_weight}, solver='liblinear').fit(X_train_scaled, y_train)
    y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
    p_lr, r_lr, _ = precision_recall_curve(y_test, y_pred_proba_lr)
    precisions_lr.append(np.interp(base_recall, r_lr[::-1], p_lr[::-1]))

# Plotting
mean_precisions_lgbm = np.mean(precisions_lgbm, axis=0)
mean_precisions_lr = np.mean(precisions_lr, axis=0)

plt.plot(base_recall, mean_precisions_lgbm, 'b-', label='Mean P-R Curve (LGBM)', lw=2)
plt.plot(base_recall, mean_precisions_lr, 'g-', label='Mean P-R Curve (LR)', lw=2)

no_skill = len(y[y==1]) / len(y)
plt.plot([0, 1], [no_skill, no_skill], 'k--', label='No-Skill Classifier')

plt.xlim([-0.01, 1.01])
plt.ylim([-0.01, 1.01])
plt.xlabel('Recall (Sensitivity)', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve Comparison (Averaged over 10 Folds)', fontsize=16)
plt.legend(loc='best')
plt.show()

# Cell 11
# =============================================================================
# 1. Aggregated Confusion Matrix (LGBM)
# =============================================================================
agg_cm_lgbm = np.sum(lgbm_conf_matrices, axis=0)
plt.figure(figsize=(8, 6))
sns.set_style("whitegrid")
sns.heatmap(agg_cm_lgbm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Emergency', 'Emergency'],
            yticklabels=['Not Emergency', 'Emergency'])
plt.title('Aggregated Confusion Matrix for LGBM (10-Fold CV)', fontsize=15)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('Actual Label', fontsize=12)
plt.show()


# =============================================================================
# 2. Averaged ROC Curve (LGBM)
# =============================================================================
tprs_lgbm = []
base_fpr = np.linspace(0, 1, 101)
plt.figure(figsize=(10, 8))
sns.set_style("whitegrid")

cv_roc_data = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
for fold, (train_idx, test_idx) in enumerate(cv_roc_data.split(X, y)):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    scaler = StandardScaler().fit(X_train)
    X_train_scaled, X_test_scaled = scaler.transform(X_train), scaler.transform(X_test)
    X_train_scaled = np.nan_to_num(X_train_scaled)
    X_test_scaled = np.nan_to_num(X_test_scaled)

    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    model = lgb.LGBMClassifier(**best_params, scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE).fit(X_train_scaled, y_train)
    y_pred_proba_fold = model.predict_proba(X_test_scaled)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_pred_proba_fold)
    plt.plot(fpr, tpr, 'b', alpha=0.15)
    tpr = np.interp(base_fpr, fpr, tpr)
    tpr[0] = 0.0
    tprs_lgbm.append(tpr)

mean_tprs_lgbm = np.mean(tprs_lgbm, axis=0)
mean_tprs_lgbm[-1] = 1.0
mean_auc_lgbm = np.mean(lgbm_metrics['auc'])
std_auc_lgbm = np.std(lgbm_metrics['auc'])

plt.plot(base_fpr, mean_tprs_lgbm, 'b-', label=f'Mean ROC (AUC = {mean_auc_lgbm:.4f} ± {std_auc_lgbm:.4f})', lw=2.5)
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlim([-0.01, 1.01])
plt.ylim([-0.01, 1.01])
plt.ylabel('True Positive Rate', fontsize=12)
plt.xlabel('False Positive Rate', fontsize=12)
plt.title('Receiver Operating Characteristic (ROC) Curve for LGBM (Averaged over 10 Folds)', fontsize=15)
plt.legend(loc='lower right')
plt.show()


# =============================================================================
# 3. AUC Score Distribution Box Plot (LGBM)
# =============================================================================
plt.figure(figsize=(8, 6))
sns.set_style("whitegrid")
sns.boxplot(y=lgbm_metrics['auc'], color='lightblue')
sns.stripplot(y=lgbm_metrics['auc'], color='darkblue', jitter=0.1, size=8)
plt.title('Distribution of LGBM AUC Scores from 10-Fold CV', fontsize=15)
plt.ylabel('Area Under the Curve (AUC)', fontsize=12)
plt.ylim(0.8, 0.95)
stats_text = f"Mean AUC: {mean_auc_lgbm:.4f}\nStd. Dev.: {std_auc_lgbm:.4f}"
props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
plt.gca().text(0.05, 0.95, stats_text, transform=plt.gca().transAxes, fontsize=12,
               verticalalignment='top', bbox=props)
plt.show()


# =============================================================================
# 4. Mean Precision-Recall Curve (LGBM)
# =============================================================================
precisions_interp = []
base_recall = np.linspace(0, 1, 101)
plt.figure(figsize=(10, 8))
sns.set_style("whitegrid")

cv_pr_data = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
for fold, (train_idx, test_idx) in enumerate(cv_pr_data.split(X, y)):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    scaler = StandardScaler().fit(X_train)
    X_train_scaled, X_test_scaled = scaler.transform(X_train), scaler.transform(X_test)
    X_train_scaled = np.nan_to_num(X_train_scaled)
    X_test_scaled = np.nan_to_num(X_test_scaled)

    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    model = lgb.LGBMClassifier(**best_params, scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE).fit(X_train_scaled, y_train)
    y_pred_proba_fold = model.predict_proba(X_test_scaled)[:, 1]

    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba_fold)
    plt.plot(recall_vals, precision_vals, 'b', alpha=0.15)

    precision_interp = np.interp(base_recall, recall_vals[::-1], precision_vals[::-1])
    precisions_interp.append(precision_interp)

mean_precisions = np.mean(precisions_interp, axis=0)
plt.plot(base_recall, mean_precisions, 'b-', label='Mean Precision-Recall Curve', lw=2.5)

no_skill = len(y[y==1]) / len(y)
plt.plot([0, 1], [no_skill, no_skill], 'k--', label='No-Skill Classifier')

plt.xlim([-0.01, 1.01])
plt.ylim([-0.01, 1.01])
plt.xlabel('Recall (Sensitivity)', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve for LGBM (Averaged over 10 Folds)', fontsize=15)
plt.legend(loc='best')
plt.show()
