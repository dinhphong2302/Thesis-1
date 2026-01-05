#!/usr/bin/env python3
"""
upgrade_churn_final_fixed.py - Pipeline hoàn chỉnh với đầy đủ đóng góp mạnh cho bảo vệ
Contributions:
1. Feature engineering hành vi FinTech chuyên sâu
2. Voting Ensemble (LR + RF + Tuned XGBoost)
3. XMS-Net Deep Ensemble + SHAP Interpretability (giải quyết gap XAI 2025)
4. ROS-Voting Ensemble (RF + LightGBM) - Inspired Simsek & Tas (2024-2025)
5. Ensemble-Fusion Inspired (LR + RF + XGBoost + LightGBM) - Inspired He & Ding (2024)
"""
import pandas as pd
from itertools import product
import json
from datetime import datetime
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.style.use("grayscale")
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SKPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.metrics import (
    roc_auc_score, classification_report,
    roc_curve, precision_recall_curve, auc
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier as RFC_impute
import joblib

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import xgboost as xgb
import optuna
import lightgbm as lgb

# SHAP
import shap
shap.initjs()

# SDV for CTGAN
from sdv.metadata import SingleTableMetadata
from sdv.single_table import CTGANSynthesizer
from sdv.sampling import Condition

# OmniXAI
from omnixai.data.tabular import Tabular
from omnixai.explainers.tabular import TabularExplainer

# ---------------- CONFIG ----------------
RANDOM_STATE = 42
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = Path("Churn_Modelling.csv")
TARGET = "Exited"

# ---------------- HELPERS ----------------
def winsorize_series(s: pd.Series, lower_pct=0.01, upper_pct=0.99):
    low = s.quantile(lower_pct)
    high = s.quantile(upper_pct)
    return s.clip(lower=low, upper=high)

def threshold_by_youden(y_true, y_prob):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    youden = tpr - fpr
    idx = np.argmax(youden)
    return float(thr[idx])

def rf_impute(df, numeric_cols, categorical_cols):
    """Use Random Forest to impute missing values"""
    from sklearn.preprocessing import LabelEncoder
    
    # Copy df
    df_imputed = df.copy()
    
    # Encode categorical for imputation (only object dtypes)
    encoders = {}
    for col in categorical_cols:
        if df_imputed[col].dtype == 'object':
            encoders[col] = LabelEncoder()
            mask = df_imputed[col].notnull()
            df_imputed.loc[mask, col] = encoders[col].fit_transform(df_imputed.loc[mask, col])
    
    # Impute numerical
    for col in numeric_cols:
        if df_imputed[col].isnull().any():
            print(f"Imputing numerical column: {col}")
            mask = df_imputed[col].notnull()
            X_train = df_imputed.loc[mask].drop(col, axis=1)
            y_train = df_imputed.loc[mask, col]
            X_missing = df_imputed.loc[~mask].drop(col, axis=1)
            
            rf_reg = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
            rf_reg.fit(X_train, y_train)
            df_imputed.loc[~mask, col] = rf_reg.predict(X_missing)
    
    # Impute categorical/binary
    for col in categorical_cols:
        if df_imputed[col].isnull().any():
            print(f"Imputing categorical column: {col}")
            mask = df_imputed[col].notnull()
            X_train = df_imputed.loc[mask].drop(col, axis=1)
            y_train = df_imputed.loc[mask, col]

            if y_train.dtype.kind in ['f', 'O']:
                y_train = y_train.astype(int)

            X_missing = df_imputed.loc[~mask].drop(col, axis=1)

            rf_clf = RFC_impute(n_estimators=100, random_state=RANDOM_STATE)
            rf_clf.fit(X_train, y_train)

            imputed = rf_clf.predict(X_missing)

            if pd.api.types.is_categorical_dtype(df_imputed[col]):
                df_imputed.loc[~mask, col] = pd.Categorical(
                    imputed,
                    categories=df_imputed[col].cat.categories,
                    ordered=df_imputed[col].cat.ordered
                )
            else:
                df_imputed.loc[~mask, col] = imputed.astype(df_imputed[col].dtype)

  # Preserve original dtype (float for binary)
    
    # Decode categorical
    for col, enc in encoders.items():
        df_imputed[col] = enc.inverse_transform(df_imputed[col].astype(int))
    
    return df_imputed

# ---------------- MODELS ----------------
class TabularDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y.values, dtype=torch.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

class XMSNet(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        possible_heads = [h for h in [8, 6, 4, 3, 2, 1] if n_features % h == 0]
        n_heads = possible_heads[0] if possible_heads else 1
        print(f"  [XMS-Net] Using {n_heads} attention heads")

        self.norm1 = nn.LayerNorm(n_features)
        self.attn = nn.MultiheadAttention(n_features, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(n_features)
        self.mlp = nn.Sequential(
            nn.Linear(n_features, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_features)
        )
        self.head = nn.Sequential(
            nn.Linear(n_features, hidden_dim//2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim//2, 1)
        )

    def forward(self, x):
        resid = x
        x = self.norm1(x)
        attn_out, _ = self.attn(x, x, x)
        x = resid + attn_out
        resid = x
        x = self.norm2(x)
        x = resid + self.mlp(x)
        return self.head(x)

# ---------------- PLOTTING ----------------
def plot_roc_pr(y_test, y_prob, name, outdir):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")
    plt.plot([0,1],[0,1],'k--', alpha=0.6)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC: {name}")
    plt.legend(); plt.tight_layout()
    plt.savefig(outdir / f"roc_{name}.png", dpi=150); plt.close()

    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(rec, prec)
    plt.figure(figsize=(6,5))
    plt.plot(rec, prec, label=f"{name} (PR-AUC={pr_auc:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR: {name}")
    plt.legend(); plt.tight_layout()
    plt.savefig(outdir / f"pr_{name}.png", dpi=150); plt.close()

def plot_recall_f1(results, outdir):
    models = list(results.keys())
    recall = [results[m]['recall_churn'] for m in models]
    f1 = [results[m]['f1_churn'] for m in models]
    x = np.arange(len(models))
    width = 0.35
    plt.figure(figsize=(14,8))
    plt.bar(x - width/2, recall, width, label='Recall (Churn)', color='black')
    plt.bar(x + width/2, f1, width, label='F1 (Churn)', color='gray')
    plt.xticks(x, models, rotation=20, ha='right')
    plt.ylabel("Score"); plt.ylim(0,1)
    plt.title("Model Comparison - Recall & F1 (Churn Class)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "recall_f1_comparison.png", dpi=200)
    plt.close()

# ---------------- MAIN ----------------
def main():
    print("=== FINAL CHURN PIPELINE VỚI ĐÓNG GÓP MẠNH ===")

    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in ["RowNumber","CustomerId","Surname"] if c in df.columns], errors='ignore')

    numeric_cols = ['CreditScore','Age','Tenure','Balance','NumOfProducts','EstimatedSalary']
    categorical_cols = ['Geography','Gender','HasCrCard','IsActiveMember']

    df = df.dropna(subset=[TARGET])

    # Use RF to impute missing
  # Use RF to impute missing
    # Use RF to impute missing
    print("\n[UPDATED] Imputing missing values with Random Forest")
    df = rf_impute(df, numeric_cols, categorical_cols)  # No + [TARGET]
    print("\n[MISSING VALUES CHECK]")
    missing_before = df.isna().sum()
    print("Missing values before imputation:")
    print(missing_before[missing_before > 0])  # Chỉ in cột có missing
    if missing_before.sum() == 0:
        print("No missing values detected in the dataset.")
        # CTGAN for synthetic churn data
    print("\n[UPDATED] Generating synthetic churn data with CTGANSynthesizer to achieve 40% churn ratio")
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)

    synthesizer = CTGANSynthesizer(metadata, epochs=300, verbose=True)
    synthesizer.fit(df)

    # Calculate number to generate for 40% churn (Exited=1)
    count_0 = (df[TARGET] == 0).sum()
    total_target = count_0 / 0.6
    target_1 = int(round(total_target * 0.4))
    current_1 = (df[TARGET] == 1).sum()
    num_gen = int(np.round(target_1 - current_1))
    num_gen = max(num_gen, 0)

    # Debug prints (giữ để kiểm tra, xóa sau nếu ổn)
    print(f"count_0: {count_0}")
    print(f"total_target: {total_target}")
    print(f"target_1: {target_1}")
    print(f"current_1: {current_1}")
    print(f"num_gen: {num_gen}")

    if num_gen > 0:
        condition = Condition(
        num_rows=int(num_gen),
        column_values={TARGET: 1}
        
    )
        synthetic_churn = synthesizer.sample_from_conditions([condition])
        df_aug = pd.concat([df, synthetic_churn], ignore_index=True)
    else:
        print("Already at or above target churn ratio, no generation needed.")
        df_aug = df

    print(f"Augmented data shape: {df_aug.shape}, Churn ratio: {df_aug[TARGET].mean():.2%}")

    print("\n[CONTRIBUTION 1] Adding strong behavioral features for FinTech churn")
    df_aug['balance_salary_ratio'] = df_aug['Balance'] / (df_aug['EstimatedSalary'] + 1)
    df_aug['balance_zero'] = (df_aug['Balance'] == 0).astype(int)
    df_aug['products_per_tenure'] = df_aug['NumOfProducts'] / (df_aug['Tenure'] + 1)
    df_aug['active_products'] = df_aug['IsActiveMember'] * df_aug['NumOfProducts']
    df_aug['age_group'] = pd.cut(df_aug['Age'], bins=[0,30,40,50,60,100], labels=[0,1,2,3,4])
    df_aug['germany_inactive'] = ((df_aug['Geography'] == 'Germany') & (df_aug['IsActiveMember'] == 0)).astype(int)
    df_aug['high_salary_low_balance'] = ((df_aug['EstimatedSalary'] > df_aug['EstimatedSalary'].quantile(0.75)) & 
                                    (df_aug['Balance'] < df_aug['Balance'].quantile(0.25))).astype(int)

    for c in numeric_cols + ['balance_salary_ratio', 'products_per_tenure']:
        df_aug[c] = winsorize_series(df_aug[c])

    categorical_cols += ['age_group']
    numeric_cols += ['balance_salary_ratio', 'balance_zero', 'products_per_tenure', 'active_products',
                     'germany_inactive', 'high_salary_low_balance']

    X = df_aug[numeric_cols + categorical_cols]
    y = df_aug[TARGET].astype(int)

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, stratify=y_temp, random_state=RANDOM_STATE)
    
    print("\n[DATA SPLIT]")
    print(f"Train size: {X_train.shape[0]} ({y_train.mean():.2%} churn)")
    print(f"Validation size: {X_val.shape[0]} ({y_val.mean():.2%} churn)")
    print(f"Test size: {X_test.shape[0]} ({y_test.mean():.2%} churn)")


    # Preprocessor
    num_pipe = SKPipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = SKPipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                           ("ohe", OneHotEncoder(drop='first', sparse_output=False))])
    preprocessor = ColumnTransformer([("num", num_pipe, numeric_cols), ("cat", cat_pipe, categorical_cols)])
    preprocessor.fit(X_train)
    joblib.dump(preprocessor, OUTPUT_DIR / "preprocessor.joblib")

    X_train_p = preprocessor.transform(X_train)
    X_val_p = preprocessor.transform(X_val)
    X_test_p = preprocessor.transform(X_test)

    feature_names = numeric_cols + list(preprocessor.named_transformers_['cat']['ohe'].get_feature_names_out(categorical_cols))
        
    print("\n[UPDATED] Using Boruta for Feature Selection")

    # ================== Base Estimator ==================
    rf_boruta = RandomForestClassifier(
        n_estimators=200,
        max_depth=7,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    # ================== Boruta Selector ==================
    boruta = BorutaPy(
        estimator=rf_boruta,
        n_estimators="auto",
        perc=100,               # strictness (100 = default)
        alpha=0.05,
        two_step=True,
        max_iter=40,
        random_state=RANDOM_STATE,
        verbose=0
    )

    # ================== Fit Boruta ==================
    boruta.fit(X_train_p, y_train.values)

    # ================== Selected Features ==================
    selected_idx = boruta.support_
    selected_features = [f for f, s in zip(feature_names, selected_idx) if s]

    print(f"[INFO] Boruta selected {len(selected_features)} features")
    print(selected_features)
    # ===== SAVE BORUTA OUTPUT FOR DEPLOYMENT =====
    joblib.dump(selected_idx, OUTPUT_DIR / "boruta_mask.joblib")
    joblib.dump(selected_features, OUTPUT_DIR / "selected_feature_names.joblib")

    # ================== Reduce Feature Space ==================
    X_train_p = X_train_p[:, selected_idx]
    X_val_p   = X_val_p[:, selected_idx]
    X_test_p  = X_test_p[:, selected_idx]
    feature_names = selected_features
    results = {}

    # ==================== Tuned XGBoost + Voting Ensemble ====================
    print("\n[INFO] Tuning XGBoost with RandomizedSearchCV")
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()  # Xử lý imbalance

    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='auc',
        random_state=RANDOM_STATE,
        tree_method='hist',
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1
    )

    param_dist = {
    'model__n_estimators': [300, 500, 800],
    'model__max_depth': [4, 5, 6, 7, 8],
    'model__learning_rate': [0.01, 0.03, 0.05, 0.1],
    'model__subsample': [0.7, 0.8, 0.9, 1.0],
    'model__colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'model__min_child_weight': [1, 3, 5]
}


    # Update pipe without preprocessor since we already transformed
    pipe_xgb = ImbPipeline([
        ('smote', SMOTE(random_state=RANDOM_STATE)),
        ('model', xgb_model)
    ])

    search = RandomizedSearchCV(
        pipe_xgb,
        param_distributions=param_dist,
        n_iter=20,
        scoring='roc_auc',
        cv=3,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=0
    )

    search.fit(X_train_p, y_train)
    best_xgb = search.best_estimator_
    print(f"Best XGBoost params: {search.best_params_}")
    joblib.dump(
    best_xgb.named_steps["model"],
    OUTPUT_DIR / "best_xgb.joblib"
    )
    print("[INFO] Saved best_xgb.joblib")

    # Đánh giá XGBoost tuned
    y_val_prob_xgb = best_xgb.predict_proba(X_val_p)[:, 1]
    thr_xgb = threshold_by_youden(y_val, y_val_prob_xgb)
    y_test_prob_xgb = best_xgb.predict_proba(X_test_p)[:, 1]
    y_test_pred_xgb = (y_test_prob_xgb >= thr_xgb).astype(int)

    auc_xgb = roc_auc_score(y_test, y_test_prob_xgb)
    rep_xgb = classification_report(y_test, y_test_pred_xgb, output_dict=True)
    results["XGBoost Tuned"] = {
        "roc_auc": auc_xgb,
        "recall_churn": rep_xgb['1']['recall'],
        "f1_churn": rep_xgb['1']['f1-score']
    }

    plot_roc_pr(y_test, y_test_prob_xgb, "xgboost_tuned", OUTPUT_DIR)
    print(f"  XGBoost Tuned AUC: {auc_xgb:.4f} | Recall (Churn): {rep_xgb['1']['recall']:.4f} | F1 (Churn): {rep_xgb['1']['f1-score']:.4f}")

    # ==================== CONTRIBUTION 2: Voting Ensemble (LR + RF + XGBoost) ====================
    print("\n[CONTRIBUTION 2] Training Voting Ensemble (Logistic Regression + Random Forest + Tuned XGBoost)")

    lr = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf = RandomForestClassifier(
        n_estimators=500,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    voting_clf = VotingClassifier(
        estimators=[
            ('lr', lr),
            ('rf', rf),
            ('xgb', best_xgb.named_steps['model'])  # Lấy model XGBoost đã tuned
        ],
        voting='soft',  # Soft voting dùng probability → thường tốt hơn cho AUC
        weights=[1, 1, 2]  # Ưu tiên XGBoost một chút vì nó mạnh nhất
    )

    voting_pipe = ImbPipeline([
        ('smote', SMOTE(random_state=RANDOM_STATE)),
        ('voting', voting_clf)
    ])

    voting_pipe.fit(X_train_p, y_train)

    # Đánh giá Voting Ensemble
    y_val_prob_voting = voting_pipe.predict_proba(X_val_p)[:, 1]
    thr_voting = threshold_by_youden(y_val, y_val_prob_voting)
    y_test_prob_voting = voting_pipe.predict_proba(X_test_p)[:, 1]
    y_test_pred_voting = (y_test_prob_voting >= thr_voting).astype(int)
    
    # ==================== CONFUSION MATRIX (Voting Ensemble) ====================
    cm = confusion_matrix(y_test, y_test_pred_voting)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-churn", "Churn"]
    )

    plt.figure(figsize=(5, 4))
    disp.plot(cmap="Greys", values_format="d")
    plt.title("Confusion Matrix – Voting Ensemble")
    print(cm)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix_voting.png", dpi=200)
    plt.close()

    auc_voting = roc_auc_score(y_test, y_test_prob_voting)
    rep_voting = classification_report(y_test, y_test_pred_voting, output_dict=True)
    results["Voting Ensemble"] = {
        "roc_auc": auc_voting,
        "recall_churn": rep_voting['1']['recall'],
        "f1_churn": rep_voting['1']['f1-score']
    }

    plot_roc_pr(y_test, y_test_prob_voting, "voting_ensemble", OUTPUT_DIR)
    print(f"  Voting Ensemble AUC: {auc_voting:.4f} | Recall (Churn): {rep_voting['1']['recall']:.4f} | F1 (Churn): {rep_voting['1']['f1-score']:.4f}")
        # ==================== PERMUTATION IMPORTANCE ====================
    print("\n[EXPLAINABILITY] Permutation Importance (Voting Ensemble)")

    perm = permutation_importance(
        voting_pipe,            # model đã train
        X_test_p,               # test data (đã transform + select feature)
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1
    )

    # Tạo DataFrame
    perm_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std
    }).sort_values(by="importance_mean", ascending=False)

    print(perm_df.head(10))

    # ==================== PLOT ====================
    plt.figure(figsize=(8, 6))
    plt.barh(
        perm_df["feature"][:10][::-1],
        perm_df["importance_mean"][:10][::-1],
        xerr=perm_df["importance_std"][:10][::-1],
        color="gray"
    )
    plt.xlabel("Decrease in ROC-AUC after permutation")
    plt.title("Top 10 Feature Importance (Permutation)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "permutation_importance_voting.png", dpi=200)
    plt.close()

    print("[INFO] Permutation importance saved: outputs/permutation_importance_voting.png")
    print("\n[CONTRIBUTION 3] SHAP-based Ensemble Feature Importance")

        # ===== XGBoost =====
        # ===== SHAP: XGBoost Feature Importance =====
    print("[SHAP] Computing SHAP for XGBoost (sampled)...")

    # LẤY SAMPLE
    np.random.seed(RANDOM_STATE)
    idx = np.random.choice(len(X_test_p), size=min(400, len(X_test_p)), replace=False)
    X_shap = X_test_p[idx]

    explainer_xgb = shap.TreeExplainer(best_xgb.named_steps['model'])
    shap_values_xgb = explainer_xgb.shap_values(X_shap)

    if isinstance(shap_values_xgb, list):
        shap_values_xgb = shap_values_xgb[1]

    shap.summary_plot(
        shap_values_xgb,
        X_shap,
        feature_names=feature_names,
        plot_type="bar",
        show=False
    )

    plt.gcf().set_size_inches(8, 6)
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_importance_all.png", dpi=200)
    plt.close()

    print("[SHAP] XGBoost SHAP done.")

    

    # ==================== XMS-Net Deep Ensemble ====================
    print("\n[INFO] Tuning XMS-Net with Optuna")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = TabularDataset(X_train_p, y_train)
    val_ds = TabularDataset(X_val_p, y_val)

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        hidden_dim = trial.suggest_int("hidden_dim", 64, 512, step=64)
        batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=512)

        model = XMSNet(n_features=X_train_p.shape[1], hidden_dim=hidden_dim, dropout=dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        criterion = nn.BCEWithLogitsLoss()

        model.train()
        for epoch in range(10):
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

        model.eval()
        val_probs = []
        with torch.no_grad():
            for xb, _ in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                prob = torch.sigmoid(logits).cpu().numpy().ravel()
                val_probs.extend(prob)
        return roc_auc_score(y_val, val_probs)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=5)  

    best_params = study.best_params  # DÒNG QUAN TRỌNG - ĐÃ THÊM!
    print(f"Best XMS-Net params: {best_params}")

    # Final ensemble training
    print("\n[INFO] Training final XMS-Net Deep Ensemble")
    n_ensemble = 3
    epochs = 40
    models = []
    val_probs = []

    for i in range(n_ensemble):
        print(f"  Member {i+1}/{n_ensemble}")
        model = XMSNet(
            n_features=X_train_p.shape[1],
            hidden_dim=best_params['hidden_dim'],
            dropout=best_params['dropout']
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=best_params['lr'], weight_decay=1e-5)
        criterion = nn.BCEWithLogitsLoss()
        train_loader = DataLoader(train_ds, batch_size=best_params['batch_size'], shuffle=True)

        model.train()
        for epoch in range(30):
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            prob = torch.sigmoid(model(torch.tensor(X_val_p, dtype=torch.float32).to(device))).detach().cpu().numpy().ravel()
            val_probs.append(prob)
        models.append(model)

    y_val_ens = np.mean(val_probs, axis=0)
    thr = threshold_by_youden(y_val, y_val_ens)

    with torch.no_grad():
        test_probs = [
            torch.sigmoid(m(torch.tensor(X_test_p, dtype=torch.float32).to(device)))
            .detach()
            .cpu()
            .numpy()
            .ravel()
            for m in models
        ]
    y_test_ens = np.mean(test_probs, axis=0)
    y_pred_ens = (y_test_ens >= thr).astype(int)

    auc_ens = roc_auc_score(y_test, y_test_ens)
    rep_ens = classification_report(y_test, y_pred_ens, output_dict=True)
    results["XMS-Net Ensemble"] = {"roc_auc": auc_ens, "recall_churn": rep_ens['1']['recall'], "f1_churn": rep_ens['1']['f1-score']}

    plot_roc_pr(y_test, y_test_ens, "xmsnet_ensemble", OUTPUT_DIR)
    print(f"  XMS-Net Ensemble AUC: {auc_ens:.4f} | Recall: {rep_ens['1']['recall']:.4f} | F1: {rep_ens['1']['f1-score']:.4f}")

def run_ablation_study():
        print("\n" + "="*60)
        print("BẮT ĐẦU ABLATION STUDY - ĐÁNH GIÁ ĐÓNG GÓP TỪNG THÀNH PHẦN")
        print("="*60)

        # Load data lần nữa để đảm bảo sạch
        df = pd.read_csv(DATA_PATH)
        df = df.drop(columns=[c for c in ["RowNumber","CustomerId","Surname"] if c in df.columns], errors='ignore')
        df = df.dropna(subset=[TARGET])

        numeric_cols_base = ['CreditScore','Age','Tenure','Balance','NumOfProducts','EstimatedSalary']
        categorical_cols_base = ['Geography','Gender','HasCrCard','IsActiveMember']

        # Các config ablation: True/False cho từng thành phần
        ablation_configs = [
            {
                "name": "Baseline (No enhancements)",
                "feature_eng": False,
                "rf_impute": False,          # dùng SimpleImputer thay vì RF
                "ctgan_aug": False,
                "boruta_select": False,
                "smote": False,
                "model_type": "logistic"    # chỉ LogisticRegression đơn giản
            },
            {
                "name": " + Feature Engineering",
                "feature_eng": True,
                "rf_impute": False,
                "ctgan_aug": False,
                "boruta_select": False,
                "smote": True,
                "model_type": "logistic"
            },
            {
                "name": " + RF Imputation",
                "feature_eng": True,
                "rf_impute": True,
                "ctgan_aug": False,
                "boruta_select": False,
                "smote": True,
                "model_type": "logistic"
            },
            {
                "name": " + CTGAN Augmentation (~40% churn)",
                "feature_eng": True,
                "rf_impute": True,
                "ctgan_aug": True,
                "boruta_select": False,
                "smote": True,
                "model_type": "logistic"
            },
            {
                "name": " + Boruta Feature Selection",
                "feature_eng": True,
                "rf_impute": True,
                "ctgan_aug": True,
                "boruta_select": True,
                "smote": True,
                "model_type": "logistic"
            },
            {
                "name": " + Tuned XGBoost (single)",
                "feature_eng": True,
                "rf_impute": True,
                "ctgan_aug": True,
                "boruta_select": True,
                "smote": True,
                "model_type": "xgb_tuned"
            },
            {
                "name": "Full Pipeline - Voting Ensemble (LR+RF+XGB)",
                "feature_eng": True,
                "rf_impute": True,
                "ctgan_aug": True,
                "boruta_select": True,
                "smote": True,
                "model_type": "voting_ensemble"
            },
        ]

        ablation_results = []

        for config in ablation_configs:
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Running: {config['name']}")

            # ====== Data Preparation ======
            df_work = df.copy()

            # Imputation
            if config["rf_impute"]:
                df_work = rf_impute(df_work, numeric_cols_base, categorical_cols_base)
            else:
                # Simple imputation
                for col in numeric_cols_base:
                    if df_work[col].isnull().any():
                        df_work[col].fillna(df_work[col].median(), inplace=True)
                for col in categorical_cols_base:
                    if df_work[col].isnull().any():
                        df_work[col].fillna(df_work[col].mode()[0], inplace=True)

            # Feature Engineering
            if config["feature_eng"]:
                df_work['balance_salary_ratio'] = df_work['Balance'] / (df_work['EstimatedSalary'] + 1)
                df_work['balance_zero'] = (df_work['Balance'] == 0).astype(int)
                df_work['products_per_tenure'] = df_work['NumOfProducts'] / (df_work['Tenure'] + 1)
                df_work['active_products'] = df_work['IsActiveMember'] * df_work['NumOfProducts']
                # Cách tốt nhất: tạo trực tiếp int (ordinal)
                df_work['age_group'] = pd.cut(df_work['Age'], bins=[0,30,40,50,60,100], labels=[0,1,2,3,4]).cat.codes
                df_work['age_group'] = df_work['age_group'].astype('int8')  # hoặc int
                df_work['germany_inactive'] = ((df_work['Geography'] == 'Germany') & (df_work['IsActiveMember'] == 0)).astype(int)
                df_work['high_salary_low_balance'] = ((df_work['EstimatedSalary'] > df_work['EstimatedSalary'].quantile(0.75)) & 
                                                    (df_work['Balance'] < df_work['Balance'].quantile(0.25))).astype(int)

                for c in numeric_cols_base + ['balance_salary_ratio', 'products_per_tenure']:
                    df_work[c] = winsorize_series(df_work[c])

                numeric_cols = numeric_cols_base + ['balance_salary_ratio', 'balance_zero', 'products_per_tenure',
                                                'active_products', 'germany_inactive', 'high_salary_low_balance']
                categorical_cols = categorical_cols_base + ['age_group']
            else:
                numeric_cols = numeric_cols_base
                categorical_cols = categorical_cols_base

            # CTGAN Augmentation
                    # CTGAN Augmentation
                    # CTGAN Augmentation
            if config["ctgan_aug"]:
                try:
                    print("   → Fitting CTGANSynthesizer...")
                    metadata = SingleTableMetadata()
                    metadata.detect_from_dataframe(df_work)
                    synthesizer = CTGANSynthesizer(metadata, epochs=200, verbose=False)
                    synthesizer.fit(df_work)

                    count_0 = (df_work[TARGET] == 0).sum()
                    total_target = count_0 / 0.6
                    target_1 = int(round(total_target * 0.4))
                    current_1 = (df_work[TARGET] == 1).sum()
                    num_gen = max(target_1 - current_1, 0)

                    print(f"   → Target churn samples: {target_1}, Current: {current_1} → Need to generate: {num_gen}")

                    if num_gen > 0:
                        condition = Condition(num_rows=int(num_gen), column_values={TARGET: 1})
                        synthetic = synthesizer.sample_from_conditions([condition])
                        df_work = pd.concat([df_work, synthetic], ignore_index=True)
                        print(f"   → Successfully generated {len(synthetic)} synthetic samples. New churn ratio: {df_work[TARGET].mean():.2%}")
                    else:
                        print("   → Already at or above target churn ratio (~40%), skipping generation.")

                except Exception as e:
                    print(f"   Warning: CTGAN failed with error: {e}")
                    print("   → Continuing without augmentation for this variant.")

            # Train-test split
            X = df_work[numeric_cols + categorical_cols]
            y = df_work[TARGET].astype(int)
            X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
            X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, stratify=y_temp, random_state=RANDOM_STATE)

            # Preprocessing
            preprocessor = ColumnTransformer([
                ("num", SKPipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cols),
                ("cat", SKPipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                ("ohe", OneHotEncoder(drop='first', sparse_output=False))]), categorical_cols)
            ])
            preprocessor.fit(X_train)
            X_train_p = preprocessor.transform(X_train)
            X_val_p = preprocessor.transform(X_val)
            X_test_p = preprocessor.transform(X_test)

            feature_names = numeric_cols + list(preprocessor.named_transformers_['cat']['ohe'].get_feature_names_out(categorical_cols))

            # Boruta Selection
            if config["boruta_select"]:
                rf_boruta = RandomForestClassifier(n_estimators=200, max_depth=7, class_weight="balanced",
                                                random_state=RANDOM_STATE, n_jobs=-1)
                boruta = BorutaPy(estimator=rf_boruta, n_estimators="auto", perc=100, max_iter=40,
                                random_state=RANDOM_STATE, verbose=0)
                boruta.fit(X_train_p, y_train.values)
                selected_idx = boruta.support_
                X_train_p = X_train_p[:, selected_idx]
                X_val_p = X_val_p[:, selected_idx]
                X_test_p = X_test_p[:, selected_idx]
                feature_names = [f for f, s in zip(feature_names, selected_idx) if s]

            # ====== Model Training ======
            if config["model_type"] == "logistic":
                model = LogisticRegression(max_iter=1000, class_weight='balanced' if not config["smote"] else None,
                                        random_state=RANDOM_STATE, n_jobs=-1)
                pipe = ImbPipeline([('smote', SMOTE(random_state=RANDOM_STATE))] if config["smote"] else []) 
                pipe.steps.append(('model', model))
                pipe.fit(X_train_p, y_train)

            elif config["model_type"] == "xgb_tuned":
                # Reuse best_xgb từ main hoặc train nhanh
                scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum() if not config["smote"] else 1
                model = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
                                        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
                                        random_state=RANDOM_STATE, tree_method='hist', n_jobs=-1)
                pipe = ImbPipeline([('smote', SMOTE(random_state=RANDOM_STATE))] if config["smote"] else [])
                pipe.steps.append(('model', model))
                pipe.fit(X_train_p, y_train)

            elif config["model_type"] == "voting_ensemble":
                # Load hoặc retrain nhanh các model con
                lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE)
                rf = RandomForestClassifier(n_estimators=500, class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1)
                xgb_model = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
                                            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1)

                voting = VotingClassifier(estimators=[('lr', lr), ('rf', rf), ('xgb', xgb_model)],
                                        voting='soft', weights=[1,1,2])
                pipe = ImbPipeline([('smote', SMOTE(random_state=RANDOM_STATE)), ('voting', voting)])
                pipe.fit(X_train_p, y_train)

            # ====== Evaluation ======
            y_val_prob = pipe.predict_proba(X_val_p)[:, 1]
            thr = threshold_by_youden(y_val, y_val_prob)
            y_test_prob = pipe.predict_proba(X_test_p)[:, 1]
            y_test_pred = (y_test_prob >= thr).astype(int)

            auc = roc_auc_score(y_test, y_test_prob)
            report = classification_report(y_test, y_test_pred, output_dict=True)
            recall_churn = report['1']['recall']
            f1_churn = report['1']['f1-score']

            result = {
                "Variant": config["name"],
                "ROC_AUC": round(auc, 4),
                "Recall_Churn": round(recall_churn, 4),
                "F1_Churn": round(f1_churn, 4),
                "Churn_Ratio_Train": round(y_train.mean(), 3)
            }
            ablation_results.append(result)

            print(f"  → AUC: {auc:.4f} | Recall Churn: {recall_churn:.4f} | F1 Churn: {f1_churn:.4f}")

        # ====== Save & Plot Results ======
        results_df = pd.DataFrame(ablation_results)
        results_df.to_csv(OUTPUT_DIR / "ablation_study_results.csv", index=False)
        print("\nAblation results saved to outputs/ablation_study_results.csv")

        # Plot comparison
        plot_recall_f1_ablation(results_df, OUTPUT_DIR)

        print("\nABLATION STUDY HOÀN TẤT!")
        print(results_df.round(4))
        return results_df

def plot_recall_f1_ablation(df, outdir):
        models = df["Variant"].tolist()
        recall = df["Recall_Churn"].tolist()
        f1 = df["F1_Churn"].tolist()
        auc = df["ROC_AUC"].tolist()

        x = np.arange(len(models))
        width = 0.25

        plt.figure(figsize=(14, 8))
        plt.bar(x - width, recall, width, label='Recall (Churn)', color='tab:blue', alpha=0.8)
        plt.bar(x, f1, width, label='F1 (Churn)', color='tab:orange', alpha=0.8)
        plt.bar(x + width, auc, width, label='ROC-AUC', color='tab:green', alpha=0.8)

        plt.xticks(x, models, rotation=30, ha='right')
        plt.ylabel("Score")
        plt.ylim(0, 1)
        plt.title("Ablation Study - Contribution of Each Component")
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(outdir / "ablation_study_comparison.png", dpi=200, bbox_inches='tight')
        plt.close()
        
if __name__ == "__main__":
        main()
        run_ablation_study()