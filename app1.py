import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

# ---------- Optional deps (handled safely) ----------
def try_import_smote_pipeline():
    try:
        from imblearn.pipeline import Pipeline as ImbPipeline
        from imblearn.over_sampling import SMOTE
        return ImbPipeline, SMOTE
    except Exception:
        return None, None

def try_import_xgb():
    try:
        from xgboost import XGBClassifier
        return XGBClassifier
    except Exception:
        return None

def try_import_lime():
    try:
        from lime.lime_tabular import LimeTabularExplainer
        return LimeTabularExplainer
    except Exception:
        return None


# ---------------------------------------------------
# Streamlit config
# ---------------------------------------------------
st.set_page_config(page_title="FinGuard Fraud Risk Engine", page_icon="🛡️", layout="wide")
st.title("🛡️ FinGuard Fraud Risk Engine — Exceptional (Pipeline + CV + XAI + Deployment)")
st.caption(
    "Dataset-ready for: finguard_transaction_data_P2.csv (Timestamp, Merchant_Category, Device_Type, Location_Region, etc.). "
    "Target: Is_Fraud. IDs are dropped to prevent leakage."
)


# ---------------------------------------------------
# Column Dropper (NEW) - keeps train/predict/batch consistent
# ---------------------------------------------------
class ColumnDropper(BaseEstimator, TransformerMixin):
    def __init__(self, cols_to_drop=None):
        self.cols_to_drop = cols_to_drop or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        drop_present = [c for c in self.cols_to_drop if c in X.columns]
        if drop_present:
            X = X.drop(columns=drop_present)
        return X


# ---------------------------------------------------
# Feature Engineering Transformer (works with your dataset)
# ---------------------------------------------------
class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Adds engineered features if base columns exist.
    - Amount_Log: log1p(Transaction_Amount)
    - Hour: extracted from Timestamp
    - Is_Night: hour in [0..5]
    IMPORTANT: Drops Timestamp after extracting Hour to prevent high-cardinality one-hot explosion.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Amount log (safe)
        if "Transaction_Amount" in X.columns:
            amt = pd.to_numeric(X["Transaction_Amount"], errors="coerce").fillna(0)
            X["Amount_Log"] = np.log1p(amt)

        # Hour & Is_Night from Timestamp (your dataset)
        if "Timestamp" in X.columns:
            dt = pd.to_datetime(X["Timestamp"], errors="coerce")
            X["Hour"] = dt.dt.hour

            hr = pd.to_numeric(X["Hour"], errors="coerce").fillna(12)  # default noon if missing
            X["Is_Night"] = ((hr >= 0) & (hr <= 5)).astype(int)

            # ✅ CRITICAL FIX: Drop raw timestamp after feature extraction
            X = X.drop(columns=["Timestamp"])

        # If Hour existed already (some datasets), ensure numeric + Is_Night
        if "Hour" in X.columns:
            hr = pd.to_numeric(X["Hour"], errors="coerce").fillna(12)
            X["Hour"] = hr
            if "Is_Night" not in X.columns:
                X["Is_Night"] = ((hr >= 0) & (hr <= 5)).astype(int)

        return X



# ---------------------------------------------------
# Helpers
# ---------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)

def show_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    fig = plt.figure(figsize=(4.8, 3.8))
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for (i, j), val in np.ndenumerate(cm):
        plt.text(j, i, int(val), ha="center", va="center")
    st.pyplot(fig)

def get_threshold_suggestions(y_true: np.ndarray, proba: np.ndarray,
                              min_precision: float,
                              cost_fp: float, cost_fn: float) -> Dict[str, float]:
    prec, rec, th = precision_recall_curve(y_true, proba)
    th = np.array(th, dtype=float)

    f1s = (2 * prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-12)
    i_f1 = int(np.argmax(f1s)) if len(f1s) else 0
    thr_f1 = float(th[i_f1]) if len(th) else 0.5

    valid = np.where(prec[:-1] >= min_precision)[0]
    if len(valid) > 0:
        i_best = valid[np.argmax(rec[:-1][valid])]
        thr_prec = float(th[i_best])
    else:
        thr_prec = thr_f1

    unique_th = np.unique(np.clip(th, 0, 1))
    if len(unique_th) == 0:
        return {"max_f1": 0.5, "recall_at_precision": 0.5, "min_cost": 0.5}

    best_cost = None
    best_thr = float(unique_th[0])
    y_true = np.asarray(y_true).astype(int)

    for t in unique_th:
        y_pred = (proba >= t).astype(int)
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        cost = fp * cost_fp + fn * cost_fn
        if (best_cost is None) or (cost < best_cost):
            best_cost = cost
            best_thr = float(t)

    return {"max_f1": thr_f1, "recall_at_precision": thr_prec, "min_cost": best_thr}

def decision_action(prob: float, thr_block: float, thr_stepup: float) -> Tuple[str, str]:
    if prob >= thr_block:
        return "BLOCK + MANUAL REVIEW", "High risk: block and send to analyst queue."
    if prob >= thr_stepup:
        return "STEP-UP AUTH", "Medium risk: OTP/2FA challenge; reduce fraud without blocking."
    return "APPROVE", "Low risk: approve and monitor."

def _pretty_feature(text: str) -> str:
    """
    Convert encoded feature names into readable labels.
    Examples:
      num__Amount_Log -> Transaction Amount (log)
      cat__Transaction_Type_UPI -> Transaction Type = UPI
      cat__Merchant_Category_Dining -> Merchant Category = Dining
    """
    t = str(text)

    # Remove transformer prefixes used by ColumnTransformer get_feature_names_out
    t = t.replace("num__", "").replace("cat__", "")

    # Make one-hot categories readable
    if "Transaction_Type_" in t:
        return "Transaction Type = " + t.split("Transaction_Type_", 1)[1]
    if "Merchant_Category_" in t:
        return "Merchant Category = " + t.split("Merchant_Category_", 1)[1]
    if "Device_Type_" in t:
        return "Device Type = " + t.split("Device_Type_", 1)[1]
    if "Location_Region_" in t:
        return "Location Region = " + t.split("Location_Region_", 1)[1]

    # Normalize common engineered/raw fields
    mapping = {
        "Amount_Log": "Transaction Amount (log)",
        "Transaction_Amount": "Transaction Amount",
        "Is_International": "International Transaction",
        "Login_Attempts": "Login Attempts",
        "Hour": "Transaction Hour",
        "Is_Night": "Night-time Transaction",
        "Account_Balance_Pre": "Account Balance (Pre)",
    }
    for k, v in mapping.items():
        if t == k:
            return v

    return t.replace("_", " ")

def lime_to_business_reasons(exp_list, top_n_pos=3, top_n_neg=2):
    """
    exp_list: LIME explanation list: [(feature_condition, weight), ...]
    Returns: (reasons_for_fraud, reasons_against_fraud)
    """
    # Split by contribution direction
    pos = [(f, w) for f, w in exp_list if w > 0]
    neg = [(f, w) for f, w in exp_list if w < 0]

    # Sort by absolute contribution magnitude
    pos = sorted(pos, key=lambda x: abs(x[1]), reverse=True)[:top_n_pos]
    neg = sorted(neg, key=lambda x: abs(x[1]), reverse=True)[:top_n_neg]

    def clean_condition(cond: str) -> str:
        # Example: "1.73 < num__Hour <= 2.59" -> "Transaction Hour is between 1.73 and 2.59"
        c = str(cond)

        # Pull out feature name part by searching for "num__" or "cat__"
        # Fallback: split by spaces and pick token containing "__"
        tokens = c.replace("(", " ").replace(")", " ").split()
        feat_token = None
        for tok in tokens:
            if "num__" in tok or "cat__" in tok:
                feat_token = tok
                break

        feat_readable = _pretty_feature(feat_token) if feat_token else c
        # Make the entire condition readable
        # Keep the original inequality text but swap the feature token with pretty label
        if feat_token:
            c = c.replace(feat_token, feat_readable)

        # Tidy " <= 0.00" for one-hot categories
        c = c.replace(" <= 0.00", " is NOT present")
        c = c.replace(" > 0.00", " is present")

        return c

    reasons_for_fraud = [clean_condition(f) for f, _ in pos]
    reasons_against_fraud = [clean_condition(f) for f, _ in neg]

    return reasons_for_fraud, reasons_against_fraud

def business_decision_narrative(prob, decision, rationale, reasons_for, reasons_against):
    """
    Creates a clean, business-friendly narrative you can show in the Explain tab.
    """
    lines = []
    lines.append(f"**Model risk score:** {prob:.3f}")
    lines.append(f"**Decision:** {decision}")
    lines.append(f"**Why this action:** {rationale}")

    if reasons_for:
        lines.append("\n**Top signals increasing fraud risk:**")
        for r in reasons_for:
            lines.append(f"- {r}")

    if reasons_against:
        lines.append("\n**Signals reducing fraud risk:**")
        for r in reasons_against:
            lines.append(f"- {r}")

    # Actionable next step per decision
    lines.append("\n**Recommended next step:**")
    if "BLOCK" in decision:
        lines.append("- Create an analyst case, freeze transaction, and contact customer if needed.")
    elif "STEP-UP" in decision:
        lines.append("- Trigger OTP/2FA, device verification, or risk-based challenge before approval.")
    else:
        lines.append("- Approve and monitor. If velocity increases, re-check with stricter threshold.")

    return "\n".join(lines)

def make_download_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ---------------------------------------------------
# Data loading UI
# ---------------------------------------------------
st.sidebar.header("📦 Data")
data_source = st.sidebar.radio(
    "Choose data source",
    ["Use default CSV name (same folder)", "Upload CSV"],
    index=0
)

csv_path = "finguard_transaction_data_P2.csv"

if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload your CSV", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV to continue.")
        st.stop()
    df = load_csv(uploaded_file)
else:
    try:
        df = load_csv(csv_path)
    except Exception as e:
        st.error(
            f"Could not find `{csv_path}`.\n\n"
            f"Fix: place it next to app.py OR use Upload CSV.\n\nError: {e}"
        )
        st.stop()

if "Is_Fraud" not in df.columns:
    st.error("Target column `Is_Fraud` not found.")
    st.write("Columns found:", list(df.columns))
    st.stop()

# ---------- NEW: Leakage/ID dropping controls ----------
st.sidebar.header("🧹 Column Handling (Recommended)")
drop_customer_id = st.sidebar.checkbox("Drop Customer_ID (recommended)", value=True)
drop_post_balance = st.sidebar.checkbox("Drop Account_Balance_Post (recommended)", value=True)

cols_to_drop = ["Transaction_ID"]  # always drop ID
if drop_customer_id:
    cols_to_drop.append("Customer_ID")
if drop_post_balance:
    cols_to_drop.append("Account_Balance_Post")

# Basic dataset metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Rows", f"{df.shape[0]:,}")
with col2:
    st.metric("Columns", f"{df.shape[1]:,}")
with col3:
    st.metric("Fraud Rate", f"{float(df['Is_Fraud'].mean())*100:.2f}%")
with col4:
    st.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

st.subheader("🔎 Dataset Preview")
st.dataframe(df.head(20), use_container_width=True)


# ---------------------------------------------------
# Tabs
# ---------------------------------------------------
tab_eda, tab_train, tab_eval, tab_explain, tab_batch = st.tabs(
    ["📊 EDA", "🏋️ Train + Cross-Validate", "📈 Evaluate + Decisions", "🧠 Explain (LIME + Global)", "📥 Batch Scoring"]
)


# ---------------------------------------------------
# EDA
# ---------------------------------------------------
with tab_eda:
    st.subheader("📊 EDA")
    st.write("This dataset uses **Timestamp**. The app automatically extracts **Hour** and **Is_Night** features.")

    c1, c2 = st.columns(2)
    with c1:
        na = df.isna().sum().sort_values(ascending=False)
        na = na[na > 0]
        st.markdown("### Missing Values")
        if na.empty:
            st.success("No missing values found.")
        else:
            st.dataframe(na.to_frame("missing_count"), use_container_width=True)

    with c2:
        st.markdown("### Target Distribution (Is_Fraud)")
        st.write(df["Is_Fraud"].value_counts(dropna=False))
        fig = plt.figure(figsize=(4.8, 3.6))
        vc = df["Is_Fraud"].value_counts()
        plt.bar(vc.index.astype(str), vc.values)
        plt.title("Is_Fraud Counts")
        plt.xlabel("Class")
        plt.ylabel("Count")
        st.pyplot(fig)

    st.markdown("### Fraud Rate by Category (useful columns from your dataset)")
    candidate = [c for c in ["Merchant_Category", "Device_Type", "Location_Region", "Transaction_Type", "Is_International"] if c in df.columns]
    if candidate:
        grp_col = st.selectbox("Group by", candidate, key="eda_grp")
        rates = df.groupby(grp_col)["Is_Fraud"].mean().sort_values(ascending=False).head(25)
        fig = plt.figure(figsize=(9, 4))
        plt.bar(rates.index.astype(str), rates.values)
        plt.xticks(rotation=45, ha="right")
        plt.title(f"Fraud Rate by {grp_col} (Top 25)")
        plt.ylabel("Fraud Rate")
        st.pyplot(fig)
    else:
        st.info("No expected grouping columns found.")


# ---------------------------------------------------
# Training + CV
# ---------------------------------------------------
@dataclass
class TrainArtifacts:
    primary_model_name: str
    pipeline: Any
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    proba_test: np.ndarray
    feature_names: Optional[list]
    X_train_transformed_dense_sample: Optional[np.ndarray]

def infer_feature_types(df_in: pd.DataFrame, target="Is_Fraud") -> Tuple[list, list]:
    X = df_in.drop(columns=[c for c in [target] if c in df_in.columns]).copy()
    X = ColumnDropper(cols_to_drop).fit_transform(X)
    X = FraudFeatureEngineer().fit_transform(X)

    numeric_cols, categorical_cols = [], []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            numeric_cols.append(c)
        else:
            categorical_cols.append(c)
    return numeric_cols, categorical_cols

def build_preprocessor(numeric_cols: list, categorical_cols: list) -> ColumnTransformer:
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop"
    )

def build_model_candidates(random_state: int, use_xgb: bool) -> Dict[str, Any]:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=5,
            min_samples_split=5,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state
        ),
        "AdaBoost": AdaBoostClassifier(n_estimators=350, learning_rate=0.3, random_state=random_state),
    }
    if use_xgb:
        XGBClassifier = try_import_xgb()
        if XGBClassifier is not None:
            models["XGBoost"] = XGBClassifier(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                reg_alpha=1.0,
                random_state=random_state,
                eval_metric="logloss"
            )
    return models

def build_pipeline(model, preprocessor, use_smote: bool, smote_strategy: Any, smote_k: int, random_state: int):
    dropper = ColumnDropper(cols_to_drop)
    feat = FraudFeatureEngineer()

    if use_smote:
        ImbPipeline, SMOTE = try_import_smote_pipeline()
        if ImbPipeline is None or SMOTE is None:
            return None, "SMOTE requested but `imbalanced-learn` not installed. Install: pip install imbalanced-learn"
        smote = SMOTE(random_state=random_state, sampling_strategy=smote_strategy, k_neighbors=smote_k)
        pipe = ImbPipeline(steps=[
            ("drop", dropper),
            ("feat", feat),
            ("prep", preprocessor),
            ("smote", smote),
            ("model", model),
        ])
        return pipe, None

    pipe = Pipeline(steps=[
        ("drop", dropper),
        ("feat", feat),
        ("prep", preprocessor),
        ("model", model),
    ])
    return pipe, None


with tab_train:
    st.subheader("🏋️ Train + Cross-Validate")

    st.sidebar.header("⚙️ Training Settings")
    test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    random_state = st.sidebar.number_input("Random state", value=42, step=1)

    st.sidebar.subheader("⚖️ Imbalance Handling")
    use_smote = st.sidebar.checkbox("Use SMOTE inside pipeline (CV-safe)", value=False)
    smote_k = st.sidebar.slider("SMOTE k_neighbors", 2, 10, 5, 1)
    smote_strategy_label = st.sidebar.selectbox("SMOTE sampling_strategy", ["auto", "0.25", "0.50", "0.75"], index=1)
    smote_strategy = "auto" if smote_strategy_label == "auto" else float(smote_strategy_label)

    st.sidebar.subheader("🔁 Cross-Validation")
    cv_folds = st.sidebar.slider("CV folds (StratifiedKFold)", 3, 8, 5, 1)
    cv_sample_cap = st.sidebar.slider("CV row cap (speed control)", 3000, 50000, min(15000, len(df)), 1000)

    st.sidebar.subheader("🚀 Optional Models")
    use_xgb = st.sidebar.checkbox("Include XGBoost (if installed)", value=False)

    num_cols, cat_cols = infer_feature_types(df, target="Is_Fraud")
    st.write(f"Detected numeric columns: **{len(num_cols)}**, categorical columns: **{len(cat_cols)}**")
    with st.expander("Show detected columns"):
        st.write("Numeric:", num_cols)
        st.write("Categorical:", cat_cols)

    preprocessor = build_preprocessor(num_cols, cat_cols)
    candidates = build_model_candidates(random_state=int(random_state), use_xgb=use_xgb)

    st.markdown("### Run cross-validation to compare models")
    if st.button("🔁 Run CV Comparison", type="primary"):
        X_all = df.drop(columns=["Is_Fraud"]).copy()
        y_all = df["Is_Fraud"].astype(int).values

        # ---- FIXED: CV sampling alignment (CRITICAL BUG FIX) ----
        if len(X_all) > cv_sample_cap:
            rng = np.random.RandomState(int(random_state))
            idx = rng.choice(len(X_all), size=int(cv_sample_cap), replace=False)
            X_all = X_all.iloc[idx].reset_index(drop=True)
            y_all = y_all[idx]

        cv = StratifiedKFold(n_splits=int(cv_folds), shuffle=True, random_state=int(random_state))
        rows = []
        scoring = {
            "pr_auc": "average_precision",
            "roc_auc": "roc_auc",
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
        }

        for name, model in candidates.items():
            pipe, err = build_pipeline(model, preprocessor, use_smote, smote_strategy, int(smote_k), int(random_state))
            if err:
                st.error(err)
                st.stop()

            with st.spinner(f"Cross-validating: {name} ..."):
                cv_res = cross_validate(pipe, X_all, y_all, cv=cv, scoring=scoring, n_jobs=-1)

            rows.append({
                "Model": name,
                "PR-AUC mean": float(np.mean(cv_res["test_pr_auc"])),
                "PR-AUC std": float(np.std(cv_res["test_pr_auc"])),
                "ROC-AUC mean": float(np.mean(cv_res["test_roc_auc"])),
                "ROC-AUC std": float(np.std(cv_res["test_roc_auc"])),
                "F1 mean": float(np.mean(cv_res["test_f1"])),
                "Recall mean": float(np.mean(cv_res["test_recall"])),
                "Precision mean": float(np.mean(cv_res["test_precision"])),
                "Accuracy mean": float(np.mean(cv_res["test_accuracy"])),
            })

        cv_df = pd.DataFrame(rows).sort_values(by="PR-AUC mean", ascending=False)
        st.session_state["cv_df"] = cv_df
        st.success("CV comparison complete ✅")
        st.dataframe(cv_df, use_container_width=True)

        st.download_button(
            "⬇️ Download CV results CSV",
            data=make_download_csv(cv_df),
            file_name="finguard_cv_results.csv",
            mime="text/csv"
        )

    st.markdown("### Train Primary Model (final)")
    primary_default = None
    if "cv_df" in st.session_state:
        primary_default = st.session_state["cv_df"].iloc[0]["Model"]

    primary_model_name = st.selectbox(
        "Primary model (used for evaluation + decisions + explanations)",
        options=list(candidates.keys()),
        index=(list(candidates.keys()).index(primary_default) if primary_default in candidates else 0),
        key="primary_model_select"
    )

    st.sidebar.subheader("🎚️ Decision Policy")
    thr_block = st.sidebar.slider("BLOCK threshold", 0.30, 0.95, 0.70, 0.01)
    thr_stepup = st.sidebar.slider("STEP-UP threshold", 0.05, 0.90, 0.40, 0.01)

    st.sidebar.subheader("💰 Cost Model (threshold optimization)")
    cost_fp = st.sidebar.number_input("Cost of False Positive (₹)", min_value=0.0, value=200.0, step=50.0)
    cost_fn = st.sidebar.number_input("Cost of False Negative (₹)", min_value=0.0, value=5000.0, step=500.0)
    min_precision = st.sidebar.slider("Min precision target", 0.10, 0.99, 0.80, 0.01)

    if st.button("🏁 Train Primary Model (Final)", type="primary"):
        X_raw = df.drop(columns=["Is_Fraud"]).copy()
        y = df["Is_Fraud"].astype(int).values

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_raw, y,
            test_size=float(test_size),
            random_state=int(random_state),
            stratify=y
        )

        model = candidates[primary_model_name]
        pipe, err = build_pipeline(model, preprocessor, use_smote, smote_strategy, int(smote_k), int(random_state))
        if err:
            st.error(err)
            st.stop()

        with st.spinner("Training primary pipeline..."):
            pipe.fit(X_train_raw, y_train)

        proba_test = pipe.predict_proba(X_test_raw)[:, 1].astype(float)

        th_sug = get_threshold_suggestions(
            y_true=y_test,
            proba=proba_test,
            min_precision=float(min_precision),
            cost_fp=float(cost_fp),
            cost_fn=float(cost_fn)
        )

        # Use min-cost threshold by default
        thr_use = float(th_sug["min_cost"])

        # Prep LIME feature space sample
        feature_names, X_train_dense_sample = None, None
        try:
            prep = pipe.named_steps["prep"]
            X_train_drop = pipe.named_steps["drop"].transform(X_train_raw)
            X_train_fe = pipe.named_steps["feat"].transform(X_train_drop)
            Xt = prep.transform(X_train_fe)
            n_cap = min(800, Xt.shape[0])
            rng = np.random.RandomState(int(random_state))
            idx = rng.choice(Xt.shape[0], size=n_cap, replace=False)
            Xt_s = Xt[idx]
            X_train_dense_sample = Xt_s.toarray() if hasattr(Xt_s, "toarray") else np.asarray(Xt_s)

            try:
                feature_names = list(prep.get_feature_names_out())
            except Exception:
                feature_names = [f"f{i}" for i in range(X_train_dense_sample.shape[1])]
        except Exception:
            pass

        st.session_state["artifacts"] = TrainArtifacts(
            primary_model_name=primary_model_name,
            pipeline=pipe,
            X_train_raw=X_train_raw,
            X_test_raw=X_test_raw,
            y_train=y_train,
            y_test=y_test,
            proba_test=proba_test,
            feature_names=feature_names,
            X_train_transformed_dense_sample=X_train_dense_sample,
        )
        st.session_state["thresholds_suggested"] = th_sug
        st.session_state["policy_block"] = float(thr_block)
        st.session_state["policy_stepup"] = float(thr_stepup)
        st.session_state["cost_fp"] = float(cost_fp)
        st.session_state["cost_fn"] = float(cost_fn)
        st.session_state["min_precision"] = float(min_precision)

        st.success("Primary model trained ✅ Now go to Evaluate / Explain / Batch tabs.")


# ---------------------------------------------------
# Evaluate + Decisions
# ---------------------------------------------------
with tab_eval:
    st.subheader("📈 Evaluate + Decisions")
    if "artifacts" not in st.session_state:
        st.warning("Train the primary model first.")
        st.stop()

    A = st.session_state["artifacts"]
    th_sug = st.session_state.get("thresholds_suggested", {"max_f1": 0.5, "recall_at_precision": 0.5, "min_cost": 0.5})

    option = st.radio(
        "Choose threshold strategy",
        options=[
            f"Min Expected Cost (₹) → {th_sug['min_cost']:.3f}",
            f"Max F1 → {th_sug['max_f1']:.3f}",
            f"Recall-max at Precision≥{st.session_state.get('min_precision',0.8):.2f} → {th_sug['recall_at_precision']:.3f}",
            "Manual",
        ],
        index=0
    )
    if option.startswith("Min Expected Cost"):
        thr_use = float(th_sug["min_cost"])
    elif option.startswith("Max F1"):
        thr_use = float(th_sug["max_f1"])
    elif option.startswith("Recall-max"):
        thr_use = float(th_sug["recall_at_precision"])
    else:
        thr_use = st.slider("Manual threshold", 0.01, 0.99, float(th_sug["min_cost"]), 0.01)

    y_test = A.y_test
    proba = A.proba_test
    y_pred = (proba >= thr_use).astype(int)

    roc_auc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("PR-AUC", f"{pr_auc:.4f}")
    m2.metric("ROC-AUC", f"{roc_auc:.4f}")
    m3.metric("Accuracy", f"{acc:.3f}")
    m4.metric("Precision", f"{prec:.3f}")
    m5.metric("Recall", f"{rec:.3f}")
    m6.metric("F1", f"{f1:.3f}")

    show_confusion_matrix(y_test, y_pred, title=f"{A.primary_model_name} — Confusion Matrix (thr={thr_use:.2f})")
    st.code(classification_report(y_test, y_pred, zero_division=0), language="text")

    c1, c2 = st.columns(2)
    with c1:
        fpr, tpr, _ = roc_curve(y_test, proba)
        fig = plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC"); plt.legend()
        plt.grid(True, alpha=0.3)
        st.pyplot(fig)

    with c2:
        precision, recall, _ = precision_recall_curve(y_test, proba)
        baseline = float(np.mean(y_test))
        fig = plt.figure(figsize=(6, 4))
        plt.plot(recall, precision, label=f"AP={pr_auc:.4f}")
        plt.hlines(baseline, 0, 1, linestyles="--", label=f"Baseline={baseline:.3f}")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curve"); plt.legend()
        plt.grid(True, alpha=0.3)
        st.pyplot(fig)

    st.markdown("### ⬇️ Downloads")
    scored = A.X_test_raw.copy()
    scored["y_true"] = y_test
    scored["proba_fraud"] = proba
    scored["y_pred"] = y_pred
    st.download_button("Download scored test CSV", data=make_download_csv(scored),
                       file_name="finguard_scored_test.csv", mime="text/csv")


# ---------------------------------------------------
# Explainability (LIME)
# ---------------------------------------------------
with tab_explain:
    st.subheader("🧠 Explainability (LIME local + business decision)")

    if "artifacts" not in st.session_state:
        st.warning("Train the primary model first.")
        st.stop()

    A = st.session_state["artifacts"]  # ✅ define A BEFORE using it

    LimeTabularExplainer = try_import_lime()
    if LimeTabularExplainer is None:
        st.error("LIME not installed. Run: pip install lime")
        st.stop()

    if A.feature_names is not None:
        st.info(f"Encoded feature count used for LIME: {len(A.feature_names)}")

    row_idx = st.number_input(
        "Pick a test-row index to explain",
        min_value=0,
        max_value=max(0, len(A.X_test_raw) - 1),
        value=0,
        step=1
    )

    x_raw = A.X_test_raw.iloc[[int(row_idx)]].copy()
    p = float(A.pipeline.predict_proba(x_raw)[0][1])

    thr_block = float(st.session_state.get("policy_block", 0.70))
    thr_stepup = float(st.session_state.get("policy_stepup", 0.40))
    decision, rationale = decision_action(p, thr_block=thr_block, thr_stepup=thr_stepup)

    c1, c2, c3 = st.columns(3)
    c1.metric("Fraud Probability", f"{p:.4f}")
    c2.metric("Decision", decision)
    c3.metric("Policy", f"Block≥{thr_block:.2f}, Step-up≥{thr_stepup:.2f}")
    st.write("**Rationale:**", rationale)

    if A.X_train_transformed_dense_sample is None or A.feature_names is None:
        st.error("Could not prepare LIME training feature space. Retrain model and ensure sklearn supports get_feature_names_out().")
        st.stop()

    prep = A.pipeline.named_steps["prep"]
    feat = A.pipeline.named_steps["feat"]
    drop = A.pipeline.named_steps["drop"]
    model = A.pipeline.named_steps["model"]

    x_drop = drop.transform(x_raw)
    x_fe = feat.transform(x_drop)
    xt = prep.transform(x_fe)
    x_dense = xt.toarray() if hasattr(xt, "toarray") else np.asarray(xt)

    def predict_proba_transformed(X_np):
        return model.predict_proba(X_np)

    explainer = LimeTabularExplainer(
        training_data=A.X_train_transformed_dense_sample.astype(float),
        feature_names=[str(n) for n in A.feature_names],
        class_names=["Not Fraud (0)", "Fraud (1)"],
        mode="classification",
        discretize_continuous=True,
        random_state=42
    )

    exp = explainer.explain_instance(
        data_row=x_dense[0].astype(float),
        predict_fn=predict_proba_transformed,
        num_features=12
    )

    # Technical output (kept)
    exp_df = pd.DataFrame(exp.as_list(label=1), columns=["Feature condition", "Impact (towards Fraud)"])
    st.dataframe(exp_df, use_container_width=True)
    fig = exp.as_pyplot_figure(label=1)
st.pyplot(fig)

# --- Add Legend (without breaking LIME figure) ---
st.markdown("### 📌 Explanation Legend")

col_leg1, col_leg2 = st.columns(2)

with col_leg1:
    st.markdown(
        """
        🟢 **Green Bars → Increase Fraud Risk**
        
        These features push the model towards class **Fraud (1)**.
        Larger bars = stronger influence.
        """
    )

with col_leg2:
    st.markdown(
        """
        🔴 **Red Bars → Reduce Fraud Risk**
        
        These features push the model towards class **Not Fraud (0)**.
        Larger bars = stronger protective signal.
        """
    )

    # ✅ Exceptional: Business-linked explanation panel
st.markdown("---")
st.subheader("💼 XAI Insights → Business Decision (Exceptional)")

exp_list = exp.as_list(label=1)
reasons_for, reasons_against = lime_to_business_reasons(exp_list, top_n_pos=4, top_n_neg=2)

summary = business_decision_narrative(
        prob=p,
        decision=decision,
        rationale=rationale,
        reasons_for=reasons_for,
        reasons_against=reasons_against
    )
st.markdown(summary)


st.subheader("Business Risk Interpretation")

exp_list = exp.as_list(label=1)

positive_factors = [f for f in exp_list if f[1] > 0]
negative_factors = [f for f in exp_list if f[1] < 0]

st.write("**Fraud Increasing Factors:**")
for f in positive_factors:
    st.write(f"- {f[0]}")

st.write("**Fraud Reducing Factors:**")
for f in negative_factors:
    st.write(f"- {f[0]}")

# ---------------------------------------------------
# Batch scoring
# ---------------------------------------------------
with tab_batch:
    st.subheader("📥 Batch Scoring")
    if "artifacts" not in st.session_state:
        st.warning("Train the primary model first.")
        st.stop()

    A = st.session_state["artifacts"]
    st.write("Upload a CSV with the same columns as your dataset (excluding Is_Fraud is fine).")

    template_cols = [c for c in df.columns if c != "Is_Fraud"]
    st.download_button("⬇️ Download batch template CSV", data=make_download_csv(pd.DataFrame(columns=template_cols)),
                       file_name="finguard_batch_template.csv", mime="text/csv")

    up = st.file_uploader("Upload CSV for batch scoring", type=["csv"], key="batch_up")
    if up is not None:
        batch = pd.read_csv(up)
        if "Is_Fraud" in batch.columns:
            batch = batch.drop(columns=["Is_Fraud"])

        if len(batch) == 0:
            st.error("Uploaded file has 0 rows.")
            st.stop()

        st.dataframe(batch.head(20), use_container_width=True)

        if st.button("🚀 Score Batch", type="primary"):
            proba = A.pipeline.predict_proba(batch)[:, 1].astype(float)

            thr_block = float(st.session_state.get("policy_block", 0.70))
            thr_stepup = float(st.session_state.get("policy_stepup", 0.40))

            decisions, rationales = [], []
            for p in proba:
                d, r = decision_action(float(p), thr_block=thr_block, thr_stepup=thr_stepup)
                decisions.append(d); rationales.append(r)

            out = batch.copy()
            out["proba_fraud"] = proba
            out["decision"] = decisions
            out["rationale"] = rationales

            st.success("Batch scoring complete ✅")
            st.dataframe(out.head(50), use_container_width=True)

            st.download_button("⬇️ Download scored batch CSV", data=make_download_csv(out),
                               file_name="finguard_batch_scored.csv", mime="text/csv")
