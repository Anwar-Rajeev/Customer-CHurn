# app.py
# Streamlit Dashboard: Customer Churn Analytics (BBA-friendly, end-to-end)
# - Loads Telco churn dataset (default) OR user-uploaded CSV
# - Preprocesses data (imputation, scaling, one-hot encoding) using sklearn Pipeline
# - Interactive slicers (filters) + visualizations
# - Simple churn prediction model (Logistic Regression) + "who is likely to churn" insights

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report


st.set_page_config(
    page_title="Customer Churn Dashboard (Streamlit)",
    page_icon="📉",
    layout="wide"
)

DEFAULT_CSV = "telco_churn.csv"  # keep your CSV in the same folder with this name


@st.cache_data(show_spinner=False)
def load_data(uploaded_file=None):
    """
    Load dataset from upload (preferred) OR from local CSV.
    """
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        if os.path.exists(DEFAULT_CSV):
            df = pd.read_csv(DEFAULT_CSV)
        else:
            # Friendly message if user forgets to place the CSV
            st.error(
                f"Couldn't find '{DEFAULT_CSV}' in this folder. "
                f"Either upload the CSV from the sidebar, or place it beside app.py."
            )
            st.stop()
    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lightweight cleaning so the app works even if column dtypes differ slightly.
    """
    df = df.copy()

    # Standardize target to 0/1 if present
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].astype(str).str.strip()
        # Common variants: Yes/No, 1/0, True/False
        df["ChurnFlag"] = df["Churn"].map({"Yes": 1, "No": 0, "1": 1, "0": 0, "True": 1, "False": 0})
        if df["ChurnFlag"].isna().any():
            # Fallback: treat anything not "No" as churn
            df["ChurnFlag"] = (df["Churn"].str.lower() == "yes").astype(int)
    else:
        df["ChurnFlag"] = np.nan

    # Ensure numeric columns are numeric if they exist
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame):
    """
    Train a simple, interpretable model:
    - Numeric: impute median + scale
    - Categorical: impute most_frequent + one-hot encode
    - Model: Logistic Regression (balanced)
    """
    # Drop rows where target is missing (shouldn't happen for Telco dataset)
    df_train = df.dropna(subset=["ChurnFlag"]).copy()

    # Remove ID-like columns from features
    drop_cols = [c for c in ["customerID", "Churn", "ChurnFlag"] if c in df_train.columns]
    X = df_train.drop(columns=drop_cols)
    y = df_train["ChurnFlag"].astype(int)

    # Identify numeric vs categorical
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols)
        ],
        remainder="drop"
    )

    model = LogisticRegression(max_iter=2000, class_weight="balanced")

    clf = Pipeline(steps=[
        ("prep", preprocessor),
        ("model", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)
    prob = clf.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "report": classification_report(y_test, pred, output_dict=False)
    }

    return clf, metrics, numeric_cols, categorical_cols


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sidebar slicers: these are typical for churn analysis and easy for BBA learners.
    """
    st.sidebar.header("🔎 Filters (Slicers)")

    # Categorical filters (only if present)
    def multiselect_filter(col, label=None):
        if col in df.columns:
            options = sorted(df[col].dropna().astype(str).unique().tolist())
            chosen = st.sidebar.multiselect(label or col, options, default=options)
            return df[df[col].astype(str).isin(chosen)]
        return df

    df_f = df.copy()
    df_f = multiselect_filter("gender", "Gender")
    df_f = multiselect_filter("SeniorCitizen", "Senior Citizen (0/1)")
    df_f = multiselect_filter("Contract", "Contract")
    df_f = multiselect_filter("InternetService", "Internet Service")
    df_f = multiselect_filter("PaymentMethod", "Payment Method")
    df_f = multiselect_filter("Churn", "Churn (Yes/No)")

    # Numeric sliders
    if "tenure" in df_f.columns:
        tmin, tmax = int(np.nanmin(df_f["tenure"])), int(np.nanmax(df_f["tenure"]))
        t_range = st.sidebar.slider("Tenure (months)", tmin, tmax, (tmin, tmax))
        df_f = df_f[df_f["tenure"].between(t_range[0], t_range[1])]

    if "MonthlyCharges" in df_f.columns:
        mmin, mmax = float(np.nanmin(df_f["MonthlyCharges"])), float(np.nanmax(df_f["MonthlyCharges"]))
        m_range = st.sidebar.slider("Monthly Charges", float(mmin), float(mmax), (float(mmin), float(mmax)))
        df_f = df_f[df_f["MonthlyCharges"].between(m_range[0], m_range[1])]

    return df_f


def churn_insights(df: pd.DataFrame) -> pd.DataFrame:
    """
    Data-driven insight table: segment churn rate by key categorical columns.
    """
    segments = []
    for col in ["Contract", "PaymentMethod", "InternetService", "TechSupport", "OnlineSecurity", "PaperlessBilling"]:
        if col in df.columns:
            seg = (df.groupby(col)["ChurnFlag"]
                     .agg(churn_rate="mean", customers="count")
                     .reset_index()
                     .sort_values(["churn_rate", "customers"], ascending=[False, False])
                  )
            seg["feature"] = col
            seg.rename(columns={col: "segment"}, inplace=True)
            segments.append(seg[["feature", "segment", "customers", "churn_rate"]])

    if segments:
        out = pd.concat(segments, ignore_index=True)
        out["churn_rate"] = (out["churn_rate"] * 100).round(2)
        out = out.sort_values(["churn_rate", "customers"], ascending=[False, False])
        return out
    return pd.DataFrame(columns=["feature", "segment", "customers", "churn_rate"])


def main():
    st.title("📉 Customer Churn Dashboard (Python + Streamlit)")
    st.caption("Built for teaching BBA students: preprocessing + slicers + insights + a simple churn model.")

    # Upload option
    uploaded = st.sidebar.file_uploader("Upload churn CSV (optional)", type=["csv"])
    raw = load_data(uploaded)
    df = basic_cleaning(raw)

    # Filters (slicers)
    df_filtered = apply_filters(df)

    # KPIs
    total = len(df_filtered)
    churn_rate = float(df_filtered["ChurnFlag"].mean()) if "ChurnFlag" in df_filtered.columns else np.nan
    avg_tenure = float(df_filtered["tenure"].mean()) if "tenure" in df_filtered.columns else np.nan
    avg_monthly = float(df_filtered["MonthlyCharges"].mean()) if "MonthlyCharges" in df_filtered.columns else np.nan

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers (filtered)", f"{total:,}")
    c2.metric("Churn rate (filtered)", f"{(churn_rate*100):.2f}%" if not np.isnan(churn_rate) else "NA")
    c3.metric("Avg tenure", f"{avg_tenure:.1f} months" if not np.isnan(avg_tenure) else "NA")
    c4.metric("Avg Monthly Charges", f"{avg_monthly:.2f}" if not np.isnan(avg_monthly) else "NA")

    tabs = st.tabs(["📊 Overview", "🧩 Segment Insights", "🤖 Churn Prediction", "🧾 Data Preview"])

    # ---------------- Overview ----------------
    with tabs[0]:
        left, right = st.columns([1.1, 0.9])

        with left:
            st.subheader("Churn by Contract / Payment")
            if "Contract" in df_filtered.columns:
                fig = px.histogram(
                    df_filtered,
                    x="Contract",
                    color="Churn",
                    barmode="group",
                    title="Churn count by Contract"
                )
                st.plotly_chart(fig, use_container_width=True)

            if "PaymentMethod" in df_filtered.columns:
                fig2 = px.histogram(
                    df_filtered,
                    x="PaymentMethod",
                    color="Churn",
                    barmode="group",
                    title="Churn count by Payment Method"
                )
                st.plotly_chart(fig2, use_container_width=True)

        with right:
            st.subheader("Tenure & Charges Patterns")
            if "tenure" in df_filtered.columns:
                fig3 = px.histogram(df_filtered, x="tenure", color="Churn", nbins=30, title="Tenure distribution (by churn)")
                st.plotly_chart(fig3, use_container_width=True)

            if set(["MonthlyCharges", "tenure"]).issubset(df_filtered.columns):
                fig4 = px.scatter(
                    df_filtered,
                    x="tenure",
                    y="MonthlyCharges",
                    color="Churn",
                    title="Monthly Charges vs Tenure (colored by churn)",
                    opacity=0.7
                )
                st.plotly_chart(fig4, use_container_width=True)

    # ---------------- Segment Insights ----------------
    with tabs[1]:
        st.subheader("Which customers are more likely to churn?")
        st.write(
            "This table is computed directly from your data (not assumptions). "
            "Higher churn% segments are the risky customer profiles."
        )
        insight_table = churn_insights(df)
        st.dataframe(insight_table, use_container_width=True, height=420)

        st.markdown("**Teaching tip (how to explain):**")
        st.markdown(
            "- A *segment* is a group of customers sharing one attribute (e.g., Contract = Month-to-month).\n"
            "- *Churn %* tells how risky that group is.\n"
            "- Managers act on this: improve retention offers, support, pricing plans, or payment options."
        )

    # ---------------- Prediction ----------------
    with tabs[2]:
        st.subheader("Predict churn probability (simple ML)")
        st.caption("Model: Logistic Regression with preprocessing pipeline (imputation + scaling + one-hot encoding).")

        clf, metrics, num_cols, cat_cols = train_model(df)

        m1, m2 = st.columns(2)
        with m1:
            st.metric("Model Accuracy (hold-out)", f"{metrics['accuracy']:.3f}")
            st.metric("ROC-AUC (hold-out)", f"{metrics['roc_auc']:.3f}")
        with m2:
            with st.expander("Classification report (text)"):
                st.text(metrics["report"])

        st.markdown("### Predict for a custom customer (what-if analysis)")
        st.write("Fill inputs below. The app returns churn probability (0 to 1).")

        # Build an input form based on columns available (simple approach)
        # We'll use typical columns from Telco dataset; if missing, we skip them.
        with st.form("predict_form"):
            cols = st.columns(3)

            def pick(col, options, idx, label=None):
                return cols[idx].selectbox(label or col, options)

            def number(col, value, idx, label=None, minv=None, maxv=None):
                return cols[idx].number_input(label or col, value=value, min_value=minv, max_value=maxv)

            row = {}

            # Numeric
            if "tenure" in df.columns:
                row["tenure"] = number("tenure", float(df["tenure"].median()), 0, "Tenure (months)", 0.0, 72.0)
            if "MonthlyCharges" in df.columns:
                row["MonthlyCharges"] = number("MonthlyCharges", float(df["MonthlyCharges"].median()), 1, "Monthly Charges", 0.0, 200.0)
            if "TotalCharges" in df.columns:
                row["TotalCharges"] = number("TotalCharges", float(df["TotalCharges"].median()), 2, "Total Charges", 0.0, 10000.0)

            # Categorical (common)
            cat_candidates = [
                "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
                "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"
            ]
            cat_ui = [c for c in cat_candidates if c in df.columns]

            # render remaining in a simple grid
            # We'll cycle columns 0,1,2 for layout.
            for i, c in enumerate(cat_ui):
                opts = sorted(df[c].dropna().astype(str).unique().tolist())
                row[c] = st.selectbox(c, opts, key=f"sel_{c}")

            submitted = st.form_submit_button("Predict churn probability")

        if submitted:
            X_one = pd.DataFrame([row])
            # Ensure numeric conversion safety
            for c in ["tenure", "MonthlyCharges", "TotalCharges"]:
                if c in X_one.columns:
                    X_one[c] = pd.to_numeric(X_one[c], errors="coerce")
            prob = float(clf.predict_proba(X_one)[0, 1])
            st.success(f"Predicted churn probability: **{prob:.2f}**")

            if prob >= 0.70:
                st.warning("High risk customer → consider retention offer, proactive support, or contract upgrade.")
            elif prob >= 0.40:
                st.info("Medium risk customer → monitor, targeted engagement.")
            else:
                st.write("Low risk customer → maintain experience.")

        st.markdown("### Predict churn risk for the *filtered* customers")
        if len(df_filtered) > 0:
            drop_cols = [c for c in ["customerID", "Churn", "ChurnFlag"] if c in df_filtered.columns]
            Xf = df_filtered.drop(columns=drop_cols)
            probs = clf.predict_proba(Xf)[:, 1]
            df_out = df_filtered.copy()
            df_out["Predicted_Churn_Prob"] = probs
            st.dataframe(
                df_out.sort_values("Predicted_Churn_Prob", ascending=False).head(30),
                use_container_width=True,
                height=420
            )
            st.caption("Top 30 highest-risk customers (within current slicer filters).")

    # ---------------- Data Preview ----------------
    with tabs[3]:
        st.subheader("Data preview")
        st.write("This helps students connect columns to analysis logic.")
        st.dataframe(df_filtered.head(200), use_container_width=True, height=520)

        st.markdown("### Quick notes (preprocessing)")
        st.markdown(
            "- **Missing values**: handled using SimpleImputer (median for numeric, most-frequent for categorical)\n"
            "- **Scaling**: StandardScaler applied to numeric columns (tenure, charges)\n"
            "- **Encoding**: OneHotEncoder converts categorical columns to dummy variables\n"
            "- **Model**: Logistic Regression (interpretable baseline)"
        )


if __name__ == "__main__":
    main()
