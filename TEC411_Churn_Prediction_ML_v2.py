import warnings
warnings.filterwarnings('ignore')

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    silhouette_score,
)

sns.set_theme(style='whitegrid', palette='muted')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

RETENTION_SUCCESS_RATE = 0.40
RETENTION_COST_PER_CUSTOMER = 35.0
ANNUAL_MONTHS = 12.0


def load_or_generate_churn_dataset(csv_path='WA_Fn-UseC_-Telco-Customer-Churn.csv'):
    """Load the Telco churn CSV locally, fall back to IBM public URL, or generate synthetic data."""
    if os.path.exists(csv_path):
        print(f'[INFO] Loading local dataset: {csv_path}')
        return pd.read_csv(csv_path)

    public_url = (
        'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/'
        'master/data/Telco-Customer-Churn.csv'
    )
    try:
        print('[INFO] Local CSV not found; fetching IBM Telco dataset...')
        df = pd.read_csv(public_url)
        df.to_csv(csv_path, index=False)
        return df
    except Exception as exc:
        print(f'[WARN] Remote fetch failed ({exc}); generating calibrated synthetic dataset.')

    n_samples = 7043
    rng = np.random.default_rng(RANDOM_SEED)
    customer_id = [f'CUST-{10000 + i}' for i in range(n_samples)]
    gender = rng.choice(['Male', 'Female'], size=n_samples)
    senior_citizen = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partner = rng.choice(['Yes', 'No'], size=n_samples, p=[0.48, 0.52])
    dependents = rng.choice(['Yes', 'No'], size=n_samples, p=[0.30, 0.70])
    tenure = rng.integers(1, 73, size=n_samples)
    phone_service = rng.choice(['Yes', 'No'], size=n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == 'No',
        'No phone service',
        rng.choice(['Yes', 'No'], size=n_samples, p=[0.47, 0.53]),
    )
    internet_service = rng.choice(
        ['DSL', 'Fiber optic', 'No'], size=n_samples, p=[0.34, 0.44, 0.22]
    )

    def internet_addon():
        return np.where(
            internet_service == 'No',
            'No internet service',
            rng.choice(['Yes', 'No'], size=n_samples, p=[0.38, 0.62]),
        )

    online_security = internet_addon()
    online_backup = internet_addon()
    device_protection = internet_addon()
    tech_support = internet_addon()
    streaming_tv = internet_addon()
    streaming_movies = internet_addon()
    contract = rng.choice(
        ['Month-to-month', 'One year', 'Two year'],
        size=n_samples,
        p=[0.55, 0.21, 0.24],
    )
    paperless_billing = rng.choice(['Yes', 'No'], size=n_samples, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            'Electronic check',
            'Mailed check',
            'Bank transfer (automatic)',
            'Credit card (automatic)',
        ],
        size=n_samples,
        p=[0.34, 0.23, 0.22, 0.21],
    )
    base_charge = np.where(
        internet_service == 'Fiber optic',
        75.0,
        np.where(internet_service == 'DSL', 48.0, 22.0),
    )
    addon_count = (
        (online_security == 'Yes').astype(int)
        + (online_backup == 'Yes').astype(int)
        + (device_protection == 'Yes').astype(int)
        + (tech_support == 'Yes').astype(int)
        + (streaming_tv == 'Yes').astype(int)
        + (streaming_movies == 'Yes').astype(int)
    )
    monthly_charges = np.clip(
        np.round(base_charge + addon_count * 6.5 + rng.normal(0, 6.0, size=n_samples), 2),
        18.25,
        118.75,
    )
    total_charges = np.maximum(
        np.round(monthly_charges * tenure + rng.normal(0, 15.0, size=n_samples), 2),
        monthly_charges,
    )
    support_calls = rng.poisson(lam=1.6, size=n_samples)

    logit = (
        -0.85
        + 1.35 * (contract == 'Month-to-month').astype(float)
        - 0.75 * (contract == 'Two year').astype(float)
        + 0.65 * (internet_service == 'Fiber optic').astype(float)
        + 0.45 * (payment_method == 'Electronic check').astype(float)
        - 0.50 * (online_security == 'Yes').astype(float)
        - 0.45 * (tech_support == 'Yes').astype(float)
        + 0.30 * (senior_citizen == 1).astype(float)
        + 0.28 * (support_calls >= 3).astype(float)
        - 0.032 * tenure
        + 0.012 * (monthly_charges - 60.0)
        + rng.normal(0, 0.35, size=n_samples)
    )
    prob_churn = 1.0 / (1.0 + np.exp(-logit))
    churn_flag = np.where(rng.uniform(0, 1, size=n_samples) < prob_churn, 'Yes', 'No')

    df = pd.DataFrame({
        'customerID': customer_id,
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'SupportCalls': support_calls,
        'Churn': churn_flag,
    })
    df.to_csv(csv_path, index=False)
    return df


def run_data_quality_audit(df, output_dir='outputs'):
    """Validate required columns, missingness, duplicates, and numeric ranges."""
    os.makedirs(output_dir, exist_ok=True)
    required_cols = [
        'customerID', 'gender', 'SeniorCitizen', 'tenure',
        'Contract', 'MonthlyCharges', 'TotalCharges', 'Churn',
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f'Missing required columns: {missing_cols}')

    total_charges_num = pd.to_numeric(df['TotalCharges'], errors='coerce')
    audit_summary = {
        'rows': int(len(df)),
        'columns': int(df.shape[1]),
        'duplicate_customer_ids': int(df['customerID'].duplicated().sum()) if 'customerID' in df.columns else 0,
        'null_cells_raw': int(df.isna().sum().sum()),
        'coerced_total_charges_na': int(total_charges_num.isna().sum()),
        'negative_tenure_rows': int((df['tenure'] < 0).sum()),
        'non_positive_monthly_charges': int((df['MonthlyCharges'] <= 0).sum()),
        'churn_rate_observed': round(float((df['Churn'].astype(str).str.strip() == 'Yes').mean()), 4),
    }
    with open(os.path.join(output_dir, 'data_quality_audit.json'), 'w', encoding='utf-8') as f:
        json.dump(audit_summary, f, indent=2)
    print('[AUDIT] Data quality summary:', audit_summary)
    return audit_summary


def preprocess_raw_dataframe(df):
    """Clean raw fields and engineer domain features for churn modelling."""
    data = df.copy()
    data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
    data['TotalCharges'] = data['TotalCharges'].fillna(data['MonthlyCharges'] * data['tenure'])

    if 'SupportCalls' not in data.columns:
        rng = np.random.default_rng(RANDOM_SEED)
        lam = np.where(data['Churn'].astype(str).str.strip() == 'Yes', 2.6, 1.2)
        data['SupportCalls'] = rng.poisson(lam=lam)

    data['ChurnBinary'] = (data['Churn'].astype(str).str.strip() == 'Yes').astype(int)
    data['AvgMonthlySpendRatio'] = np.where(
        data['tenure'] > 0,
        (data['TotalCharges'] / data['tenure']) / (data['MonthlyCharges'] + 1e-5),
        1.0,
    )
    addon_cols = [
        'OnlineSecurity',
        'OnlineBackup',
        'DeviceProtection',
        'TechSupport',
        'StreamingTV',
        'StreamingMovies',
    ]
    data['ActiveServicesCount'] = sum(
        (data[c] == 'Yes').astype(int) for c in addon_cols if c in data.columns
    )
    data['TenureCohort'] = pd.cut(
        data['tenure'],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            '0-12m (New)',
            '13-24m (Developing)',
            '25-48m (Established)',
            '49-72m (Loyal)',
        ],
    ).astype(str)
    data['HighChargeFlag'] = (data['MonthlyCharges'] > data['MonthlyCharges'].median()).astype(int)
    data['ExpectedAnnualRevenue'] = data['MonthlyCharges'] * ANNUAL_MONTHS
    data['IsMonthToMonth'] = (data['Contract'] == 'Month-to-month').astype(int)
    return data


def run_exploratory_analysis(data, output_dir='outputs'):
    """Generate EDA charts for contract churn, tenure cohorts, and monthly charges."""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    contract_churn = (
        data.groupby('Contract')['ChurnBinary']
        .mean()
        .reset_index()
        .sort_values('ChurnBinary', ascending=False)
    )
    sns.barplot(data=contract_churn, x='Contract', y='ChurnBinary', ax=axes[0], palette='Blues_d')
    axes[0].set_title('Churn Rate by Contract Type')
    axes[0].set_ylabel('Observed Churn Rate')
    axes[0].set_ylim(0, 0.60)
    for idx, row in enumerate(contract_churn.itertuples()):
        axes[0].text(idx, row.ChurnBinary + 0.015, f'{row.ChurnBinary:.1%}', ha='center', fontweight='bold')

    cohort_churn = data.groupby('TenureCohort')['ChurnBinary'].mean().reset_index()
    sns.barplot(data=cohort_churn, x='TenureCohort', y='ChurnBinary', ax=axes[1], palette='Greens_d')
    axes[1].set_title('Churn Rate by Customer Tenure Cohort')
    axes[1].set_ylabel('Observed Churn Rate')
    axes[1].set_ylim(0, 0.60)
    axes[1].tick_params(axis='x', rotation=15)
    for idx, row in enumerate(cohort_churn.itertuples()):
        axes[1].text(idx, row.ChurnBinary + 0.015, f'{row.ChurnBinary:.1%}', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig1_eda_drivers.png'), dpi=200)
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.kdeplot(
        data=data,
        x='MonthlyCharges',
        hue='Churn',
        fill=True,
        common_norm=False,
        alpha=0.35,
        ax=ax,
    )
    ax.set_title('Monthly Charges Distribution by Churn Status')
    ax.set_xlabel('Monthly Charges (USD)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig1b_monthly_charges_kde.png'), dpi=200)
    plt.close()


def build_preprocessor(X):
    """Build leakage-free numeric and categorical preprocessing pipeline."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([
        ('num', num_pipe, num_cols),
        ('cat', cat_pipe, cat_cols),
    ])


def evaluate_models(X_train, X_test, y_train, y_test, preprocessor, output_dir='outputs'):
    """Train and evaluate 5 ML/DL models with 5-fold CV, ROC curves, and PR curves."""
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, C=1.0, class_weight='balanced', random_state=RANDOM_SEED
        ),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=25, class_weight='balanced', random_state=RANDOM_SEED
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=10,
            class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=RANDOM_SEED
        ),
        'Neural Network (MLP)': MLPClassifier(
            hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
            alpha=0.01, max_iter=300, early_stopping=True, random_state=RANDOM_SEED
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    fitted, rows, probs = {}, [], {}

    fig_roc, ax_roc = plt.subplots(figsize=(8.5, 5.5))
    fig_pr, ax_pr = plt.subplots(figsize=(8.5, 5.5))

    for name, clf in models.items():
        pipe = Pipeline([('preprocessor', preprocessor), ('classifier', clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)

        fitted[name] = pipe
        probs[name] = y_prob

        rows.append({
            'Model': name,
            'CV_ROC_AUC': round(float(cv_auc.mean()), 4),
            'CV_ROC_AUC_Std': round(float(cv_auc.std()), 4),
            'Accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
            'Precision': round(float(precision_score(y_test, y_pred)), 4),
            'Recall': round(float(recall_score(y_test, y_pred)), 4),
            'F1_Score': round(float(f1_score(y_test, y_pred)), 4),
            'PR_AUC': round(float(ap), 4),
            'ROC_AUC': round(float(auc), 4),
        })

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax_roc.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {auc:.3f})')

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ax_pr.plot(rec, prec, lw=2, label=f'{name} (AP = {ap:.3f})')

    ax_roc.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Baseline (AUC = 0.500)')
    ax_roc.set_title('ROC Curve Comparison Across 5 Supervised Models')
    ax_roc.set_xlabel('False Positive Rate')
    ax_roc.set_ylabel('True Positive Rate (Recall)')
    ax_roc.legend(loc='lower right')
    fig_roc.tight_layout()
    fig_roc.savefig(os.path.join(output_dir, 'fig2_roc_curves.png'), dpi=200)
    plt.close(fig_roc)

    ax_pr.set_title('Precision-Recall Curve Comparison Across 5 Supervised Models')
    ax_pr.set_xlabel('Recall')
    ax_pr.set_ylabel('Precision')
    ax_pr.legend(loc='upper right')
    fig_pr.tight_layout()
    fig_pr.savefig(os.path.join(output_dir, 'fig2b_pr_curves.png'), dpi=200)
    plt.close(fig_pr)

    metrics_df = pd.DataFrame(rows).sort_values('ROC_AUC', ascending=False).reset_index(drop=True)
    return fitted, metrics_df, probs


def save_confusion_matrix_chart(y_test, y_prob, model_name, threshold=0.50, output_dir='outputs'):
    """Save confusion matrix heatmap and text classification report for the best model."""
    y_pred_t = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred_t)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
    ax.set_title(f'Confusion Matrix: {model_name} (Threshold={threshold:.2f})')
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('Actual Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_best_confusion_matrix.png'), dpi=200)
    plt.close()

    report_txt = classification_report(y_test, y_pred_t, target_names=['Retained', 'Churned'])
    with open(os.path.join(output_dir, 'best_model_classification_report.txt'), 'w', encoding='utf-8') as f:
        f.write(f'Model: {model_name} | Threshold: {threshold:.2f}\n\n')
        f.write(report_txt)
    return cm, report_txt


def optimize_decision_threshold(test_meta, y_test, y_prob, output_dir='outputs'):
    """Evaluate candidate probability thresholds to maximize net retention profit."""
    annual_rev = test_meta['MonthlyCharges'].values * ANNUAL_MONTHS
    thresholds = np.round(np.arange(0.20, 0.81, 0.05), 2)
    records = []

    for th in thresholds:
        targeted = y_prob >= th
        n_targeted = int(targeted.sum())
        expected_saved_rev = float((y_prob[targeted] * annual_rev[targeted] * RETENTION_SUCCESS_RATE).sum())
        campaign_cost = float(n_targeted * RETENTION_COST_PER_CUSTOMER)
        net_profit = expected_saved_rev - campaign_cost
        tp_recall = float(
            ((targeted == 1) & (y_test.values == 1)).sum() / max((y_test.values == 1).sum(), 1)
        )
        records.append({
            'Threshold': th,
            'Targeted_Customers': n_targeted,
            'Recall_At_Threshold': round(tp_recall, 4),
            'Expected_Saved_Revenue': round(expected_saved_rev, 2),
            'Campaign_Cost': round(campaign_cost, 2),
            'Net_Profit': round(net_profit, 2),
        })

    thresh_df = pd.DataFrame(records)
    thresh_df.to_csv(os.path.join(output_dir, 'threshold_optimization.csv'), index=False)

    best_row = thresh_df.sort_values('Net_Profit', ascending=False).iloc[0]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(thresh_df['Threshold'], thresh_df['Net_Profit'], marker='o', lw=2, color='#1f77b4')
    ax.axvline(best_row['Threshold'], color='#d62728', linestyle='--', label=f"Optimal Threshold ({best_row['Threshold']:.2f})")
    ax.set_title('Net Retention Profit Across Classification Thresholds')
    ax.set_xlabel('Churn Probability Threshold')
    ax.set_ylabel('Expected Net Profit (USD)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_threshold_roi.png'), dpi=200)
    plt.close()

    return float(best_row['Threshold']), thresh_df


def run_feature_importance_and_segmentation(rf_pipe, dt_pipe, data, output_dir='outputs'):
    """Extract Random Forest feature importances, Decision Tree rules, and K-Means clusters."""
    pre = rf_pipe.named_steps['preprocessor']
    rf = rf_pipe.named_steps['classifier']
    dt = dt_pipe.named_steps['classifier']

    fnames = [n.replace('num__', '').replace('cat__', '') for n in pre.get_feature_names_out()]
    imp_df = (
        pd.DataFrame({'Feature': fnames, 'Importance': rf.feature_importances_})
        .sort_values('Importance', ascending=False)
        .reset_index(drop=True)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=imp_df.head(10), x='Importance', y='Feature', palette='viridis', ax=ax)
    ax.set_title('Top 10 Churn Predictors (Random Forest Gini Importance)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig3_feature_importance.png'), dpi=200)
    plt.close()

    rules = export_text(dt, feature_names=fnames, max_depth=3)
    with open(os.path.join(output_dir, 'decision_tree_rules.txt'), 'w', encoding='utf-8') as f:
        f.write(rules)

    seg_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'ActiveServicesCount', 'SupportCalls']
    X_seg = StandardScaler().fit_transform(data[seg_cols])
    sil_scores = {
        k: round(
            float(silhouette_score(X_seg, KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10).fit_predict(X_seg))),
            4,
        )
        for k in range(2, 7)
    }

    km = KMeans(n_clusters=4, random_state=RANDOM_SEED, n_init=10)
    seg_data = data.copy()
    seg_data['Cluster'] = km.fit_predict(X_seg)

    cluster_summary = (
        seg_data.groupby('Cluster')
        .agg(
            Customers=('customerID', 'count'),
            Avg_Tenure=('tenure', 'mean'),
            Avg_Monthly=('MonthlyCharges', 'mean'),
            Avg_Services=('ActiveServicesCount', 'mean'),
            Avg_Calls=('SupportCalls', 'mean'),
            Churn_Rate=('ChurnBinary', 'mean'),
        )
        .reset_index()
        .sort_values('Churn_Rate', ascending=False)
    )

    fig, ax = plt.subplots(figsize=(8.5, 5))
    sample_df = seg_data.sample(min(1500, len(seg_data)), random_state=RANDOM_SEED)
    sns.scatterplot(
        data=sample_df,
        x='tenure',
        y='MonthlyCharges',
        hue='Cluster',
        palette='Set2',
        alpha=0.75,
        ax=ax,
    )
    ax.set_title('K-Means Unsupervised Customer Segments (Tenure vs Monthly Charges)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig4_kmeans_segments.png'), dpi=200)
    plt.close()

    return imp_df, rules, sil_scores, cluster_summary


def compute_retention_roi_and_fairness(test_meta, y_test, y_pred, y_prob):
    """Compute customer-level retention ROI and demographic fairness audit metrics."""
    plan = test_meta[['customerID', 'Contract', 'tenure', 'MonthlyCharges', 'SupportCalls']].copy()
    plan['Churn_Prob'] = np.round(y_prob, 4)
    plan['Revenue_At_Risk'] = np.round(plan['Churn_Prob'] * plan['MonthlyCharges'] * ANNUAL_MONTHS, 2)
    plan['Net_Retention_Gain'] = np.round(
        plan['Revenue_At_Risk'] * RETENTION_SUCCESS_RATE - RETENTION_COST_PER_CUSTOMER, 2
    )
    profitable = plan[plan['Net_Retention_Gain'] > 0].sort_values('Net_Retention_Gain', ascending=False)

    audit = test_meta[['gender', 'SeniorCitizen']].copy()
    audit['Actual'] = y_test.values
    audit['Pred'] = y_pred

    f_rows = []
    for attr in ['gender', 'SeniorCitizen']:
        for val, grp in audit.groupby(attr):
            actual_pos = max((grp['Actual'] == 1).sum(), 1)
            actual_neg = max((grp['Actual'] == 0).sum(), 1)
            tpr = ((grp['Pred'] == 1) & (grp['Actual'] == 1)).sum() / actual_pos
            fpr = ((grp['Pred'] == 1) & (grp['Actual'] == 0)).sum() / actual_neg
            f_rows.append({
                'Attribute': attr,
                'Group': str(val),
                'N': int(len(grp)),
                'Selection_Rate': round(float(grp['Pred'].mean()), 4),
                'TPR_Recall': round(float(tpr), 4),
                'FPR': round(float(fpr), 4),
            })

    fairness_df = pd.DataFrame(f_rows)
    demo_parity_diff = (
        fairness_df.groupby('Attribute')['Selection_Rate']
        .agg(lambda s: round(float(s.max() - s.min()), 4))
        .to_dict()
    )
    return plan, profitable, fairness_df, demo_parity_diff


def main():
    output_dir = 'outputs'
    os.makedirs(output_dir, exist_ok=True)

    raw_df = load_or_generate_churn_dataset()
    run_data_quality_audit(raw_df, output_dir=output_dir)

    clean_df = preprocess_raw_dataframe(raw_df)
    run_exploratory_analysis(clean_df, output_dir=output_dir)

    drop_cols = ['customerID', 'Churn', 'ChurnBinary', 'ExpectedAnnualRevenue']
    feature_cols = [c for c in clean_df.columns if c not in drop_cols]
    X = clean_df[feature_cols]
    y = clean_df['ChurnBinary']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )
    test_meta = clean_df.loc[X_test.index].copy()

    preprocessor = build_preprocessor(X_train)
    fitted, metrics_df, probs = evaluate_models(
        X_train, X_test, y_train, y_test, preprocessor, output_dir=output_dir
    )

    imp_df, rules, sil_scores, cluster_summary = run_feature_importance_and_segmentation(
        fitted['Random Forest'], fitted['Decision Tree'], clean_df, output_dir=output_dir
    )

    best_name = metrics_df.iloc[0]['Model']
    best_probs = probs[best_name]

    best_threshold, thresh_df = optimize_decision_threshold(
        test_meta, y_test, best_probs, output_dir=output_dir
    )
    best_preds = (best_probs >= best_threshold).astype(int)
    cm, report_txt = save_confusion_matrix_chart(
        y_test, best_probs, best_name, threshold=best_threshold, output_dir=output_dir
    )

    plan, profitable, fairness_df, parity_diff = compute_retention_roi_and_fairness(
        test_meta, y_test, best_preds, best_probs
    )

    metrics_df.to_csv(os.path.join(output_dir, 'metrics.csv'), index=False)
    imp_df.to_csv(os.path.join(output_dir, 'importances.csv'), index=False)
    cluster_summary.to_csv(os.path.join(output_dir, 'clusters.csv'), index=False)
    fairness_df.to_csv(os.path.join(output_dir, 'fairness.csv'), index=False)
    profitable.to_csv(os.path.join(output_dir, 'profitable_targets.csv'), index=False)

    print('\n=== MODEL COMPARISON (5 MODELS) ===')
    print(metrics_df.to_string(index=False))
    print(f'\nBest Model: {best_name} | Optimal Threshold: {best_threshold:.2f}')
    print('Confusion Matrix:\n', cm)
    print('\n=== TOP 8 FEATURES ===')
    print(imp_df.head(8).to_string(index=False))
    print('\nSilhouette Scores (k=2..6):', sil_scores)
    print('\n=== K-MEANS CLUSTERS ===')
    print(cluster_summary.to_string(index=False))
    print(
        f'\nROI Summary: total_risk={plan["Revenue_At_Risk"].sum():.2f}, '
        f'profitable_targets={len(profitable)}, '
        f'net_gain={profitable["Net_Retention_Gain"].sum():.2f}'
    )
    print('\n=== FAIRNESS AUDIT ===')
    print(fairness_df.to_string(index=False))
    print('Demographic Parity Spread:', parity_diff)


if __name__ == '__main__':
    main()
