import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="InsureIQ", page_icon="🏥", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%); }
.metric-box { background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(168,85,247,0.2)); border: 1px solid rgba(139,92,246,0.4); border-radius: 12px; padding: 18px 12px; text-align: center; }
.metric-val { font-size: 1.8rem; font-weight: 700; color: #a78bfa; }
.metric-label { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1.2px; margin-top: 4px; }
.pred-box { background: linear-gradient(135deg, #4f46e5, #7c3aed, #9333ea); border-radius: 20px; padding: 40px; text-align: center; box-shadow: 0 25px 60px rgba(139,92,246,0.45); margin: 28px 0; }
.pred-amount { font-size: 3.8rem; font-weight: 800; color: white; letter-spacing: -1px; }
.pred-label { font-size: 0.9rem; color: rgba(255,255,255,0.75); margin-bottom: 6px; letter-spacing: 1px; text-transform: uppercase; }
.risk-low { background: rgba(16,185,129,0.25); border: 1px solid #10b981; color: #10b981; border-radius: 50px; padding: 6px 20px; font-weight: 600; }
.risk-medium { background: rgba(245,158,11,0.25); border: 1px solid #f59e0b; color: #f59e0b; border-radius: 50px; padding: 6px 20px; font-weight: 600; }
.risk-high { background: rgba(239,68,68,0.25); border: 1px solid #ef4444; color: #ef4444; border-radius: 50px; padding: 6px 20px; font-weight: 600; }
.section-title { font-size: 1.1rem; font-weight: 700; color: #a78bfa; margin-bottom: 16px; padding-bottom: 8px; border-bottom: 1px solid rgba(139,92,246,0.3); }
.insight-row { display: flex; align-items: center; background: rgba(255,255,255,0.04); border-radius: 10px; padding: 12px 16px; margin-bottom: 8px; border-left: 3px solid #6366f1; }
.card { background: rgba(255,255,255,0.05); border: 1px solid rgba(139,92,246,0.25); border-radius: 16px; padding: 24px; margin-bottom: 20px; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════
#  TRAIN FUNCTION
# ══════════════════════════════════════════
@st.cache_resource
def get_model():
    df = pd.read_csv('insurance.csv')
    df_cleaned = df.copy()
    df_cleaned.drop_duplicates(inplace=True)
    df_cleaned['sex']    = df_cleaned['sex'].map({'male': 0, 'female': 1})
    df_cleaned['smoker'] = df_cleaned['smoker'].map({'no': 0, 'yes': 1})
    df_cleaned.rename(columns={'sex': 'is_female', 'smoker': 'is_smoker'}, inplace=True)
    df_cleaned = pd.get_dummies(df_cleaned, columns=['region'])
    df_cleaned = df_cleaned.astype(int)
    df_cleaned['bmi_category'] = pd.cut(df_cleaned['bmi'],
        bins=[-float('inf'), 18.5, 25, 30, float('inf')],
        labels=['Underweight', 'Normal', 'Overweight', 'Obese'])
    df_cleaned['age_group'] = pd.cut(df_cleaned['age'],
        bins=[0, 25, 40, 55, float('inf')],
        labels=['Young', 'Adult', 'Middle_Aged', 'Senior'])
    df_cleaned['risk_score'] = (df_cleaned['is_smoker'] * 3 +
        (df_cleaned['bmi'] > 30).astype(int) * 2 +
        (df_cleaned['age'] > 50).astype(int))
    df_cleaned = pd.get_dummies(df_cleaned, columns=['bmi_category', 'age_group'])
    df_cleaned = df_cleaned.astype(int)

    FEATURES   = ['age', 'is_female', 'bmi', 'children', 'is_smoker',
                  'risk_score', 'region_southeast', 'bmi_category_Obese', 'age_group_Senior']
    SCALE_COLS = ['age', 'bmi', 'children', 'risk_score']

    X = df_cleaned[FEATURES]
    y = df_cleaned['charges']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler  = StandardScaler()
    X_train = X_train.copy()
    X_test  = X_test.copy()
    X_train[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
    X_test[SCALE_COLS]  = scaler.transform(X_test[SCALE_COLS])

    X_train_np = np.hstack([np.ones((X_train.shape[0], 1)), X_train.values])
    X_test_np  = np.hstack([np.ones((X_test.shape[0],  1)), X_test.values])
    y_train_np = y_train.values.reshape(-1, 1)
    y_test_np  = y_test.values.reshape(-1, 1)

    def hypothesis(X, theta):   return X @ theta
    def compute_cost(X, y, theta):
        m = len(y)
        return (1/(2*m)) * np.sum((hypothesis(X, theta) - y)**2)
    def gradient_descent(X, y, theta, lr, iters):
        m = len(y)
        cost_history, grad_history = [], []
        for _ in range(iters):
            errors   = hypothesis(X, theta) - y
            gradient = (1/m) * (X.T @ errors)
            theta    = theta - lr * gradient
            cost_history.append(compute_cost(X, y, theta))
            grad_history.append(np.linalg.norm(gradient))
        return theta, cost_history, grad_history

    theta_init = np.zeros((X_train_np.shape[1], 1))
    theta, cost_history, grad_history = gradient_descent(
        X_train_np, y_train_np, theta_init, lr=0.05, iters=5000)

    y_pred = hypothesis(X_test_np, theta).flatten()
    y_true = y_test_np.flatten()
    rmse   = np.sqrt(np.mean((y_pred - y_true)**2))
    mae    = np.mean(np.abs(y_pred - y_true))
    r2     = 1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - y_true.mean())**2)

    return {
        'theta': theta, 'scaler': scaler,
        'cost_history': cost_history, 'grad_history': grad_history,
        'metrics': {'rmse': round(rmse,2), 'mae': round(mae,2), 'r2': round(r2,4)},
        'scale_cols': SCALE_COLS
    }

with st.spinner('Training model... please wait'):
    model = get_model()

theta        = model['theta']
scaler       = model['scaler']
metrics      = model['metrics']
cost_history = model['cost_history']
grad_history = model['grad_history']

# ══════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════
st.markdown("""
<div style='padding: 10px 0 20px;'>
    <h1 style='color:white; font-size:2rem; font-weight:800; margin:0;'>🏥 InsureIQ</h1>
    <p style='color:#94a3b8; margin-top:6px;'>NumPy Linear Regression from scratch · Gradient Descent · Feature Engineering</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="metric-box"><div class="metric-val">${metrics["rmse"]:,.0f}</div><div class="metric-label">RMSE</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="metric-box"><div class="metric-val">${metrics["mae"]:,.0f}</div><div class="metric-label">MAE</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric-box"><div class="metric-val">{metrics["r2"]}</div><div class="metric-label">R² Score</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="metric-box"><div class="metric-val">5000</div><div class="metric-label">Iterations</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📈 Model Training", "📊 Insights"])

# ══════════════════════════════════════════
#  TAB 1 — PREDICTION
# ══════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">👤 Enter Your Details</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        age      = st.slider("Age", 18, 64, 35)
        sex      = st.selectbox("Sex", ["Male", "Female"])
        children = st.slider("Number of Children", 0, 5, 1)

    with col2:
        bmi    = st.slider("BMI", 10.0, 55.0, 27.0, step=0.1)
        smoker = st.selectbox("Smoker", ["No", "Yes"])
        region = st.selectbox("Region", ["Northeast", "Northwest", "Southeast", "Southwest"])

    with col3:
        if   bmi < 18.5: bmi_label, bmi_color = "Underweight", "#60a5fa"
        elif bmi < 25:   bmi_label, bmi_color = "Normal",      "#10b981"
        elif bmi < 30:   bmi_label, bmi_color = "Overweight",  "#f59e0b"
        else:            bmi_label, bmi_color = "Obese",       "#ef4444"

        st.markdown(f"""
        <div style='background:rgba(255,255,255,0.04); border-radius:12px; padding:20px;
                    border-left: 4px solid {bmi_color}; margin-top:8px;'>
            <div style='color:#94a3b8; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px;'>BMI Category</div>
            <div style='color:{bmi_color}; font-size:1.5rem; font-weight:700; margin-top:6px;'>{bmi_label}</div>
            <div style='color:#64748b; font-size:0.8rem; margin-top:4px;'>BMI: {bmi}</div>
        </div>
        <div style='background:rgba(255,255,255,0.04); border-radius:12px; padding:20px;
                    border-left: 4px solid #6366f1; margin-top:12px;'>
            <div style='color:#94a3b8; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px;'>Risk Score</div>
            <div style='color:#a78bfa; font-size:1.5rem; font-weight:700; margin-top:6px;'>
                {int((1 if smoker=="Yes" else 0)*3 + int(bmi>30)*2 + int(age>50))} / 6
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮  Predict My Insurance Charge", use_container_width=True)

    if predict_btn:
        is_female        = 1 if sex    == 'Female'    else 0
        is_smoker        = 1 if smoker == 'Yes'       else 0
        region_southeast = 1 if region == 'Southeast' else 0
        bmi_obese        = 1 if bmi    >= 30          else 0
        age_senior       = 1 if age    >= 55          else 0
        risk_score       = is_smoker * 3 + int(bmi > 30) * 2 + int(age > 50)

        raw    = np.array([[age, bmi, children, risk_score]], dtype=float)
        scaled = scaler.transform(raw)
        age_s, bmi_s, children_s, risk_s = scaled[0]

        row   = np.array([[age_s, is_female, bmi_s, children_s, is_smoker,
                            risk_s, region_southeast, bmi_obese, age_senior]])
        row_b = np.hstack([np.ones((1, 1)), row])
        pred  = float((row_b @ theta)[0][0])

        if   risk_score <= 1: risk_label, risk_class = "Low Risk",    "risk-low"
        elif risk_score <= 3: risk_label, risk_class = "Medium Risk", "risk-medium"
        else:                 risk_label, risk_class = "High Risk",   "risk-high"

        st.markdown(f"""
        <div class="pred-box">
            <div class="pred-label">Estimated Annual Insurance Charge</div>
            <div class="pred-amount">${pred:,.2f}</div>
            <div class="pred-label" style="margin-top:8px;">per year</div>
            <br>
            <span class="{risk_class}">{risk_label} · Risk Score: {risk_score}/6</span>
        </div>
        """, unsafe_allow_html=True)

        cb1, cb2, cb3 = st.columns(3)
        cb1.markdown(f'<div class="metric-box"><div class="metric-val">${pred/12:,.0f}</div><div class="metric-label">Per Month</div></div>', unsafe_allow_html=True)
        cb2.markdown(f'<div class="metric-box"><div class="metric-val">${pred/52:,.0f}</div><div class="metric-label">Per Week</div></div>', unsafe_allow_html=True)
        cb3.markdown(f'<div class="metric-box"><div class="metric-val">${pred/365:,.0f}</div><div class="metric-label">Per Day</div></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════
#  TAB 2 — MODEL TRAINING
# ══════════════════════════════════════════
with tab2:
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-title">📉 Cost Convergence</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7,4))
        fig.patch.set_alpha(0); ax.patch.set_alpha(0)
        ax.plot(cost_history, color='#818cf8', linewidth=2)
        ax.fill_between(range(len(cost_history)), cost_history, alpha=0.15, color='#818cf8')
        ax.set_xlabel('Iteration', color='#94a3b8')
        ax.set_ylabel('Cost J(θ)', color='#94a3b8')
        ax.tick_params(colors='#64748b')
        for s in ax.spines.values(): s.set_edgecolor('#334155')
        st.pyplot(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">📐 Gradient Magnitude</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(7,4))
        fig2.patch.set_alpha(0); ax2.patch.set_alpha(0)
        ax2.plot(grad_history, color='#f472b6', linewidth=2)
        ax2.fill_between(range(len(grad_history)), grad_history, alpha=0.15, color='#f472b6')
        ax2.set_xlabel('Iteration', color='#94a3b8')
        ax2.set_ylabel('||∇J||', color='#94a3b8')
        ax2.tick_params(colors='#64748b')
        for s in ax2.spines.values(): s.set_edgecolor('#334155')
        st.pyplot(fig2, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">📐 Mathematics</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.markdown('<div class="card" style="text-align:center;"><div style="color:#a78bfa;font-weight:700;margin-bottom:12px;">Hypothesis</div><div style="font-size:1.1rem;color:white;font-family:monospace;">h(X) = X · θ</div></div>', unsafe_allow_html=True)
    m2.markdown('<div class="card" style="text-align:center;"><div style="color:#a78bfa;font-weight:700;margin-bottom:12px;">Cost Function</div><div style="font-size:1rem;color:white;font-family:monospace;">J = 1/2m · Σ(h(xᵢ)−yᵢ)²</div></div>', unsafe_allow_html=True)
    m3.markdown('<div class="card" style="text-align:center;"><div style="color:#a78bfa;font-weight:700;margin-bottom:12px;">Gradient Descent</div><div style="font-size:1rem;color:white;font-family:monospace;">θ = θ − α · ∂J/∂θ</div></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════
#  TAB 3 — INSIGHTS
# ══════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">💡 Key Findings</div>', unsafe_allow_html=True)
    for icon, title, desc in [
        ("🚬","Smokers pay 3–4× more",        "Strongest single predictor"),
        ("⚖️","BMI > 30 sharply raises cost",  "2nd most impactful feature"),
        ("👴","Age is 2nd strongest factor",    "Older = higher baseline charges"),
        ("🌍","Region has minimal impact",      "Southeast slightly higher"),
        ("👶","More children → slightly higher","Small but consistent effect"),
        ("⚧", "Gender has very little impact",  "Not a significant predictor"),
    ]:
        st.markdown(f"""
        <div class="insight-row">
            <span style="font-size:1.3rem;margin-right:12px;">{icon}</span>
            <div>
                <div style="color:#e2e8f0;font-weight:600;font-size:0.9rem;">{title}</div>
                <div style="color:#64748b;font-size:0.8rem;margin-top:2px;">{desc}</div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    bi1, bi2 = st.columns(2)
    bi1.markdown("""<div class="card"><div style="color:#10b981;font-weight:700;margin-bottom:12px;">✅ What this enables</div>
    <div style="color:#94a3b8;font-size:0.88rem;line-height:1.8;">• Data-driven premium pricing<br>• Identify high-risk customers<br>• Reduce mispriced policy losses<br>• Personalize plans by risk profile</div></div>""", unsafe_allow_html=True)
    bi2.markdown("""<div class="card"><div style="color:#f59e0b;font-weight:700;margin-bottom:12px;">🚀 Future Improvements</div>
    <div style="color:#94a3b8;font-size:0.88rem;line-height:1.8;">• Try Ridge / Lasso Regression<br>• Add XGBoost for comparison<br>• Add SHAP explainability<br>• Deploy on Streamlit Cloud</div></div>""", unsafe_allow_html=True)