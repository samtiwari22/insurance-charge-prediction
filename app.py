import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ══════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════
st.set_page_config(
    page_title="InsureIQ",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════
#  CSS
# ══════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(15, 12, 41, 0.95) !important;
    border-right: 1px solid rgba(139, 92, 246, 0.3);
}

/* Inputs */
.stSlider > div > div > div { background: #6366f1; }
.stSelectbox > div > div    { background: rgba(255,255,255,0.05); border: 1px solid rgba(139,92,246,0.4); border-radius: 8px; color: white; }
.stNumberInput > div > div  { background: rgba(255,255,255,0.05); border: 1px solid rgba(139,92,246,0.4); border-radius: 8px; }

/* Cards */
.card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(139,92,246,0.25);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 20px;
}

/* Metric box */
.metric-box {
    background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(168,85,247,0.2));
    border: 1px solid rgba(139,92,246,0.4);
    border-radius: 12px;
    padding: 18px 12px;
    text-align: center;
}
.metric-val   { font-size: 1.8rem; font-weight: 700; color: #a78bfa; }
.metric-label { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1.2px; margin-top: 4px; }

/* Prediction */
.pred-box {
    background: linear-gradient(135deg, #4f46e5, #7c3aed, #9333ea);
    border-radius: 20px;
    padding: 40px;
    text-align: center;
    box-shadow: 0 25px 60px rgba(139,92,246,0.45);
    margin: 28px 0;
}
.pred-amount { font-size: 3.8rem; font-weight: 800; color: white; letter-spacing: -1px; }
.pred-label  { font-size: 0.9rem; color: rgba(255,255,255,0.75); margin-bottom: 6px; letter-spacing: 1px; text-transform: uppercase; }

/* Risk pill */
.risk-pill {
    display: inline-block;
    padding: 6px 20px;
    border-radius: 50px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-top: 14px;
}
.risk-low    { background: rgba(16,185,129,0.25); border: 1px solid #10b981; color: #10b981; }
.risk-medium { background: rgba(245,158,11,0.25); border: 1px solid #f59e0b; color: #f59e0b; }
.risk-high   { background: rgba(239,68,68,0.25);  border: 1px solid #ef4444; color: #ef4444; }

/* Section header */
.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #a78bfa;
    letter-spacing: 0.5px;
    margin-bottom: 16px;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(139,92,246,0.3);
}

/* Insight row */
.insight-row {
    display: flex;
    align-items: center;
    background: rgba(255,255,255,0.04);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 8px;
    border-left: 3px solid #6366f1;
}
.insight-icon  { font-size: 1.3rem; margin-right: 12px; }
.insight-text  { font-size: 0.88rem; color: #cbd5e1; }
.insight-value { font-size: 0.88rem; color: #a78bfa; font-weight: 600; margin-left: auto; }

/* Tab styling */
button[data-baseweb="tab"] {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 8px !important;
    color: #94a3b8 !important;
    font-size: 0.85rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(99,102,241,0.3) !important;
    color: white !important;
}

/* Matplotlib transparent */
.stPlotlyChart, .stImage { background: transparent !important; }

/* Hide default streamlit branding */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════
#  LOAD MODEL
# ══════════════════════════════════════════
@st.cache_resource
def load_model():
    with open('models/model.pkl',    'rb') as f: theta    = pickle.load(f)
    with open('models/scaler.pkl',   'rb') as f: scaler   = pickle.load(f)
    with open('models/metadata.pkl', 'rb') as f: metadata = pickle.load(f)
    return theta, scaler, metadata

try:
    theta, scaler, metadata = load_model()
    model_loaded = True
except:
    model_loaded = False

# ══════════════════════════════════════════
#  PREDICT FUNCTION — matches your notebook
# ══════════════════════════════════════════
def predict(theta, scaler, age, sex, bmi, children, smoker, region):
    is_female        = 1 if sex    == 'Female'    else 0
    is_smoker        = 1 if smoker == 'Yes'       else 0
    region_southeast = 1 if region == 'Southeast' else 0
    bmi_obese        = 1 if bmi    >= 30          else 0
    age_senior       = 1 if age    >= 55          else 0
    risk_score       = is_smoker * 3 + int(bmi > 30) * 2 + int(age > 50)

    import numpy as np
    raw    = np.array([[age, bmi, children, risk_score]], dtype=float)
    scaled = scaler.transform(raw)
    age_s, bmi_s, children_s, risk_s = scaled[0]

    row   = np.array([[age_s, is_female, bmi_s, children_s, is_smoker,
                        risk_s, region_southeast, bmi_obese, age_senior]])
    row_b = np.hstack([np.ones((1, 1)), row])
    pred  = float((row_b @ theta)[0][0])
    return pred, risk_score, is_smoker, bmi_obese, age_senior

# ══════════════════════════════════════════
#  SIDEBAR — INPUTS
# ══════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 20px 0 28px;'>
        <div style='font-size:2.4rem;'>🏥</div>
        <div style='font-size:1.3rem; font-weight:800; color:white; margin-top:6px;'>InsureIQ</div>
        <div style='font-size:0.75rem; color:#94a3b8; margin-top:4px; letter-spacing:1px;'>INSURANCE CHARGE PREDICTOR</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">👤 Personal Details</div>', unsafe_allow_html=True)

    age      = st.slider("Age", 18, 64, 35)
    sex      = st.selectbox("Sex", ["Male", "Female"])
    children = st.slider("Number of Children", 0, 5, 1)
    region   = st.selectbox("Region", ["Northeast", "Northwest", "Southeast", "Southwest"])

    st.markdown('<div class="section-title" style="margin-top:20px;">🏃 Health Details</div>', unsafe_allow_html=True)

    bmi    = st.slider("BMI", 10.0, 55.0, 27.0, step=0.1)
    smoker = st.selectbox("Smoker", ["No", "Yes"])

    # BMI visual indicator
    if bmi < 18.5:
        bmi_label, bmi_color = "Underweight", "#60a5fa"
    elif bmi < 25:
        bmi_label, bmi_color = "Normal",      "#10b981"
    elif bmi < 30:
        bmi_label, bmi_color = "Overweight",  "#f59e0b"
    else:
        bmi_label, bmi_color = "Obese",       "#ef4444"

    st.markdown(f"""
    <div style='background:rgba(255,255,255,0.04); border-radius:8px; padding:10px 14px; margin-top:-8px;
                border-left: 3px solid {bmi_color};'>
        <span style='color:{bmi_color}; font-weight:600; font-size:0.85rem;'>BMI Category: {bmi_label}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮  Predict My Charge", use_container_width=True)

# ══════════════════════════════════════════
#  MAIN AREA
# ══════════════════════════════════════════
if not model_loaded:
    st.error("⚠️ Model files not found. Run `python train_model.py` first.")
    st.stop()

# ── Header ──
st.markdown("""
<div style='padding: 10px 0 28px;'>
    <h1 style='color:white; font-size:2rem; font-weight:800; margin:0;'>
        Insurance Charge Predictor
    </h1>
    <p style='color:#94a3b8; margin-top:6px; font-size:0.95rem;'>
        Built with NumPy Linear Regression from scratch · Gradient Descent · Feature Engineering
    </p>
</div>
""", unsafe_allow_html=True)

# ── Model Metrics Row ──
metrics = metadata['metrics']
c1, c2, c3, c4 = st.columns(4)

c1.markdown(f"""
<div class="metric-box">
    <div class="metric-val">${metrics['rmse']:,.0f}</div>
    <div class="metric-label">RMSE</div>
</div>""", unsafe_allow_html=True)

c2.markdown(f"""
<div class="metric-box">
    <div class="metric-val">${metrics['mae']:,.0f}</div>
    <div class="metric-label">MAE</div>
</div>""", unsafe_allow_html=True)

c3.markdown(f"""
<div class="metric-box">
    <div class="metric-val">{metrics['r2']}</div>
    <div class="metric-label">R² Score</div>
</div>""", unsafe_allow_html=True)

c4.markdown(f"""
<div class="metric-box">
    <div class="metric-val">5000</div>
    <div class="metric-label">Iterations</div>
</div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📈 Model Training", "📊 Insights"])

# ─────────────────────────────────────────
#  TAB 1 — PREDICTION
# ─────────────────────────────────────────
with tab1:
    if predict_btn:
        pred, risk_score, is_smoker, bmi_obese, age_senior = predict(
            theta, scaler, age, sex, bmi, children, smoker, region
        )

        # Risk label
        if risk_score <= 1:
            risk_label, risk_class = "Low Risk",    "risk-low"
        elif risk_score <= 3:
            risk_label, risk_class = "Medium Risk", "risk-medium"
        else:
            risk_label, risk_class = "High Risk",   "risk-high"

        # Prediction card
        st.markdown(f"""
        <div class="pred-box">
            <div class="pred-label">Estimated Annual Insurance Charge</div>
            <div class="pred-amount">${pred:,.2f}</div>
            <div class="pred-label" style="margin-top:8px;">per year</div>
            <span class="risk-pill {risk_class}">{risk_label} · Risk Score: {risk_score}/6</span>
        </div>
        """, unsafe_allow_html=True)

        # Two columns
        col_l, col_r = st.columns(2)

        # ── Left: Input Summary ──
        with col_l:
            st.markdown('<div class="section-title">📋 Input Summary</div>', unsafe_allow_html=True)

            rows = [
                ("👤", "Age",      f"{age} years",   ""),
                ("⚧",  "Sex",      sex,               ""),
                ("⚖️", "BMI",      f"{bmi}",          bmi_label),
                ("👶", "Children", str(children),     ""),
                ("🚬", "Smoker",   smoker,            ""),
                ("🌍", "Region",   region,            ""),
            ]
            for icon, label, val, extra in rows:
                extra_html = f'<span style="color:#94a3b8; font-size:0.78rem; margin-left:6px;">({extra})</span>' if extra else ''
                st.markdown(f"""
                <div class="insight-row">
                    <span class="insight-icon">{icon}</span>
                    <span class="insight-text">{label}</span>
                    <span class="insight-value">{val}{extra_html}</span>
                </div>""", unsafe_allow_html=True)

        # ── Right: Risk Factors ──
        with col_r:
            st.markdown('<div class="section-title">⚠️ Risk Factor Breakdown</div>', unsafe_allow_html=True)

            factors = [
                ("🚬", "Smoker",        is_smoker,   "+3 pts", "#ef4444"),
                ("⚖️", "Obese (BMI≥30)", bmi_obese,  "+2 pts", "#f59e0b"),
                ("👴", "Senior (Age>50)", age_senior, "+1 pt",  "#f59e0b"),
            ]

            for icon, label, active, pts, color in factors:
                if active:
                    st.markdown(f"""
                    <div style='background:rgba(239,68,68,0.08); border:1px solid rgba(239,68,68,0.3);
                                border-radius:10px; padding:12px 16px; margin-bottom:8px;
                                display:flex; align-items:center;'>
                        <span style='font-size:1.2rem; margin-right:10px;'>{icon}</span>
                        <span style='color:#e2e8f0; font-size:0.88rem;'>{label}</span>
                        <span style='color:{color}; font-weight:700; margin-left:auto; font-size:0.88rem;'>{pts}</span>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style='background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08);
                                border-radius:10px; padding:12px 16px; margin-bottom:8px;
                                display:flex; align-items:center; opacity:0.45;'>
                        <span style='font-size:1.2rem; margin-right:10px;'>{icon}</span>
                        <span style='color:#94a3b8; font-size:0.88rem;'>{label}</span>
                        <span style='color:#64748b; margin-left:auto; font-size:0.88rem;'>Not active</span>
                    </div>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div style='background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(139,92,246,0.2));
                        border: 1px solid rgba(139,92,246,0.5); border-radius:10px;
                        padding:14px 16px; margin-top:8px; text-align:center;'>
                <span style='color:#a78bfa; font-size:1rem; font-weight:700;'>
                    Total Risk Score: {risk_score} / 6
                </span>
            </div>""", unsafe_allow_html=True)

        # ── Monthly breakdown ──
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">💰 Cost Breakdown</div>', unsafe_allow_html=True)

        cb1, cb2, cb3 = st.columns(3)
        cb1.markdown(f"""
        <div class="metric-box">
            <div class="metric-val">${pred/12:,.0f}</div>
            <div class="metric-label">Per Month</div>
        </div>""", unsafe_allow_html=True)
        cb2.markdown(f"""
        <div class="metric-box">
            <div class="metric-val">${pred/52:,.0f}</div>
            <div class="metric-label">Per Week</div>
        </div>""", unsafe_allow_html=True)
        cb3.markdown(f"""
        <div class="metric-box">
            <div class="metric-val">${pred/365:,.0f}</div>
            <div class="metric-label">Per Day</div>
        </div>""", unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style='text-align:center; padding: 80px 40px; color:#64748b;'>
            <div style='font-size:4rem;'>🔮</div>
            <div style='font-size:1.1rem; margin-top:16px; font-weight:600; color:#94a3b8;'>
                Fill in your details in the sidebar
            </div>
            <div style='font-size:0.88rem; margin-top:8px;'>
                Then click "Predict My Charge" to see your estimated insurance cost
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────
#  TAB 2 — MODEL TRAINING
# ─────────────────────────────────────────
with tab2:
    cost_history = metadata['cost_history']
    grad_history = metadata['grad_history']

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-title">📉 Cost Function Convergence</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        ax.plot(cost_history, color='#818cf8', linewidth=2)
        ax.fill_between(range(len(cost_history)), cost_history, alpha=0.15, color='#818cf8')
        ax.set_xlabel('Iteration', color='#94a3b8')
        ax.set_ylabel('Cost J(θ)', color='#94a3b8')
        ax.tick_params(colors='#64748b')
        for spine in ax.spines.values(): spine.set_edgecolor('#334155')
        st.pyplot(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">📐 Gradient Magnitude</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        fig2.patch.set_alpha(0)
        ax2.patch.set_alpha(0)
        ax2.plot(grad_history, color='#f472b6', linewidth=2)
        ax2.fill_between(range(len(grad_history)), grad_history, alpha=0.15, color='#f472b6')
        ax2.set_xlabel('Iteration', color='#94a3b8')
        ax2.set_ylabel('||∇J||', color='#94a3b8')
        ax2.tick_params(colors='#64748b')
        for spine in ax2.spines.values(): spine.set_edgecolor('#334155')
        st.pyplot(fig2, use_container_width=True)

    # Math section
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">📐 Mathematics Behind the Model</div>', unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)

    m1.markdown("""
    <div class="card" style="text-align:center;">
        <div style="color:#a78bfa; font-weight:700; margin-bottom:12px;">Hypothesis</div>
        <div style="font-size:1.1rem; color:white; font-family:monospace;">h(X) = X · θ</div>
        <div style="color:#94a3b8; font-size:0.8rem; margin-top:10px;">
            Weighted sum of all input features
        </div>
    </div>""", unsafe_allow_html=True)

    m2.markdown("""
    <div class="card" style="text-align:center;">
        <div style="color:#a78bfa; font-weight:700; margin-bottom:12px;">Cost Function</div>
        <div style="font-size:1rem; color:white; font-family:monospace;">J = 1/2m · Σ(h(xᵢ)−yᵢ)²</div>
        <div style="color:#94a3b8; font-size:0.8rem; margin-top:10px;">
            Mean Squared Error — penalizes large errors
        </div>
    </div>""", unsafe_allow_html=True)

    m3.markdown("""
    <div class="card" style="text-align:center;">
        <div style="color:#a78bfa; font-weight:700; margin-bottom:12px;">Gradient Descent</div>
        <div style="font-size:1rem; color:white; font-family:monospace;">θ = θ − α · ∂J/∂θ</div>
        <div style="color:#94a3b8; font-size:0.8rem; margin-top:10px;">
            Update rule — step toward minimum
        </div>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  TAB 3 — INSIGHTS
# ─────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-title">💡 Key Business Findings</div>', unsafe_allow_html=True)

    findings = [
        ("🚬", "Smokers pay 3–4× more",         "Strongest single predictor of charges"),
        ("⚖️", "BMI > 30 sharply raises cost",  "2nd most impactful feature"),
        ("👴", "Age is the 2nd strongest factor","Older = higher baseline charges"),
        ("🌍", "Region has minimal impact",       "Southeast slightly higher than others"),
        ("👶", "More children → slightly higher","Small but consistent effect"),
        ("⚧",  "Gender has very little impact",  "Not a significant predictor"),
    ]
    for icon, title, desc in findings:
        st.markdown(f"""
        <div class="insight-row">
            <span class="insight-icon">{icon}</span>
            <div>
                <div style="color:#e2e8f0; font-weight:600; font-size:0.9rem;">{title}</div>
                <div style="color:#64748b; font-size:0.8rem; margin-top:2px;">{desc}</div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">🏢 Business Impact</div>', unsafe_allow_html=True)

    bi1, bi2 = st.columns(2)
    with bi1:
        st.markdown("""
        <div class="card">
            <div style="color:#10b981; font-weight:700; margin-bottom:12px;">✅ What this model enables</div>
            <div style="color:#94a3b8; font-size:0.88rem; line-height:1.8;">
                • Set data-driven, fair premium prices<br>
                • Identify high-risk customers early<br>
                • Reduce losses from mispriced policies<br>
                • Personalize plans by risk profile
            </div>
        </div>""", unsafe_allow_html=True)

    with bi2:
        st.markdown("""
        <div class="card">
            <div style="color:#f59e0b; font-weight:700; margin-bottom:12px;">🚀 Future Improvements</div>
            <div style="color:#94a3b8; font-size:0.88rem; line-height:1.8;">
                • Try Ridge / Lasso Regression<br>
                • Add XGBoost for comparison<br>
                • Add SHAP values for explainability<br>
                • Deploy on Streamlit Cloud
            </div>
        </div>""", unsafe_allow_html=True)