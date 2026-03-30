"""
Predictive Maintenance Dashboard
NASA CMAPSS FD001 · XGBoost + BiLSTM Autoencoder + Ensemble

Zagon:
    streamlit run Streamlit_dashboard.py

Secrets (.env v isti mapi):
    OPENAI_API_KEY=sk-...
    TELEGRAM_BOT_TOKEN=...
    TELEGRAM_CHAT_ID=...
"""

from openai import OpenAI
from sklearn.metrics import mean_squared_error, mean_absolute_error
import requests
import joblib
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
import os
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURACIJA — mora biti prva
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="PredictiveMaintenance · FD001",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS — light theme
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #f8fafc;
    color: #1e293b;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}
[data-testid="stSidebar"] * { color: #475569 !important; }

/* Remove default padding */
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* Metric cards */
.pm-card {
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 18px 22px;
    margin-bottom: 10px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    transition: border-color 0.2s;
}
.pm-card:hover { border-color: #cbd5e1; }

.pm-label {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 8px;
}
.pm-value {
    font-family: 'Space Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    line-height: 1;
}
.pm-unit { font-size: 12px; color: #94a3b8; margin-left: 4px; font-weight: 400; }
.pm-sub  { font-size: 11px; color: #94a3b8; margin-top: 4px; font-family: 'Space Mono', monospace; }

/* Status colors */
.c-ok     { color: #059669; }
.c-warn   { color: #d97706; }
.c-crit   { color: #dc2626; }
.c-blue   { color: #2563eb; }
.c-purple { color: #7c3aed; }

/* Alert boxes */
.pm-alert {
    padding: 12px 16px;
    border-radius: 6px;
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    margin-bottom: 10px;
    border-left: 3px solid;
}
.pm-alert-ok   { background: #ecfdf5; border-color: #059669; color: #065f46; }
.pm-alert-warn { background: #fffbeb; border-color: #d97706; color: #78350f; }
.pm-alert-crit { background: #fef2f2; border-color: #dc2626; color: #7f1d1d; }
.pm-alert-info { background: #eff6ff; border-color: #2563eb; color: #1e3a8a; }

/* Section headers */
.pm-section {
    font-family: 'DM Sans', sans-serif;
    font-size: 14px;
    font-weight: 600;
    color: #1e293b;
    text-transform: uppercase;
    letter-spacing: 2px;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 8px;
    margin: 24px 0 16px 0;
}

/* Model badge */
.pm-badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    padding: 3px 8px;
    border-radius: 4px;
    margin-right: 6px;
}
.badge-xgb { background: #dbeafe; color: #1d4ed8; border: 1px solid #bfdbfe; }
.badge-ae  { background: #ede9fe; color: #6d28d9; border: 1px solid #ddd6fe; }
.badge-ens { background: #d1fae5; color: #065f46; border: 1px solid #a7f3d0; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: #ffffff;
    border-bottom: 1px solid #e2e8f0;
    padding: 0;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: #94a3b8;
    padding: 10px 20px;
    border-radius: 6px 6px 0 0;
}
.stTabs [aria-selected="true"] {
    color: #1e293b !important;
    background: #f1f5f9 !important;
    border-bottom: 2px solid #059669 !important;
}

/* Dataframe */
[data-testid="stDataFrame"] { border: 1px solid #e2e8f0; border-radius: 8px; }

/* Selectbox, slider */
.stSelectbox > div > div { background: #ffffff; border-color: #e2e8f0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ZAMENJAJ TUDI plotly_layout FUNKCIJO Z NASLEDNJO:
# ─────────────────────────────────────────────────────────────────────────────

def plotly_layout(h=360):
    return dict(
        paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
        font=dict(color="#64748b", family="Space Mono", size=10),
        height=h, margin=dict(l=50, r=20, t=30, b=50),
        xaxis=dict(gridcolor="#e2e8f0", color="#94a3b8", linecolor="#e2e8f0"),
        yaxis=dict(gridcolor="#e2e8f0", color="#94a3b8", linecolor="#e2e8f0"),
        legend=dict(bgcolor="#ffffff", bordercolor="#e2e8f0", borderwidth=1),
    )

# ─────────────────────────────────────────────────────────────────────────────
# KONSTANTE
# ─────────────────────────────────────────────────────────────────────────────


COLS = (["engine_id", "cycle"] +
        [f"op{i}" for i in range(1, 4)] +
        [f"s{i}" for i in range(1, 22)])

DROP_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
DROP_OPS = ["op3"]
FEATURE_COLS = [c for c in COLS[2:] if c not in DROP_SENSORS + DROP_OPS]
CLIP_RUL = 125

# ─────────────────────────────────────────────────────────────────────────────
# SECRETS
# ─────────────────────────────────────────────────────────────────────────────

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def status(rul, alarm, crit):
    if rul <= crit:
        return "c-crit", "pm-alert-crit", "🔴 CRITICAL"
    if rul <= alarm:
        return "c-warn", "pm-alert-warn", "🟡 WARNING"
    return "c-ok", "pm-alert-ok", "🟢 NOMINAL"


def hi_status(hi):
    if hi <= 0.22:
        return "c-crit", "pm-alert-crit", "🔴 CRITICAL"
    if hi <= 0.45:
        return "c-warn", "pm-alert-warn", "🟡 DEGRADED"
    return "c-ok", "pm-alert-ok", "🟢 HEALTHY"


def card(label, value, unit="", sub="", color="c-blue"):
    return f"""
    <div class="pm-card">
        <div class="pm-label">{label}</div>
        <div class="pm-value {color}">{value}<span class="pm-unit">{unit}</span></div>
        {"<div class='pm-sub'>"+sub+"</div>" if sub else ""}
    </div>"""


def plotly_layout(h=360):
    return dict(
        paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
        font=dict(color="#64748b", family="Space Mono", size=10),
        height=h, margin=dict(l=50, r=20, t=30, b=50),
        xaxis=dict(gridcolor="#1e2130", color="#475569", linecolor="#1e2130"),
        yaxis=dict(gridcolor="#1e2130", color="#475569", linecolor="#1e2130"),
        legend=dict(bgcolor="#ffffff", bordercolor="#e2e8f0", borderwidth=1),
    )


def send_telegram(msg):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return False, "Telegram ni konfiguriran."
    try:
        r = requests.get(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            params={"chat_id": TELEGRAM_CHAT_ID,
                    "text": msg, "parse_mode": "HTML"},
            timeout=5
        )
        if r.status_code == 200:
            from datetime import datetime
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open("alerts_log.txt", "a", encoding="utf-8") as f:
                f.write(
                    f"[{ts}] {msg.replace('<b>', '').replace('</b>', '')}\n")
            return True, "Poslano!"
        return False, r.text
    except Exception as e:
        return False, str(e)


def get_gpt(engine_id, pred_rul, sensors):
    if not OPENAI_API_KEY:
        return "OpenAI API ključ ni nastavljen."
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        prompt = f"""Motor #{engine_id} · Napovedan RUL: {pred_rul:.0f} ciklov
Senzorji: {sensors}

V 2-3 stavkih razloži degradacijo kot izkušen inženir vzdrževanja.
Omeni fizikalni vzrok (HPC, turbina, temperatura, tlak)."""
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=130
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"Napaka: {e}"


@st.cache_resource
def load_xgb():
    try:
        base = os.path.join(os.path.dirname(__file__), "rul_xgboost_fd001")
        return joblib.load(os.path.join(base, "xgb_rul_fd001.pkl")), \
            joblib.load(os.path.join(base, "scaler_fd001.pkl"))
    except Exception as e:
        st.error(f"Model ni najden: {e}")
        st.stop()


def feature_engineering(df):
    df = df.copy()
    for col in FEATURE_COLS:
        df[col] = df.groupby("engine_id")[col].transform(
            lambda x: x.rolling(3, min_periods=1).mean())
    roll_cols = []
    for w in [5, 10, 20]:
        for col in FEATURE_COLS:
            df[f"{col}_rmean_{w}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.rolling(w, min_periods=1).mean())
            df[f"{col}_rstd_{w}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.rolling(w, min_periods=1).std().fillna(0))
            roll_cols += [f"{col}_rmean_{w}", f"{col}_rstd_{w}"]
    lag_cols = []
    for lag in [1, 3]:
        for col in FEATURE_COLS:
            df[f"{col}_lag_{lag}"] = df.groupby(
                "engine_id")[col].shift(lag).fillna(0)
            lag_cols.append(f"{col}_lag_{lag}")
    df["temp_diff_egt"] = df["s11"] - df["s4"]
    lag_cols.append("temp_diff_egt")
    cum_cols = []
    for col in ["s2", "s4", "s15"]:
        df[f"{col}_cum_change"] = df.groupby(
            "engine_id")[col].transform(lambda x: x - x.iloc[0])
        cum_cols.append(f"{col}_cum_change")
    ALL_FEATURES = FEATURE_COLS + roll_cols + lag_cols + cum_cols
    return df, ALL_FEATURES

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────


with st.sidebar:
    st.markdown("""
    <div style="padding: 8px 0 20px 0;">
        <div style="font-family:'Space Mono',monospace; font-size:13px; font-weight:700; color:#e2e8f0;">
            ⚙️ PredMaint
        </div>
        <div style="font-family:'Space Mono',monospace; font-size:10px; color:#334155; margin-top:4px;">
            NASA CMAPSS FD001
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="pm-label">Podatki</div>', unsafe_allow_html=True)
    use_saved = st.checkbox("Uporabi shranjene napovedi", value=True)
    upload_test = st.file_uploader("test_FD001.txt", type="txt")
    upload_rul = st.file_uploader("RUL_FD001.txt",  type="txt")

    st.markdown("---")
    st.markdown('<div class="pm-label">Pragovi</div>', unsafe_allow_html=True)
    ALARM_RUL = st.slider("Opozorilo (cikli)", 10, 80, 50)
    CRIT_RUL = st.slider("Kritično (cikli)",   5, 40, 20)

# ─────────────────────────────────────────────────────────────────────────────
# NALAGANJE PODATKOV
# ─────────────────────────────────────────────────────────────────────────────

model_xgb, scaler_xgb = load_xgb()

if use_saved:
    try:
        base = os.path.join(os.path.dirname(__file__), "rul_xgboost_fd001")
        preds_df = pd.read_csv(os.path.join(base, "test_preds.csv"))
        preds_df = preds_df[["engine_id", "pred_rul", "true_rul"]].copy()
        test_df = None
    except:
        st.error("test_preds.csv ni najden.")
        st.stop()
elif upload_test and upload_rul:
    test_df = pd.read_csv(upload_test, sep=r"\s+", header=None, names=COLS)
    rul_df = pd.read_csv(upload_rul, header=None, names=["true_rul"])
    df_fe, ALL_FEATURES = feature_engineering(test_df)
    df_fe[ALL_FEATURES] = scaler_xgb.transform(df_fe[ALL_FEATURES])
    last = df_fe.groupby("engine_id").last().reset_index()
    preds_df = last[["engine_id"]].copy()
    preds_df["pred_rul"] = np.clip(
        model_xgb.predict(last[ALL_FEATURES]), 0, CLIP_RUL)
    preds_df["true_rul"] = np.clip(
        rul_df["true_rul"].values[:len(preds_df)], 0, CLIP_RUL)
else:
    st.info("Uploadaj podatke ali omogoči 'Uporabi shranjene napovedi'.")
    st.stop()

preds_df["error"] = preds_df["pred_rul"] - preds_df["true_rul"]
preds_df["abs_error"] = preds_df["error"].abs()

# Naloži AE rezultate
try:
    ae_df = pd.read_csv("ae_results_improved.csv")
    # Ujemamo stolpce z novim formatom
    ae_cols = ["engine_id", "health_index",
               "gmm_state", "pred_rul_ae", "pred_rul_ens"]
    ae_df = ae_df[ae_cols].copy()
    merged = preds_df.merge(ae_df, on="engine_id", how="left")
    ae_ok = True
except Exception as e:
    merged = preds_df.copy()
    ae_ok = False

# Fleet stats
n_crit = (preds_df["pred_rul"] <= CRIT_RUL).sum()
n_warn = ((preds_df["pred_rul"] > CRIT_RUL) & (
    preds_df["pred_rul"] <= ALARM_RUL)).sum()
n_ok = (preds_df["pred_rul"] > ALARM_RUL).sum()

with st.sidebar:
    st.markdown("---")
    st.markdown('<div class="pm-label">Fleet Status</div>',
                unsafe_allow_html=True)
    st.markdown(f"""
    <div class="pm-alert pm-alert-crit">🔴 Kritično &nbsp; <b>{n_crit}</b></div>
    <div class="pm-alert pm-alert-warn">🟡 Opozorilo &nbsp; <b>{n_warn}</b></div>
    <div class="pm-alert pm-alert-ok">🟢 Nominalno &nbsp; <b>{n_ok}</b></div>
    """, unsafe_allow_html=True)

    if ae_ok:
        n_hi_crit = (merged["health_index"] <= 0.22).sum()
        n_hi_warn = ((merged["health_index"] > 0.22) &
                     (merged["health_index"] <= 0.45)).sum()
        st.markdown("---")
        st.markdown('<div class="pm-label">Health Index</div>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div class="pm-alert pm-alert-crit">🔴 HI Critical &nbsp; <b>{n_hi_crit}</b></div>
        <div class="pm-alert pm-alert-warn">🟡 HI Degraded &nbsp; <b>{n_hi_warn}</b></div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div style="display:flex; align-items:baseline; gap:16px; margin-bottom:4px;">
    <div style="font-family:'Space Mono',monospace; font-size:22px; font-weight:700; color:#e2e8f0;">
        Predictive Maintenance
    </div>
    <div style="font-family:'Space Mono',monospace; font-size:11px; color:#334155;">
        NASA CMAPSS FD001
    </div>
</div>
<div style="margin-bottom:20px;">
    <span class="pm-badge badge-xgb">XGBoost</span>
    <span class="pm-badge badge-ae">BiLSTM AE</span>
    <span class="pm-badge badge-ens">Ensemble</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "⚡ Fleet Overview",
    "📊 Model Performance",
    "🔔 Alerts & AI",
    "🫀 Health Index"
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — Fleet Overview
# ═══════════════════════════════════════════════════════════════════════════
with tab1:

    engine_id = st.selectbox(
        "Motor",
        preds_df["engine_id"].tolist(),
        format_func=lambda x: f"#{x:03d}"
    )

    row = preds_df[preds_df["engine_id"] == engine_id].iloc[0]
    pred = float(row["pred_rul"])
    true = float(row["true_rul"])
    err = float(row["error"])
    deg = min(100, max(0, (1 - pred / CLIP_RUL) * 100))

    sc, ac, stxt = status(pred, ALARM_RUL, CRIT_RUL)

    # Motor header
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:12px; margin:8px 0 20px 0;">
        <div style="font-family:'Space Mono',monospace; font-size:18px; font-weight:700; color:#e2e8f0;">
            Motor #{engine_id:03d}
        </div>
        <div class="pm-alert {ac}" style="margin:0; padding:6px 14px; font-size:11px;">
            {stxt}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 4 metrike
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(card("Napovedani RUL",
                    f"{pred:.0f}", "ciklov", color=sc), unsafe_allow_html=True)
    with c2:
        st.markdown(card(
            "Pravi RUL", f"{true:.0f}", "ciklov", color="c-blue"), unsafe_allow_html=True)
    ec = "c-crit" if abs(err) > 20 else "c-warn" if abs(err) > 10 else "c-ok"
    with c3:
        st.markdown(card("Napaka modela",
                    f"{err:+.0f}", "ciklov", color=ec), unsafe_allow_html=True)
    dc = "c-crit" if deg > 85 else "c-warn" if deg > 65 else "c-ok"
    with c4:
        st.markdown(
            card("Degradacija", f"{deg:.0f}", "%", color=dc), unsafe_allow_html=True)

    # Grafi
    col_l, col_r = st.columns([1.5, 1])

    with col_l:
        st.markdown(
            '<div class="pm-section">Napovedi vs Pravi RUL — vsi motorji</div>', unsafe_allow_html=True)
        colors = ["#f87171" if r <= CRIT_RUL else "#fbbf24" if r <= ALARM_RUL else "#60a5fa"
                  for r in preds_df["pred_rul"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[0, 125], y=[0, 125], mode="lines",
            line=dict(color="#2d3154", dash="dash", width=1), showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=preds_df["true_rul"], y=preds_df["pred_rul"],
            mode="markers",
            marker=dict(color=colors, size=8, opacity=0.85,
                        line=dict(color="#0c0e14", width=1)),
            text=[f"Motor #{int(r.engine_id)}<br>Pravi: {r.true_rul:.0f}<br>Napoved: {r.pred_rul:.0f}"
                  for _, r in preds_df.iterrows()],
            hoverinfo="text", name="Motorji"
        ))
        fig.add_trace(go.Scatter(
            x=[true], y=[pred], mode="markers",
            marker=dict(color="#ffffff", size=14, symbol="star",
                        line=dict(color="#34d399", width=2)),
            name=f"Motor #{engine_id}", hoverinfo="skip"
        ))
        rmse_xgb = np.sqrt(mean_squared_error(
            preds_df["true_rul"], preds_df["pred_rul"]))
        lay = plotly_layout(360)
        lay["xaxis"]["title"] = "Pravi RUL [cikli]"
        lay["yaxis"]["title"] = "Napovedani RUL [cikli]"
        lay["title"] = dict(text=f"XGBoost · RMSE {rmse_xgb:.1f}",
                            font=dict(size=11, color="#475569", family="Space Mono"))
        fig.update_layout(**lay)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown('<div class="pm-section">RUL Gauge</div>',
                    unsafe_allow_html=True)
        gc = "#f87171" if pred <= CRIT_RUL else "#fbbf24" if pred <= ALARM_RUL else "#34d399"
        fig2 = go.Figure(go.Indicator(
            mode="gauge+number", value=pred,
            number=dict(font=dict(color=gc, family="Space Mono",
                        size=48), valueformat=".0f"),
            gauge=dict(
                axis=dict(range=[0, 125], tickfont=dict(
                    color="#475569", family="Space Mono", size=9)),
                bar=dict(color=gc, thickness=0.25),
                bgcolor="#0c0e14", borderwidth=0,
                steps=[
                    dict(range=[0, CRIT_RUL],           color="#1a0808"),
                    dict(range=[CRIT_RUL, ALARM_RUL],   color="#1a1408"),
                    dict(range=[ALARM_RUL, 125],         color="#061a10"),
                ],
                threshold=dict(line=dict(color="#475569", width=1),
                               thickness=0.8, value=pred)
            )
        ))
        fig2.update_layout(paper_bgcolor="#ffffff", margin=dict(
            l=20, r=20, t=10, b=10), height=260)
        st.plotly_chart(fig2, use_container_width=True)

        # Ensemble vs AE vs XGB za ta motor
        if ae_ok:
            ae_row = merged[merged["engine_id"] == engine_id].iloc[0]
            st.markdown(f"""
            <div class="pm-card" style="margin-top:8px;">
                <div class="pm-label">Model primerjava</div>
                <div style="font-family:'Space Mono',monospace; font-size:10px; margin-top:8px;">
                    <span class="pm-badge badge-xgb">XGB</span>
                    <span class="c-blue">{ae_row['pred_rul']:.0f}</span> ciklov<br><br>
                    <span class="pm-badge badge-ae">AE</span>
                    <span class="c-purple">{ae_row['pred_rul_ae']:.0f}</span> ciklov<br><br>
                    <span class="pm-badge badge-ens">ENS</span>
                    <span class="c-ok">{ae_row['pred_rul_ens']:.0f}</span> ciklov
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Trajektorije senzorjev
    if test_df is not None:
        st.markdown(
            '<div class="pm-section">Senzorske trajektorije</div>', unsafe_allow_html=True)
        eng_data = test_df[test_df["engine_id"] == engine_id]
        fig3 = go.Figure()
        sensor_colors = {"s4": "#60a5fa", "s11": "#34d399",
                         "s2": "#fbbf24", "s15": "#a78bfa"}
        for s, col in sensor_colors.items():
            fig3.add_trace(go.Scatter(
                x=eng_data["cycle"], y=eng_data[s],
                mode="lines", name=s,
                line=dict(color=col, width=1.5)
            ))
        lay3 = plotly_layout(260)
        lay3["xaxis"]["title"] = "Cikel"
        lay3["yaxis"]["title"] = "Vrednost"
        fig3.update_layout(**lay3)
        st.plotly_chart(fig3, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — Model Performance
# ═══════════════════════════════════════════════════════════════════════════
with tab2:

    rmse_xgb = np.sqrt(mean_squared_error(
        preds_df["true_rul"], preds_df["pred_rul"]))
    mae_xgb = mean_absolute_error(preds_df["true_rul"], preds_df["pred_rul"])
    r_xgb = np.corrcoef(preds_df["true_rul"], preds_df["pred_rul"])[0, 1]
    diff = preds_df["pred_rul"] - preds_df["true_rul"]
    nasa = float(
        np.sum(np.where(diff < 0, np.exp(-diff/13)-1, np.exp(diff/10)-1)))

    # XGBoost metrike
    st.markdown('<div class="pm-section">XGBoost Supervised</div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(card("RMSE", f"{rmse_xgb:.2f}", "ciklov",
                    color="c-blue"), unsafe_allow_html=True)
    with c2:
        st.markdown(card("MAE",  f"{mae_xgb:.2f}",  "ciklov",
                    color="c-blue"), unsafe_allow_html=True)
    with c3:
        st.markdown(
            card("Korelacija R", f"{r_xgb:.3f}", color="c-blue"), unsafe_allow_html=True)
    with c4:
        st.markdown(card(
            "NASA Score", f"{nasa:.0f}", sub="nižje = boljše", color="c-blue"), unsafe_allow_html=True)

    # Model primerjava
    if ae_ok:
        st.markdown('<div class="pm-section">Model Primerjava</div>',
                    unsafe_allow_html=True)

        rmse_ae = np.sqrt(mean_squared_error(
            merged["true_rul"], merged["pred_rul_ae"]))
        rmse_ens = np.sqrt(mean_squared_error(
            merged["true_rul"], merged["pred_rul_ens"]))
        r_ae = np.corrcoef(merged["true_rul"], merged["pred_rul_ae"])[0, 1]
        r_ens = np.corrcoef(merged["true_rul"], merged["pred_rul_ens"])[0, 1]
        mae_ae = mean_absolute_error(merged["true_rul"], merged["pred_rul_ae"])
        mae_ens = mean_absolute_error(
            merged["true_rul"], merged["pred_rul_ens"])

        col_l, col_r = st.columns([1, 1])

        with col_l:
            # Tabela primerjave
            comp_data = {
                "Model":     ["XGBoost (supervised)", "BiLSTM AE (unsupervised)", "Ensemble (Grid Search)"],
                "RMSE":      [f"{rmse_xgb:.2f}", f"{rmse_ae:.2f}", f"{rmse_ens:.2f}"],
                "MAE":       [f"{mae_xgb:.2f}",  f"{mae_ae:.2f}",  f"{mae_ens:.2f}"],
                "R":         [f"{r_xgb:.3f}",    f"{r_ae:.3f}",    f"{r_ens:.3f}"],
            }
            st.dataframe(pd.DataFrame(comp_data),
                         use_container_width=True, hide_index=True)

            # Bar chart RMSE
            fig_bar = go.Figure(go.Bar(
                x=["XGBoost", "BiLSTM AE", "Ensemble"],
                y=[rmse_xgb, rmse_ae, rmse_ens],
                marker_color=["#60a5fa", "#a78bfa", "#34d399"],
                text=[f"{v:.2f}" for v in [rmse_xgb, rmse_ae, rmse_ens]],
                textposition="outside",
                textfont=dict(family="Space Mono", size=10, color="#94a3b8")
            ))
            lay_bar = plotly_layout(280)
            lay_bar["yaxis"]["title"] = "RMSE [cikli]"
            lay_bar["showlegend"] = False
            lay_bar["title"] = dict(text="RMSE primerjava",
                                    font=dict(size=11, color="#475569", family="Space Mono"))
            fig_bar.update_layout(**lay_bar)
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_r:
            # Scatter primerjava
            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(
                x=[0, 125], y=[0, 125], mode="lines",
                line=dict(color="#2d3154", dash="dash"), showlegend=False
            ))
            fig_sc.add_trace(go.Scatter(
                x=merged["true_rul"], y=merged["pred_rul"],
                mode="markers", name="XGBoost",
                marker=dict(color="#60a5fa", size=6, opacity=0.7)
            ))
            fig_sc.add_trace(go.Scatter(
                x=merged["true_rul"], y=merged["pred_rul_ae"],
                mode="markers", name="BiLSTM AE",
                marker=dict(color="#a78bfa", size=6, opacity=0.7)
            ))
            fig_sc.add_trace(go.Scatter(
                x=merged["true_rul"], y=merged["pred_rul_ens"],
                mode="markers", name="Ensemble",
                marker=dict(color="#34d399", size=6, opacity=0.7)
            ))
            lay_sc = plotly_layout(360)
            lay_sc["xaxis"]["title"] = "Pravi RUL"
            lay_sc["yaxis"]["title"] = "Napovedani RUL"
            fig_sc.update_layout(**lay_sc)
            st.plotly_chart(fig_sc, use_container_width=True)

    # Histogram napak
    st.markdown('<div class="pm-section">Porazdelitev napak — XGBoost</div>',
                unsafe_allow_html=True)
    errors = preds_df["error"].values
    fig4 = go.Figure()
    fig4.add_trace(go.Histogram(x=errors, nbinsx=25,
                   marker_color="#60a5fa", opacity=0.8,
                   marker_line=dict(color="#0c0e14", width=0.5)))
    fig4.add_vline(x=0,             line_color="#f87171", line_width=2)
    fig4.add_vline(x=errors.mean(), line_color="#fbbf24",
                   line_dash="dash", line_width=1.5)
    lay4 = plotly_layout(280)
    lay4["xaxis"]["title"] = "Napaka (napovedano − pravo) [cikli]"
    lay4["yaxis"]["title"] = "Frekvenca"
    fig4.update_layout(**lay4)
    st.plotly_chart(fig4, use_container_width=True)

    # Fleet tabela
    st.markdown('<div class="pm-section">Fleet tabela</div>',
                unsafe_allow_html=True)
    if ae_ok:
        disp = merged[["engine_id", "pred_rul", "true_rul", "error",
                       "pred_rul_ae", "pred_rul_ens", "health_index"]].copy()
        disp.columns = ["Motor", "XGB RUL", "Pravi RUL",
                        "Napaka", "AE RUL", "Ensemble RUL", "Health Index"]
    else:
        disp = preds_df[["engine_id", "pred_rul",
                         "true_rul", "error", "abs_error"]].copy()
        disp.columns = ["Motor", "Napoved RUL",
                        "Pravi RUL", "Napaka", "Abs napaka"]
    st.dataframe(disp.sort_values("XGB RUL" if ae_ok else "Napoved RUL").reset_index(drop=True),
                 height=360, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — Alerts & AI
# ═══════════════════════════════════════════════════════════════════════════
with tab3:

    st.markdown('<div class="pm-section">Motorji ki potrebujejo pozornost</div>',
                unsafe_allow_html=True)
    alert_df = preds_df[preds_df["pred_rul"]
                        <= ALARM_RUL].sort_values("pred_rul")

    if alert_df.empty:
        st.markdown('<div class="pm-alert pm-alert-ok">✅ Vsi motorji so nominalni.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="pm-alert pm-alert-info">ℹ️ {len(alert_df)} motorjev potrebuje pozornost.</div>',
                    unsafe_allow_html=True)

        for _, row in alert_df.iterrows():
            eng = int(row["engine_id"])
            rul = float(row["pred_rul"])
            sc2, ac2, stxt2 = status(rul, ALARM_RUL, CRIT_RUL)

            with st.expander(f"Motor #{eng:03d} · RUL {rul:.0f} ciklov · {stxt2}"):
                ca, cb = st.columns(2)

                with ca:
                    st.markdown(f"""
                    <div class="pm-card">
                        <div class="pm-label">Status</div>
                        <div class="pm-value {sc2}" style="font-size:18px;">{stxt2}</div>
                        <div class="pm-sub" style="margin-top:10px;">
                            XGB napoved: {rul:.0f} ciklov<br>
                            Pravi RUL: {float(row['true_rul']):.0f} ciklov<br>
                            Napaka: {float(row['error']):+.0f} ciklov
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    msg = f"⚠️ <b>PM Alert · Motor #{eng:03d}</b>\nRUL: {rul:.0f} ciklov\nStatus: {stxt2}"
                    if st.button(f"📱 Telegram alert", key=f"tg_{eng}"):
                        ok, info = send_telegram(msg)
                        st.success(f"✅ {info}") if ok else st.error(
                            f"❌ {info}")

                with cb:
                    if st.button(f"🤖 GPT razlaga", key=f"ai_{eng}"):
                        last_row = preds_df[preds_df["engine_id"]
                                            == eng].iloc[0]
                        sensors = {s: round(float(last_row[s]), 3)
                                   for s in ["s2", "s4", "s11", "s15"] if s in last_row}
                        with st.spinner("Generiram..."):
                            expl = get_gpt(eng, rul, sensors)
                        st.markdown(f'<div class="pm-alert pm-alert-warn">{expl}</div>',
                                    unsafe_allow_html=True)

    # Alert log
    st.markdown('<div class="pm-section">Alert Log</div>',
                unsafe_allow_html=True)
    try:
        with open("alerts_log.txt", "r", encoding="utf-8") as f:
            logs = f.readlines()
        if logs:
            st.code("".join(logs[-20:]), language="text")
        else:
            st.info("Ni poslanih alertov.")
    except:
        st.info("Ni poslanih alertov.")

    if st.button("🗑️ Počisti log"):
        open("alerts_log.txt", "w").close()
        st.success("Log počiščen.")
        st.rerun()

# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — Health Index
# ═══════════════════════════════════════════════════════════════════════════
with tab4:

    st.markdown("""
    <div class="pm-alert pm-alert-info" style="margin-bottom:16px;">
        <span class="pm-badge badge-ae">BiLSTM AE</span>
        Unsupervised model — naučil se je samo zdravega delovanja.
        Rekonstrukcijska napaka → Health Index (1.0 = zdrav, 0.0 = kritično).
    </div>
    """, unsafe_allow_html=True)

    if not ae_ok:
        st.error(
            "ae_results_improved.csv ni najden. Poženi autoencoder_gmm_fd001_improved.py.")
    else:
        state_labels = {0: "🟢 Zdrav", 1: "🟡 Degradiran", 2: "🔴 Kritičen"}

        ae_engine = st.selectbox(
            "Motor", merged["engine_id"].tolist(),
            format_func=lambda x: f"#{int(x):03d}",
            key="ae_sel"
        )
        ae_row = merged[merged["engine_id"] == ae_engine].iloc[0]
        hi_val = float(ae_row["health_index"])
        state = int(ae_row["gmm_state"])
        rul_xgb_v = float(ae_row["pred_rul"])
        rul_ae_v = float(ae_row["pred_rul_ae"])
        rul_ens_v = float(ae_row["pred_rul_ens"])

        hsc, hac, htxt = hi_status(hi_val)

        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:12px; margin:8px 0 20px 0;">
            <div style="font-family:'Space Mono',monospace; font-size:18px; font-weight:700; color:#e2e8f0;">
                Motor #{int(ae_engine):03d}
            </div>
            <div class="pm-alert {hac}" style="margin:0; padding:6px 14px; font-size:11px;">{htxt}</div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                card("Health Index", f"{hi_val:.3f}", color=hsc), unsafe_allow_html=True)
        with c2:
            st.markdown(
                card("AE Cluster", f"#{state}", color="c-blue"), unsafe_allow_html=True)
        with c3:
            st.markdown(card(
                "AE RUL", f"{rul_ae_v:.0f}", "ciklov", color="c-purple"), unsafe_allow_html=True)
        with c4:
            st.markdown(card(
                "Ensemble RUL", f"{rul_ens_v:.0f}", "ciklov", color="c-ok"), unsafe_allow_html=True)
        col_l, col_r = st.columns([1, 1.4])

    with col_l:
        st.markdown(
            '<div class="pm-section">Health Index Gauge</div>', unsafe_allow_html=True)
        gc = "#f87171" if hi_val <= 0.22 else "#fbbf24" if hi_val <= 0.45 else "#34d399"
        fig_hi = go.Figure(go.Indicator(
            mode="gauge+number", value=hi_val,
            number=dict(font=dict(color=gc, size=48, family="Space Mono"),
                        valueformat=".3f"),
            gauge=dict(
                axis=dict(range=[0, 1], tickformat=".1f",
                          tickfont=dict(color="#475569", family="Space Mono", size=9)),
                bar=dict(color=gc, thickness=0.25),
                bgcolor="#0c0e14", borderwidth=0,
                steps=[
                    dict(range=[0, 0.22],    color="#1a0808"),
                    dict(range=[0.22, 0.45], color="#1a1408"),
                    dict(range=[0.45, 1.0],  color="#061a10"),
                ]
            )
        ))
        fig_hi.update_layout(paper_bgcolor="#ffffff",
                             margin=dict(l=20, r=20, t=10, b=10), height=280)
        st.plotly_chart(fig_hi, use_container_width=True)

    with col_r:
        st.markdown(
            '<div class="pm-section">Health Index distribucija — fleet</div>', unsafe_allow_html=True)
        fig_hi_dist = go.Figure()
        hi_colors = ["#f87171" if h <= 0.22 else "#fbbf24" if h <= 0.45 else "#34d399"
                     for h in merged["health_index"]]
        fig_hi_dist.add_trace(go.Bar(
            x=merged["engine_id"],
            y=merged["health_index"],
            marker_color=hi_colors,
            marker_line=dict(color="#0c0e14", width=0.3),
            text=[f"{h:.2f}" for h in merged["health_index"]],
            textposition="outside",
            textfont=dict(size=7, family="Space Mono", color="#64748b")
        ))
        fig_hi_dist.add_hline(y=0.22, line_color="#f87171", line_dash="dash",
                              line_width=1, annotation_text="Critical",
                              annotation_font=dict(color="#f87171", size=9))
        fig_hi_dist.add_hline(y=0.45, line_color="#fbbf24", line_dash="dash",
                              line_width=1, annotation_text="Warning",
                              annotation_font=dict(color="#fbbf24", size=9))
        lay_hi = plotly_layout(320)
        lay_hi["xaxis"]["title"] = "Motor ID"
        lay_hi["yaxis"]["title"] = "Health Index"
        lay_hi["yaxis"]["range"] = [0, 1.15]
        fig_hi_dist.update_layout(**lay_hi)
        st.plotly_chart(fig_hi_dist, use_container_width=True)

# HI trend po ciklih
st.markdown('<div class="pm-section">Health Index trend — degradacija po ciklih</div>',
            unsafe_allow_html=True)

try:
    base_dir = os.path.dirname(__file__)
    hi_trend = pd.read_csv(os.path.join(base_dir, "hi_trend.csv"))

    motor_lengths = hi_trend.groupby("engine_id")["cycle"].max()
    selected = (motor_lengths.nlargest(3).index.tolist() +
                motor_lengths.nsmallest(3).index.tolist())

    fig_trend = go.Figure()
    colors = ["#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed", "#0891b2"]

    for i, eng in enumerate(selected):
        eng_data = hi_trend[hi_trend["engine_id"] == eng]
        fig_trend.add_trace(go.Scatter(
            x=eng_data["cycle"], y=eng_data["health_index"],
            mode="lines", name=f"Motor #{eng}",
            line=dict(color=colors[i], width=1.8)
        ))

    fig_trend.add_hline(y=0.22, line_color="#dc2626", line_dash="dash",
                        line_width=1, annotation_text="Critical",
                        annotation_font=dict(color="#dc2626", size=10))
    fig_trend.add_hline(y=0.45, line_color="#d97706", line_dash="dash",
                        line_width=1, annotation_text="Warning",
                        annotation_font=dict(color="#d97706", size=10))

    lay_t = plotly_layout(320)
    lay_t["xaxis"]["title"] = "Cikel"
    lay_t["yaxis"]["title"] = "Health Index"
    lay_t["yaxis"]["range"] = [0, 1.05]
    fig_trend.update_layout(**lay_t)
    st.plotly_chart(fig_trend, use_container_width=True)

    # HI vs RUL korelacija
    st.markdown('<div class="pm-section">Health Index vs RUL — korelacija</div>',
                unsafe_allow_html=True)

    fig_corr = go.Figure()
    fig_corr.add_trace(go.Scatter(
        x=hi_trend["RUL"],
        y=hi_trend["health_index"],
        mode="markers",
        marker=dict(
            color=hi_trend["RUL"],
            colorscale="RdYlGn",
            size=3,
            opacity=0.4,
            colorbar=dict(title="RUL", thickness=12)
        ),
        name="HI vs RUL"
    ))

    # Trend linija
    z = np.polyfit(hi_trend["RUL"], hi_trend["health_index"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(0, 125, 100)
    fig_corr.add_trace(go.Scatter(
        x=x_line, y=p(x_line),
        mode="lines",
        line=dict(color="#dc2626", width=2, dash="dash"),
        name="Trend"
    ))

    corr = hi_trend["RUL"].corr(hi_trend["health_index"])

    lay_corr = plotly_layout(320)
    lay_corr["xaxis"]["title"] = "Pravi RUL [cikli]"
    lay_corr["yaxis"]["title"] = "Health Index"
    lay_corr["yaxis"]["range"] = [0, 1.05]
    lay_corr["title"] = dict(
        text=f"Korelacija HI vs RUL: r = {corr:.3f}",
        font=dict(size=11, color="#64748b", family="Space Mono")
    )
    fig_corr.update_layout(**lay_corr)
    st.plotly_chart(fig_corr, use_container_width=True)

except Exception as e:
    st.warning(f"HI trend ni na voljo: {e}")

except Exception as e:
    st.warning(f"HI trend ni na voljo: {e}")

    # Scatter XGB vs AE vs Ensemble
    st.markdown(
        '<div class="pm-section">Model primerjava — vsi motorji</div>', unsafe_allow_html=True)
    fig_comp = go.Figure()
    fig_comp.add_trace(go.Scatter(
        x=[0, 125], y=[0, 125], mode="lines",
        line=dict(color="#2d3154", dash="dash"), showlegend=False
    ))
    fig_comp.add_trace(go.Scatter(
        x=merged["true_rul"], y=merged["pred_rul"],
        mode="markers", name="XGBoost",
        marker=dict(color="#60a5fa", size=7, opacity=0.75)
    ))
    fig_comp.add_trace(go.Scatter(
        x=merged["true_rul"], y=merged["pred_rul_ae"],
        mode="markers", name="BiLSTM AE",
        marker=dict(color="#a78bfa", size=7, opacity=0.75)
    ))
    fig_comp.add_trace(go.Scatter(
        x=merged["true_rul"], y=merged["pred_rul_ens"],
        mode="markers", name="Ensemble",
        marker=dict(color="#34d399", size=7, opacity=0.75)
    ))
    lay_comp = plotly_layout(380)
    lay_comp["xaxis"]["title"] = "Pravi RUL [cikli]"
    lay_comp["yaxis"]["title"] = "Napovedani RUL [cikli]"
    fig_comp.update_layout(**lay_comp)
    st.plotly_chart(fig_comp, use_container_width=True)

    # Fleet tabela
    st.markdown(
        '<div class="pm-section">Fleet tabela — Health Index</div>', unsafe_allow_html=True)
    disp_hi = merged[["engine_id", "health_index", "gmm_state",
                      "pred_rul", "pred_rul_ae", "pred_rul_ens"]].copy()
    disp_hi["gmm_state"] = disp_hi["gmm_state"].map(state_labels)
    disp_hi.columns = ["Motor", "Health Index",
                       "GMM State", "XGB RUL", "AE RUL", "Ensemble RUL"]
    st.dataframe(disp_hi.sort_values("Health Index").reset_index(drop=True),
                 height=360, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-top:40px; padding-top:16px; border-top:1px solid #1e2130;
     font-family:'Space Mono',monospace; font-size:10px; color:#1e2130; text-align:center;">
    NASA CMAPSS FD001 · XGBoost RMSE 16.6 · BiLSTM AE · Ensemble · Predictive Maintenance
</div>
""", unsafe_allow_html=True)
