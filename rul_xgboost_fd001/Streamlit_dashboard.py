"""
CMAPSS FD001 — Predictive Maintenance Dashboard (finalna verzija)
=================================================================
Instalacija:
    pip install streamlit plotly pandas numpy scikit-learn xgboost joblib requests openai

Zagon:
    streamlit run dashboard.py

Secrets (ustvari .streamlit/secrets.toml):
    OPENAI_API_KEY = "sk-..."
    TELEGRAM_TOKEN = "..."
    TELEGRAM_CHAT_ID = "..."
"""

import os
from dotenv import load_dotenv
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import requests
from sklearn.metrics import mean_squared_error, mean_absolute_error
from openai import OpenAI

# ===========================================================================
# KONFIGURACIJA — mora biti PRVA stvar v scriptu
# ===========================================================================

st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    .metric-card {
        background: #1a1d27; border: 1px solid #2d3148;
        border-radius: 8px; padding: 20px 24px; margin-bottom: 12px;
    }
    .metric-label {
        font-family: 'IBM Plex Mono', monospace; font-size: 11px;
        color: #6b7280; text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 6px;
    }
    .metric-value { font-family: 'IBM Plex Mono', monospace; font-size: 32px; font-weight: 600; color: #f9fafb; }
    .metric-unit  { font-size: 14px; color: #6b7280; margin-left: 4px; }
    .status-ok   { color: #10b981; }
    .status-warn { color: #f59e0b; }
    .status-crit { color: #ef4444; }
    .alert-box   { padding: 14px 18px; border-radius: 6px; font-family: 'IBM Plex Mono', monospace; font-size: 13px; margin-bottom: 12px; }
    .alert-ok    { background: #052e16; border-left: 3px solid #10b981; color: #6ee7b7; }
    .alert-warn  { background: #1c1407; border-left: 3px solid #f59e0b; color: #fcd34d; }
    .alert-crit  { background: #1f0909; border-left: 3px solid #ef4444; color: #fca5a5; }
</style>
""", unsafe_allow_html=True)

# ===========================================================================
# KONSTANTE — enake kot v rul_xgboost_fd001.py
# ===========================================================================

COLS = (
    ["engine_id", "cycle"] +
    [f"op{i}" for i in range(1, 4)] +
    [f"s{i}" for i in range(1, 22)]
)

DROP_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
DROP_OPS = ["op3"]
FEATURE_COLS = [c for c in COLS[2:] if c not in DROP_SENSORS + DROP_OPS]
CLIP_RUL = 125
ALARM_RUL = 50
KRITICNO_RUL = 20

# ===========================================================================
# SECRETS
# ===========================================================================

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY",  "")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# ===========================================================================
# FUNKCIJE
# ===========================================================================


@st.cache_resource
def load_model_and_scaler():
    try:
        model = joblib.load("xgb_rul_fd001.pkl")
        scaler = joblib.load("scaler_fd001.pkl")
        return model, scaler
    except FileNotFoundError:
        st.error(
            "Model ni najden! Najprej poženi rul_xgboost_fd001.py da generiraš xgb_rul_fd001.pkl")
        st.stop()


def feature_engineering(df):
    """
    MORA biti identično kot v rul_xgboost_fd001.py sekcija 3!
    """
    df = df.copy()

    # Korak 1: Smoothing
    for col in FEATURE_COLS:
        df[col] = df.groupby("engine_id")[col].transform(
            lambda x: x.rolling(3, min_periods=1).mean()
        )

    # Korak 2: Rolling mean/std — okna 5, 10, 20
    roll_cols = []
    for window in [5, 10, 20]:
        for col in FEATURE_COLS:
            df[f"{col}_rmean_{window}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            df[f"{col}_rstd_{window}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.rolling(window, min_periods=1).std().fillna(0)
            )
            roll_cols.extend([f"{col}_rmean_{window}", f"{col}_rstd_{window}"])

    # Korak 3: Lagi 1 in 3
    lag_cols = []
    for lag in [1, 3]:
        for col in FEATURE_COLS:
            df[f"{col}_lag_{lag}"] = df.groupby(
                "engine_id")[col].shift(lag).fillna(0)
            lag_cols.append(f"{col}_lag_{lag}")

    # Korak 4: Temperaturna razlika
    if "s4" in FEATURE_COLS and "s11" in FEATURE_COLS:
        df["temp_diff_egt"] = df["s11"] - df["s4"]
        lag_cols.append("temp_diff_egt")

    # Korak 5: Kumulativna sprememba
    cum_cols = []
    for col in ["s2", "s4", "s15"]:
        df[f"{col}_cum_change"] = df.groupby("engine_id")[col].transform(
            lambda x: x - x.iloc[0]
        )
        cum_cols.append(f"{col}_cum_change")

    ALL_FEATURES = FEATURE_COLS + roll_cols + lag_cols + cum_cols
    return df, ALL_FEATURES


def predict_rul(df, model, scaler):
    df_fe, ALL_FEATURES = feature_engineering(df)
    df_fe[ALL_FEATURES] = scaler.transform(df_fe[ALL_FEATURES])
    last = df_fe.groupby("engine_id").last().reset_index()
    preds = np.clip(model.predict(last[ALL_FEATURES]), 0, CLIP_RUL)
    last["pred_rul"] = preds
    return last[["engine_id", "pred_rul"]]


def get_ai_explanation(engine_id, pred_rul, last_row):
    if not OPENAI_API_KEY:
        return "OpenAI API ključ ni nastavljen v secrets."
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        top_sensors = {col: round(float(last_row[col]), 3) for col in [
            "s2", "s4", "s11", "s15"] if col in last_row}
        prompt = f"""
Motor #{engine_id} ima napovedan RUL {pred_rul:.0f} ciklov.
Vrednosti ključnih senzorjev v zadnjem ciklu: {top_sensors}.

V 2-3 stavkih razloži zakaj motor degradira na podlagi teh senzorjev.
Omeni kateri senzor kaže na degradacijo in kaj to pomeni fizikalno (HPC, turbina, temperatura).
Govori kot inženir vzdrževanja, ne kot računalnik.
"""
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=120
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Napaka pri GPT razlagi: {e}"


def send_telegram(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return False, "Telegram ni konfiguriran v secrets."
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        params = {"chat_id": TELEGRAM_CHAT_ID,
                  "text": message, "parse_mode": "HTML"}
        r = requests.get(url, params=params, timeout=5)
        if r.status_code == 200:
            save_alert_log(message)
            return True, "Poslano!"
        return False, f"Napaka: {r.text}"
    except Exception as e:
        return False, str(e)


def save_alert_log(message):
    """Shrani alert v alerts_log.txt z datumom in uro."""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] {message.replace('<b>', '').replace('</b>', '')}\n"
    with open("alerts_log.txt", "a", encoding="utf-8") as f:
        f.write(log_line)


def status_info(rul):
    if rul <= KRITICNO_RUL:
        return "status-crit", "alert-crit", "🔴 KRITIČNO"
    if rul <= ALARM_RUL:
        return "status-warn", "alert-warn", "🟡 OPOZORILO"
    return "status-ok", "alert-ok", "🟢 V REDU"


# ===========================================================================
# SIDEBAR — upload + nastavitve
# ===========================================================================

with st.sidebar:
    st.markdown("### ⚙️ PM Dashboard")
    st.markdown("NASA CMAPSS FD001 · XGBoost")
    st.markdown("---")

    st.markdown("**PODATKI**")
    uploaded_test = st.file_uploader("test_FD001.txt", type="txt")
    uploaded_rul = st.file_uploader("RUL_FD001.txt",  type="txt")

    use_saved = st.checkbox(
        "Uporabi test_preds.csv (že izračunano)", value=True)

    st.markdown("---")
    st.markdown("**PRAGOVI**")
    ALARM_RUL = st.slider("Opozorilo (cikli)",  10, 80, 50)
    KRITICNO_RUL = st.slider("Kritično (cikli)",    5, 40, 20)

# ===========================================================================
# NALAGANJE PODATKOV
# ===========================================================================

model, scaler = load_model_and_scaler()

# Pridobi napovedi — ali iz CSV ali iz svežega izračuna
if use_saved:
    try:
        preds_df = pd.read_csv("test_preds.csv")
        preds_df = preds_df[["engine_id", "pred_rul", "true_rul"]].copy()
        test_df = None
    except FileNotFoundError:
        st.warning(
            "test_preds.csv ni najden — uploadaj podatke ali poženi model.")
        st.stop()

elif uploaded_test and uploaded_rul:
    test_df = pd.read_csv(uploaded_test, sep=r"\s+", header=None, names=COLS)
    rul_df = pd.read_csv(uploaded_rul,  header=None, names=["true_rul"])
    with st.spinner("Računam napovedi..."):
        preds_df = predict_rul(test_df, model, scaler)
        preds_df["true_rul"] = np.clip(
            rul_df["true_rul"].values[:len(preds_df)], 0, CLIP_RUL)
else:
    st.info(
        "Uploadaj test_FD001.txt in RUL_FD001.txt ali omogoči 'Uporabi test_preds.csv'.")
    st.stop()

preds_df["error"] = preds_df["pred_rul"] - preds_df["true_rul"]
preds_df["abs_error"] = preds_df["error"].abs()

# Fleet statistike
n_crit = (preds_df["pred_rul"] <= KRITICNO_RUL).sum()
n_warn = ((preds_df["pred_rul"] > KRITICNO_RUL) &
          (preds_df["pred_rul"] <= ALARM_RUL)).sum()
n_ok = (preds_df["pred_rul"] > ALARM_RUL).sum()

with st.sidebar:
    st.markdown("---")
    st.markdown("**FLEET STATUS**")
    st.markdown(f"""
    <div class="alert-crit alert-box">🔴 Kritično: {n_crit}</div>
    <div class="alert-warn alert-box">🟡 Opozorilo: {n_warn}</div>
    <div class="alert-ok   alert-box">🟢 V redu: {n_ok}</div>
    """, unsafe_allow_html=True)

# ===========================================================================
# TABS
# ===========================================================================

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Napovedi & Fleet", "📈 Metrike & Eval", "🔔 Alerti & AI Razlage", "🫀 Health Index (AE)"])

# ---------------------------------------------------------------------------
# TAB 1 — Napovedi
# ---------------------------------------------------------------------------
with tab1:

    # Motor selector
    engine_id = st.selectbox(
        "Izberi motor",
        options=preds_df["engine_id"].tolist(),
        format_func=lambda x: f"Motor #{x:03d}"
    )

    row = preds_df[preds_df["engine_id"] == engine_id].iloc[0]
    pred = float(row["pred_rul"])
    true = float(row["true_rul"])
    err = float(row["error"])

    status_cls, alert_cls, status_txt = status_info(pred)
    deg_pct = min(100, max(0, (1 - pred / CLIP_RUL) * 100))

    # Header
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:16px; margin-bottom:20px;">
        <div style="font-family:'IBM Plex Mono',monospace; font-size:20px; font-weight:600; color:#f9fafb;">Motor #{engine_id:03d}</div>
        <div class="alert-box {alert_cls}" style="margin:0; padding:8px 14px;">{status_txt}</div>
    </div>
    """, unsafe_allow_html=True)

    # 4 metrike
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Napovedani RUL</div><div class="metric-value {status_cls}">{pred:.0f}<span class="metric-unit">ciklov</span></div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Pravi RUL</div><div class="metric-value">{true:.0f}<span class="metric-unit">ciklov</span></div></div>', unsafe_allow_html=True)
    with c3:
        err_cls = "status-crit" if abs(
            err) > 20 else "status-warn" if abs(err) > 10 else "status-ok"
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Napaka modela</div><div class="metric-value {err_cls}">{err:+.0f}<span class="metric-unit">ciklov</span></div></div>', unsafe_allow_html=True)
    with c4:
        deg_cls = "status-crit" if deg_pct > 85 else "status-warn" if deg_pct > 65 else "status-ok"
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Degradacija</div><div class="metric-value {deg_cls}">{deg_pct:.0f}<span class="metric-unit">%</span></div></div>', unsafe_allow_html=True)

    # Grafi
    col_l, col_r = st.columns([1.4, 1])

    with col_l:
        st.markdown("##### Napovedi vs Pravi RUL — vsi motorji")
        colors = ["#ef4444" if r <= KRITICNO_RUL else "#f59e0b" if r <= ALARM_RUL else "#3b82f6"
                  for r in preds_df["pred_rul"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 125], y=[0, 125], mode="lines",
                                 line=dict(color="#374151", dash="dash", width=1), showlegend=False))
        fig.add_trace(go.Scatter(
            x=preds_df["true_rul"], y=preds_df["pred_rul"],
            mode="markers", marker=dict(color=colors, size=7, opacity=0.8),
            text=[f"Motor #{int(r.engine_id)}<br>Pravi: {r.true_rul:.0f}<br>Napoved: {r.pred_rul:.0f}" for _,
                  r in preds_df.iterrows()],
            hoverinfo="text", name="Motorji"
        ))
        fig.add_trace(go.Scatter(x=[true], y=[pred], mode="markers",
                                 marker=dict(color="#ffffff", size=14, symbol="star",
                                             line=dict(color="#6366f1", width=2)),
                                 name=f"Motor #{engine_id}", hoverinfo="skip"))
        rmse = np.sqrt(
            ((preds_df["pred_rul"] - preds_df["true_rul"])**2).mean())
        fig.update_layout(
            paper_bgcolor="#1a1d27", plot_bgcolor="#1a1d27",
            font=dict(color="#9ca3af", family="IBM Plex Mono"),
            height=360, margin=dict(l=40, r=20, t=40, b=40),
            title=dict(text=f"RMSE={rmse:.1f}",
                       font=dict(size=11, color="#6b7280")),
            xaxis=dict(title="Pravi RUL",
                       gridcolor="#1f2937", color="#6b7280"),
            yaxis=dict(title="Napovedani RUL",
                       gridcolor="#1f2937", color="#6b7280"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown("##### RUL Gauge — izbrani motor")
        gauge_col = "#ef4444" if pred <= KRITICNO_RUL else "#f59e0b" if pred <= ALARM_RUL else "#10b981"
        fig2 = go.Figure(go.Indicator(
            mode="gauge+number", value=pred,
            number=dict(font=dict(color=gauge_col,
                        family="IBM Plex Mono", size=44), suffix=" ciklov"),
            gauge=dict(
                axis=dict(range=[0, 125], tickfont=dict(
                    color="#6b7280", family="IBM Plex Mono")),
                bar=dict(color=gauge_col), bgcolor="#0f1117", borderwidth=0,
                steps=[
                    dict(range=[0, KRITICNO_RUL], color="#1f0909"),
                    dict(range=[KRITICNO_RUL, ALARM_RUL], color="#1c1407"),
                    dict(range=[ALARM_RUL, 125], color="#052e16"),
                ]
            )
        ))
        fig2.update_layout(paper_bgcolor="#1a1d27", font=dict(color="#9ca3af"),
                           margin=dict(l=20, r=20, t=20, b=20), height=280)
        st.plotly_chart(fig2, use_container_width=True)

    # Senzorske trajektorije (če imamo test_df)
    if test_df is not None:
        st.markdown(
            "##### Senzorske trajektorije — Motor #{:03d}".format(engine_id))
        eng_data = test_df[test_df["engine_id"] == engine_id]
        fig3 = go.Figure()
        for col, color in zip(["s2", "s4", "s11"], ["#3b82f6", "#10b981", "#f59e0b"]):
            fig3.add_trace(go.Scatter(x=eng_data["cycle"], y=eng_data[col],
                                      mode="lines", name=col, line=dict(color=color, width=1.5)))
        fig3.update_layout(
            paper_bgcolor="#1a1d27", plot_bgcolor="#1a1d27",
            font=dict(color="#9ca3af", family="IBM Plex Mono"),
            height=280, margin=dict(l=40, r=20, t=30, b=40),
            xaxis=dict(title="Cikel", gridcolor="#1f2937", color="#6b7280"),
            yaxis=dict(title="Vrednost senzorja",
                       gridcolor="#1f2937", color="#6b7280"),
            legend=dict(bgcolor="#1a1d27")
        )
        st.plotly_chart(fig3, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2 — Metrike
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("### Model Performance")

    rmse = np.sqrt(mean_squared_error(
        preds_df["true_rul"], preds_df["pred_rul"]))
    mae = mean_absolute_error(preds_df["true_rul"], preds_df["pred_rul"])
    corr = np.corrcoef(preds_df["true_rul"], preds_df["pred_rul"])[0, 1]
    diff = preds_df["pred_rul"] - preds_df["true_rul"]
    nasa = float(
        np.sum(np.where(diff < 0, np.exp(-diff/13)-1, np.exp(diff/10)-1)))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RMSE",        f"{rmse:.2f} ciklov")
    m2.metric("MAE",         f"{mae:.2f} ciklov")
    m3.metric("Korelacija R", f"{corr:.3f}")
    m4.metric("NASA Score",  f"{nasa:.0f}")

    # Histogram napak
    st.markdown("##### Porazdelitev napak")
    errors = preds_df["error"].values
    fig4 = go.Figure()
    fig4.add_trace(go.Histogram(x=errors, nbinsx=25,
                   marker_color="#6366f1", opacity=0.8))
    fig4.add_vline(x=0,            line_color="#ef4444", line_width=2)
    fig4.add_vline(x=errors.mean(), line_color="#f59e0b",
                   line_dash="dash", line_width=1.5)
    fig4.update_layout(
        paper_bgcolor="#1a1d27", plot_bgcolor="#1a1d27",
        font=dict(color="#9ca3af", family="IBM Plex Mono"),
        height=300, margin=dict(l=40, r=20, t=20, b=40),
        xaxis=dict(
            title="Napaka (napovedano − pravo) [cikli]", gridcolor="#1f2937", color="#6b7280"),
        yaxis=dict(title="N motorjev", gridcolor="#1f2937", color="#6b7280"),
    )
    st.plotly_chart(fig4, use_container_width=True)

    # Tabela vseh motorjev
    st.markdown("##### Fleet tabela")
    display = preds_df[["engine_id", "pred_rul",
                        "true_rul", "error", "abs_error"]].copy()
    display.columns = ["Motor", "Napoved RUL",
                       "Pravi RUL", "Napaka", "Abs napaka"]
    st.dataframe(display.sort_values("Napoved RUL").reset_index(drop=True),
                 height=320, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3 — Alerti & AI razlage
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("### Alerti & AI Razlage")

    # Samo motorji ki potrebujejo pozornost
    alert_df = preds_df[preds_df["pred_rul"]
                        <= ALARM_RUL].sort_values("pred_rul")

    if alert_df.empty:
        st.markdown(
            '<div class="alert-box alert-ok">✅ Vsi motorji so v redu — nobeden ne presega praga opozorila.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f"**{len(alert_df)} motorjev potrebuje pozornost:**")

        for _, row in alert_df.iterrows():
            eng = int(row["engine_id"])
            rul = float(row["pred_rul"])
            status_cls, alert_cls, status_txt = status_info(rul)

            with st.expander(f"Motor #{eng:03d} — RUL: {rul:.0f} ciklov — {status_txt}"):
                col_a, col_b = st.columns([1, 1])

                with col_a:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Status</div>
                        <div class="metric-value {status_cls}" style="font-size:20px">{status_txt}</div>
                        <div style="font-family:'IBM Plex Mono',monospace; font-size:12px; color:#6b7280; margin-top:8px">
                            Napoved: {rul:.0f} ciklov<br>
                            Pravi RUL: {float(row['true_rul']):.0f} ciklov<br>
                            Napaka: {float(row['error']):+.0f} ciklov
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                with col_b:
                    # AI razlaga
                    if st.button(f"🤖 GPT razlaga", key=f"ai_{eng}"):
                        last_row = preds_df[preds_df["engine_id"]
                                            == eng].iloc[0]
                        with st.spinner("Generiram razlago..."):
                            explanation = get_ai_explanation(
                                eng, rul, last_row)
                        st.markdown(f"""
                        <div class="alert-box alert-warn">{explanation}</div>
                        """, unsafe_allow_html=True)

                # Telegram gumb
                msg = f"⚠️ <b>PM Alert</b>\nMotor #{eng:03d}\nRUL: {rul:.0f} ciklov\nStatus: {status_txt}"
                if st.button(f"📱 Pošlji Telegram alert", key=f"tg_{eng}"):
                    ok, info = send_telegram(msg)
                    if ok:
                        st.success(f"✅ {info}")
                    else:
                        st.error(f"❌ {info}")

    st.markdown("---")
    st.markdown("---")
    st.markdown("##### Alert log")

    try:
        with open("alerts_log.txt", "r", encoding="utf-8") as f:
            logs = f.readlines()
        if logs:
            st.code("".join(logs[-20:]), language="text")
        else:
            st.info("Se ni poslanih alertov.")
    except FileNotFoundError:
        st.info("Se ni poslanih alertov — log bo ustvarjen ob prvem alertu.")

    if st.button("Pocisti log"):
        with open("alerts_log.txt", "w", encoding="utf-8") as f:
            f.write("")
        st.success("Log pociscen.")
        st.rerun()

# ---------------------------------------------------------------------------
# TAB 4 — Health Index (LSTM Autoencoder + GMM)
# ---------------------------------------------------------------------------
with tab4:
    st.markdown("### 🫀 Health Index — LSTM Autoencoder + GMM (Unsupervised)")

    st.markdown("""
    <div class="alert-box alert-warn" style="margin-bottom:20px">
        ℹ️ Ta tab prikazuje rezultate <b>unsupervised</b> modela.<br>
        Model se ni učil iz RUL labelov — naučil se je samo "zdravega" delovanja.
    </div>
    """, unsafe_allow_html=True)

    # Naloži rezultate iz unsupervised modela
    try:
        ae_df = pd.read_csv("ae_results.csv")

        # Popravek imena stolpca (tvoja unsupervised koda shrani "pred_rul")
        if "pred_rul" in ae_df.columns and "pred_rul_ae" not in ae_df.columns:
            ae_df = ae_df.rename(columns={"pred_rul": "pred_rul_ae"})

        # Združimo z XGBoost rezultati
        merged = preds_df.merge(
            ae_df[["engine_id", "last_hi", "last_state", "pred_rul_ae"]],
            on="engine_id",
            how="left"
        )

        # Fallback če kakšen motor manjka AE podatke
        merged["pred_rul_ae"] = merged["pred_rul_ae"].fillna(
            merged["pred_rul"])

        ae_available = True

    except FileNotFoundError:
        ae_available = False
        st.error(
            "`ae_results.csv` ni najden! Najprej poženi `autoencoder_gmm_fd001.py`")
    except Exception as e:
        ae_available = False
        st.error(f"Napaka pri nalaganju ae_results.csv: {e}")

    if ae_available:
        # Fleet statistike za HI
        n_hi_crit = (merged["last_hi"] <= 0.2).sum()
        n_hi_warn = ((merged["last_hi"] > 0.2) &
                     (merged["last_hi"] <= 0.4)).sum()
        n_hi_ok = (merged["last_hi"] > 0.4).sum()

        state_labels = {0: "🟢 Zdrav", 1: "🟡 Degradiran", 2: "🔴 Kritičen"}

        # Izberi motor
        ae_engine = st.selectbox(
            "Izberi motor",
            options=merged["engine_id"].tolist(),
            format_func=lambda x: f"Motor #{int(x):03d}",
            key="ae_engine_select"
        )

        row = merged[merged["engine_id"] == ae_engine].iloc[0]

        hi_val = float(row["last_hi"])
        state_val = int(row.get("last_state", 1))
        xgb_rul = float(row["pred_rul"])
        ae_rul = float(row["pred_rul_ae"])

        # Status
        if hi_val <= 0.2:
            hi_cls, hi_alert, hi_txt = "status-crit", "alert-crit", "🔴 KRITIČNO"
        elif hi_val <= 0.4:
            hi_cls, hi_alert, hi_txt = "status-warn", "alert-warn", "🟡 OPOZORILO"
        else:
            hi_cls, hi_alert, hi_txt = "status-ok", "alert-ok", "🟢 ZDRAV"

        state_label = state_labels.get(state_val, "Neznano")

        # Header
        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:16px; margin-bottom:20px;">
            <div style="font-family:'IBM Plex Mono',monospace; font-size:20px; font-weight:600; color:#f9fafb;">
                Motor #{int(ae_engine):03d}
            </div>
            <div class="alert-box {hi_alert}" style="margin:0; padding:8px 14px;">{hi_txt}</div>
        </div>
        """, unsafe_allow_html=True)

        # Metrike
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Health Index", f"{hi_val:.3f}")
        c2.metric("GMM Stanje", state_label)
        c3.metric("XGBoost RUL", f"{xgb_rul:.0f} ciklov")
        c4.metric("AE ocena RUL", f"{ae_rul:.0f} ciklov")

        # HI Gauge
        gauge_color = "#ef4444" if hi_val <= 0.2 else "#f59e0b" if hi_val <= 0.4 else "#10b981"
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=hi_val,
            number=dict(font=dict(color=gauge_color,
                        size=48, family="IBM Plex Mono")),
            gauge=dict(
                axis=dict(range=[0, 1]),
                bar=dict(color=gauge_color),
                steps=[
                    dict(range=[0, 0.2], color="#1f0909"),
                    dict(range=[0.2, 0.4], color="#1c1407"),
                    dict(range=[0.4, 1.0], color="#052e16")
                ]
            )
        ))
        fig_gauge.update_layout(
            height=280, paper_bgcolor="#1a1d27", margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Avtomatski Telegram alert za kritičen HI
        if hi_val <= 0.2 and "hi_alert_sent" not in st.session_state:
            msg = f"🚨 <b>KRITIČEN HEALTH INDEX</b>\nMotor #{int(ae_engine):03d}\nHI: {hi_val:.3f}\nXGBoost RUL: {xgb_rul:.0f} ciklov"
            success, info = send_telegram(msg)
            if success:
                st.success("Kritičen HI alert poslan na Telegram!")
            st.session_state.hi_alert_sent = True

        # Primerjava XGBoost vs AE
        st.markdown("---")
        st.markdown("##### Primerjava XGBoost vs Autoencoder")
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Scatter(x=merged["true_rul"], y=merged["pred_rul"],
                                      mode="markers", name="XGBoost (supervised)",
                                      marker=dict(color="#3b82f6", size=7, opacity=0.7)))
        fig_comp.add_trace(go.Scatter(x=merged["true_rul"], y=merged["pred_rul_ae"],
                                      mode="markers", name="LSTM AE (unsupervised)",
                                      marker=dict(color="#9C27B0", size=7, opacity=0.7)))
        fig_comp.add_trace(go.Scatter(x=[0, 125], y=[0, 125], mode="lines",
                                      line=dict(color="#374151", dash="dash"), showlegend=False))
        fig_comp.update_layout(
            height=380, paper_bgcolor="#1a1d27", plot_bgcolor="#1a1d27",
            font=dict(color="#9ca3af", family="IBM Plex Mono"),
            xaxis_title="Pravi RUL [cikli]",
            yaxis_title="Napovedani RUL [cikli]"
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        # Fleet tabela
        st.markdown("##### Fleet tabela — Health Index")
        display = merged[["engine_id", "last_hi",
                          "last_state", "pred_rul", "pred_rul_ae"]].copy()
        display["last_state"] = display["last_state"].map(state_labels)
        display.columns = ["Motor", "Health Index",
                           "GMM State", "XGBoost RUL", "AE RUL"]
        st.dataframe(display.sort_values("Health Index").reset_index(drop=True),
                     height=350, use_container_width=True)

    else:
        st.info("Ko boš zagnal unsupervised model in ustvaril `ae_results.csv`, se bo tukaj prikazal Health Index.")

# ===========================================================================
# FOOTER
# ===========================================================================
st.markdown("---")
st.markdown("""
<div style="font-family:'IBM Plex Mono',monospace; font-size:11px; color:#374151; text-align:center">
    NASA CMAPSS FD001 · XGBoost RUL + LSTM Autoencoder · Predictive Maintenance Demo
</div>
""", unsafe_allow_html=True)
